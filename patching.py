"""Stage patching: retarget retrieved cues onto an arbitrary (unseen) stage.

Implements supplementary Sec. D / Fig. 4 of the paper:

    retrieved commands C_out = <p_norm, c_req, Attribute, val>   (source stage)
    target digital twin (MVR or stage JSON)                       (target stage)
        1. Coordinate Projection   real xyz -> normalized x_hat
        2. Cost Matrix             C_ij = w_s*||p_norm_i - x_hat_j|| + w_h*hw_penalty(c_req_i, c_j)
        3. Optimal Permutation     Kuhn-Munkres (scipy linear_sum_assignment)
    -> Logical Layout Map (source fixture -> target fixture)
    -> Patch Table (target fixture -> DMX universe/address)
    -> cues rewritten with target fixture ids / attribute names

A *conflict* is two commands inside one execution window that assign different
values to the same (fixture, attribute) pair. After assignment every target
fixture is owned by at most one assignment row, so conflicts are 0 by
construction; the metrics re-check this explicitly.

Choices the paper leaves open are fields of PatchConfig (see README / report).
"""

from __future__ import annotations

import io
import json
import os
import re
import uuid
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

# ---------------------------------------------------------------------------
# Attribute families / capability vector c = [c_pan, c_tilt, c_rgb, c_cmy, c_gobo, ...]
# ---------------------------------------------------------------------------

FAMILIES = (
    'pan', 'tilt', 'dimmer', 'rgb', 'cmy', 'color_wheel', 'gobo', 'prism',
    'zoom', 'focus', 'frost', 'iris', 'shutter', 'blade', 'effect',
)
FAMILY_INDEX = {f: i for i, f in enumerate(FAMILIES)}
HARD_FAMILIES = ('pan', 'tilt', 'dimmer')
COLOR_MIX = ('rgb', 'cmy')

# GDTF attribute name -> grandMA2 attribute name (the console we export to).
# MA2 exposes both additive and subtractive mixing through COLORRGB1..n, so a
# CMY fixture still receives COLORRGB values (MA2 converts internally).
GDTF_TO_MA2 = {
    'DIMMER': 'DIM', 'PAN': 'PAN', 'TILT': 'TILT',
    'COLORADD_R': 'COLORRGB1', 'COLORADD_G': 'COLORRGB2', 'COLORADD_B': 'COLORRGB3',
    'COLORADD_A': 'COLORRGB4', 'COLORADD_W': 'COLORRGB5',
    'COLORRGB_RED': 'COLORRGB1', 'COLORRGB_GREEN': 'COLORRGB2', 'COLORRGB_BLUE': 'COLORRGB3',
    'COLORSUB_C': 'COLORRGB1', 'COLORSUB_M': 'COLORRGB2', 'COLORSUB_Y': 'COLORRGB3',
    'COLOR1': 'COLOR1', 'COLOR2': 'COLOR2', 'CTO': 'CTO', 'CTC': 'CTC',
    'GOBO1': 'GOBO1', 'GOBO1POS': 'GOBO1_POS', 'GOBO2': 'GOBO2', 'GOBO2POS': 'GOBO2_POS',
    'PRISM1': 'PRISMA1', 'PRISM1POS': 'PRISMA1_POS', 'PRISM2': 'PRISMA2',
    'ZOOM': 'ZOOM', 'FOCUS1': 'FOCUS', 'FROST1': 'FROST', 'IRIS': 'IRIS',
    'SHUTTER1': 'SHUTTER', 'SHUTTER1STROBE': 'SHUTTER',
}

_FAMILY_RULES = [
    ('pan', r'^PAN\d?$'),
    ('tilt', r'^TILT\d?$'),
    ('dimmer', r'^(DIM\d?|DIMMER|INTENSITY|WHITE DIMMER)$'),
    ('cmy', r'^(CMYMACRO|CYMMACRO|COLORSUB_.*)$'),
    ('rgb', r'^(COLORRGB\d+|COLORHSB\d|HUE|TINT|COLORADD_.*|COLORRGB_.*|COLORMIXER\d?)$'),
    ('color_wheel', r'^(COLOR\d|COLORMACROS?|CTO|CTC|CCT|COLORTEMPERATURE)$'),
    ('gobo', r'^(GOBO ?\d*(_POS|_ROT|POS|ROT)?|GOBOMACRO)$'),
    ('prism', r'^(PRISMA?\d*(_POS|_ROT|POS|ROT| ROT)?|PRISMMACRO|PISM2( ROT)?)$'),
    ('zoom', r'^ZOOM\d?(POS)?$'),
    ('focus', r'^(FOCUS\d?|AUTOFOCUS|UPFOCUS|DOWNFOCUS)$'),
    ('frost', r'^(FROST\d?|LIGHTFROST|H FROST)$'),
    ('iris', r'^(IRIS\d?|IRIS MACRO|IRISMACRO)$'),
    ('shutter', r'^(SHUTTER\d?|STROBE|MASTERSHUTTERSTROBE|WSTROBE|SHUTTER\dSTROBE)$'),
    ('blade', r'^(BLADE.*|SHAPER ROT|BEAMSHAPER|BARNDOOR\d)$'),
    ('effect', r'^(EFFECT(WHEEL|INDEXROTATE|MACROS)\d?|ANIMATIONWHEEL|ANIMATIONINDEXROTATE|EFFECTS\d.*|ANIMATION.*)$'),
]
_FAMILY_RE = [(f, re.compile(p)) for f, p in _FAMILY_RULES]


def to_ma2_attribute(name: str) -> str:
    """Canonical (grandMA2) spelling of an attribute name from MA2 or GDTF."""
    key = name.strip().upper()
    return GDTF_TO_MA2.get(key, key)


def attribute_family(name: str) -> str:
    """Family of one attribute; 'other' for control/macro/speed channels."""
    key = to_ma2_attribute(name)
    raw = name.strip().upper()
    for fam, rx in _FAMILY_RE:
        if rx.match(raw) or rx.match(key):
            return fam
    return 'other'


def capability_vector(attributes: Iterable[str]) -> np.ndarray:
    """Binary c vector over FAMILIES ('other' attributes are not part of c)."""
    vec = np.zeros(len(FAMILIES), dtype=np.float32)
    for a in attributes:
        fam = attribute_family(a)
        if fam in FAMILY_INDEX:
            vec[FAMILY_INDEX[fam]] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Stage model
# ---------------------------------------------------------------------------

@dataclass
class Fixture:
    fid: str
    position: Tuple[float, float, float]          # real coordinates (metres)
    attributes: List[str]                         # attribute names (MA2 or GDTF)
    name: str = ''
    fixture_type: str = ''
    universe: Optional[int] = None
    address: Optional[int] = None
    footprint: int = 0

    def __post_init__(self):
        self.fid = str(self.fid)
        self.position = tuple(float(v) for v in self.position)
        self.ma2_attributes = {to_ma2_attribute(a) for a in self.attributes}
        self.families = {attribute_family(a) for a in self.attributes} - {'other'}
        self.capability = capability_vector(self.attributes)


@dataclass
class Stage:
    name: str
    fixtures: List[Fixture]
    source: str = ''

    def __post_init__(self):
        self.by_id = {f.fid: f for f in self.fixtures}

    @property
    def positions(self) -> np.ndarray:
        return np.array([f.position for f in self.fixtures], dtype=np.float64).reshape(-1, 3)

    def to_json(self) -> dict:
        return {
            'name': self.name,
            'fixtures': [{
                'fid': f.fid, 'name': f.name, 'fixture_type': f.fixture_type,
                'position': list(f.position), 'attributes': list(f.attributes),
                'universe': f.universe, 'address': f.address, 'footprint': f.footprint,
            } for f in self.fixtures],
        }

    @classmethod
    def from_json(cls, data: dict, source: str = '') -> 'Stage':
        fx = [Fixture(fid=d['fid'], position=d['position'], attributes=d.get('attributes', []),
                      name=d.get('name', ''), fixture_type=d.get('fixture_type', ''),
                      universe=d.get('universe'), address=d.get('address'),
                      footprint=d.get('footprint', 0))
              for d in data['fixtures']]
        return cls(name=data.get('name', ''), fixtures=fx, source=source)


def normalize_coords(points: np.ndarray, mode: str = 'center_isotropic') -> np.ndarray:
    """Coordinate Projection into the shared normalized space.

    center_isotropic: origin at bounding-box centre, divide by the largest
        half-extent -> [-1, 1] on the longest axis, aspect ratio preserved.
    minmax: per-axis min-max to [-1, 1] (aspect ratio not preserved).
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(P) == 0:
        return P
    lo, hi = P.min(axis=0), P.max(axis=0)
    centre = (lo + hi) / 2.0
    half = (hi - lo) / 2.0
    if mode == 'minmax':
        half = np.where(half > 1e-9, half, 1.0)
        return (P - centre) / half
    if mode == 'center_isotropic':
        scale = half.max()
        return (P - centre) / (scale if scale > 1e-9 else 1.0)
    raise ValueError(f'unknown normalization mode: {mode}')


# ---------------------------------------------------------------------------
# Stage IO: stage JSON and MVR (GeneralSceneDescription.xml + GDTF)
# ---------------------------------------------------------------------------

def _strip_ns(root: ET.Element):
    for el in root.iter():
        if isinstance(el.tag, str) and '}' in el.tag:
            el.tag = el.tag.split('}', 1)[1]


def _parse_matrix(text: Optional[str]) -> np.ndarray:
    """MVR Matrix '{ux,uy,uz}{vx,vy,vz}{wx,wy,wz}{ox,oy,oz}' -> 4x4 row-vector form (mm)."""
    M = np.eye(4)
    if not text:
        return M
    rows = re.findall(r'\{([^}]*)\}', text)
    if len(rows) != 4:
        return M
    for i, r in enumerate(rows):
        M[i, :3] = [float(v) for v in r.split(',')]
    return M


def _format_matrix(pos_mm: Sequence[float]) -> str:
    x, y, z = (float(v) for v in pos_mm)
    return f'{{1,0,0}}{{0,1,0}}{{0,0,1}}{{{x:.3f},{y:.3f},{z:.3f}}}'


def _gdtf_modes(gdtf_bytes: bytes) -> Tuple[str, Dict[str, List[str]]]:
    with zipfile.ZipFile(io.BytesIO(gdtf_bytes)) as gz:
        root = ET.fromstring(gz.read('description.xml'))
    _strip_ns(root)
    ft = root.find('FixtureType')
    type_name = ft.get('Name', '') if ft is not None else ''
    modes = {}
    for mode in root.iter('DMXMode'):
        attrs = []
        for lc in mode.iter('LogicalChannel'):
            a = lc.get('Attribute')
            if a and a not in attrs:
                attrs.append(a)
        modes[mode.get('Name', '')] = attrs
    return type_name, modes


def _parse_address(text: str) -> Tuple[Optional[int], Optional[int]]:
    text = (text or '').strip()
    if not text:
        return None, None
    if '.' in text:
        u, a = text.split('.', 1)
        return int(u), int(a)
    absolute = int(text)
    return (absolute - 1) // 512 + 1, (absolute - 1) % 512 + 1


def load_mvr(path: str, profiles: Optional[Dict[str, List[str]]] = None) -> Stage:
    """Parse an MVR file into a Stage.

    Positions compose the Matrix of every enclosing Layer/GroupObject/Truss.
    Capabilities come from the embedded GDTF (DMXMode -> LogicalChannel
    Attribute). `profiles` (GDTFSpec -> attribute list) is a fallback for
    GDTF files that are not bundled in the archive.
    """
    profiles = profiles or {}
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        root = ET.fromstring(z.read('GeneralSceneDescription.xml'))
        _strip_ns(root)
        gdtf_cache: Dict[str, Tuple[str, Dict[str, List[str]]]] = {}

        def gdtf(spec: str):
            if spec in gdtf_cache:
                return gdtf_cache[spec]
            fname = spec if spec.lower().endswith('.gdtf') else spec + '.gdtf'
            info = ('', {})
            if fname in names:
                info = _gdtf_modes(z.read(fname))
            gdtf_cache[spec] = info
            return info

        fixtures: List[Fixture] = []
        container_tags = {'Layer', 'GroupObject', 'Truss', 'SceneObject', 'Support', 'Projector', 'VideoScreen'}

        def walk(el: ET.Element, parent: np.ndarray):
            for child in el:
                tag = child.tag
                if tag == 'Fixture':
                    M = _parse_matrix(child.findtext('Matrix')) @ parent
                    spec = (child.findtext('GDTFSpec') or '').strip()
                    mode = (child.findtext('GDTFMode') or '').strip()
                    type_name, modes = gdtf(spec)
                    attrs = modes.get(mode) or (next(iter(modes.values())) if modes else None)
                    if attrs is None:
                        attrs = profiles.get(spec, [])
                    if not attrs:
                        print(f'[patching] warning: no capability info for fixture '
                              f'{child.get("name")} (GDTFSpec={spec!r}); it can only take "other" commands')
                    fid = (child.findtext('FixtureID') or '').strip() or child.get('uuid', '')
                    addr_el = child.find('Addresses/Address')
                    uni, adr = _parse_address(addr_el.text if addr_el is not None else '')
                    fixtures.append(Fixture(
                        fid=fid, position=tuple(M[3, :3] / 1000.0), attributes=list(attrs),
                        name=child.get('name', ''), fixture_type=type_name or spec,
                        universe=uni, address=adr, footprint=len(attrs)))
                    walk(child, M)
                elif tag in container_tags:
                    M = _parse_matrix(child.findtext('Matrix')) @ parent
                    walk(child, M)
                else:
                    walk(child, parent)

        walk(root, np.eye(4))
    name = os.path.splitext(os.path.basename(path))[0]
    return Stage(name=name, fixtures=fixtures, source=path)


def _gdtf_description(type_name: str, attributes: Sequence[str]) -> bytes:
    root = ET.Element('GDTF', {'DataVersion': '1.2'})
    ft = ET.SubElement(root, 'FixtureType', {
        'Name': type_name, 'ShortName': type_name, 'LongName': type_name,
        'Manufacturer': 'LightMuse', 'Description': 'Generated profile (attribute list only)',
        'FixtureTypeID': str(uuid.uuid5(uuid.NAMESPACE_URL, type_name)).upper(),
    })
    defs = ET.SubElement(ET.SubElement(ft, 'AttributeDefinitions'), 'Attributes')
    for a in attributes:
        ET.SubElement(defs, 'Attribute', {'Name': a, 'Pretty': a})
    modes = ET.SubElement(ft, 'DMXModes')
    mode = ET.SubElement(modes, 'DMXMode', {'Name': 'Default', 'Geometry': 'Body'})
    chans = ET.SubElement(mode, 'DMXChannels')
    for i, a in enumerate(attributes, start=1):
        ch = ET.SubElement(chans, 'DMXChannel', {'DMXBreak': '1', 'Offset': str(i), 'Geometry': 'Body'})
        ET.SubElement(ch, 'LogicalChannel', {'Attribute': a})
    return ET.tostring(root, encoding='utf-8', xml_declaration=True)


def write_mvr(stage: Stage, path: str):
    """Write a Stage as MVR (one generated GDTF per distinct attribute set)."""
    root = ET.Element('GeneralSceneDescription', {'verMajor': '1', 'verMinor': '5'})
    scene = ET.SubElement(root, 'Scene')
    layer = ET.SubElement(ET.SubElement(scene, 'Layers'), 'Layer', {
        'name': stage.name, 'uuid': str(uuid.uuid5(uuid.NAMESPACE_URL, stage.name)).upper()})
    children = ET.SubElement(layer, 'ChildList')
    gdtfs: Dict[Tuple[str, ...], str] = {}
    for f in stage.fixtures:
        key = tuple(f.attributes)
        if key not in gdtfs:   # one GDTF per attribute set; file names must be unique
            gdtfs[key] = f'{f.fixture_type or "LM_Type"}_{len(gdtfs) + 1}'
        spec = gdtfs[key]
        el = ET.SubElement(children, 'Fixture', {
            'name': f.name or f'Fixture {f.fid}',
            'uuid': str(uuid.uuid5(uuid.NAMESPACE_URL, f'{stage.name}/{f.fid}')).upper()})
        ET.SubElement(el, 'Matrix').text = _format_matrix(np.asarray(f.position) * 1000.0)
        ET.SubElement(el, 'GDTFSpec').text = spec + '.gdtf'
        ET.SubElement(el, 'GDTFMode').text = 'Default'
        ET.SubElement(el, 'FixtureID').text = f.fid
        if f.universe is not None and f.address is not None:
            addrs = ET.SubElement(el, 'Addresses')
            ET.SubElement(addrs, 'Address', {'break': '0'}).text = str((f.universe - 1) * 512 + f.address)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('GeneralSceneDescription.xml', ET.tostring(root, encoding='utf-8', xml_declaration=True))
        for attrs, spec in gdtfs.items():
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as gz:
                gz.writestr('description.xml', _gdtf_description(spec, attrs))
            z.writestr(spec + '.gdtf', buf.getvalue())


def load_stage(path: str) -> Stage:
    """Target stage from .mvr or stage .json (see Stage.to_json)."""
    if path.lower().endswith('.mvr'):
        return load_mvr(path)
    with open(path, 'r', encoding='utf-8') as f:
        return Stage.from_json(json.load(f), source=path)


def assign_dmx_addresses(fixtures: List[Fixture], start_universe: int = 1):
    """Sequential DMX patch (no fixture crosses a universe boundary)."""
    uni, nxt = start_universe, 1
    for f in fixtures:
        fp = max(1, f.footprint or len(f.attributes))
        if nxt + fp - 1 > 512:
            uni, nxt = uni + 1, 1
        f.universe, f.address = uni, nxt
        nxt += fp


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

@dataclass
class PatchConfig:
    w_spatial: float = 1.0          # weight of ||p_norm_i - x_hat_j||_2
    w_hw: float = 1.0               # weight of hardware / attribute mismatch term
    hard_penalty: float = 1e6       # missing pan/tilt/dimmer or any colour; large finite, not inf
    soft_family_penalty: float = 0.25   # per missing secondary family (gobo, prism, zoom, ...)
    color_cross_penalty: float = 0.5    # RGB command on CMY-only fixture or vice versa
    other_attr_penalty: float = 0.02    # per unsupported control/macro attribute (capped at 10)
    w_priority: float = 0.05        # prefer higher-ranked retrieved cues when rows > fixtures
    norm_mode: str = 'center_isotropic'
    granularity: str = 'fixture'    # 'fixture' | 'command' (one row per fixture-attribute family group)
    overflow: str = 'merge'         # rows that get no fixture: 'merge' into a compatible same-valued fixture, else drop; 'drop'


def _cmd_key(cd: dict) -> Tuple[str, str, str]:
    return (str(cd['fixture_id']), str(cd['attribute_name']), str(cd.get('value_multipart_index', '0')))


@dataclass
class Row:
    """One assignment row: commands of one source fixture (or one family of it) in one cue."""
    cue_slot: int
    src_show: str
    src_fid: str
    family: Optional[str]
    commands: List[dict]
    p_norm: np.ndarray
    priority: float
    families: Counter = field(default_factory=Counter)
    other_attrs: set = field(default_factory=set)

    def __post_init__(self):
        for cd in self.commands:
            fam = attribute_family(cd['attribute_name'])
            if fam == 'other':
                self.other_attrs.add(to_ma2_attribute(cd['attribute_name']))
            else:
                self.families[fam] += 1


def hardware_penalty(row: Row, fx: Fixture, cfg: PatchConfig) -> float:
    """Explicit c_req vs c_j compatibility check."""
    cost = 0.0
    tf = fx.families
    for fam in row.families:
        if fam in HARD_FAMILIES:
            if fam not in tf:
                return cfg.hard_penalty
        elif fam in COLOR_MIX:
            other = 'cmy' if fam == 'rgb' else 'rgb'
            if fam in tf:
                continue
            if other in tf:
                cost += cfg.color_cross_penalty
            elif 'color_wheel' in tf:
                cost += 2 * cfg.soft_family_penalty
            else:
                return cfg.hard_penalty
        elif fam not in tf:
            cost += cfg.soft_family_penalty
    missing_other = len(row.other_attrs - fx.ma2_attributes)
    cost += cfg.other_attr_penalty * min(missing_other, 10)
    return cost


def translate_commands(commands: List[dict], fx: Fixture) -> Tuple[List[dict], List[dict]]:
    """Rename commands to the target fixture; drop attributes it does not have."""
    kept, dropped = [], []
    for cd in commands:
        attr = to_ma2_attribute(cd['attribute_name'])
        if attr in fx.ma2_attributes:
            new = dict(cd)
            new['fixture_id'] = fx.fid
            new['attribute_name'] = attr
            kept.append(new)
        else:
            dropped.append(cd)
    return kept, dropped


def dedupe_cue(cuedatas: List[dict]) -> List[dict]:
    """One command per (fixture, attribute, multipart) inside a cue; last wins, as on the console.

    The parsed cue_sequence JSON repeats CueData entries (~3.4x on average); these
    are parsing artefacts, not conflicts between retrieved commands.
    """
    out: Dict[Tuple, dict] = {}
    for cd in cuedatas:
        out[_cmd_key(cd)] = cd
    return list(out.values())


def build_rows(cues: List[dict], source_stages: Dict[str, Stage], cfg: PatchConfig,
               src_norm_cache: Dict[str, Dict[str, np.ndarray]]) -> List[Row]:
    """cues: [{'CueDatas': [...], 'show': str, 'priority': float}] of one window."""
    rows = []
    for slot, cue in enumerate(cues):
        show = cue.get('show', '')
        if show not in src_norm_cache:
            st = source_stages.get(show)
            if st is None:
                src_norm_cache[show] = {}
            else:
                P = normalize_coords(st.positions, cfg.norm_mode)
                src_norm_cache[show] = {f.fid: P[i] for i, f in enumerate(st.fixtures)}
        coords = src_norm_cache[show]
        per_fx: Dict[str, Dict[Tuple, dict]] = defaultdict(dict)
        for cd in cue['CueDatas']:
            per_fx[str(cd['fixture_id'])][_cmd_key(cd)] = cd   # duplicate key inside a cue: last wins (MA2)
        for fid, cmds in per_fx.items():
            p = coords.get(fid)
            if p is None:
                p = np.zeros(3)
            cmd_list = list(cmds.values())
            if cfg.granularity == 'command':
                groups = defaultdict(list)
                for cd in cmd_list:
                    groups[attribute_family(cd['attribute_name'])].append(cd)
                for fam, g in groups.items():
                    rows.append(Row(slot, show, fid, fam, g, p, cue.get('priority', 0.0)))
            else:
                rows.append(Row(slot, show, fid, None, cmd_list, p, cue.get('priority', 0.0)))
    return rows


def count_conflicts(commands: Iterable[dict]) -> Tuple[int, int]:
    """Return (#conflicting commands, #conflicting fixture-attribute keys) in one window.

    A command conflicts if an earlier command in the window set the same
    (fixture, attribute, multipart) key to a different value.
    """
    seen: Dict[Tuple, set] = defaultdict(set)
    n_cmd = 0
    bad_keys = set()
    for cd in commands:
        k = _cmd_key(cd)
        v = str(cd.get('value'))
        if seen[k] and v not in seen[k]:
            n_cmd += 1
            bad_keys.add(k)
        seen[k].add(v)
    return n_cmd, len(bad_keys)


@dataclass
class WindowResult:
    patched_cues: List[List[dict]]           # per cue slot: rewritten CueDatas
    layout: List[dict]                       # Logical Layout Map entries
    metrics: Dict[str, float]


def patch_window(cues: List[dict], source_stages: Dict[str, Stage], target: Stage,
                 cfg: PatchConfig, src_norm_cache: Optional[dict] = None,
                 tgt_norm: Optional[np.ndarray] = None) -> WindowResult:
    """Patch all cues of one execution window jointly onto the target stage."""
    src_norm_cache = {} if src_norm_cache is None else src_norm_cache
    if tgt_norm is None:
        tgt_norm = normalize_coords(target.positions, cfg.norm_mode)
    n_raw = sum(len(cue['CueDatas']) for cue in cues)
    cues = [dict(cue, CueDatas=dedupe_cue(cue['CueDatas'])) for cue in cues]
    rows = build_rows(cues, source_stages, cfg, src_norm_cache)
    all_in = [cd for cue in cues for cd in cue['CueDatas']]
    target_ids = set(target.by_id)

    # columns: one per target fixture, or per (fixture, family) for command granularity
    if cfg.granularity == 'command':
        cols = [(j, fam) for j, fx in enumerate(target.fixtures)
                for fam in sorted(fx.families | {'other'})]
    else:
        cols = [(j, None) for j in range(len(target.fixtures))]

    n, m = len(rows), len(cols)
    C = np.zeros((n, m))
    spatial = np.zeros((n, m))
    if n and m:
        P = np.stack([r.p_norm for r in rows])
        X = tgt_norm[[j for j, _ in cols]]
        spatial = np.linalg.norm(P[:, None, :] - X[None, :, :], axis=-1)
        # hardware term depends only on the row's requirement signature and the fixture
        hw_by_sig: Dict[Tuple, np.ndarray] = {}
        fam_mask: Dict[Optional[str], np.ndarray] = {}
        col_fx = np.array([j for j, _ in cols])
        for i, r in enumerate(rows):
            sig = (frozenset(r.families), frozenset(r.other_attrs))
            if sig not in hw_by_sig:
                per_fx = np.array([hardware_penalty(r, fx, cfg) for fx in target.fixtures])
                hw_by_sig[sig] = np.where(per_fx >= cfg.hard_penalty, cfg.hard_penalty, cfg.w_hw * per_fx)
            C[i] = hw_by_sig[sig][col_fx]
            if r.family is not None:
                if r.family not in fam_mask:
                    # RGB<->CMY slot only when the fixture lacks the row's own mixing family,
                    # otherwise two rows would write the same MA2 COLORRGB channels
                    fam_mask[r.family] = np.array([
                        fam is not None and fam != r.family
                        and not (r.family in COLOR_MIX and fam in COLOR_MIX
                                 and r.family not in target.fixtures[j].families)
                        for j, fam in cols])
                C[i, fam_mask[r.family]] = cfg.hard_penalty
            C[i] += cfg.w_priority * (1.0 - r.priority)
        C = np.where(C >= cfg.hard_penalty, cfg.hard_penalty, C + cfg.w_spatial * spatial)

    assigned: Dict[int, int] = {}
    if n and m:
        ri, ci = linear_sum_assignment(C)
        for i, c in zip(ri, ci):
            if C[i, c] < cfg.hard_penalty:
                assigned[i] = c

    # owner state per target column -> {cmd key (tgt): value}
    written: Dict[int, Dict[Tuple, str]] = defaultdict(dict)
    patched: List[List[dict]] = [[] for _ in cues]
    layout = []
    stats = Counter()
    dists = []

    def emit(i: int, c: int, mode: str):
        r = rows[i]
        fx = target.fixtures[cols[c][0]]
        kept, dropped = translate_commands(r.commands, fx)
        for cd in kept:
            written[c][_cmd_key(cd)] = str(cd.get('value'))
        patched[r.cue_slot].extend(kept)
        stats['attr_dropped'] += len(dropped)
        stats[f'cmds_{mode}'] += len(kept)
        d = float(spatial[i, c])
        dists.append(d)
        layout.append({'cue_slot': r.cue_slot, 'src_show': r.src_show, 'src_fixture': r.src_fid,
                       'family': r.family, 'tgt_fixture': fx.fid, 'mode': mode,
                       'cost': round(float(C[i, c]), 4), 'distance': round(d, 4),
                       'n_commands': len(kept), 'n_attr_dropped': len(dropped)})
        if fx.fid == r.src_fid:
            stats['rows_kept_id'] += 1

    for i, c in sorted(assigned.items()):
        emit(i, c, 'assigned')
        stats['rows_assigned'] += 1

    for i in range(n):
        if i in assigned:
            continue
        r = rows[i]
        placed = False
        if cfg.overflow == 'merge':
            for c in np.argsort(C[i]):
                if C[i, c] >= cfg.hard_penalty:
                    break
                if c not in written:          # only merge into fixtures that are already in use
                    continue
                fx = target.fixtures[cols[c][0]]
                kept, _ = translate_commands(r.commands, fx)
                if all(written[c].get(_cmd_key(cd), str(cd.get('value'))) == str(cd.get('value')) for cd in kept):
                    emit(i, c, 'merged')
                    stats['rows_merged'] += 1
                    placed = True
                    break
        if not placed:
            stats['rows_dropped'] += 1
            stats['cmds_dropped'] += len(r.commands)
            layout.append({'cue_slot': r.cue_slot, 'src_show': r.src_show, 'src_fixture': r.src_fid,
                           'family': r.family, 'tgt_fixture': None, 'mode': 'dropped',
                           'n_commands': len(r.commands)})

    all_out = [cd for p in patched for cd in p]
    before_conf, before_keys = count_conflicts(all_in)
    after_conf, after_keys = count_conflicts(all_out)
    incompatible = sum(1 for cd in all_out
                       if cd['fixture_id'] not in target_ids
                       or cd['attribute_name'] not in target.by_id[cd['fixture_id']].ma2_attributes)
    placed_rows = stats['rows_assigned'] + stats['rows_merged']
    metrics = {
        'n_cues': len(cues),
        'n_rows': n,
        'n_commands_raw': n_raw,
        'intra_cue_duplicates': n_raw - len(all_in),
        'n_commands': len(all_in),
        'n_commands_out': len(all_out),
        'invalid_ids_before': sum(1 for cd in all_in if str(cd['fixture_id']) not in target_ids),
        'invalid_ids_after': sum(1 for cd in all_out if cd['fixture_id'] not in target_ids),
        'conflicts_before': before_conf,
        'conflict_keys_before': before_keys,
        'conflicts_after': after_conf,
        'conflict_keys_after': after_keys,
        'incompatible_after': incompatible,
        'rows_assigned': stats['rows_assigned'],
        'rows_merged': stats['rows_merged'],
        'rows_dropped': stats['rows_dropped'],
        'rows_kept_id': stats['rows_kept_id'],
        'cmds_merged': stats['cmds_merged'],
        'cmds_dropped_rows': stats['cmds_dropped'],
        'cmds_dropped_attr': stats['attr_dropped'],
        'keep_ratio': stats['rows_kept_id'] / placed_rows if placed_rows else 0.0,
        'distances': dists,
    }
    return WindowResult(patched_cues=patched, layout=layout, metrics=metrics)


def summarize_metrics(window_metrics: List[Dict]) -> Dict:
    """Aggregate per-window metrics (sums + distance statistics)."""
    out: Dict[str, float] = {}
    keys = [k for k in (window_metrics[0] if window_metrics else {}) if k not in ('distances', 'keep_ratio')]
    for k in keys:
        out[k] = int(sum(w[k] for w in window_metrics))
    placed = out.get('rows_assigned', 0) + out.get('rows_merged', 0)
    out['n_windows'] = len(window_metrics)
    out['keep_ratio'] = out.get('rows_kept_id', 0) / placed if placed else 0.0
    d = np.array([x for w in window_metrics for x in w['distances']]) if window_metrics else np.array([])
    out['distance'] = ({'mean': float(d.mean()), 'median': float(np.median(d)),
                        'p90': float(np.percentile(d, 90)), 'max': float(d.max())}
                       if d.size else {'mean': 0.0, 'median': 0.0, 'p90': 0.0, 'max': 0.0})
    return out


def patch_table(target: Stage) -> List[dict]:
    """Target fixture -> DMX universe/address, for the console."""
    return [{'fixture_id': f.fid, 'name': f.name, 'fixture_type': f.fixture_type,
             'universe': f.universe, 'address': f.address, 'footprint': f.footprint,
             'position_m': [round(v, 3) for v in f.position]} for f in target.fixtures]


def write_patch_table_csv(target: Stage, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('fixture_id,name,fixture_type,universe,address,footprint,x_m,y_m,z_m\n')
        for r in patch_table(target):
            x, y, z = r['position_m']
            f.write(f"{r['fixture_id']},{r['name']},{r['fixture_type']},{r['universe']},"
                    f"{r['address']},{r['footprint']},{x},{y},{z}\n")


def config_dict(cfg: PatchConfig) -> dict:
    return asdict(cfg)
