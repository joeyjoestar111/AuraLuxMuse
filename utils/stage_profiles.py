"""Source-stage fixture profiles and pseudo layouts.

The dataset ships no MVR / fixture sheet for its stages, so the spatial part of
each fixture profile (p_norm) is *synthesised* here, deterministically, from
what the cue data does contain:

  * capability c_req  - attributes a fixture was ever programmed with
                        (reliable, observed in the data)
  * position          - PSEUDO coordinates from a layout heuristic
                        (not measured; see pseudo_layout)

Heuristic: grandMA2 programmers number fixtures in contiguous blocks per
fixture type and rig position (e.g. 101-112 = one truss of spots). Fixtures are
sorted by numeric id and split into runs whenever the capability class changes
or the id sequence jumps. Each run is laid out as one bar along x; runs are
stacked in depth (y); height (z) depends on class: moving heads on overhead
trusses, colour washes / LED on the floor, everything else mid-height.

CLI (writes data/stages/<show>.json and .mvr):
    python -m utils.stage_profiles --shows haoyang show9
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, Iterable, List

import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from patching import Fixture, Stage, assign_dmx_addresses, attribute_family, write_mvr

STAGE_WIDTH_M = 16.0
STAGE_DEPTH_M = 10.0
CLASS_HEIGHT_M = {'moving': 7.0, 'other': 4.0, 'wash': 0.5}
MAX_SPACING_M = 0.8


def collect_inventory(corpus: Iterable[dict]) -> Dict[str, Dict[str, set]]:
    """{show: {fixture_id: {attribute names}}} from show-tagged corpus items."""
    inv: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for item in corpus:
        show = item.get('show', '')
        for cd in item.get('CueDatas', []):
            inv[show][str(cd['fixture_id'])].add(str(cd['attribute_name']))
    return inv


def _fid_sort_key(fid: str):
    try:
        return (0, float(fid), fid)
    except ValueError:
        return (1, 0.0, fid)


def _fixture_class(attrs: set) -> str:
    fams = {attribute_family(a) for a in attrs}
    if 'pan' in fams or 'tilt' in fams:
        return 'moving'
    if 'rgb' in fams or 'cmy' in fams or 'color_wheel' in fams:
        return 'wash'
    return 'other'


def _signature(attrs: set) -> frozenset:
    return frozenset({attribute_family(a) for a in attrs} - {'other'})


def pseudo_layout(fixtures: Dict[str, set]) -> Dict[str, tuple]:
    """Deterministic pseudo positions (metres) for one stage's fixtures."""
    fids = sorted(fixtures, key=_fid_sort_key)
    runs: List[List[str]] = []
    prev = None
    for fid in fids:
        k = _fid_sort_key(fid)
        new_run = (
            prev is None
            or k[0] == 1 or prev[0][0] == 1
            or _signature(fixtures[fid]) != _signature(fixtures[prev[1]])
            or abs(k[1] - prev[0][1] - 1.0) > 1e-6
        )
        if new_run:
            runs.append([fid])
        else:
            runs[-1].append(fid)
        prev = (k, fid)

    by_class: Dict[str, List[List[str]]] = defaultdict(list)
    for run in runs:
        by_class[_fixture_class(fixtures[run[0]])].append(run)

    pos = {}
    for cls, cls_runs in by_class.items():
        z = CLASS_HEIGHT_M[cls]
        n_rows = len(cls_runs)
        for r, run in enumerate(cls_runs):
            y = -STAGE_DEPTH_M / 2 + (r + 0.5) * STAGE_DEPTH_M / n_rows
            n = len(run)
            spacing = min(MAX_SPACING_M, STAGE_WIDTH_M / n)
            for j, fid in enumerate(run):
                pos[fid] = ((j - (n - 1) / 2.0) * spacing, y, z)
    return pos


def stage_from_inventory(name: str, fixtures: Dict[str, set]) -> Stage:
    pos = pseudo_layout(fixtures)
    fx = []
    for fid in sorted(fixtures, key=_fid_sort_key):
        attrs = sorted(fixtures[fid])
        cls = _fixture_class(fixtures[fid])
        fx.append(Fixture(fid=fid, position=pos[fid], attributes=attrs,
                          name=f'{name} {fid}', fixture_type=f'{name}_{cls}_{len(attrs)}attr',
                          footprint=len(attrs)))
    assign_dmx_addresses(fx)
    return Stage(name=name, fixtures=fx, source='pseudo_layout')


def build_source_stages(corpus: Iterable[dict], cache_dir: str = '') -> Dict[str, Stage]:
    """Profiles for every show in the corpus (cached as stage JSON)."""
    inv = collect_inventory(corpus)
    stages = {}
    for show, fixtures in inv.items():
        path = os.path.join(cache_dir, f'{show}.json') if cache_dir else ''
        if path and os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as f:
                st = Stage.from_json(json.load(f), source=path)
            if set(st.by_id) == set(fixtures):
                stages[show] = st
                continue
        st = stage_from_inventory(show, fixtures)
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(st.to_json(), f, indent=1, ensure_ascii=False)
        stages[show] = st
    return stages


def main():
    from utils.corpus import build_full_corpus
    p = argparse.ArgumentParser(description='Write pseudo-layout stage JSON + MVR for given shows')
    p.add_argument('--shows', nargs='+', required=True)
    p.add_argument('--data_root', default=os.path.join(ROOT_DIR, 'data'))
    p.add_argument('--out_dir', default=os.path.join(ROOT_DIR, 'data', 'stages'))
    args = p.parse_args()
    corpus = build_full_corpus(args.data_root,
                               cache_path=os.path.join(args.data_root, 'corpus_cache', 'full_corpus_v2.pkl'))
    inv = collect_inventory(corpus)
    os.makedirs(args.out_dir, exist_ok=True)
    for show in args.shows:
        if show not in inv:
            print(f'{show}: not in corpus, skipped')
            continue
        st = stage_from_inventory(show, inv[show])
        with open(os.path.join(args.out_dir, f'{show}.json'), 'w', encoding='utf-8') as f:
            json.dump(st.to_json(), f, indent=1, ensure_ascii=False)
        write_mvr(st, os.path.join(args.out_dir, f'{show}.mvr'))
        print(f'{show}: {len(st.fixtures)} fixtures -> {args.out_dir}/{show}.{{json,mvr}}')


if __name__ == '__main__':
    main()
