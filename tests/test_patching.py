"""Unit tests for patching.py (python -m unittest tests.test_patching)."""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import patching as P
from utils.stage_profiles import stage_from_inventory

MOVING = ['DIM', 'PAN', 'TILT', 'COLORRGB1', 'COLORRGB2', 'COLORRGB3', 'GOBO1', 'SHUTTER']
WASH = ['DIM', 'COLORRGB1', 'COLORRGB2', 'COLORRGB3']


def cd(fid, attr, value):
    return {'value_multipart_index': '0', 'effect_multipart_index': '0',
            'fixture_id': str(fid), 'attribute_name': attr, 'value': str(value)}


def make_stage(name, n_moving, n_wash, start=101):
    inv = {}
    for i in range(n_moving):
        inv[str(start + i)] = set(MOVING)
    for i in range(n_wash):
        inv[str(start + 100 + i)] = set(WASH)
    return stage_from_inventory(name, inv)


def cue_for(stage, value, attrs=('DIM', 'PAN', 'TILT', 'COLORRGB1')):
    out = []
    for f in stage.fixtures:
        for a in attrs:
            if a in f.attributes:
                out.append(cd(f.fid, a, value))
    return out


class FamilyTests(unittest.TestCase):
    def test_families(self):
        self.assertEqual(P.attribute_family('PAN'), 'pan')
        self.assertEqual(P.attribute_family('PANMODE'), 'other')
        self.assertEqual(P.attribute_family('COLORRGB5'), 'rgb')
        self.assertEqual(P.attribute_family('ColorSub_C'), 'cmy')
        self.assertEqual(P.attribute_family('ColorAdd_R'), 'rgb')
        self.assertEqual(P.attribute_family('GOBO2_POS'), 'gobo')
        self.assertEqual(P.attribute_family('PRISMA1_POS'), 'prism')
        self.assertEqual(P.attribute_family('Dimmer'), 'dimmer')
        self.assertEqual(P.attribute_family('LAMPCONTROL'), 'other')
        c = P.capability_vector(['PAN', 'TILT', 'DIM'])
        self.assertEqual(c[P.FAMILY_INDEX['pan']], 1)
        self.assertEqual(c[P.FAMILY_INDEX['gobo']], 0)

    def test_normalize(self):
        pts = np.array([[0, 0, 0], [10, 4, 2], [5, 2, 1]], dtype=float)
        n = P.normalize_coords(pts, 'center_isotropic')
        self.assertAlmostEqual(np.abs(n).max(), 1.0)
        np.testing.assert_allclose(n[2], [0, 0, 0])
        np.testing.assert_allclose(n[1], [1, 0.4, 0.2])
        m = P.normalize_coords(pts, 'minmax')
        np.testing.assert_allclose(m[1], [1, 1, 1])
        # projection is invariant to translation + uniform scale of the rig
        np.testing.assert_allclose(P.normalize_coords(pts * 3 + 7), n)


class MvrTests(unittest.TestCase):
    def test_roundtrip(self):
        st = make_stage('rt', 6, 4)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'rt.mvr')
            P.write_mvr(st, path)
            back = P.load_stage(path)
        self.assertEqual([f.fid for f in back.fixtures], [f.fid for f in st.fixtures])
        np.testing.assert_allclose(back.positions, st.positions, atol=1e-6)
        for a, b in zip(back.fixtures, st.fixtures):
            self.assertEqual(sorted(a.attributes), sorted(b.attributes))
            self.assertEqual((a.universe, a.address), (b.universe, b.address))


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = P.PatchConfig()

    def test_identity(self):
        st = make_stage('src', 8, 6)
        cue = {'CueDatas': cue_for(st, 50), 'show': 'src', 'priority': 1.0}
        res = P.patch_window([cue], {'src': st}, st, self.cfg)
        m = res.metrics
        self.assertEqual(m['keep_ratio'], 1.0)
        self.assertEqual(max(m['distances']), 0.0)
        self.assertEqual(m['conflicts_after'], 0)
        self.assertEqual(m['n_commands_out'], m['n_commands'])

    def test_conflicts_resolved_by_reassignment(self):
        a = make_stage('a', 4, 0, start=101)
        b = make_stage('b', 4, 0, start=101)       # same ids, different show
        tgt = make_stage('t', 12, 4, start=1001)
        cues = [{'CueDatas': cue_for(a, 10), 'show': 'a', 'priority': 1.0},
                {'CueDatas': cue_for(b, 90), 'show': 'b', 'priority': 0.5}]
        res = P.patch_window(cues, {'a': a, 'b': b}, tgt, self.cfg)
        m = res.metrics
        self.assertGreater(m['conflicts_before'], 0)
        self.assertEqual(m['invalid_ids_before'], m['n_commands'])
        self.assertEqual(m['conflicts_after'], 0)
        self.assertEqual(m['invalid_ids_after'], 0)
        self.assertEqual(m['incompatible_after'], 0)
        self.assertEqual(m['rows_dropped'], 0)
        tgt_ids = [e['tgt_fixture'] for e in res.layout]
        self.assertEqual(len(tgt_ids), len(set(tgt_ids)))

    def test_pan_tilt_never_on_fixed_fixture(self):
        src = make_stage('s', 3, 0)
        tgt = make_stage('t', 0, 5)                # washes only
        cue = {'CueDatas': cue_for(src, 30), 'show': 's', 'priority': 1.0}
        res = P.patch_window([cue], {'s': src}, tgt, self.cfg)
        self.assertEqual(res.metrics['rows_assigned'], 0)
        self.assertEqual(res.metrics['rows_dropped'], 3)
        self.assertEqual(res.metrics['incompatible_after'], 0)

    def test_overflow_merge_and_drop(self):
        src = make_stage('s', 6, 0)
        tgt = make_stage('t', 2, 0)
        same = {'CueDatas': cue_for(src, 40), 'show': 's', 'priority': 1.0}
        res = P.patch_window([same], {'s': src}, tgt, self.cfg)
        m = res.metrics
        self.assertEqual(m['rows_assigned'], 2)
        self.assertEqual(m['rows_merged'], 4)       # identical values -> merge, no conflict
        self.assertEqual(m['conflicts_after'], 0)
        diff = {'CueDatas': [dict(c, value=str(i)) for i, c in enumerate(cue_for(src, 0))],
                'show': 's', 'priority': 1.0}
        res = P.patch_window([diff], {'s': src}, tgt, self.cfg)
        self.assertEqual(res.metrics['rows_dropped'], 4)
        self.assertEqual(res.metrics['conflicts_after'], 0)

    def test_command_granularity(self):
        a = make_stage('a', 4, 2)
        tgt = make_stage('t', 6, 3, start=1)
        cues = [{'CueDatas': cue_for(a, 10), 'show': 'a', 'priority': 1.0},
                {'CueDatas': cue_for(a, 80), 'show': 'a', 'priority': 0.2}]
        cfg = P.PatchConfig(granularity='command')
        res = P.patch_window(cues, {'a': a}, tgt, cfg)
        self.assertGreater(res.metrics['conflicts_before'], 0)
        self.assertEqual(res.metrics['conflicts_after'], 0)
        self.assertEqual(res.metrics['incompatible_after'], 0)


if __name__ == '__main__':
    unittest.main()
