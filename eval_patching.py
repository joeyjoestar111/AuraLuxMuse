"""Validation of the stage patching module (supplementary Sec. D).

  1. identity sanity  : every cue of show S patched onto S's own stage
                        -> keep ratio 1.0, spatial distance 0
  2. stress test      : one execution window of N fixture-attribute commands
                        drawn from cues of different source shows (paper: N=148)
                        -> conflicts before -> after, keep ratio, drops
  3. run summary      : metrics written by infer.py --target_stage (patch/summary.json)

    python eval_patching.py --target_stage data/stages/haoyang.mvr \
        --identity_shows haoyang show9 --run_dir outputs/pamoe_softalign_haoyang_test
"""

import argparse
import json
import os
import random
import sys

import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(CURRENT_DIR)

import patching
from utils.corpus import build_full_corpus
from utils.stage_profiles import build_source_stages


def _resolve(p):
    return p if os.path.isabs(p) else os.path.join(CURRENT_DIR, p)


def identity_check(corpus, stages, show, cfg):
    st = stages[show]
    items = [c for c in corpus if c['show'] == show]
    wm = []
    cache = {}
    tgt_norm = patching.normalize_coords(st.positions, cfg.norm_mode)
    for c in items:
        res = patching.patch_window([{'CueDatas': c['CueDatas'], 'show': show, 'priority': 1.0}],
                                    stages, st, cfg, cache, tgt_norm)
        wm.append(res.metrics)
    s = patching.summarize_metrics(wm)
    return {'show': show, 'n_cues': len(items), 'n_fixtures': len(st.fixtures),
            'keep_ratio': s['keep_ratio'], 'distance': s['distance'],
            'conflicts_after': s['conflicts_after'], 'invalid_ids_after': s['invalid_ids_after'],
            'incompatible_after': s['incompatible_after'], 'rows_dropped': s['rows_dropped'],
            'cmds_dropped_attr': s['cmds_dropped_attr'],
            'identity_ok': s['keep_ratio'] == 1.0 and s['distance']['max'] == 0.0}


def _key(cd):
    return (str(cd['fixture_id']), str(cd['attribute_name']))


def stress_window(corpus, rng, n_commands, n_cues, mode='overlap'):
    """One window of exactly n_commands commands from n_cues cues of distinct source shows.

    random : commands taken in fixture-id order from randomly drawn cues.
    overlap: adversarial, like the paper's stress test - cues are chosen to share
             (fixture id, attribute) keys and shared keys are taken first, so the
             naive (identity-id) patch collides as much as the data allows.
    """
    budget = [n_commands // n_cues + (1 if k < n_commands % n_cues else 0) for k in range(n_cues)]
    corpus = [dict(c, CueDatas=patching.dedupe_cue(c['CueDatas'])) for c in corpus]
    by_show = {}
    for i, c in enumerate(corpus):
        if len(c['CueDatas']) >= max(budget):
            by_show.setdefault(c['show'], []).append(i)
    first_show = rng.choice(sorted(by_show))
    chosen = [corpus[rng.choice(by_show[first_show])]]
    used = {first_show}
    while len(chosen) < n_cues:
        cands = [i for s in sorted(by_show) if s not in used for i in by_show[s]]
        if mode == 'overlap':
            ref = {_key(cd) for c in chosen for cd in c['CueDatas']}
            pool = rng.sample(cands, min(300, len(cands)))
            best = max(pool, key=lambda i: len(ref & {_key(cd) for cd in corpus[i]['CueDatas']}))
        else:
            best = rng.choice(cands)
        chosen.append(corpus[best])
        used.add(corpus[best]['show'])
    counts = {}
    for c in chosen:
        for k in {_key(cd) for cd in c['CueDatas']}:
            counts[k] = counts.get(k, 0) + 1
    cues = []
    for k, item in enumerate(chosen):
        if mode == 'overlap':
            order = lambda cd: (-counts[_key(cd)], patching_fid_key(cd['fixture_id']), cd['attribute_name'])
        else:
            order = lambda cd: (patching_fid_key(cd['fixture_id']), cd['attribute_name'])
        cmds = sorted(item['CueDatas'], key=order)
        cues.append({'CueDatas': cmds[:budget[k]], 'show': item['show'], 'priority': 1.0 - k / n_cues})
    return cues


def patching_fid_key(fid):
    try:
        return (0, float(fid))
    except ValueError:
        return (1, 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--target_stage', default='data/stages/haoyang.mvr')
    p.add_argument('--identity_shows', nargs='*', default=['haoyang'])
    p.add_argument('--corpus_cache', default='data/corpus_cache/full_corpus_v2.pkl')
    p.add_argument('--stage_profile_dir', default='data/stage_profiles')
    p.add_argument('--stress_commands', type=int, default=148)
    p.add_argument('--stress_cues', type=int, default=4)
    p.add_argument('--stress_seeds', type=int, default=20)
    p.add_argument('--stress_modes', nargs='+', default=['overlap', 'random'], choices=['overlap', 'random'])
    p.add_argument('--granularity', default='fixture', choices=['fixture', 'command'])
    p.add_argument('--run_dir', default='')
    p.add_argument('--out', default='')
    args = p.parse_args()

    cfg = patching.PatchConfig(granularity=args.granularity)
    corpus = build_full_corpus(os.path.join(CURRENT_DIR, 'data'), cache_path=_resolve(args.corpus_cache))
    stages = build_source_stages(corpus, _resolve(args.stage_profile_dir))
    target = patching.load_stage(_resolve(args.target_stage))
    report = {'target_stage': target.name, 'patch_config': patching.config_dict(cfg)}

    print('== 1. identity sanity (source stage -> itself) ==')
    report['identity'] = []
    for show in args.identity_shows:
        r = identity_check(corpus, stages, show, cfg)
        report['identity'].append(r)
        print(f"{show:12s} cues={r['n_cues']:4d} fixtures={r['n_fixtures']:4d} keep={r['keep_ratio']:.3f} "
              f"dist_max={r['distance']['max']:.4f} conflicts={r['conflicts_after']} "
              f"dropped_rows={r['rows_dropped']} -> {'OK' if r['identity_ok'] else 'NOT IDENTITY'}")
    # the MVR target must reproduce the pseudo-layout source profile exactly
    if target.name in stages:
        src = stages[target.name]
        same = (set(src.by_id) == set(target.by_id) and np.allclose(
            [src.by_id[k].position for k in sorted(src.by_id)],
            [target.by_id[k].position for k in sorted(src.by_id)], atol=1e-6))
        report['mvr_matches_source_profile'] = bool(same)
        print(f"MVR target '{target.name}' == source profile: {same}")

    tgt_norm = patching.normalize_coords(target.positions, cfg.norm_mode)
    report['stress'] = {}
    for mode in args.stress_modes:
        print(f'\n== 2. stress test ({mode}): {args.stress_commands} commands, {args.stress_cues} cues from '
              f'distinct source shows, target={target.name} ==')
        runs = []
        for seed in range(args.stress_seeds):
            rng = random.Random(seed)
            cues = stress_window(corpus, rng, args.stress_commands, args.stress_cues, mode)
            res = patching.patch_window(cues, stages, target, cfg, {}, tgt_norm)
            m = dict(res.metrics)
            d = np.array(m.pop('distances')) if m['distances'] else np.zeros(1)
            m['distance_mean'] = float(d.mean())
            m['shows'] = [c['show'] for c in cues]
            runs.append(m)
            if seed < 3:
                print(f"seed {seed}: shows={m['shows']} cmds={m['n_commands']} "
                      f"conflicts {m['conflicts_before']} -> {m['conflicts_after']} | invalid ids "
                      f"{m['invalid_ids_before']} -> {m['invalid_ids_after']} | incompatible {m['incompatible_after']} | "
                      f"keep {m['keep_ratio']:.3f} | rows a/m/d {m['rows_assigned']}/{m['rows_merged']}/{m['rows_dropped']}"
                      f" | attr dropped {m['cmds_dropped_attr']}")
        agg = {k: float(np.mean([r[k] for r in runs])) for k in
               ('n_commands', 'conflicts_before', 'conflicts_after', 'invalid_ids_before', 'invalid_ids_after',
                'incompatible_after', 'keep_ratio', 'rows_assigned', 'rows_merged', 'rows_dropped',
                'cmds_dropped_rows', 'cmds_dropped_attr', 'distance_mean')}
        agg['max_conflicts_after'] = max(r['conflicts_after'] for r in runs)
        agg['max_conflicts_before'] = max(r['conflicts_before'] for r in runs)
        report['stress'][mode] = {'seeds': args.stress_seeds, 'mean': agg, 'runs': runs}
        print(f"mean over {args.stress_seeds} seeds: cmds {agg['n_commands']:.0f}, conflicts "
              f"{agg['conflicts_before']:.1f} (max {agg['max_conflicts_before']}) -> {agg['conflicts_after']:.1f} "
              f"(max {agg['max_conflicts_after']}), invalid ids {agg['invalid_ids_before']:.1f} -> "
              f"{agg['invalid_ids_after']:.1f}, keep {agg['keep_ratio']:.3f}, rows dropped {agg['rows_dropped']:.1f}, "
              f"merged {agg['rows_merged']:.1f}, attr dropped {agg['cmds_dropped_attr']:.1f}, "
              f"dist mean {agg['distance_mean']:.3f}")

    if args.run_dir:
        path = os.path.join(_resolve(args.run_dir), 'patch', 'summary.json')
        with open(path, 'r', encoding='utf-8') as f:
            summary = json.load(f)
        report['run_summary'] = summary['total']
        print(f'\n== 3. inference run: {args.run_dir} ==')
        hdr = ('song', 'win', 'maxK', 'raw', 'cmds', 'inv_b', 'inv_a', 'conf_b', 'conf_a', 'incomp',
               'drop_rows', 'drop_cmd', 'drop_attr', 'merged', 'keep', 'd_mean', 'd_max')
        print(' '.join(f'{h:>9s}' for h in hdr))
        rows = list(summary['songs'].items()) + [('TOTAL', summary['total'])]
        for name, s in rows:
            d = s.get('distance') or {}
            vals = (name[:9], s['n_windows'], s['max_cues_per_window'], s['n_commands_raw'], s['n_commands'],
                    s['invalid_ids_before'], s['invalid_ids_after'], s['conflicts_before'], s['conflicts_after'],
                    s['incompatible_after'], s['rows_dropped'], s['cmds_dropped_rows'], s['cmds_dropped_attr'],
                    s['cmds_merged'], f"{s['keep_ratio']:.3f}",
                    f"{d.get('mean', float('nan')):.3f}", f"{d.get('max', float('nan')):.3f}")
            print(' '.join(f'{str(v):>9s}' for v in vals))

    out = _resolve(args.out) if args.out else (
        os.path.join(_resolve(args.run_dir), 'patch', 'patch_eval.json') if args.run_dir
        else os.path.join(CURRENT_DIR, 'outputs', f'patch_eval_{target.name}.json'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f'\nReport -> {out}')


if __name__ == '__main__':
    main()
