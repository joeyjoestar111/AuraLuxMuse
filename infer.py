"""Inference entrypoint for LightMuse (LAMP + density-based retrieval).

Pipeline per audio file:
    wav/mp3 -> VGGish features [T, 128]
           -> density model predicts lam[B, W] over sliding windows
           -> overlap-add to global density [T], smooth, NMS peak-pick
           -> each peak frame queries LAMP music encoder -> top-1 cue from corpus
           -> [--target_stage] peaks are grouped into execution windows; the K cues
              of a window are patched jointly onto the target stage (patching.py)
           -> emit {filename}.json in outputs/{tag}_{stage}[_{split}]/cue and /timecode
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(CURRENT_DIR, 'torchvggish'))
sys.path.append(CURRENT_DIR)

from models.cue_predictor import VGG
from models.density import build_density_model, default_checkpoint_name
from models.timecode_predictor import LAMP, LAMP_PAMoE, LightingAestheticEmbedding
from utils.audio_processing import AudioProcessing
import patching
from utils.corpus import (
    build_corpus_for_show,
    build_full_corpus,
    cues_to_features,
    encode_corpus_batched,
    load_cue_corpus,
)
from utils.density_decode import (
    calibrate_density,
    make_windows_from_sequence,
    reconstruct_global_density,
    select_global_peaks,
    smooth_density,
    window_count_to_int,
)
from utils.stage_profiles import build_source_stages

# Each VGGish step covers 0.96s; output timecodes are in 30fps frames.
VGG_SECONDS_PER_STEP = 0.96
FRAMES_PER_SECOND = 30.0
FRAMES_PER_VGG_STEP = FRAMES_PER_SECOND * VGG_SECONDS_PER_STEP
MAX_CUE_TOKENS = 512


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(CURRENT_DIR, path)


def parse_args():
    p = argparse.ArgumentParser(description='LightMuse inference: density + LAMP retrieval')
    # Model selection
    p.add_argument('--alignment_type', type=str, default='soft', choices=['hard', 'soft'])
    p.add_argument('--use_softalign', action='store_true')
    p.add_argument('--use_pamoe', action='store_true')
    p.add_argument('--lamp_hard_path', type=str, default='checkpoints/LAMP_model.pth')
    p.add_argument('--lamp_soft_path', type=str, default='checkpoints/LAMP_SoftAlignment.pth')
    p.add_argument('--pamoe_path', type=str, default='checkpoints/LAMP_PAMoE_model.pth')
    p.add_argument('--pamoe_soft_path', type=str, default='checkpoints/LAMP_PAMoE_SoftAlignment.pth')
    p.add_argument('--backbone', type=str, default='tcn', choices=['tcn', 'transformer'])
    p.add_argument('--metadata_checkpoint', type=str, default='',
                   help='Density model ckpt; empty = auto-pick by backbone')
    # Data
    p.add_argument('--split', type=str, default='', choices=['', 'train', 'val', 'test'],
                   help='Read audio from data/<split>/audio (overridden by --audio_path)')
    p.add_argument('--audio_path', type=str, default='',
                   help='Audio dir; default data/<split>/audio, or data/test/audio without --split')
    p.add_argument('--cue_corpus_path', type=str, default='data/cue_corpus.json')
    p.add_argument('--corpus_source', type=str, default='full', choices=['full', 'legacy_json'],
                   help='full: all shows from timecode+cue_sequence, show-tagged and de-duplicated; '
                        'legacy_json: cue_corpus.json (no show provenance -> no source coordinates)')
    p.add_argument('--corpus_cache', type=str, default='data/corpus_cache/full_corpus_v2.pkl')
    p.add_argument('--exclude_shows', type=str, nargs='*', default=[],
                   help='Shows removed from the corpus (e.g. the target stage for a strict unseen-stage run)')
    p.add_argument('--restrict_show', type=str, default='',
                   help='Rebuild corpus from a single show (e.g. show9); empty = use the whole corpus')
    p.add_argument('--output_root', type=str, default='outputs')
    p.add_argument('--run_name', type=str, default='', help='Output folder name; default <tag>_<stage>[_<split>]')
    # Retrieval
    p.add_argument('--similarity', type=str, default='cosine', choices=['cosine', 'dot'],
                   help='cosine (paper Sec 3.6) or raw dot product (training objective / old behaviour)')
    p.add_argument('--preference', type=str, default='',
                   help='PAMoE preference "color,brightness,zone,rhythm" (color 0-9, others 0-4); '
                        'empty = first entry of preference.json')
    # Patching onto a target stage (Appendix D)
    p.add_argument('--target_stage', type=str, default='',
                   help='Target stage (.mvr or stage .json). Empty = no patching (source fixture ids)')
    p.add_argument('--stage_profile_dir', type=str, default='data/stage_profiles',
                   help='Cache of source-stage fixture profiles (capabilities + pseudo coordinates)')
    p.add_argument('--exec_window', type=int, default=4,
                   help='Execution window in VGG steps; cues triggered inside one window are patched jointly')
    p.add_argument('--patch_w_spatial', type=float, default=1.0)
    p.add_argument('--patch_w_hw', type=float, default=1.0)
    p.add_argument('--patch_hard_penalty', type=float, default=1e6)
    p.add_argument('--patch_norm', type=str, default='center_isotropic', choices=['center_isotropic', 'minmax'])
    p.add_argument('--patch_granularity', type=str, default='fixture', choices=['fixture', 'command'])
    p.add_argument('--patch_overflow', type=str, default='merge', choices=['merge', 'drop'])
    # Windowing
    p.add_argument('--window_size', type=int, default=64)
    p.add_argument('--window_stride', type=int, default=4)
    p.add_argument('--count_method', type=str, default='round', choices=['round', 'floor', 'ceil'])
    p.add_argument('--init_batch_size', type=int, default=512)
    # Density calibration & peak selection
    p.add_argument('--density_scale', type=float, default=0.0, help='0 = auto-calibrate')
    p.add_argument('--auto_scale_percentile', type=float, default=95.0)
    p.add_argument('--min_events', type=int, default=0)
    p.add_argument('--max_events', type=int, default=200)
    p.add_argument('--nms_radius', type=int, default=3)
    p.add_argument('--smooth_kernel', type=int, default=3)
    p.add_argument('--k_factor', type=float, default=1.0)
    # Runtime
    p.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    return p.parse_args()


def resolve_device(choice: str) -> torch.device:
    if choice == 'cpu':
        return torch.device('cpu')
    if choice == 'cuda':
        if not torch.cuda.is_available():
            print('Requested CUDA but not available; using CPU')
            return torch.device('cpu')
        return torch.device('cuda')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def resolve_lamp_path(args) -> tuple:
    use_soft = args.use_softalign or args.alignment_type == 'soft'
    if args.use_pamoe:
        ckpt = args.pamoe_soft_path if use_soft else args.pamoe_path
        variant = 'LAMP_PAMoE + SoftAlign' if use_soft else 'LAMP_PAMoE'
    else:
        ckpt = args.lamp_soft_path if use_soft else args.lamp_hard_path
        variant = 'LAMP + SoftAlign' if use_soft else 'LAMP (hard)'
    return _resolve(ckpt), variant, use_soft


def load_lamp_model(args, device: torch.device) -> torch.nn.Module:
    ckpt_path, variant, _ = resolve_lamp_path(args)
    print(f"Model variant: {variant}")
    print(f"LAMP checkpoint: {ckpt_path}")
    factory = LAMP_PAMoE if args.use_pamoe else LAMP
    try:
        model = factory(music_type=1, lighting_type=1)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
    except RuntimeError as e:
        if 'cuda' in str(e).lower():
            print(f"CUDA error during LAMP load: {e}. Falling back to CPU.")
            device = torch.device('cpu')
            model = factory(music_type=1, lighting_type=1, device=device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        else:
            raise
    return model.eval()


def load_density_model(args, device: torch.device) -> torch.nn.Module:
    model = build_density_model(args.backbone).to(device)

    requested = args.metadata_checkpoint
    auto_ckpt = os.path.join(CURRENT_DIR, 'checkpoints', default_checkpoint_name(args.backbone))
    ckpt_path = _resolve(requested) if requested else auto_ckpt
    if not os.path.isfile(ckpt_path):
        print(f"Warning: density checkpoint not found at {ckpt_path}; falling back to {auto_ckpt}")
        ckpt_path = auto_ckpt
    print(f"Resolved density checkpoint: {ckpt_path}")

    try:
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Density model loaded.")
    except FileNotFoundError:
        print(f"Density checkpoint missing at {ckpt_path}; using random init.")
    except Exception as e:
        print(f"Strict load failed ({e}); trying strict=False...")
        try:
            model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
            print("Density model loaded (strict=False).")
        except Exception as e2:
            print(f"Fallback load failed: {e2}. Using random init.")
    return model.eval()


def load_cue_corpus_with_filter(args) -> list:
    if args.restrict_show:
        filtered = build_corpus_for_show(args.restrict_show, os.path.join(CURRENT_DIR, 'data'))
        if filtered:
            print(f"Restricted corpus for {args.restrict_show}: {len(filtered)} items")
            return filtered
        print(f"Warning: restricted corpus for {args.restrict_show} empty. Falling back to global corpus.")
    if args.corpus_source == 'full':
        corpus = build_full_corpus(os.path.join(CURRENT_DIR, 'data'), exclude_shows=args.exclude_shows,
                                   cache_path=_resolve(args.corpus_cache) if args.corpus_cache else '')
        shows = sorted({c['show'] for c in corpus})
        print(f"Loaded full cue corpus: {len(corpus)} items from {len(shows)} shows")
        return corpus
    corpus = load_cue_corpus(_resolve(args.cue_corpus_path))
    print(f"Loaded cue corpus: {len(corpus)} items")
    return corpus


PREFERENCE_LEVELS = (10, 5, 5, 5)   # color, brightness, zone, rhythm


def build_preference_vector(device: torch.device, preference: str = '', lamp_model=None):
    """Build one aesthetic preference vector phi(s) for PAMoE gating.

    Uses the checkpoint's own aesthetic_embed when present so the vector is
    deterministic across runs (a fresh LightingAestheticEmbedding is random).
    """
    try:
        if preference:
            vals = [int(v) for v in preference.replace(' ', '').split(',')]
            if len(vals) != 4:
                raise ValueError(f'--preference needs 4 values, got {preference!r}')
            for v, n, name in zip(vals, PREFERENCE_LEVELS, ('color', 'brightness', 'zone', 'rhythm')):
                if not 0 <= v < n:
                    raise ValueError(f'preference {name}={v} outside [0, {n - 1}]')
        else:
            pref_path = os.path.join(CURRENT_DIR, 'preference.json')
            if not os.path.exists(pref_path):
                return None
            with open(pref_path, 'r', encoding='utf-8') as f:
                prefs = json.load(f)
            if not isinstance(prefs, dict) or not prefs:
                return None
            vals = [int(v) for v in next(iter(prefs.values()))]
        print(f"Preference s = {vals} (color, brightness, zone, rhythm)")
        e = [torch.tensor([v], dtype=torch.long) for v in vals]
        aest = getattr(lamp_model, 'aesthetic_embed', None)
        if aest is None:
            torch.manual_seed(0)
            aest = LightingAestheticEmbedding()
        aest = aest.cpu()
        with torch.no_grad():
            vec = aest(*e).detach().to(device)
        if lamp_model is not None and hasattr(lamp_model, 'aesthetic_embed'):
            lamp_model.aesthetic_embed.to(device)
        return vec
    except ValueError:
        raise
    except Exception as e:
        print(f"Preference vector unavailable: {e}")
        return None


def extract_vgg_features(audio_dir: str, item: str, vgg: VGG, device: torch.device) -> torch.Tensor:
    ap = AudioProcessing(audio_dir)
    audio_feature = ap.to_mel(item)
    with torch.no_grad():
        return vgg(audio_feature.to(torch.device('cpu'))).detach().to(device)


def predict_density(meta_model, windows: torch.Tensor, args, device: torch.device):
    with torch.no_grad():
        lam = meta_model(windows.to(device))
        lam = calibrate_density(lam, args.density_scale, args.auto_scale_percentile)
    return lam


def decide_peak_count(lam: torch.Tensor, args) -> int:
    counts_int = [window_count_to_int(c, args.count_method) for c in lam.sum(dim=1).cpu().numpy().tolist()]
    total = sum(counts_int)
    if total <= 0:
        return 0
    k_raw = int(max(1, round(total * args.k_factor)))
    return min(max(args.min_events, k_raw), args.max_events)


def retrieve_top1(lamp_model, audio_frame: torch.Tensor, corpus_pooled: torch.Tensor,
                  similarity: str = 'dot') -> tuple:
    """Return (corpus index, similarity score) of the best match."""
    with torch.no_grad():
        music_feature = lamp_model.music_encoder(audio_frame).float()
        corpus = corpus_pooled.float()
        if similarity == 'cosine':
            music_feature = torch.nn.functional.normalize(music_feature, dim=-1)
            corpus = torch.nn.functional.normalize(corpus, dim=-1)
        scores = torch.matmul(music_feature, corpus.T)
        top = torch.topk(scores, k=1)
    return int(top.indices[0, 0].item()), float(top.values[0, 0].item())


def build_timecode_entries(peak_frames: list) -> list:
    """One timecode event per output cue; output cues are numbered 1..N in event order."""
    entries = []
    for number, frame in enumerate(peak_frames, start=1):
        frame_30fps = int(round(frame * FRAMES_PER_VGG_STEP))
        entries.append({"time": frame_30fps, "cue": [1, 1, number]})
    return entries


def _source_ref(cue_item: dict, cue_idx: int) -> dict:
    return {
        'corpus_index': cue_idx,
        'show': cue_item.get('show', ''),
        'seq': cue_item.get('seq', ''),
        'number': cue_item.get('number', cue_item.get('Num')),
    }


def build_output_cues(cue_corpus: list, selected: list) -> list:
    """Unpatched output: source fixture ids, renumbered so cues from different shows never collide."""
    out = []
    for number, (cue_idx, score) in enumerate(selected, start=1):
        item = cue_corpus[cue_idx]
        out.append({'number': number, 'CueDatas': item['CueDatas'],
                    'source': {**_source_ref(item, cue_idx), 'similarity': round(score, 6)}})
    return out


class StagePatcher:
    """Groups a song's retrieved cues into execution windows and patches each onto the target stage."""

    def __init__(self, args, cue_corpus: list, run_root: str):
        self.cfg = patching.PatchConfig(
            w_spatial=args.patch_w_spatial, w_hw=args.patch_w_hw,
            hard_penalty=args.patch_hard_penalty, norm_mode=args.patch_norm,
            granularity=args.patch_granularity, overflow=args.patch_overflow)
        self.exec_window = max(1, args.exec_window)
        self.target = patching.load_stage(_resolve(args.target_stage))
        shows = {c.get('show', '') for c in cue_corpus}
        seen = 'SEEN (its own cues are in the corpus)' if self.target.name in shows else 'UNSEEN'
        print(f"Target stage '{self.target.name}': {len(self.target.fixtures)} fixtures, "
              f"from {self.target.source} -> {seen}")
        if '' in shows:
            print("Warning: corpus items without show provenance; their source coordinates default to origin")
        self.source_stages = build_source_stages(cue_corpus, _resolve(args.stage_profile_dir))
        print(f"Source stage profiles: {len(self.source_stages)} shows ({_resolve(args.stage_profile_dir)})")
        self.tgt_norm = patching.normalize_coords(self.target.positions, self.cfg.norm_mode)
        self.src_norm_cache = {}
        self.patch_dir = os.path.join(run_root, 'patch')
        os.makedirs(self.patch_dir, exist_ok=True)
        patching.write_patch_table_csv(self.target, os.path.join(self.patch_dir, 'patch_table.csv'))
        self.song_summaries = {}
        self.all_distances = []

    def patch_song(self, filename: str, cue_corpus: list, selected: list, peak_frames: list) -> list:
        scores = np.array([s for _, s in selected], dtype=np.float64)
        lo, hi = float(scores.min()), float(scores.max())
        prio = (scores - lo) / (hi - lo) if hi > lo else np.ones_like(scores)

        windows = {}
        for ev, frame in enumerate(peak_frames):
            windows.setdefault(int(frame) // self.exec_window, []).append(ev)

        out_cues = [None] * len(selected)
        layout, window_metrics = [], []
        for w, events in sorted(windows.items()):
            slots, slot_of = [], {}
            for ev in events:
                idx = selected[ev][0]
                if idx not in slot_of:          # same cue retrieved twice in a window: patch once
                    slot_of[idx] = len(slots)
                    slots.append(ev)
            cues = [{'CueDatas': cue_corpus[selected[ev][0]]['CueDatas'],
                     'show': cue_corpus[selected[ev][0]].get('show', ''),
                     'priority': float(prio[ev])} for ev in slots]
            res = patching.patch_window(cues, self.source_stages, self.target, self.cfg,
                                        self.src_norm_cache, self.tgt_norm)
            window_metrics.append(res.metrics)
            for entry in res.layout:
                ev = slots[entry['cue_slot']]
                entry.update({'window': w, 'event': ev + 1,
                              'corpus_index': selected[ev][0]})
                layout.append(entry)
            for ev in events:
                idx = selected[ev][0]
                item = cue_corpus[idx]
                out_cues[ev] = {'number': ev + 1, 'CueDatas': res.patched_cues[slot_of[idx]],
                                'source': {**_source_ref(item, idx), 'similarity': round(selected[ev][1], 6),
                                           'window': w}}

        summary = patching.summarize_metrics(window_metrics)
        self.all_distances.extend(d for m in window_metrics for d in m['distances'])
        summary['max_cues_per_window'] = max((m['n_cues'] for m in window_metrics), default=0)
        summary['windows_with_conflicts_before'] = sum(1 for m in window_metrics if m['conflicts_before'] > 0)
        self.song_summaries[filename] = summary
        with open(os.path.join(self.patch_dir, f'{filename}_layout_map.json'), 'w', encoding='utf-8') as f:
            json.dump(layout, f, indent=1, ensure_ascii=False)
        with open(os.path.join(self.patch_dir, f'{filename}_metrics.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        print(f"Patching — windows: {summary['n_windows']}, commands: {summary['n_commands']}, "
              f"invalid ids {summary['invalid_ids_before']} -> {summary['invalid_ids_after']}, "
              f"conflicts {summary['conflicts_before']} -> {summary['conflicts_after']}, "
              f"incompatible {summary['incompatible_after']}, keep {summary['keep_ratio']:.3f}")
        return out_cues

    def write_summary(self, args):
        total = {}
        songs = list(self.song_summaries.values())
        for k in (songs[0] if songs else {}):
            if isinstance(songs[0][k], (int, float)) and k not in ('keep_ratio',):
                total[k] = sum(s[k] for s in songs)
        placed = total.get('rows_assigned', 0) + total.get('rows_merged', 0)
        total['keep_ratio'] = total.get('rows_kept_id', 0) / placed if placed else 0.0
        total['max_cues_per_window'] = max((s['max_cues_per_window'] for s in songs), default=0)
        d = np.array(self.all_distances)
        total['distance'] = ({'mean': float(d.mean()), 'median': float(np.median(d)),
                              'p90': float(np.percentile(d, 90)), 'max': float(d.max())} if d.size else {})
        report = {'target_stage': self.target.name, 'target_source': self.target.source,
                  'n_target_fixtures': len(self.target.fixtures), 'exec_window_steps': self.exec_window,
                  'patch_config': patching.config_dict(self.cfg), 'total': total,
                  'songs': self.song_summaries, 'args': vars(args)}
        with open(os.path.join(self.patch_dir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Patch summary -> {os.path.join(self.patch_dir, 'summary.json')}")


def output_dirs(args, use_soft: bool) -> tuple:
    if args.use_pamoe and use_soft:
        tag = 'pamoe_softalign'
    elif args.use_pamoe:
        tag = 'pamoe'
    elif use_soft:
        tag = 'softalign'
    else:
        tag = 'hard'
    if args.target_stage:
        show = os.path.splitext(os.path.basename(args.target_stage))[0]
    else:
        show = args.restrict_show or 'all'
    name = args.run_name or f'{tag}_{show}' + (f'_{args.split}' if args.split else '')
    root = os.path.join(CURRENT_DIR, args.output_root, name)
    cue_dir = os.path.join(root, 'cue')
    time_dir = os.path.join(root, 'timecode')
    os.makedirs(cue_dir, exist_ok=True)
    os.makedirs(time_dir, exist_ok=True)
    return root, cue_dir, time_dir


def process_audio_file(item: str, audio_dir: str, vgg, lamp_model, meta_model,
                      cue_corpus, corpus_pooled, args, device, cue_dir, time_dir, patcher=None):
    filename = item[:-4]
    print(f"\nProcessing file: {filename}")

    vgg_feature = extract_vgg_features(audio_dir, item, vgg, device)
    if vgg_feature.shape[0] < args.window_size:
        print(f"File too short for window_size={args.window_size}, skipping.")
        return

    windows, starts = make_windows_from_sequence(vgg_feature, args.window_size, args.window_stride)
    if windows.shape[0] == 0:
        print("No windows created, skipping.")
        return

    lam = predict_density(meta_model, windows, args, device)
    lam_cpu = lam.detach().cpu()
    print(f"Lambda stats — min: {lam_cpu.min():.4f}, max: {lam_cpu.max():.4f}, mean: {lam_cpu.mean():.4f}")

    k_final = decide_peak_count(lam, args)
    if k_final <= 0:
        print("No positive event counts predicted; skipping retrieval.")
        return

    global_density = reconstruct_global_density(lam, starts, vgg_feature.shape[0])
    global_density = smooth_density(global_density, args.smooth_kernel)

    peak_indices = sorted(select_global_peaks(global_density, k=k_final, nms_radius=args.nms_radius))
    print(f"Peak selection — k_final: {k_final}, nms_radius: {args.nms_radius}, peaks: {len(peak_indices)}")

    selected = []
    for frame_idx in peak_indices:
        frame_idx = int(max(0, min(frame_idx, vgg_feature.shape[0] - 1)))
        audio_frame = vgg_feature[frame_idx:frame_idx + 1]
        selected.append(retrieve_top1(lamp_model, audio_frame, corpus_pooled, args.similarity))

    if not selected:
        print("No cues selected, skipping outputs.")
        return

    src_shows = {cue_corpus[i].get('show', '') for i, _ in selected}
    print(f"Retrieved {len(selected)} cues ({len({i for i, _ in selected})} distinct) "
          f"from {len(src_shows)} source shows")
    if patcher is not None:
        final_cue = patcher.patch_song(filename, cue_corpus, selected, peak_indices)
    else:
        final_cue = build_output_cues(cue_corpus, selected)
    with open(os.path.join(cue_dir, f"{filename}.json"), 'w', encoding='utf-8') as f:
        json.dump(final_cue, f, indent=4, ensure_ascii=False)

    timecodes = build_timecode_entries(peak_indices)
    with open(os.path.join(time_dir, f"{filename}.json"), 'w', encoding='utf-8') as f:
        json.dump(timecodes, f, indent=4, ensure_ascii=False)

    times = [tc['time'] for tc in timecodes]
    print(f"VGG length: {vgg_feature.shape[0]} steps (~{vgg_feature.shape[0] * VGG_SECONDS_PER_STEP:.2f}s)")
    print(f"Timecodes: count={len(times)}, range=[{min(times)}, {max(times)}]")


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Use PAMoE: {args.use_pamoe} | SoftAlign: {args.use_softalign or args.alignment_type == 'soft'}")

    lamp_model = load_lamp_model(args, device)
    meta_model = load_density_model(args, device)
    cue_corpus = load_cue_corpus_with_filter(args)

    corpus_features = cues_to_features(cue_corpus, max_len=MAX_CUE_TOKENS)
    preference_vector = (build_preference_vector(device, args.preference, lamp_model)
                         if args.use_pamoe else None)
    corpus_pooled = encode_corpus_batched(
        corpus_features, lamp_model, device,
        init_batch_size=args.init_batch_size,
        use_pamoe=args.use_pamoe,
        preference_vector=preference_vector,
    )
    if corpus_pooled is None:
        print("Warning: empty cue corpus; retrieval will be skipped.")
        return

    _, _, use_soft = resolve_lamp_path(args)
    run_root, cue_dir, time_dir = output_dirs(args, use_soft)
    patcher = StagePatcher(args, cue_corpus, run_root) if args.target_stage else None

    vgg = VGG(); vgg.eval()
    audio_rel = args.audio_path or (f'data/{args.split}/audio' if args.split else 'data/test/audio')
    audio_dir = _resolve(audio_rel)
    print(f"Audio dir: {audio_dir} | output: {run_root}")
    for item in sorted(os.listdir(audio_dir)):
        if not (item.endswith('.wav') or item.endswith('.mp3')):
            continue
        process_audio_file(item, audio_dir, vgg, lamp_model, meta_model,
                           cue_corpus, corpus_pooled, args, device, cue_dir, time_dir, patcher)

    if patcher is not None:
        patcher.write_summary(args)
    print("\nInference completed.")


if __name__ == '__main__':
    main()
