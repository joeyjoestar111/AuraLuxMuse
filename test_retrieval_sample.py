import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "torchvggish"))
sys.path.append(current_dir)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import json
import argparse

from utils.audio_processing import AudioProcessing
from models.cue_predictor import VGG
from utils.embedding import Embedding, attribute_name_map
from models.timecode_predictor import LAMP, LAMP_PAMoE, LightingAestheticEmbedding

# -----------------------------
# Config & CLI
# -----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='Metadata-density based retrieval (sample)')
parser.add_argument('--alignment_type', type=str, default='soft', choices=['hard', 'soft'],
                    help='Alignment type: hard (LAMP_model.pth) or soft (LAMP_SoftAlignment.pth)')
parser.add_argument('--use_softalign', action='store_true', help='Enable SoftAlignment checkpoint branch')
parser.add_argument('--use_pamoe', action='store_true', help='Enable PAMoE gating on lighting features')
parser.add_argument('--lamp_hard_path', type=str, default='checkpoints/LAMP_model.pth',
                    help='Checkpoint path for baseline LAMP (hard alignment)')
parser.add_argument('--lamp_soft_path', type=str, default='checkpoints/LAMP_SoftAlignment.pth',
                    help='Checkpoint path for LAMP with SoftAlignment')
parser.add_argument('--pamoe_path', type=str, default='checkpoints/LAMP_PAMoE_model.pth',
                    help='Checkpoint path for LAMP_PAMoE (hard alignment)')
parser.add_argument('--pamoe_soft_path', type=str, default='checkpoints/LAMP_PAMoE_SoftAlignment.pth',
                    help='Checkpoint path for LAMP_PAMoE with SoftAlignment')
parser.add_argument('--backbone', type=str, default='tcn', choices=['tcn', 'transformer'],
                    help='Backbone of metadata density model')
parser.add_argument('--metadata_checkpoint', type=str, default='checkpoints/metadata_density_tcn.pth',
                    help='Path to trained metadata density model checkpoint (leave empty to auto-pick by backbone)')
parser.add_argument('--audio_path', type=str, default='data/test/audio',
                    help='Path to test audio directory')
parser.add_argument('--cue_corpus_path', type=str, default='data/cue_corpus.json',
                    help='Path to cue corpus JSON')
parser.add_argument('--window_size', type=int, default=64, help='Window size used for density model')
parser.add_argument('--window_stride', type=int, default=4, help='Window stride used for density model')
parser.add_argument('--count_method', type=str, default='round', choices=['round', 'floor', 'ceil'],
                    help='Convert window sum(lambda_t) to integer count')
parser.add_argument('--init_batch_size', type=int, default=512, help='Initial batch size for corpus encoding')
parser.add_argument('--restrict_show', type=str, default='show9', help='Restrict cue corpus to a single show name (e.g., show6)')
# Density calibration and peak selection controls
parser.add_argument('--density_scale', type=float, default=0.0,
                    help='Manual scaling factor applied to window sums; 0 for auto-calibration')
parser.add_argument('--auto_scale_percentile', type=float, default=95.0,
                    help='Percentile of window sums to map to 1.0 when auto-calibrating')
parser.add_argument('--min_events', type=int, default=0,
                    help='Minimum number of events per track for peak decoding')
parser.add_argument('--max_events', type=int, default=200,
                    help='Maximum number of events per track to cap peak decoding')
# Densification controls
parser.add_argument('--nms_radius', type=int, default=3,
                    help='Non-maximum suppression radius (smaller -> denser peaks)')
parser.add_argument('--smooth_kernel', type=int, default=3,
                    help='Smoothing kernel size for global density (1 or less to disable)')
parser.add_argument('--k_factor', type=float, default=1.0,
                    help='Multiplier applied to predicted total events for peak count')
parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'],
                    help='Inference device: auto (prefer CUDA), cpu, or cuda')
args = parser.parse_args()

# Time mapping constants
# Each VGGish feature step represents ~0.96 seconds of audio.
VGG_SECONDS_PER_STEP = 0.96
FRAMES_PER_SECOND = 30.0
FRAMES_PER_VGG_STEP = FRAMES_PER_SECOND * VGG_SECONDS_PER_STEP  # 28.8 frames per VGG step

# -----------------------------
# Paths
# -----------------------------
use_softalign = args.use_softalign or (args.alignment_type == 'soft')
if args.use_pamoe:
    lamp_path = os.path.join(current_dir, args.pamoe_soft_path if use_softalign else args.pamoe_path)
    model_variant = 'LAMP_PAMoE + SoftAlign' if use_softalign else 'LAMP_PAMoE'
else:
    lamp_path = os.path.join(current_dir, args.lamp_soft_path if use_softalign else args.lamp_hard_path)
    model_variant = 'LAMP + SoftAlign' if use_softalign else 'LAMP (hard)'

print(f"Use PAMoE: {args.use_pamoe}")
print(f"Use SoftAlign: {use_softalign}")
print(f"Model variant: {model_variant}")
print(f"LAMP checkpoint: {lamp_path}")
print(f"Metadata checkpoint (raw arg): {args.metadata_checkpoint}")
if args.restrict_show:
    print(f"Restricting cue corpus to show: {args.restrict_show}")

# Resolve device from CLI
if args.device == 'cpu':
    device = torch.device('cpu')
elif args.device == 'cuda':
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        print("Requested CUDA device but not available; falling back to CPU")
        device = torch.device('cpu')
else:
    # auto: keep precomputed device
    pass
print(f"Using device: {device}")

# -----------------------------
# Utils
# -----------------------------

def build_vgg_sequence(audio_dir: str):
    """Return list of (name, vgg_seq[T, 128])."""
    seqs = []
    ap = AudioProcessing(audio_dir)
    vgg = VGG()
    vgg.eval()
    with torch.no_grad():
        for item in os.listdir(audio_dir):
            if not (item.endswith('.wav') or item.endswith('.mp3')):
                continue
            name = item[:-4]
            print(f"Processing: {item}")
            audio_feature = ap.to_mel(item)
            vgg_feature = vgg(audio_feature.to(torch.device("cpu")))  # [T, 128]
            seqs.append((name, vgg_feature.detach().clone()))
    return seqs


def make_windows_from_sequence(features: torch.Tensor, win_size: int, stride: int):
    """Slice features [T, 128] into windows and return (windows[B,W,128], starts[List[int]]).

    We return window start indices so that downstream decoding can locate
    per-window density peaks relative to the global frame axis, instead
    of collapsing everything to the window center.
    """
    T = features.shape[0]
    xs, starts = [], []
    for start in range(0, max(0, T - win_size + 1), stride):
        end = start + win_size
        if end > T:
            break
        xw = features[start:end]                      # [W, 128]
        xs.append(xw.unsqueeze(0))
        starts.append(start)
    if len(xs) == 0:
        return torch.empty(0, win_size, 128), []
    X = torch.cat(xs, dim=0)
    return X, starts


def encode_corpus_batched(corpus_features, model, device, init_batch_size=8, use_pamoe=False, preference_vector=None):
    """Batch encode cue corpus with model.lighting_encoder -> pooled features [N, D].

    If use_pamoe is True and a preference_vector is provided, apply PAMoE gating
    to sequence features before pooling.
    """
    if len(corpus_features) == 0:
        return None
    pooled_list = []
    curr_bs = max(1, init_batch_size)
    n = len(corpus_features)
    start = 0
    while start < n:
        end = min(start + curr_bs, n)
        batch = corpus_features[start:end]
        batch_tensor = torch.tensor(batch, dtype=torch.float32, device=device)
        try:
            with torch.no_grad():
                if device.type == "cuda":
                    with torch.cuda.amp.autocast():
                        encoded = model.lighting_encoder(batch_tensor)
                else:
                    encoded = model.lighting_encoder(batch_tensor)
                if use_pamoe and hasattr(model, 'pamoe'):
                    pref = preference_vector
                    if pref is None:
                        # fallback to data-driven gating if no preference provided
                        encoded = model.pamoe(encoded)
                    else:
                        pref = pref.to(device)
                        if pref.dim() == 1:
                            pref = pref.unsqueeze(0)
                        # repeat preference for current batch size
                        pref = pref.repeat(encoded.shape[0], 1)
                        encoded = model.pamoe(encoded, pref)
                pooled = encoded.mean(dim=1)
                pooled_list.append(pooled.detach())
            start = end
            del batch_tensor, encoded, pooled
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            if curr_bs == 1:
                raise
            curr_bs = max(1, curr_bs // 2)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"CUDA OOM encountered, reducing batch size to {curr_bs} and retrying...")
    cue_corpus_pooled = torch.cat(pooled_list, dim=0)
    return cue_corpus_pooled

# -----------------------------
# Density Models (mirror train_metadata_sample)
# -----------------------------

class TCNBlock(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=5, dilation=1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size, padding=pad, dilation=dilation)
        self.act = nn.ReLU()
        self.proj = nn.Conv1d(out_dim, out_dim, 1)
        self.norm = nn.BatchNorm1d(out_dim)
        self.res_proj = nn.Conv1d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x):  # x: [B, C, T]
        h = self.conv(x)
        h = self.act(h)
        h = self.proj(h)
        h = self.norm(h)
        r = self.res_proj(x)
        return self.act(h + r)


class TCNCountDensity(nn.Module):
    def __init__(self, input_dim=128, hidden=128, layers=4):
        super().__init__()
        chans = [input_dim] + [hidden] * layers
        blocks = []
        for i in range(layers):
            blocks.append(TCNBlock(chans[i], chans[i+1], kernel_size=5, dilation=2**i))
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x):  # x: [B, W, D]
        x = x.transpose(1, 2)           # [B, D, W]
        h = self.tcn(x)                 # [B, H, W]
        lam = self.head(h)              # [B, 1, W]
        lam = F.softplus(lam)           # non-negative
        return lam.squeeze(1)           # [B, W]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):  # x: [B, W, D]
        W = x.size(1)
        return x + self.pe[:W].unsqueeze(0)


class TransformerCountDensity(nn.Module):
    def __init__(self, input_dim=128, model_dim=128, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, model_dim)
        enc_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=heads, dim_feedforward=model_dim*2, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.pos = PositionalEncoding(model_dim)
        self.head = nn.Linear(model_dim, 1)

    def forward(self, x):  # x: [B, W, D]
        h = self.proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        lam = self.head(h)              # [B, W, 1]
        lam = F.softplus(lam).squeeze(-1)  # [B, W]
        return lam

# -----------------------------
# Load Models & Corpus
# -----------------------------

# LAMP/LAMP_PAMoE model with device selection and safe checkpoint loading
try:
    if args.use_pamoe:
        lamp_model = LAMP_PAMoE(music_type=1, lighting_type=1)
    else:
        lamp_model = LAMP(music_type=1, lighting_type=1)
    lamp_state = torch.load(lamp_path, map_location=device)
    lamp_model.load_state_dict(lamp_state)
    lamp_model.eval()
except RuntimeError as e:
    # Handle potential CUDA OOM by falling back to CPU
    if 'CUDA' in str(e) or 'cuda' in str(e):
        print(f"CUDA error during LAMP init/load: {e}. Falling back to CPU.")
        device = torch.device('cpu')
        if args.use_pamoe:
            lamp_model = LAMP_PAMoE(music_type=1, lighting_type=1, device=device)
        else:
            lamp_model = LAMP(music_type=1, lighting_type=1, device=device)
        lamp_state = torch.load(lamp_path, map_location=device)
        lamp_model.load_state_dict(lamp_state)
        lamp_model.eval()
    else:
        raise

"""
Resolve checkpoint path:
- If --metadata_checkpoint is empty, pick by backbone:
  tcn -> ./checkpoints/metadata_density_tcn.pth
  transformer -> ./checkpoints/metadata_density_transformer.pth
- If provided but file missing, fall back to auto path.
"""
# Metadata density model
if args.backbone == 'transformer':
    meta_model = TransformerCountDensity().to(device)
    auto_ckpt = os.path.join(current_dir, 'checkpoints', 'metadata_density_transformer.pth')
else:
    meta_model = TCNCountDensity().to(device)
    auto_ckpt = os.path.join(current_dir, 'checkpoints', 'metadata_density_tcn.pth')

ckpt_path = args.metadata_checkpoint
if not ckpt_path:
    ckpt_path = auto_ckpt
elif not os.path.isabs(ckpt_path):
    ckpt_path = os.path.join(current_dir, ckpt_path)

if not os.path.isfile(ckpt_path):
    print(f"Warning: checkpoint not found at {ckpt_path}. Falling back to auto path.")
    ckpt_path = auto_ckpt

print(f"Resolved metadata checkpoint: {ckpt_path}")

loaded = False
try:
    state = torch.load(ckpt_path, map_location=device)
    meta_model.load_state_dict(state)
    loaded = True
except FileNotFoundError:
    print(f"Warning: metadata checkpoint not found at {ckpt_path}")
except Exception as e:
    print(f"Error loading checkpoint strictly: {e}. Trying strict=False...")
    try:
        state = torch.load(ckpt_path, map_location=device)
        meta_model.load_state_dict(state, strict=False)
        loaded = True
    except Exception as e2:
        print(f"Fallback load failed: {e2}")

if loaded:
    meta_model.eval()
    print("Metadata density model loaded successfully!")
else:
    print("Using random initialization for metadata model")

# Load cue corpus
cue_corpus_path = os.path.join(current_dir, args.cue_corpus_path)
try:
    total_size = os.path.getsize(cue_corpus_path)
    read_bytes = 0
    chunks = []
    bar_width = 30
    with open(cue_corpus_path, 'rb') as f:
        while True:
            data = f.read(1024 * 1024)  # 1MB chunks
            if not data:
                break
            chunks.append(data)
            read_bytes += len(data)
            pct = (read_bytes / total_size) if total_size > 0 else 1.0
            filled = int(bar_width * pct)
            bar = '[' + '#' * filled + '-' * (bar_width - filled) + f'] {pct*100:6.2f}%'
            sys.stdout.write('\rReading cue corpus ' + bar)
            sys.stdout.flush()
    sys.stdout.write('\n')
    file_content = b''.join(chunks).decode('utf-8')
    # Stream-parse top-level array with progress to avoid perceived hang
    import json as _json
    from json.decoder import JSONDecoder
    s = file_content.lstrip()
    if len(s) > 0 and s[0] == '[':
        dec = JSONDecoder()
        idx = 1  # skip '['
        n_total = len(s)
        cue_corpus = []
        while True:
            # skip whitespace
            while idx < n_total and s[idx].isspace():
                idx += 1
            if idx >= n_total:
                break
            if s[idx] == ']':
                idx += 1
                break
            # decode next element
            obj, next_idx = dec.raw_decode(s, idx)
            cue_corpus.append(obj)
            idx = next_idx
            # skip whitespace and optional comma
            while idx < n_total and s[idx].isspace():
                idx += 1
            if idx < n_total and s[idx] == ',':
                idx += 1
            # parsing progress bar
            pct = min(1.0, max(0.0, idx / max(1, n_total)))
            filled = int(bar_width * pct)
            bar = '[' + '#' * filled + '-' * (bar_width - filled) + f'] {pct*100:6.2f}%'
            sys.stdout.write('\rParsing cue corpus ' + bar)
            sys.stdout.flush()
        sys.stdout.write('\n')
    else:
        # Fallback: not an array; parse as generic JSON
        cue_corpus = _json.loads(file_content)
        if not isinstance(cue_corpus, list):
            raise ValueError('cue_corpus.json format error: expected a list of cues')
    print(f"Loaded cue corpus: {len(cue_corpus)} items")
except Exception as e:
    print(f"Error loading cue corpus from {cue_corpus_path}: {e}")
    cue_corpus = []

# Optionally restrict corpus to a single show by rebuilding it from timecode/cue_sequence
def build_corpus_for_show(show_name: str):
    corpus = []
    timecode_file = os.path.join(current_dir, 'data', 'timecode', f'{show_name}.json')
    cue_seq_dir = os.path.join(current_dir, 'data', 'cue_sequence')
    if not os.path.isfile(timecode_file):
        print(f"Warning: timecode file not found for show {show_name}: {timecode_file}")
        return corpus
    try:
        with open(timecode_file, 'r', encoding='utf-8') as f:
            timecodes = json.load(f)
    except Exception as e:
        print(f"Warning: failed to read timecode for {show_name}: {e}")
        return corpus
    for tc in timecodes:
        subtrack = tc.get('Subtrack')
        if not isinstance(subtrack, list):
            continue
        for st in subtrack:
            event = st.get('Event')
            if not isinstance(event, list):
                continue
            for ev in event:
                # Each event expected to have 'cue': [..., cue_sequence, specific_cue]
                cue_list = ev.get('cue') if isinstance(ev, dict) else None
                if not (isinstance(cue_list, list) and len(cue_list) >= 2):
                    continue
                cue_sequence = str(cue_list[-2])
                specific_cue = cue_list[-1]
                seq_file = os.path.join(cue_seq_dir, f"{show_name}_{cue_sequence}.json")
                if not os.path.exists(seq_file):
                    # fallback to sequence 0
                    seq_file = os.path.join(cue_seq_dir, f"{show_name}_0.json")
                    if not os.path.exists(seq_file):
                        continue
                try:
                    with open(seq_file, 'r', encoding='utf-8') as f:
                        seq_json = json.load(f)
                except Exception:
                    continue
                # The seq_json appears to be a list of items, each item: [ { 'Number': { 'number': <int> }, 'CueDatas': [...] }, ... ]
                try:
                    for c in seq_json:
                        if not (isinstance(c, list) and len(c) > 0 and isinstance(c[0], dict)):
                            continue
                        num_root = c[0].get('Number', {})
                        target_num = None
                        if isinstance(num_root, dict):
                            target_num = num_root.get('number')
                        if target_num != specific_cue:
                            continue
                        cuedatas = c[0].get('CueDatas')
                        if not isinstance(cuedatas, list):
                            break
                        cuedatas = [cd for cd in cuedatas if cd.get('fixture_id') is not None and cd.get('attribute_name') is not None]
                        if len(cuedatas) == 0:
                            break
                        corpus.append({
                            'number': specific_cue,
                            'CueDatas': cuedatas,
                            'show': show_name
                        })
                        break
                except Exception:
                    continue
    return corpus

if args.restrict_show:
    filtered = build_corpus_for_show(args.restrict_show)
    if len(filtered) == 0:
        print(f"Warning: restricted corpus for show {args.restrict_show} is empty. Using global corpus.")
    else:
        cue_corpus = filtered
        print(f"Restricted corpus size for {args.restrict_show}: {len(cue_corpus)}")

# Encode corpus features
cue_corpus_features = []
for item in cue_corpus:
    group_embedding = []
    if isinstance(item, dict) and 'CueDatas' in item and isinstance(item['CueDatas'], list):
        for cue in item['CueDatas']:
            attribute_name = cue.get('attribute_name')
            value = cue.get('value', 0)
            if not isinstance(value, float):
                try:
                    value = float(value)
                except Exception:
                    value = 0.0
            attribute_index = attribute_name_map.get(attribute_name, -1)
            if attribute_index == -1:
                continue
            group_embedding.append([attribute_index, value])
    if len(group_embedding) < 512:
        group_embedding.extend([[0, 0]] * (512 - len(group_embedding)))
    else:
        group_embedding = group_embedding[:512]
    cue_corpus_features.append(group_embedding)

if len(cue_corpus_features) > 0:
    # If PAMoE enabled, build preference vector from preference.json
    preference_vector = None
    if args.use_pamoe:
        try:
            pref_path = os.path.join(current_dir, 'preference.json')
            if os.path.exists(pref_path):
                with open(pref_path, 'r', encoding='utf-8') as f:
                    preference = json.load(f)
                # Use the first track name found in preference mapping as default, or a generic vector
                # Here we attempt to pick by restrict_show first, otherwise any key
                if isinstance(preference, dict):
                    # preference file maps filename -> [e1,e2,e3,e4]
                    # pick an arbitrary key (no strong coupling with test files)
                    key = next(iter(preference.keys()), None)
                    vals = preference.get(key, [0,0,0,0])
                    e1 = torch.tensor([int(vals[0])], dtype=torch.long)
                    e2 = torch.tensor([int(vals[1])], dtype=torch.long)
                    e3 = torch.tensor([int(vals[2])], dtype=torch.long)
                    e4 = torch.tensor([int(vals[3])], dtype=torch.long)
                    aest = LightingAestheticEmbedding()
                    preference_vector = aest(e1, e2, e3, e4).detach().to(device)
        except Exception as e:
            print(f"Preference vector unavailable: {e}")

    cue_corpus_pooled = encode_corpus_batched(
        cue_corpus_features,
        lamp_model,
        device,
        init_batch_size=args.init_batch_size,
        use_pamoe=args.use_pamoe,
        preference_vector=preference_vector,
    )
    num_corpus_cues = cue_corpus_pooled.shape[0]
else:
    cue_corpus_pooled = None
    num_corpus_cues = 0
    print("Warning: cue corpus features are empty; retrieval will be skipped.")

# -----------------------------
# Retrieval by density
# -----------------------------

def retrieve_top_k_cues(audio_frame, cue_corpus_pooled, k=1):
    music_feature = lamp_model.music_encoder(audio_frame)  # [1, D]
    similarity = torch.matmul(music_feature, cue_corpus_pooled.T)
    top_k_values, top_k_indices = torch.topk(similarity, k=k)
    return top_k_indices.tolist()[0]


def window_count_to_int(x: float, method: str = 'round') -> int:
    if method == 'floor':
        return int(np.floor(x))
    if method == 'ceil':
        return int(np.ceil(x))
    return int(np.round(x))


def reconstruct_global_density(lam_windows: torch.Tensor, win_starts: list, total_frames: int) -> torch.Tensor:
    """Overlap-add window densities into a global per-frame density timeline.

    lam_windows: [B, W] non-negative densities per window
    win_starts: list of B start indices for each window
    total_frames: total number of VGG frames for the track

    Returns: [T] global density (averaged over overlaps)
    """
    device_ = lam_windows.device
    T = int(total_frames)
    global_sum = torch.zeros(T, device=device_)
    global_weight = torch.zeros(T, device=device_)
    W = lam_windows.shape[1]
    for bi, s in enumerate(win_starts):
        s_int = int(s)
        e_int = min(s_int + W, T)
        w_len = e_int - s_int
        if w_len <= 0:
            continue
        global_sum[s_int:e_int] += lam_windows[bi, :w_len]
        global_weight[s_int:e_int] += 1.0
    global_weight = torch.clamp(global_weight, min=1.0)
    global_density = global_sum / global_weight
    return global_density


def select_global_peaks(global_density: torch.Tensor, k: int, nms_radius: int = 3) -> list:
    """Select up to k peak indices from global density with simple NMS.

    global_density: [T]
    k: number of peaks to select
    nms_radius: suppress neighbors within +/- radius

    Returns: list of frame indices (ints), sorted by density descending.
    """
    if k <= 0:
        return []
    dens_cpu = global_density.detach().cpu()
    values, idxs = torch.sort(dens_cpu, descending=True)
    selected = []
    taken = np.zeros(dens_cpu.shape[0], dtype=bool)
    for i in range(idxs.shape[0]):
        if len(selected) >= k:
            break
        idx = int(idxs[i].item())
        if taken[idx]:
            continue
        selected.append(idx)
        lo = max(0, idx - nms_radius)
        hi = min(dens_cpu.shape[0], idx + nms_radius + 1)
        taken[lo:hi] = True
    return selected


# Output directories
mode_tag = (
    'pamoe_softalign' if (args.use_pamoe and use_softalign) else
    'pamoe' if args.use_pamoe else
    'softalign' if use_softalign else
    'hard'
)
cue_output_dir = os.path.join(current_dir, f"outputs_{mode_tag}_{args.restrict_show}/cue")
os.makedirs(cue_output_dir, exist_ok=True)

timecode_output_dir = os.path.join(current_dir, f"outputs_{mode_tag}_{args.restrict_show}/timecode")
os.makedirs(timecode_output_dir, exist_ok=True)

# Process test audio files
audio_path = os.path.join(current_dir, args.audio_path)
emb = Embedding()

for item in os.listdir(audio_path):
    if not (item.endswith('.wav') or item.endswith('.mp3')):
        continue
    filename = item[:-4]
    print(f"\nProcessing file: {filename}")

    # VGG features
    ap = AudioProcessing(audio_path)
    audio_feature = ap.to_mel(item)
    vgg = VGG(); vgg.eval()
    with torch.no_grad():
        vgg_feature = vgg(audio_feature.to(torch.device("cpu"))).detach().to(device)  # [T, 128]

    if vgg_feature.shape[0] < args.window_size:
        print(f"File too short for window_size={args.window_size}, skipping...")
        continue

    # Make windows and window starts (for peak-based decoding)
    Xwin, win_starts = make_windows_from_sequence(vgg_feature, args.window_size, args.window_stride)
    if Xwin.shape[0] == 0:
        print("No windows created, skipping...")
        continue

    # Predict density lambda per window
    meta_model.eval()
    with torch.no_grad():
        lam = meta_model(Xwin.to(device))  # [B, W]
        # Optional: apply density scaling to influence event counts
        try:
            if args.density_scale and float(args.density_scale) > 0.0:
                scale_factor = float(args.density_scale)
                lam = lam * scale_factor
                print(f"Applied manual density scale: x{scale_factor:.3f}")
            else:
                # Auto-calibrate: map chosen percentile of window sums to ~1.0
                window_sums = lam.sum(dim=1).detach().cpu().numpy()
                pval = np.percentile(window_sums, float(args.auto_scale_percentile))
                if pval > 0:
                    scale_factor = 1.0 / float(pval)
                    lam = lam * scale_factor
                    print(f"Auto-calibrated scale (p{args.auto_scale_percentile:.1f} -> 1): x{scale_factor:.3f}")
                else:
                    print("Auto-calibration skipped (percentile value <= 0)")
        except Exception as e:
            print(f"Density scaling failed: {e}")

        counts = lam.sum(dim=1).cpu().numpy().tolist()  # [B]

    # 输出 metadata 预测结果（lambda 与窗口计数）
    try:
        lam_cpu = lam.detach().cpu()
        lam_min = float(lam_cpu.min().item()) if lam_cpu.numel() > 0 else 0.0
        lam_max = float(lam_cpu.max().item()) if lam_cpu.numel() > 0 else 0.0
        lam_mean = float(lam_cpu.mean().item()) if lam_cpu.numel() > 0 else 0.0
        print(f"Lambda stats — min: {lam_min:.4f}, max: {lam_max:.4f}, mean: {lam_mean:.4f}")
    except Exception:
        print("Lambda stats unavailable (tensor reduction failed)")

    # 打印窗口计数（浮点）与整型计数（根据选择的 method）
    counts_preview = counts[:20] if len(counts) > 20 else counts
    preview_suffix = f" ... (+{len(counts) - 20} more)" if len(counts) > 20 else ""
    print(f"Window counts (float) preview: {counts_preview}{preview_suffix}")
    counts_int = [window_count_to_int(c, method=args.count_method) for c in counts]
    counts_int_preview = counts_int[:20] if len(counts_int) > 20 else counts_int
    int_suffix = f" ... (+{len(counts_int) - 20} more)" if len(counts_int) > 20 else ""
    print(f"Window counts (int, method={args.count_method}) preview: {counts_int_preview}{int_suffix}")
    print(f"Total predicted cues (sum of int counts): {sum(counts_int)}")

    if cue_corpus_pooled is None or num_corpus_cues == 0:
        print("Cue corpus unavailable; skipping retrieval for this file.")
        continue

    # Global overlap-add reconstruction and peak decoding to avoid stride/grid alignment
    final_cue_idx = []
    selected_cues_with_length = []
    selected_frame_indices = []

    counts_int = [window_count_to_int(c, method=args.count_method) for c in counts]
    total_pred_events = sum(counts_int)
    if total_pred_events <= 0:
        print("No positive event counts predicted; skipping retrieval for this file.")
        continue

    global_density = reconstruct_global_density(lam, win_starts, vgg_feature.shape[0])
    # Optional smoothing to stabilize peaks (smaller kernel -> more detail)
    try:
        ksz = int(getattr(args, 'smooth_kernel', 3))
        if ksz > 1:
            kernel = torch.ones(ksz, device=global_density.device) / float(ksz)
            pad = (kernel.shape[0] - 1) // 2
            gd = F.pad(global_density.unsqueeze(0).unsqueeze(0), (pad, pad), mode='replicate')
            smoothed = F.conv1d(gd, kernel.view(1, 1, -1)).squeeze(0).squeeze(0)
            global_density = smoothed
            print(f"Applied smoothing kernel size: {ksz}")
        else:
            print("Smoothing disabled (kernel <= 1)")
    except Exception as e:
        print(f"Smoothing failed: {e}")

    # Select global peaks with NMS and k derived from total events and k_factor
    k_raw = int(max(1, round(total_pred_events * float(getattr(args, 'k_factor', 1.0)))))
    k_final = min(max(args.min_events, k_raw), args.max_events)
    peak_indices = select_global_peaks(global_density, k=k_final, nms_radius=int(getattr(args, 'nms_radius', 3)))
    print(f"Peak selection — k_final: {k_final}, nms_radius: {getattr(args, 'nms_radius', 3)}")
    peak_indices.sort()  # sort ascending for chronological order

    for frame_idx in peak_indices:
        frame_idx = int(max(0, min(frame_idx, vgg_feature.shape[0] - 1)))
        audio_frame = vgg_feature[frame_idx:frame_idx+1]
        selected = retrieve_top_k_cues(audio_frame, cue_corpus_pooled, k=1)
        selected_cues_with_length.append(selected)
        selected_frame_indices.append(frame_idx)
        for idx in selected:
            final_cue_idx.append(idx)

    if len(final_cue_idx) == 0:
        print("No cues selected for this file, skipping outputs...")
        continue

    # Build final cues from corpus
    final_cue = [cue_corpus[i] for i in final_cue_idx if i < len(cue_corpus)]

    # Save cue JSON
    cue_out_path = os.path.join(cue_output_dir, f"{filename}.json")
    with open(cue_out_path, "w", encoding="utf-8") as f:
        json.dump(final_cue, f, indent=4, ensure_ascii=False)
    print(f"Filtered cues saved to {cue_out_path}")

    # Build timecodes using frame indices (converted to 30fps frames)
    frame_indices_flat = []
    for gi, group in enumerate(selected_cues_with_length):
        frame_idx = selected_frame_indices[gi]
        for _ in group:
            frame_indices_flat.append(frame_idx)

    final_timecode = []
    for j, idx in enumerate(final_cue_idx):
        cue_item = cue_corpus[idx]
        # Prefer explicit number field; if absent, fallback to Num or index
        if isinstance(cue_item, dict):
            number = cue_item.get('number')
            if number is None:
                number = cue_item.get('Num', idx + 1)
        else:
            number = idx + 1
        # Convert VGG index to 30fps frame index
        # frames_30fps = round(vgg_index * 30 * 0.96)
        frame_int = int(round(frame_indices_flat[j] * FRAMES_PER_VGG_STEP))
        new_timecode = {
            "time": frame_int,
            "cue": [1, 1, number]
        }
        final_timecode.append(new_timecode)

    # Debug: report estimated durations and time ranges
    try:
        T = int(vgg_feature.shape[0])
        duration_sec_est = T * VGG_SECONDS_PER_STEP
        frames_30fps_est = int(round(T * FRAMES_PER_VGG_STEP))
        times_list = [tc["time"] for tc in final_timecode]
        min_time = min(times_list) if len(times_list) > 0 else 0
        max_time = max(times_list) if len(times_list) > 0 else 0
        print(f"VGG length: {T} steps; ~{duration_sec_est:.2f}s; ~{frames_30fps_est} frames@30fps")
        print(f"Timecode range (30fps frames): min={min_time}, max={max_time}; count={len(times_list)}")
        if len(times_list) > 0:
            sorted_times = sorted(times_list)
            head = sorted_times[:10]
            tail = sorted_times[-10:] if len(sorted_times) > 10 else sorted_times
            print(f"Timecode sample head: {head}")
            print(f"Timecode sample tail: {tail}")
    except Exception as e:
        print(f"Timecode debug print failed: {e}")

    time_out_path = os.path.join(timecode_output_dir, f"{filename}.json")
    with open(time_out_path, "w", encoding="utf-8") as f:
        json.dump(final_timecode, f, indent=4, ensure_ascii=False)
    print(f"Final timecode saved to {time_out_path}")

print("\nMetadata-density based retrieval (sample) completed!")