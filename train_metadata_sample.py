import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "torchvggish"))
sys.path.append(current_dir)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple

from utils.audio_processing import AudioProcessing
from models.cue_predictor import VGG
from utils.embedding import Embedding

# -----------------------------
# Config
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_train_path = 'data/train/audio'
cue_train_path = 'data/train/cue_aligned'
audio_val_path = 'data/val/audio'
cue_val_path = 'data/val/cue_aligned'

checkpoint_dir = "./checkpoints"
os.makedirs(checkpoint_dir, exist_ok=True)

# window config
WINDOW_SIZE = 64   # number of frames per window
WINDOW_STRIDE = 4 # stride between windows
INPUT_DIM = 128    # VGG feature dimension

# seconds per VGG frame (keep consistent with retrieval pipeline)
# Note: retrieval uses seconds = index / (30 * 0.96), so here we
# convert frames to seconds by multiplying with the inverse.
TIME_PER_FRAME = 1.0 / (30.0 * 0.96)

BACKBONE = os.environ.get("BACKBONE", "tcn")  # "tcn" or "transformer"
LR = float(os.environ.get("LR", 1e-3))
EPOCHS = int(os.environ.get("EPOCHS", 100))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))
PATIENCE = int(os.environ.get("PATIENCE", 8))

# -----------------------------
# Data utilities
# -----------------------------

def build_vgg_sequence(audio_dir: str) -> List[Tuple[str, torch.Tensor]]:
    """Return list of (name, vgg_seq[T, 128])."""
    seqs = []
    ap = AudioProcessing(audio_dir)
    vgg = VGG()
    vgg.eval()  # Set VGG to evaluation mode
    
    with torch.no_grad():  # Disable gradient computation for VGG feature extraction
        for item in os.listdir(audio_dir):
            if not (item.endswith('.wav') or item.endswith('.mp3')):
                continue
            name = item[:-4]
            print(f"Processing: {item}")
            audio_feature = ap.to_mel(item)
            vgg_feature = vgg(audio_feature.to(torch.device("cpu")))  # [T, 128]
            # Detach to ensure no gradient connection
            seqs.append((name, vgg_feature.detach().clone()))
    return seqs


def load_timelist(cue_dir: str, name: str) -> List[float]:
    """Return list of event times in SECONDS from cue JSON.

    Note: The aligned cue files store time as frame indices. We convert
    frames -> seconds using TIME_PER_FRAME to ensure consistency with
    window boundaries computed in seconds.
    """
    emb = Embedding()
    t_list = emb.get_timelist(os.path.join(cue_dir, name + ".json"))
    # Convert frame indices to seconds for correct membership counting
    return [float(t) * TIME_PER_FRAME for t in t_list if t is not None]

def make_windows(features: torch.Tensor, timelist_seconds: List[float],
                 win_size: int = WINDOW_SIZE, stride: int = WINDOW_STRIDE) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice features into windows and label each window by the number of events whose
    timestamps (in seconds) fall inside the window's time span.

    - features: [T, 128]
    - timelist_seconds: List of event timestamps in seconds
    return: (X_windows[B, W, 128], c_w[B, 1])
    """
    T = features.shape[0]
    xs, ys = [], []
    for start in range(0, max(0, T - win_size + 1), stride):
        end = start + win_size
        if end > T:
            break
        # Window boundaries in seconds
        start_sec = start * TIME_PER_FRAME
        end_sec = end * TIME_PER_FRAME
        # Count events directly by time membership (no per-frame discretization)
        cw = sum(1.0 for t in timelist_seconds if start_sec <= float(t) < end_sec)
        xw = features[start:end]  # [W, 128]
        xs.append(xw.unsqueeze(0))
        ys.append(torch.tensor([[float(cw)]], dtype=torch.float32))
    if len(xs) == 0:
        return torch.empty(0, win_size, INPUT_DIM), torch.empty(0, 1)
    X = torch.cat(xs, dim=0)
    Y = torch.cat(ys, dim=0)
    return X, Y


class WindowCountDataset(Dataset):
    def __init__(self, audio_dir: str, cue_dir: str):
        self.samples = []
        seqs = build_vgg_sequence(audio_dir)
        for name, vgg_seq in seqs:
            T = vgg_seq.shape[0]
            timelist = load_timelist(cue_dir, name)
            # Directly compute window labels from event times (seconds)
            X, Y = make_windows(vgg_seq, timelist)
            if X.shape[0] == 0:
                continue
            self.samples.append((X, Y))
        # flatten
        self.X = torch.cat([s[0] for s in self.samples], dim=0)
        self.Y = torch.cat([s[1] for s in self.samples], dim=0)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

# -----------------------------
# Models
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
    def __init__(self, input_dim=INPUT_DIM, hidden=128, layers=4):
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
    def __init__(self, input_dim=INPUT_DIM, model_dim=128, heads=4, layers=2, dropout=0.1):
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
# Training & Evaluation
# -----------------------------

def window_sum_loss(lambda_t: torch.Tensor, c_w: torch.Tensor):
    """Align sum(lambda_t) within window to count c_w."""
    pred_counts = lambda_t.sum(dim=1, keepdim=True)  # [B, 1]
    return F.smooth_l1_loss(pred_counts, c_w)


def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for X, Y in loader:
        X = X.to(device)
        Y = Y.to(device)
        opt.zero_grad()
        lam = model(X)
        loss = window_sum_loss(lam, Y)
        loss.backward()
        opt.step()
        total += loss.item()
    return total / max(1, len(loader))


def eval_epoch(model, loader):
    model.eval()
    total = 0.0
    mae = 0.0
    mse = 0.0
    n = 0
    with torch.no_grad():
        for X, Y in loader:
            X = X.to(device)
            Y = Y.to(device)
            lam = model(X)
            loss = window_sum_loss(lam, Y)
            pred = lam.sum(dim=1, keepdim=True)
            err = torch.abs(pred - Y)
            mae += err.mean().item()
            mse += ((pred - Y) ** 2).mean().item()
            total += loss.item()
            n += 1
    return total / max(1, n), mae / max(1, n), mse / max(1, n)

# -----------------------------
# Main
# -----------------------------

def main():
    print(f"Building datasets with WINDOW_SIZE={WINDOW_SIZE}, STRIDE={WINDOW_STRIDE} ...")
    train_ds = WindowCountDataset(audio_train_path, cue_train_path)
    val_ds = WindowCountDataset(audio_val_path, cue_val_path)
    print(f"Train windows: {len(train_ds)}, Val windows: {len(val_ds)}")

    # Sanity check: label distribution after unit fix (seconds)
    try:
        train_labels = train_ds.Y.detach().cpu().numpy().reshape(-1)
        val_labels = val_ds.Y.detach().cpu().numpy().reshape(-1)
        print(f"Train labels — mean: {np.mean(train_labels):.4f}, nonzero ratio: {np.mean(train_labels > 0):.4f}, max: {np.max(train_labels):.1f}")
        print(f"Val labels   — mean: {np.mean(val_labels):.4f}, nonzero ratio: {np.mean(val_labels > 0):.4f}, max: {np.max(val_labels):.1f}")
    except Exception as e:
        print(f"Label stats unavailable: {e}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    if BACKBONE.lower() == 'transformer':
        model = TransformerCountDensity().to(device)
        ckpt_path = os.path.join(checkpoint_dir, 'metadata_density_transformer.pth')
    else:
        model = TCNCountDensity().to(device)
        ckpt_path = os.path.join(checkpoint_dir, 'metadata_density_tcn.pth')

    opt = optim.Adam(model.parameters(), lr=LR)

    best_val = float('inf')
    patience = 0
    for epoch in range(1, EPOCHS + 1):
        tr = train_epoch(model, train_loader, opt)
        vl, mae, mse = eval_epoch(model, val_loader)
        print(f"Epoch {epoch:03d} | train_loss={tr:.6f} val_loss={vl:.6f} MAE={mae:.4f} MSE={mse:.4f}")
        if vl < best_val:
            best_val = vl
            patience = 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved best to {ckpt_path}")
        else:
            patience += 1
            if patience >= PATIENCE:
                print("Early stopping.")
                break

    # Final eval
    model.load_state_dict(torch.load(ckpt_path))
    vl, mae, mse = eval_epoch(model, val_loader)
    print(f"Final | val_loss={vl:.6f} MAE={mae:.4f} MSE={mse:.4f}")


if __name__ == '__main__':
    main()