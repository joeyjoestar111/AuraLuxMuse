"""Train window-level cue density models (TCN or Transformer).

Each VGGish feature step covers ~0.96s. For every sliding window the
label is the count of cue timestamps that fall within the window's time
span. The density head predicts a non-negative lam[T] whose sum matches
the in-window count (Smooth L1). Checkpoint is saved per backbone:

    tcn        -> checkpoints/metadata_density_tcn.pth
    transformer -> checkpoints/metadata_density_transformer.pth

Controls via env vars: BACKBONE, LR, EPOCHS, BATCH_SIZE, PATIENCE.
"""

import os
import sys
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "torchvggish"))
sys.path.append(current_dir)

from models.cue_predictor import VGG
from models.density import build_density_model, default_checkpoint_name
from utils.audio_processing import AudioProcessing
from utils.embedding import Embedding

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AUDIO_TRAIN_PATH = 'data/train/audio'
CUE_TRAIN_PATH = 'data/train/cue_aligned'
AUDIO_VAL_PATH = 'data/val/audio'
CUE_VAL_PATH = 'data/val/cue_aligned'
CHECKPOINT_DIR = "./checkpoints"

WINDOW_SIZE = 64
WINDOW_STRIDE = 4
INPUT_DIM = 128
TIME_PER_FRAME = 1.0 / (30.0 * 0.96)

BACKBONE = os.environ.get("BACKBONE", "tcn")
LR = float(os.environ.get("LR", 1e-3))
EPOCHS = int(os.environ.get("EPOCHS", 100))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 64))
PATIENCE = int(os.environ.get("PATIENCE", 8))

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def build_vgg_sequence(audio_dir: str) -> List[Tuple[str, torch.Tensor]]:
    ap = AudioProcessing(audio_dir)
    vgg = VGG().eval()
    seqs = []
    with torch.no_grad():
        for item in os.listdir(audio_dir):
            if not (item.endswith('.wav') or item.endswith('.mp3')):
                continue
            name = item[:-4]
            print(f"Processing: {item}")
            audio_feature = ap.to_mel(item)
            vgg_feature = vgg(audio_feature.to(torch.device("cpu")))
            seqs.append((name, vgg_feature.detach().clone()))
    return seqs


def load_timelist_seconds(cue_dir: str, name: str) -> List[float]:
    emb = Embedding()
    t_list = emb.get_timelist(os.path.join(cue_dir, name + ".json"))
    return [float(t) * TIME_PER_FRAME for t in t_list if t is not None]


def make_windows(features: torch.Tensor, timelist_seconds: List[float],
                 win_size: int = WINDOW_SIZE, stride: int = WINDOW_STRIDE):
    T = features.shape[0]
    xs, ys = [], []
    for start in range(0, max(0, T - win_size + 1), stride):
        end = start + win_size
        if end > T:
            break
        start_sec = start * TIME_PER_FRAME
        end_sec = end * TIME_PER_FRAME
        cw = sum(1.0 for t in timelist_seconds if start_sec <= t < end_sec)
        xs.append(features[start:end].unsqueeze(0))
        ys.append(torch.tensor([[float(cw)]], dtype=torch.float32))
    if not xs:
        return torch.empty(0, win_size, INPUT_DIM), torch.empty(0, 1)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


class WindowCountDataset(Dataset):
    def __init__(self, audio_dir: str, cue_dir: str):
        pieces = []
        for name, vgg_seq in build_vgg_sequence(audio_dir):
            timelist = load_timelist_seconds(cue_dir, name)
            X, Y = make_windows(vgg_seq, timelist)
            if X.shape[0] > 0:
                pieces.append((X, Y))
        if not pieces:
            self.X = torch.empty(0, WINDOW_SIZE, INPUT_DIM)
            self.Y = torch.empty(0, 1)
        else:
            self.X = torch.cat([p[0] for p in pieces], dim=0)
            self.Y = torch.cat([p[1] for p in pieces], dim=0)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def window_sum_loss(lam: torch.Tensor, c_w: torch.Tensor) -> torch.Tensor:
    pred_counts = lam.sum(dim=1, keepdim=True)
    return F.smooth_l1_loss(pred_counts, c_w)


def train_epoch(model, loader, opt):
    model.train()
    total = 0.0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        opt.zero_grad()
        loss = window_sum_loss(model(X), Y)
        loss.backward()
        opt.step()
        total += loss.item()
    return total / max(1, len(loader))


def eval_epoch(model, loader):
    model.eval()
    total = mae = mse = 0.0
    n = 0
    with torch.no_grad():
        for X, Y in loader:
            X, Y = X.to(device), Y.to(device)
            lam = model(X)
            pred = lam.sum(dim=1, keepdim=True)
            total += window_sum_loss(lam, Y).item()
            mae += torch.abs(pred - Y).mean().item()
            mse += ((pred - Y) ** 2).mean().item()
            n += 1
    return total / max(1, n), mae / max(1, n), mse / max(1, n)


def main():
    print(f"Building datasets: WINDOW_SIZE={WINDOW_SIZE}, STRIDE={WINDOW_STRIDE}")
    train_ds = WindowCountDataset(AUDIO_TRAIN_PATH, CUE_TRAIN_PATH)
    val_ds = WindowCountDataset(AUDIO_VAL_PATH, CUE_VAL_PATH)
    print(f"Train windows: {len(train_ds)}, Val windows: {len(val_ds)}")

    if len(train_ds) > 0:
        t_lab = train_ds.Y.numpy().reshape(-1)
        v_lab = val_ds.Y.numpy().reshape(-1)
        print(f"Train labels — mean: {np.mean(t_lab):.4f}, nonzero: {np.mean(t_lab > 0):.4f}, max: {np.max(t_lab):.1f}")
        print(f"Val labels   — mean: {np.mean(v_lab):.4f}, nonzero: {np.mean(v_lab > 0):.4f}, max: {np.max(v_lab):.1f}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_density_model(BACKBONE.lower()).to(device)
    ckpt_path = os.path.join(CHECKPOINT_DIR, default_checkpoint_name(BACKBONE.lower()))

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

    model.load_state_dict(torch.load(ckpt_path))
    vl, mae, mse = eval_epoch(model, val_loader)
    print(f"Final | val_loss={vl:.6f} MAE={mae:.4f} MSE={mse:.4f}")


if __name__ == '__main__':
    main()
