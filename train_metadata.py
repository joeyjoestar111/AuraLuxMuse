import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "torchvggish"))
sys.path.append(current_dir)

from models.cue_predictor import MetaDataPredictor, VGG
from utils.audio_processing import AudioProcessing
from utils.embedding import Embedding


TIME_PER_FRAME = 1.0 / (30.0 * 0.96)


class WindowCountDataset(Dataset):
    def __init__(self, windows_x: torch.Tensor, windows_y: torch.Tensor):
        self.windows_x = windows_x
        self.windows_y = windows_y

    def __len__(self):
        return self.windows_x.shape[0]

    def __getitem__(self, idx):
        return self.windows_x[idx], self.windows_y[idx]


def build_windows(audio_dir: str, cue_dir: str, window_size: int, stride: int):
    ap = AudioProcessing(audio_dir)
    vgg = VGG().eval()
    emb = Embedding()

    xs, ys = [], []
    for item in sorted(os.listdir(audio_dir)):
        if not (item.endswith('.wav') or item.endswith('.mp3')):
            continue

        name = item[:-4]
        if name == 'lianyungang':
            continue

        cue_file = os.path.join(cue_dir, name + '.json')
        if not os.path.exists(cue_file):
            continue

        with torch.no_grad():
            audio_feature = ap.to_mel(item)
            frame_features = vgg(audio_feature.to(torch.device("cpu"))).detach().cpu()  # [T, 128]

        timelist_raw = emb.get_timelist(cue_file)
        timelist_seconds = [float(t) * TIME_PER_FRAME for t in timelist_raw if t is not None]

        total_frames = frame_features.shape[0]
        for start in range(0, max(0, total_frames - window_size + 1), stride):
            end = start + window_size
            if end > total_frames:
                break

            start_sec = start * TIME_PER_FRAME
            end_sec = end * TIME_PER_FRAME
            count_in_window = sum(1.0 for t in timelist_seconds if start_sec <= t < end_sec)

            xs.append(frame_features[start:end].unsqueeze(0))
            ys.append(torch.tensor([[float(count_in_window)]], dtype=torch.float32))

    if len(xs) == 0:
        return torch.empty(0, window_size, 128), torch.empty(0, 1)

    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def predict_window_counts(model: torch.nn.Module, windows_x: torch.Tensor, device: torch.device, batch_size: int):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, windows_x.shape[0], batch_size):
            x = windows_x[i:i + batch_size].to(device)  # [B, W, 128]
            frame_pred = model(x.reshape(-1, x.shape[-1])).reshape(x.shape[0], x.shape[1])
            window_pred = frame_pred.sum(dim=1, keepdim=True)
            preds.append(window_pred.cpu())
    return torch.cat(preds, dim=0).numpy().reshape(-1)


def evaluate_metrics(model: torch.nn.Module, windows_x: torch.Tensor, windows_y: torch.Tensor, device: torch.device, batch_size: int):
    y_true = windows_y.numpy().reshape(-1)
    y_pred = predict_window_counts(model, windows_x, device, batch_size)

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    bias = float(np.mean(y_pred - y_true))

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'bias_pred_minus_true': bias,
        'mean_true': float(np.mean(y_true)),
        'mean_pred': float(np.mean(y_pred)),
    }


def main():
    parser = argparse.ArgumentParser(description='Train MetaDataPredictor with density-aware window-count objective')
    parser.add_argument('--train_audio_path', type=str, default='data/train/audio')
    parser.add_argument('--train_cue_path', type=str, default='data/train/cue_aligned')
    parser.add_argument('--val_audio_path', type=str, default='data/val/audio')
    parser.add_argument('--val_cue_path', type=str, default='data/val/cue_aligned')
    parser.add_argument('--window_size', type=int, default=64)
    parser.add_argument('--window_stride', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--eval_batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--positive_weight', type=float, default=2.0, help='Extra weight for windows with count > 0')
    parser.add_argument('--poisson_loss_weight', type=float, default=0.2, help='Weight for Poisson NLL on window counts')
    parser.add_argument('--mean_loss_weight', type=float, default=0.2, help='Weight for batch-level mean count alignment')
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--reset_checkpoint', action='store_true', help='Ignore existing metadata_model.pth and train from scratch')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints')
    parser.add_argument('--history_path', type=str, default='./all_outputs/metadata_predictor_train_history.json')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.history_path), exist_ok=True)

    metadata_predictor_path = os.path.join(args.checkpoint_dir, 'metadata_model.pth')

    print(f"Using device: {device}")
    print("Building train windows...")
    train_x, train_y = build_windows(args.train_audio_path, args.train_cue_path, args.window_size, args.window_stride)
    print("Building val windows...")
    val_x, val_y = build_windows(args.val_audio_path, args.val_cue_path, args.window_size, args.window_stride)

    if train_x.shape[0] == 0 or val_x.shape[0] == 0:
        raise RuntimeError('No train/val windows built. Check audio/cue paths and data files.')

    print(f"Train windows: {train_x.shape[0]}, Val windows: {val_x.shape[0]}")
    print(f"Train label mean: {train_y.mean().item():.4f}, Val label mean: {val_y.mean().item():.4f}")

    train_loader = DataLoader(WindowCountDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)

    model = MetaDataPredictor(input_dim=128, hidden_dim=256, output_dim=1).to(device)
    if os.path.exists(metadata_predictor_path) and not args.reset_checkpoint:
        model.load_state_dict(torch.load(metadata_predictor_path, map_location=device))
        print(f"Loaded existing checkpoint: {metadata_predictor_path}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_mae = float('inf')
    patience_count = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)  # [B, W, 128]
            batch_y = batch_y.to(device)  # [B, 1]

            pred_frame = model(batch_x.reshape(-1, batch_x.shape[-1])).reshape(batch_x.shape[0], batch_x.shape[1])
            pred_count = pred_frame.sum(dim=1, keepdim=True)

            sample_weight = 1.0 + args.positive_weight * (batch_y > 0).float()
            huber_per_sample = F.smooth_l1_loss(pred_count, batch_y, reduction='none')
            huber_loss = (huber_per_sample * sample_weight).mean()

            poisson_loss = F.poisson_nll_loss(
                pred_count.clamp(min=1e-6),
                batch_y,
                log_input=False,
                full=True,
                reduction='mean',
            )
            mean_loss = F.l1_loss(pred_count.mean(), batch_y.mean())
            loss = huber_loss + args.poisson_loss_weight * poisson_loss + args.mean_loss_weight * mean_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= max(1, len(train_loader))
        val_metrics = evaluate_metrics(model, val_x, val_y, device, args.eval_batch_size)

        log_item = {
            'epoch': epoch,
            'train_loss': float(train_loss),
            **val_metrics,
        }
        history.append(log_item)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_mae={val_metrics['mae']:.6f} | "
            f"val_rmse={val_metrics['rmse']:.6f} | "
            f"val_r2={val_metrics['r2']:.6f} | "
            f"val_bias={val_metrics['bias_pred_minus_true']:.6f}"
        )

        if val_metrics['mae'] < best_val_mae:
            best_val_mae = val_metrics['mae']
            patience_count = 0
            torch.save(model.state_dict(), metadata_predictor_path)
            print(f"Saved best checkpoint to {metadata_predictor_path} (val_mae={best_val_mae:.6f})")
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print("Early stopping triggered.")
                break

    with open(args.history_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'window_size': args.window_size,
                'window_stride': args.window_stride,
                'epochs': args.epochs,
                'batch_size': args.batch_size,
                'lr': args.lr,
                'positive_weight': args.positive_weight,
                'poisson_loss_weight': args.poisson_loss_weight,
                'mean_loss_weight': args.mean_loss_weight,
                'best_val_mae': best_val_mae,
                'history': history,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved training history to {args.history_path}")


if __name__ == '__main__':
    main()