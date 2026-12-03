"""Density-based peak decoding utilities.

Given per-window densities lam[B, W] and window starts, reconstruct a
global per-frame density via overlap-add, optionally smooth it, then
select k peak frames with non-maximum suppression. Peak frames become
retrieval query points.
"""

import numpy as np
import torch
import torch.nn.functional as F


def make_windows_from_sequence(features: torch.Tensor, win_size: int, stride: int):
    """Slice [T, D] into windows [B, W, D] and return starts for overlap-add."""
    T = features.shape[0]
    xs, starts = [], []
    for start in range(0, max(0, T - win_size + 1), stride):
        end = start + win_size
        if end > T:
            break
        xs.append(features[start:end].unsqueeze(0))
        starts.append(start)
    if not xs:
        return torch.empty(0, win_size, features.shape[-1]), []
    return torch.cat(xs, dim=0), starts


def window_count_to_int(x: float, method: str = 'round') -> int:
    if method == 'floor':
        return int(np.floor(x))
    if method == 'ceil':
        return int(np.ceil(x))
    return int(np.round(x))


def calibrate_density(lam: torch.Tensor, density_scale: float, auto_scale_percentile: float) -> torch.Tensor:
    """Apply manual or auto-percentile scaling to window densities."""
    if density_scale and density_scale > 0.0:
        print(f"Applied manual density scale: x{density_scale:.3f}")
        return lam * density_scale

    window_sums = lam.sum(dim=1).detach().cpu().numpy()
    pval = float(np.percentile(window_sums, auto_scale_percentile))
    if pval <= 0:
        print("Auto-calibration skipped (percentile value <= 0)")
        return lam
    scale = 1.0 / pval
    print(f"Auto-calibrated scale (p{auto_scale_percentile:.1f} -> 1): x{scale:.3f}")
    return lam * scale


def reconstruct_global_density(lam_windows: torch.Tensor, win_starts: list, total_frames: int) -> torch.Tensor:
    """Overlap-add per-window densities into a [T] global timeline."""
    device = lam_windows.device
    T = int(total_frames)
    W = lam_windows.shape[1]
    global_sum = torch.zeros(T, device=device)
    global_weight = torch.zeros(T, device=device)
    for bi, s in enumerate(win_starts):
        s_int = int(s)
        e_int = min(s_int + W, T)
        w_len = e_int - s_int
        if w_len <= 0:
            continue
        global_sum[s_int:e_int] += lam_windows[bi, :w_len]
        global_weight[s_int:e_int] += 1.0
    return global_sum / torch.clamp(global_weight, min=1.0)


def smooth_density(global_density: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size <= 1:
        print("Smoothing disabled (kernel <= 1)")
        return global_density
    kernel = torch.ones(kernel_size, device=global_density.device) / float(kernel_size)
    pad = (kernel_size - 1) // 2
    gd = F.pad(global_density.unsqueeze(0).unsqueeze(0), (pad, pad), mode='replicate')
    smoothed = F.conv1d(gd, kernel.view(1, 1, -1)).squeeze(0).squeeze(0)
    print(f"Applied smoothing kernel size: {kernel_size}")
    return smoothed


def select_global_peaks(global_density: torch.Tensor, k: int, nms_radius: int = 3) -> list:
    """Pick top-k frames by density with simple radius NMS."""
    if k <= 0:
        return []
    dens = global_density.detach().cpu()
    _, order = torch.sort(dens, descending=True)
    taken = np.zeros(dens.shape[0], dtype=bool)
    selected = []
    for i in range(order.shape[0]):
        if len(selected) >= k:
            break
        idx = int(order[i].item())
        if taken[idx]:
            continue
        selected.append(idx)
        lo = max(0, idx - nms_radius)
        hi = min(dens.shape[0], idx + nms_radius + 1)
        taken[lo:hi] = True
    return selected
