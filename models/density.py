"""Window-level cue density models used by train_metadata.py and infer.py.

Both models map a window of VGGish features [B, W, D] to a non-negative
per-frame density lam[B, W]. Summing over W yields the expected cue count
in that window; overlap-adding across windows reconstructs a global
per-frame density timeline used for peak decoding at inference time.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TCNBlock(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=5, dilation=1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size, padding=pad, dilation=dilation)
        self.act = nn.ReLU()
        self.proj = nn.Conv1d(out_dim, out_dim, 1)
        self.norm = nn.BatchNorm1d(out_dim)
        self.res_proj = nn.Conv1d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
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
        blocks = [TCNBlock(chans[i], chans[i + 1], kernel_size=5, dilation=2 ** i) for i in range(layers)]
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x):
        x = x.transpose(1, 2)
        h = self.tcn(x)
        lam = self.head(h)
        lam = F.softplus(lam)
        return lam.squeeze(1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        W = x.size(1)
        return x + self.pe[:W].unsqueeze(0)


class TransformerCountDensity(nn.Module):
    def __init__(self, input_dim=128, model_dim=128, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, model_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=heads, dim_feedforward=model_dim * 2,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.pos = PositionalEncoding(model_dim)
        self.head = nn.Linear(model_dim, 1)

    def forward(self, x):
        h = self.proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        lam = self.head(h)
        return F.softplus(lam).squeeze(-1)


def build_density_model(backbone: str) -> nn.Module:
    if backbone == 'transformer':
        return TransformerCountDensity()
    if backbone == 'tcn':
        return TCNCountDensity()
    raise ValueError(f"Unknown density backbone: {backbone}")


def default_checkpoint_name(backbone: str) -> str:
    return {
        'tcn': 'metadata_density_tcn.pth',
        'transformer': 'metadata_density_transformer.pth',
    }[backbone]
