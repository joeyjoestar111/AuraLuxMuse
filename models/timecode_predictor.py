import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from transformers import Wav2Vec2Model, Wav2Vec2Processor
from torchvggish.vggish import VGGish
from torchvggish.audioset import vggish_input

# 定义音乐编码器
class MusicEncoder1(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=128):
        super(MusicEncoder1, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.mlp(x)
    
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))

class MusicEncoder2(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=256, output_dim=128):
        super(MusicEncoder2, self).__init__()
        # Expand to hidden_dim
        self.conv = nn.Conv1d(1, hidden_dim, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        # Residual blocks
        self.res_block1 = ResidualBlock(hidden_dim)
        self.res_block2 = ResidualBlock(hidden_dim)

        # Reduce to output_dim
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = x.unsqueeze(1)  # [B, 1, 256]
        x = self.relu(self.conv(x))  
        x = self.res_block1(x)
        x = x.mean(dim=2)
        x = self.output_proj(x)
        return x

# 定义光照编码器
class LightingEncoder1(nn.Module):
    def __init__(self, input_dim=3, embed_dim=128, num_heads=4, num_layers=4):
        super().__init__()
        self.embedding = nn.Linear(input_dim, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        """
        x: [batch_size, len(cuedata), 3]
        输出: [batch_size, len(cuedata), embed_dim]
        """
        B, N, C = x.shape  # B: batch_size, N: len(cuedata), C: 3
        x = self.embedding(x)  # [B, N, embed_dim]
        x = self.transformer(x) # [B, N, embed_dim]
        return x

class LightingEncoder2(nn.Module):
    def __init__(self, input_dim=3, embed_dim=128, num_blocks=1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, embed_dim)  # [B, N, 3] → [B, N, 128]
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(embed_dim) for _ in range(num_blocks)]
        )

    def forward(self, x):
        """
        输入: x [batch_size, seq_len, 3]
        输出: x [batch_size, seq_len, embed_dim]
        """
        # 投影到 embed_dim
        x = self.input_proj(x)       # [B, 512, 128]  
        x = x.permute(0, 2, 1)
        x = self.res_blocks(x)
        x = x.permute(0, 2, 1)
        return x


# LAMP模型
class LAMP(nn.Module):
    def __init__(self, music_type, lighting_type, input_dim = 2):
        super(LAMP, self).__init__()
        self.device = torch.device("cuda") 
        if music_type == 1:
            self.music_encoder = MusicEncoder1().to(self.device)
        elif music_type == 2:
            self.music_encoder = MusicEncoder2().to(self.device)
        if lighting_type == 1:
            self.lighting_encoder = LightingEncoder1(input_dim=input_dim).to(self.device)
        elif lighting_type == 2:
            self.lighting_encoder = LightingEncoder2().to(self.device)

    def forward(self, audio_waveform, cue_sequence):
        audio_waveform = audio_waveform.to(self.device)  
        music_features = self.music_encoder(audio_waveform) 
        music_features = music_features.to(self.device)
        if cue_sequence is not None:
            cue_sequence = cue_sequence.to(self.device)
            lighting_features = self.lighting_encoder(cue_sequence)
        else:
            lighting_features = None

        return music_features, lighting_features

def contrastive_loss(music_features,lighting_features, temperature=0.07):
    similarity = (music_features @ lighting_features.T) / temperature
    labels = torch.arange(similarity.size(0)).to(similarity.device)
    return F.cross_entropy(similarity, labels)

class LightingAestheticEmbedding(nn.Module):
    def __init__(self, embed_dim=32):
        super().__init__()
        self.color_embed = nn.Embedding(10, embed_dim)   
        self.brightness_embed = nn.Embedding(5, embed_dim)
        self.spatial_embed = nn.Embedding(5, embed_dim) 
        self.rhythm_embed = nn.Embedding(5, embed_dim)

    def forward(self, color_id, brightness_id, spatial_id, rhythm_id):
        color_vec = self.color_embed(color_id)
        bright_vec = self.brightness_embed(brightness_id)
        spatial_vec = self.spatial_embed(spatial_id)
        rhythm_vec = self.rhythm_embed(rhythm_id)

        # 可拼接，也可求和/平均
        return torch.cat([color_vec, bright_vec, spatial_vec, rhythm_vec], dim=-1)

class PAMoE(nn.Module):
    def __init__(self, input_dim, num_experts, expert_dim):
        super(PAMoE, self).__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(input_dim, expert_dim),
            nn.ReLU(),
            nn.Linear(expert_dim, input_dim)
        ) for _ in range(num_experts)])

        self.gating = nn.Linear(input_dim, num_experts)

    def forward(self, x, expert_vector):
        # x: [B, N, D]，expert_vector: [B, num_experts]（soft或one-hot）
        B, N, D = x.shape
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            expert_out = expert(x)
            weight = expert_vector[:, i].view(B, 1, 1)  # shape: [B, 1, 1]
            out += expert_out * weight  # 加权求和
        return out


class LAMP_PAMoE(nn.Module):
    def __init__(self, music_type, lighting_type, input_dim = 2):
        super(LAMP_PAMoE, self).__init__()
        self.device = torch.device("cuda") 
        if music_type == 1:
            self.music_encoder = MusicEncoder1().to(self.device)
        elif music_type == 2:
            self.music_encoder = MusicEncoder2().to(self.device)
        if lighting_type == 1:
            self.lighting_encoder = LightingEncoder1(input_dim=input_dim).to(self.device)
        elif lighting_type == 2:
            self.lighting_encoder = LightingEncoder2().to(self.device)
        self.pamoe = PAMoE(input_dim=128, expert_dim=128, num_experts=4).to(self.device)

    def forward(self, audio_waveform, cue_sequence, preference_vector=None):
        audio_waveform = audio_waveform.to(self.device)  
        music_features = self.music_encoder(audio_waveform) 
        music_features = music_features.to(self.device)
        if cue_sequence is not None:
            cue_sequence = cue_sequence.to(self.device)
            lighting_features = self.lighting_encoder(cue_sequence)
        else:
            lighting_features = None
        if preference_vector is not None:
            preference_vector = preference_vector.to(self.device)
            lighting_features = self.pamoe(lighting_features, preference_vector)
        return music_features, lighting_features

def contrastive_loss(music_features,lighting_features, temperature=0.07):
    similarity = (music_features @ lighting_features.T) / temperature
    labels = torch.arange(similarity.size(0)).to(similarity.device)
    return F.cross_entropy(similarity, labels)