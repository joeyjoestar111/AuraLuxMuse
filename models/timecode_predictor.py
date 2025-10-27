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

# LAMP模型 - Soft Alignment版本
class LAMP_SoftAlignment(nn.Module):
    def __init__(self, music_type, lighting_type, input_dim=2, lambda_same_type=0.3):
        super(LAMP_SoftAlignment, self).__init__()
        self.device = torch.device("cuda")
        self.lambda_same_type = lambda_same_type
        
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

def soft_alignment_contrastive_loss(music_features, lighting_features, music_types, lighting_types, 
                                   lambda_same_type=0.3, temperature=0.07):
    """
    Soft alignment对比损失函数
    
    Args:
        music_features: [batch_size, feature_dim] 音乐特征
        lighting_features: [batch_size, feature_dim] 光照特征  
        music_types: [batch_size] 音乐类型标签
        lighting_types: [batch_size] 光照类型标签
        lambda_same_type: 同类型但不配对的系数，默认0.3
        temperature: 温度参数，默认0.07
    
    Returns:
        loss: 软对齐对比损失
    """
    batch_size = music_features.size(0)
    
    # 计算相似度矩阵
    similarity = (music_features @ lighting_features.T) / temperature  # [B, B]
    
    # 标准对比损失 - InfoNCE形式
    # 对于每个样本i，正样本是lighting_features[i]，负样本是其他所有lighting_features
    labels = torch.arange(batch_size).to(similarity.device)
    
    # 使用logsumexp来计算InfoNCE损失，这等价于cross_entropy但更数值稳定
    # InfoNCE = -log(exp(sim_pos) / sum(exp(sim_all)))
    # 这里cross_entropy已经包含了负号，所以不需要额外的-1
    standard_loss = F.cross_entropy(similarity, labels)
    
    # 计算同类型样本的额外损失
    same_type_loss = 0.0
    same_type_count = 0
    
    for i in range(batch_size):
        same_type_indices = []
        for j in range(batch_size):
            if i != j and music_types[i] == music_types[j]:
                same_type_indices.append(j)
        
        if len(same_type_indices) > 0:
            # 对于同类型的样本，我们希望它们的相似度适中（不要太高也不要太低）
            same_type_similarities = similarity[i, same_type_indices]
            # 使用MSE损失，目标相似度为lambda_same_type对应的logit值
            target_similarity = torch.full_like(same_type_similarities, lambda_same_type * temperature)
            same_type_loss += F.mse_loss(same_type_similarities, target_similarity)
            same_type_count += 1
    
    if same_type_count > 0:
        same_type_loss = same_type_loss / same_type_count
        # 组合两个损失
        total_loss = standard_loss + 0.1 * same_type_loss
    else:
        total_loss = standard_loss
    
    return total_loss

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
    def __init__(self, input_dim, num_experts, expert_dim, preference_dim=128):
        super(PAMoE, self).__init__()
        self.num_experts = num_experts
        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(input_dim, expert_dim),
            nn.ReLU(),
            nn.Linear(expert_dim, input_dim)
        ) for _ in range(num_experts)])

        self.gating = nn.Linear(input_dim, num_experts)
        
        # 偏好向量映射层：[128 -> num_experts]
        self.pref_gate = nn.Sequential(
            nn.Linear(preference_dim, num_experts * 2),
            nn.ReLU(),
            nn.Linear(num_experts * 2, num_experts)
        )
        
        # 融合系数，控制数据驱动权重和偏好权重的平衡
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, expert_vector=None):
        # x: [B, N, D]，expert_vector: [B, preference_dim] (128维偏好向量)
        B, N, D = x.shape
        
        # 使用全局平均池化获得序列级特征用于门控
        x_pooled = x.mean(dim=1)  # [B, D]
        data_weights = F.softmax(self.gating(x_pooled), dim=-1)  # [B, num_experts]
        
        # 基于偏好向量的权重
        if expert_vector is not None:
            pref_weights = F.softmax(self.pref_gate(expert_vector), dim=-1)  # [B, num_experts]
            # 融合两种权重
            final_weights = self.alpha * data_weights + (1 - self.alpha) * pref_weights
        else:
            final_weights = data_weights
        
        # 专家网络加权输出
        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            expert_out = expert(x)
            weight = final_weights[:, i].view(B, 1, 1)  # shape: [B, 1, 1]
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
        
        # 集成LightingAestheticEmbedding作为子模块，确保参数可训练
        self.aesthetic_embed = LightingAestheticEmbedding(embed_dim=32).to(self.device)
        
        # PAMoE模块，preference_dim设为128（4个32维embedding拼接后的维度）
        self.pamoe = PAMoE(input_dim=128, expert_dim=128, num_experts=4, preference_dim=128).to(self.device)

    def forward(self, audio_waveform, cue_sequence, preference_vector=None, 
                color_id=None, brightness_id=None, spatial_id=None, rhythm_id=None):
        audio_waveform = audio_waveform.to(self.device)  
        music_features = self.music_encoder(audio_waveform) 
        music_features = music_features.to(self.device)
        
        if cue_sequence is not None:
            cue_sequence = cue_sequence.to(self.device)
            lighting_features = self.lighting_encoder(cue_sequence)
        else:
            lighting_features = None
            
        # 处理偏好向量：可以是直接传入的128维向量，也可以通过aesthetic embedding生成
        final_preference_vector = None
        if preference_vector is not None:
            # 如果直接提供128维偏好向量
            final_preference_vector = preference_vector.to(self.device)
        elif all(x is not None for x in [color_id, brightness_id, spatial_id, rhythm_id]):
            # 如果提供了美学参数ID，通过embedding生成偏好向量
            color_id = color_id.to(self.device)
            brightness_id = brightness_id.to(self.device)
            spatial_id = spatial_id.to(self.device)
            rhythm_id = rhythm_id.to(self.device)
            final_preference_vector = self.aesthetic_embed(color_id, brightness_id, spatial_id, rhythm_id)
            
        # 应用PAMoE
        if lighting_features is not None and final_preference_vector is not None:
            lighting_features = self.pamoe(lighting_features, final_preference_vector)
        elif lighting_features is not None:
            # 即使没有偏好向量，也可以使用数据驱动的门控
            lighting_features = self.pamoe(lighting_features)
            
        return music_features, lighting_features

def contrastive_loss(music_features,lighting_features, temperature=0.07):
    similarity = (music_features @ lighting_features.T) / temperature
    labels = torch.arange(similarity.size(0)).to(similarity.device)
    return F.cross_entropy(similarity, labels)