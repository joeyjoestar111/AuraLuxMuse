import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import numpy as np
import json
from utils.embedding import Embedding
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import LAMP_SoftAlignment, soft_alignment_contrastive_loss
import xgboost as xgb
import pickle
from models.cue_predictor import VGG
from tqdm import tqdm

max_len = 512

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path='/data/dengjunyu/work/LightMuse/data/train/audio'
cue_path='/data/dengjunyu/work/LightMuse/data/train/cue_aligned'

all_audio_features, all_num_features, lighting_data = [], [], []
cuedata_num_list, audio_data = [], []
music_types = []  # 存储音乐类型标签
lighting_types = []  # 存储光照类型标签

# 从type.json文件中加载类型映射
with open('/data/dengjunyu/work/LightMuse/type.json', 'r', encoding='utf-8') as f:
    type_mapping = json.load(f)

def get_type_from_mapping(filename):
    """从type.json中获取文件名对应的类型"""
    return type_mapping.get(filename, 0)  # 如果找不到对应的文件名，返回默认类型0

def get_music_type(filename):
    """根据文件名从type.json确定音乐类型"""
    return get_type_from_mapping(filename)

def get_lighting_type(filename):
    """根据文件名从type.json确定光照类型，与音乐类型保持一致"""
    return get_type_from_mapping(filename)

for item in os.listdir(audio_path): 
    filename = item[:-4]
    if filename == 'lianyungang':
        continue
    print(f"Processing file: {item}")
    ap = AudioProcessing(audio_path)
    if item.endswith('.wav') or item.endswith('.mp3'):
        # Mel频谱特征: [frames, 1, 96, 64]
        audio_feature = ap.to_mel(item)
        embedding = Embedding()
        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu")))
        vgg_feature = vgg_feature.to(device)
        cue_feature = embedding.get_cue_embedding(os.path.join(cue_path, filename + '.json'))
        
        # 获取音乐和光照类型
        music_type = get_music_type(filename)
        lighting_type = get_lighting_type(filename)
        print(f"Processing: {filename} -> Music Type: {music_type}, Lighting Type: {lighting_type}")
        
        # 具体cuedata
        for cue in cue_feature:
            time = cue[0]
            cuedata_num = cue[1]
            if time > vgg_feature.shape[0]:
                continue
            # audio_data: [len(cue), 128]
            audio_data.append(vgg_feature[int(time)].detach().unsqueeze(0))
            # cuedatas_feature: [len(cue), len(cuedatas), 3]
            cuedata_feature = [cuedatas for cuedatas in cue[-1]]

            if len(cuedata_feature) < max_len:
                cuedata_feature.extend([[0] * 2] * (max_len - len(cuedata_feature))) 
            else:
                cuedata_feature = cuedata_feature[:max_len] 
            lighting_data.append(torch.tensor(cuedata_feature, dtype = torch.float32).unsqueeze(0))
            
            # 添加类型标签
            music_types.append(music_type)
            lighting_types.append(lighting_type)

audio_data = torch.cat(audio_data, dim=0).detach().to(torch.device("cuda"))
lighting_data = torch.cat(lighting_data, dim=0).detach().to(torch.device("cuda"))
music_types = torch.tensor(music_types, dtype=torch.long).to(device)
lighting_types = torch.tensor(lighting_types, dtype=torch.long).to(device)

# 使用LAMP_SoftAlignment模型
model = LAMP_SoftAlignment(music_type=1, lighting_type=1, input_dim=2, lambda_same_type=0.3).to(device)


class AudioLightingDataset(torch.utils.data.Dataset):
    def __init__(self, audio_data, lighting_data, music_types, lighting_types):
        self.audio_data = audio_data 
        self.lighting_data = lighting_data
        self.music_types = music_types
        self.lighting_types = lighting_types

    def __len__(self):
        return len(self.audio_data)

    def __getitem__(self, idx):
        return self.audio_data[idx], self.lighting_data[idx], self.music_types[idx], self.lighting_types[idx]

# 数据加载器
dataset = AudioLightingDataset(audio_data, lighting_data, music_types, lighting_types)
dataloader = DataLoader(dataset, batch_size=128, shuffle=True, collate_fn=None)
# 降低学习率防止训练不稳定
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

# 打印数据集统计信息
print(f"Dataset size: {len(dataset)}")
print(f"Unique music types: {torch.unique(music_types)}")
print(f"Unique lighting types: {torch.unique(lighting_types)}")

num_epochs = 500
for epoch in range(num_epochs):
    model = model.to(device)
    model.train()
    total_loss = 0
    batch_count = 0

    for audio_waveform, cue_sequence, music_type_batch, lighting_type_batch in dataloader:
        audio_waveform = audio_waveform.to(device)
        cue_sequence = cue_sequence.to(device)
        music_type_batch = music_type_batch.to(device)
        lighting_type_batch = lighting_type_batch.to(device)
        
        # 前向传播
        music_features, lighting_features = model(audio_waveform, cue_sequence)

        # 计算soft alignment对比损失
        loss = soft_alignment_contrastive_loss(
            music_features, 
            lighting_features.mean(dim=1),
            music_type_batch,
            lighting_type_batch,
            lambda_same_type=0.3
        )

        # 反向传播 & 优化
        optimizer.zero_grad()
        loss.backward()
        
        # 添加梯度裁剪防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1
        
        # 每10个batch打印一次详细信息
        if batch_count % 10 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_count}, Loss: {loss.item():.6f}")
            print(f"Music types in batch: {torch.unique(music_type_batch)}")

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.6f}")
    
    # 如果loss异常小，提前停止
    if avg_loss < 1e-6:
        print(f"Warning: Loss is extremely small ({avg_loss:.8f}), stopping training")
        break

# 创建checkpoints目录（如果不存在）
os.makedirs("./checkpoints", exist_ok=True)
torch.save(model.state_dict(), "./checkpoints/LAMP_SoftAlignment.pth")
print("LAMP_SoftAlignment Checkpoint Successful Saved")