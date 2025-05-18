import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")
import torch
import json
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import numpy as np
from utils.embedding import Embedding, attribute_name_map
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import LAMP_PAMoE, contrastive_loss, LightingAestheticEmbedding
import xgboost as xgb
import pickle
from models.cue_predictor import VGG
from tqdm import tqdm

max_len = 512
attribute_length = int(len(attribute_name_map) / 10 + 1)

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path='/data/dengjunyu/work/LightMuse/data/train/audio'
cue_path='/data/dengjunyu/work/LightMuse/data/train/cue_aligned'

all_audio_features, all_num_features, lighting_data = [], [], []
cuedata_num_list, audio_data = [], []
preference_data = []

cnt = 0
for item in os.listdir(audio_path): 
    cnt += 1
    filename = item[:-4]
    # if filename == 'lianyungang':
    #     continue
    ap = AudioProcessing(audio_path)
    if item.endswith('.wav') or item.endswith('.mp3'):
        # Mel频谱特征: [frames, 1, 96, 64]
        audio_feature = ap.to_mel(item)
        embedding = Embedding()
        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu")))
        vgg_feature = vgg_feature.to(device)
        cue_feature = embedding.get_cue_embedding_onehot(os.path.join(cue_path, filename + '.json'))
        # timelist = embedding.get_timelist(os.path.join(cue_path, filename + ".json"))
        # 具体cuedata
        with open('preference.json', 'r') as f:
            preference = json.load(f)
        [e1, e2, e3, e4] = preference[filename]
        e1 = torch.tensor([e1], dtype=torch.long)
        e2 = torch.tensor([e2], dtype=torch.long)
        e3 = torch.tensor([e3], dtype=torch.long)
        e4 = torch.tensor([e4], dtype=torch.long)
        lighting_embedding = LightingAestheticEmbedding()
        preference_vector = lighting_embedding(e1, e2, e3, e4)
        
        for cue in cue_feature:
            time = cue[0]
            if time > vgg_feature.shape[0]:
                continue
            cuedata_num = cue[1]
            # audio_data: [len(cue), 128]
            audio_data.append(vgg_feature[int(time)].detach().unsqueeze(0))
            # cuedatas_feature: [len(cue), len(cuedatas), 3]
            cuedata_feature = [cuedatas for cuedatas in cue[-1]]
            compressed_feature = []
            for row in cuedata_feature:
                # print(sum(row))
                row_tensor = torch.tensor(row, dtype=torch.float32)
                chunk_size = 10
                length = len(row_tensor)
                if length % chunk_size != 0:
                    # padding到下一个10的倍数
                    pad_len = chunk_size - (length % chunk_size)
                    row_tensor = torch.cat([row_tensor, torch.zeros(pad_len)])
                # reshape 为 (num_chunks, 10)，然后 sum
                compressed_row = row_tensor.view(-1, chunk_size).sum(dim=1)
                compressed_feature.append(compressed_row.tolist())

            if len(compressed_feature) < max_len:
                compressed_feature.extend([[0] * attribute_length] * (max_len - len(compressed_feature)))
            else:
                compressed_feature = compressed_feature[:max_len]

            lighting_data.append(torch.tensor(compressed_feature, dtype = torch.float32).unsqueeze(0))
            preference_data.append(preference_vector)

preference_data = torch.cat(preference_data, dim=0).detach().to(torch.device("cuda"))
audio_data = torch.cat(audio_data, dim=0).detach().to(torch.device("cuda"))
lighting_data = torch.cat(lighting_data, dim=0).detach().to(torch.device("cuda"))
print(lighting_data.shape)

model = LAMP_PAMoE(music_type=1, lighting_type=1, input_dim=attribute_length).to(device)

class AudioLightingDataset(torch.utils.data.Dataset):
    def __init__(self, audio_data, lighting_data, preference_vector):
        self.audio_data = audio_data 
        self.lighting_data = lighting_data  
        self.preference_vector = preference_vector

    def __len__(self):
        return len(self.audio_data)

    def __getitem__(self, idx):
        return self.audio_data[idx], self.lighting_data[idx], self.preference_vector[idx]

# 数据加载器
dataset = AudioLightingDataset(audio_data, lighting_data, preference_data)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True, collate_fn=None)
optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)

num_epochs = 400
for epoch in range(num_epochs):
    model = model.to(device)
    model.train()
    total_loss = 0

    for audio_waveform, cue_sequence, preference_vector in dataloader:
        audio_waveform, cue_sequence, preference_vector = audio_waveform.to(device), cue_sequence.to(device), preference_vector.to(device)
        # 前向传播
        music_features, lighting_features = model(audio_waveform, cue_sequence, preference_vector)

        # 计算对比损失
        loss = contrastive_loss(music_features, lighting_features.mean(dim=1))

        # 反向传播 & 优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / len(dataloader)}")

torch.save(model.state_dict(), "./checkpoints/LAMP_onehot_model.pth")
print("LAMP_PAMoE Checkpoint Successful Saved")
