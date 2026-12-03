import os
import sys
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(REPO_DIR, "torchvggish"))
sys.path.append(REPO_DIR)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from contextlib import nullcontext
import os
import numpy as np
import json
import argparse
from utils.embedding import Embedding
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import (
    LAMP,
    LAMP_SoftAlignment,
    LAMP_PAMoE,
    CLAP,
    SLAP,
    AudioCLIP,
    contrastive_loss,
    soft_alignment_contrastive_loss,
    clap_contrastive_loss,
    slap_noncontrastive_loss,
    audioclip_contrastive_loss,
    LightingAestheticEmbedding,
)
import xgboost as xgb
import pickle
from models.cue_predictor import VGG
from tqdm import tqdm

max_len = 512

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path=os.path.join(REPO_DIR, 'data', 'train', 'audio')
cue_path=os.path.join(REPO_DIR, 'data', 'train', 'cue_aligned')

parser = argparse.ArgumentParser(description='Train retrieval with optional PAMoE and Soft Alignment')
parser.add_argument('--use_pamoe', action='store_true', help='Enable PAMoE gated model with preference vector')
parser.add_argument('--use_softalign', action='store_true', help='Use soft alignment contrastive loss')
parser.add_argument('--lambda_same_type', type=float, default=0.3, help='Soft alignment lambda for same type pairs')
parser.add_argument('--batch_size', type=int, default=128, help='Training batch size')
parser.add_argument('--epochs', type=int, default=500, help='Training epochs')
parser.add_argument('--arch', type=str, default='lamp', choices=['lamp', 'clap', 'slap', 'audioclip'], help='Retrieval architecture')
parser.add_argument('--loss_log_dir', type=str, default='./all_outputs/loss_curves', help='Directory to save epoch loss curves')
parser.add_argument('--disable_amp', action='store_true', help='Disable AMP mixed precision on CUDA')
parser.add_argument('--ckpt_path', type=str, default='', help='Optional checkpoint output path')
args = parser.parse_args()

if args.arch != 'lamp' and (args.use_pamoe or args.use_softalign):
    raise ValueError("--use_pamoe and --use_softalign are only supported when --arch lamp")

all_audio_features, all_num_features, lighting_data = [], [], []
cuedata_num_list, audio_data = [], []
preference_data = []
music_types = []
lighting_types = []

if device.type == 'cuda':
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

# 类型映射（供SoftAlign使用）
type_mapping_path = os.path.join(REPO_DIR, 'type.json')
if args.use_softalign and os.path.exists(type_mapping_path):
    with open(type_mapping_path, 'r', encoding='utf-8') as f:
        type_mapping = json.load(f)
else:
    type_mapping = {}

def get_type_from_mapping(filename):
    return type_mapping.get(filename, 0)

def get_music_type(filename):
    return get_type_from_mapping(filename)

def get_lighting_type(filename):
    return get_type_from_mapping(filename)


ap = AudioProcessing(audio_path)
embedding = Embedding()
vgg = VGG().eval()
lighting_embedding = LightingAestheticEmbedding() if args.use_pamoe else None
preference_lookup = None
if args.use_pamoe:
    with open('preference.json', 'r', encoding='utf-8') as f:
        preference_lookup = json.load(f)

for item in os.listdir(audio_path): 
    filename = item[:-4]
    if filename == 'lianyungang':
        continue
    if item.endswith('.wav') or item.endswith('.mp3'):
        # Mel频谱特征: [frames, 1, 96, 64]
        audio_feature = ap.to_mel(item)
        with torch.no_grad():
            vgg_feature = vgg(audio_feature.to(torch.device("cpu")))
        vgg_feature = vgg_feature.to(device)
        cue_feature = embedding.get_cue_embedding(os.path.join(cue_path, filename + '.json'))
        
        # 偏好向量（仅在 PAMoE 时使用）
        if args.use_pamoe:
            [e1, e2, e3, e4] = preference_lookup.get(filename, [0, 0, 0, 0])
            e1 = torch.tensor([e1], dtype=torch.long)
            e2 = torch.tensor([e2], dtype=torch.long)
            e3 = torch.tensor([e3], dtype=torch.long)
            e4 = torch.tensor([e4], dtype=torch.long)
            preference_vector = lighting_embedding(e1, e2, e3, e4)
        
        # 类型标签（仅在 SoftAlign 时使用）
        if args.use_softalign:
            music_type = get_music_type(filename)
            lighting_type = get_lighting_type(filename)
        # timelist = embedding.get_timelist(os.path.join(cue_path, filename + ".json"))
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
            
            # 追加偏好与类型标签
            if args.use_pamoe:
                preference_data.append(preference_vector)
            if args.use_softalign:
                music_types.append(music_type)
                lighting_types.append(lighting_type)

audio_data = torch.cat(audio_data, dim=0).detach().to(device)
lighting_data = torch.cat(lighting_data, dim=0).detach().to(device)
if args.use_pamoe:
    preference_data = torch.cat(preference_data, dim=0).detach().to(device)
if args.use_softalign:
    music_types = torch.tensor(music_types, dtype=torch.long).to(device)
    lighting_types = torch.tensor(lighting_types, dtype=torch.long).to(device)

# 根据架构与开关选择模型
if args.arch == 'lamp':
    if args.use_pamoe:
        model = LAMP_PAMoE(music_type=1, lighting_type=1).to(device)
    elif args.use_softalign:
        model = LAMP_SoftAlignment(music_type=1, lighting_type=1, input_dim=2, lambda_same_type=args.lambda_same_type).to(device)
    else:
        model = LAMP(music_type=1, lighting_type=1, input_dim=2).to(device)
elif args.arch == 'clap':
    model = CLAP(input_dim=2, shared_dim=128).to(device)
elif args.arch == 'slap':
    model = SLAP(input_dim=2, shared_dim=128, num_heads=4).to(device)
elif args.arch == 'audioclip':
    model = AudioCLIP(input_dim=2, shared_dim=128).to(device)
else:
    raise ValueError(f"Unsupported arch: {args.arch}")


class AudioLightingDataset(torch.utils.data.Dataset):
    def __init__(self, audio_data, lighting_data):
        self.audio_data = audio_data 
        self.lighting_data = lighting_data  

    def __len__(self):
        return len(self.audio_data)

    def __getitem__(self, idx):
        return self.audio_data[idx], self.lighting_data[idx]

class AudioLightingSoftAlignDataset(torch.utils.data.Dataset):
    def __init__(self, audio_data, lighting_data, music_types, lighting_types):
        self.audio_data = audio_data 
        self.lighting_data = lighting_data
        self.music_types = music_types
        self.lighting_types = lighting_types

    def __len__(self):
        return len(self.audio_data)

    def __getitem__(self, idx):
        return self.audio_data[idx], self.lighting_data[idx], self.music_types[idx], self.lighting_types[idx]

class AudioLightingPAMoEDataset(torch.utils.data.Dataset):
    def __init__(self, audio_data, lighting_data, preference_vector, music_types, lighting_types):
        self.audio_data = audio_data 
        self.lighting_data = lighting_data  
        self.preference_vector = preference_vector
        self.music_types = music_types
        self.lighting_types = lighting_types

    def __len__(self):
        return len(self.audio_data)

    def __getitem__(self, idx):
        return (
            self.audio_data[idx],
            self.lighting_data[idx],
            self.preference_vector[idx],
            self.music_types[idx],
            self.lighting_types[idx],
        )

# 数据加载器
if args.use_pamoe:
    dataset = AudioLightingPAMoEDataset(audio_data, lighting_data, preference_data, music_types, lighting_types)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None)
elif args.use_softalign:
    dataset = AudioLightingSoftAlignDataset(audio_data, lighting_data, music_types, lighting_types)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None)
else:
    dataset = AudioLightingDataset(audio_data, lighting_data)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None)
optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
use_amp = (device.type == 'cuda') and (not args.disable_amp)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)


def autocast_context():
    if use_amp:
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    return nullcontext()

num_epochs = args.epochs
loss_history = []
for epoch in range(num_epochs):
    model = model.to(device)
    model.train()
    total_loss = 0

    if args.use_pamoe:
        for audio_waveform, cue_sequence, preference_vector, music_type_batch, lighting_type_batch in dataloader:
            audio_waveform = audio_waveform.to(device)
            cue_sequence = cue_sequence.to(device)
            preference_vector = preference_vector.to(device)
            music_type_batch = music_type_batch.to(device)
            lighting_type_batch = lighting_type_batch.to(device)

            # 前向传播（PAMoE门控）
            optimizer.zero_grad(set_to_none=True)
            with autocast_context():
                music_features, lighting_features = model(audio_waveform, cue_sequence, preference_vector)

                # 选择损失函数
                if args.use_softalign:
                    loss = soft_alignment_contrastive_loss(
                        music_features,
                        lighting_features.mean(dim=1),
                        music_type_batch,
                        lighting_type_batch,
                        lambda_same_type=args.lambda_same_type,
                    )
                else:
                    loss = contrastive_loss(music_features, lighting_features.mean(dim=1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
    elif args.use_softalign:
        for audio_waveform, cue_sequence, music_type_batch, lighting_type_batch in dataloader:
            audio_waveform = audio_waveform.to(device)
            cue_sequence = cue_sequence.to(device)
            music_type_batch = music_type_batch.to(device)
            lighting_type_batch = lighting_type_batch.to(device)

            # 前向传播
            optimizer.zero_grad(set_to_none=True)
            with autocast_context():
                music_features, lighting_features = model(audio_waveform, cue_sequence)

                # Soft alignment 损失
                loss = soft_alignment_contrastive_loss(
                    music_features,
                    lighting_features.mean(dim=1),
                    music_type_batch,
                    lighting_type_batch,
                    lambda_same_type=args.lambda_same_type,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
    else:
        for audio_waveform, cue_sequence in dataloader:
            audio_waveform, cue_sequence = audio_waveform.to(device), cue_sequence.to(device)
            # 前向传播
            optimizer.zero_grad(set_to_none=True)
            with autocast_context():
                if args.arch == 'slap':
                    online_audio, online_text_tokens, target_audio, target_text = model(audio_waveform, cue_sequence)
                    loss = slap_noncontrastive_loss(
                        online_audio,
                        online_text_tokens.mean(dim=1),
                        target_audio,
                        target_text,
                    )
                elif args.arch == 'clap':
                    music_features, lighting_features = model(audio_waveform, cue_sequence)
                    loss = clap_contrastive_loss(
                        music_features,
                        lighting_features.mean(dim=1),
                        temperature=0.07,
                    )
                elif args.arch == 'audioclip':
                    audio_features, text_tokens, image_features, text_features = model(audio_waveform, cue_sequence)
                    loss = audioclip_contrastive_loss(
                        audio_features,
                        image_features,
                        text_features,
                        model.logit_scale,
                    )
                else:
                    music_features, lighting_features = model(audio_waveform, cue_sequence)
                    loss = contrastive_loss(music_features, lighting_features.mean(dim=1))

            # 反向传播 & 优化
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if args.arch == 'slap':
                model.update_target_network(momentum=0.996)

            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    loss_history.append(avg_loss)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss} | Arch={args.arch} | PAMoE={args.use_pamoe} | SoftAlign={args.use_softalign}")

os.makedirs(args.loss_log_dir, exist_ok=True)
loss_log_path = os.path.join(args.loss_log_dir, f"train_loss_{args.arch}_ep{num_epochs}.json")
with open(loss_log_path, 'w', encoding='utf-8') as f:
    json.dump({
        'arch': args.arch,
        'epochs': num_epochs,
        'batch_size': args.batch_size,
        'use_pamoe': args.use_pamoe,
        'use_softalign': args.use_softalign,
        'amp_enabled': use_amp,
        'lambda_same_type': args.lambda_same_type,
        'loss_history': loss_history,
        'final_loss': loss_history[-1] if loss_history else None,
        'best_loss': min(loss_history) if loss_history else None,
    }, f, ensure_ascii=False, indent=2)
print(f"Saved loss history to {loss_log_path}")

os.makedirs("./checkpoints", exist_ok=True)
custom_ckpt = args.ckpt_path.strip()
if args.arch == 'lamp' and args.use_pamoe:
    if args.use_softalign:
        ckpt_path = custom_ckpt if custom_ckpt else "./checkpoints/LAMP_PAMoE_SoftAlignment.pth"
        torch.save(model.state_dict(), ckpt_path)
        print("LAMP_PAMoE_SoftAlignment Checkpoint Successful Saved")
    else:
        ckpt_path = custom_ckpt if custom_ckpt else "./checkpoints/LAMP_PAMoE_model.pth"
        torch.save(model.state_dict(), ckpt_path)
        print("LAMP_PAMoE Checkpoint Successful Saved")
elif args.arch == 'lamp' and args.use_softalign:
    ckpt_path = custom_ckpt if custom_ckpt else "./checkpoints/LAMP_SoftAlignment.pth"
    torch.save(model.state_dict(), ckpt_path)
    print("LAMP_SoftAlignment Checkpoint Successful Saved")
elif args.arch == 'lamp':
    ckpt_path = custom_ckpt if custom_ckpt else "./checkpoints/LAMP.pth"
    torch.save(model.state_dict(), ckpt_path)
    print("LAMP Checkpoint Successful Saved")
elif args.arch == 'clap':
    ckpt_path = custom_ckpt if custom_ckpt else "./checkpoints/CLAP.pth"
    torch.save(model.state_dict(), ckpt_path)
    print("CLAP Checkpoint Successful Saved")
elif args.arch == 'slap':
    ckpt_path = custom_ckpt if custom_ckpt else "./checkpoints/SLAP.pth"
    torch.save(model.state_dict(), ckpt_path)
    print("SLAP Checkpoint Successful Saved")
else:
    ckpt_path = custom_ckpt if custom_ckpt else "./checkpoints/AudioCLIP.pth"
    torch.save(model.state_dict(), ckpt_path)
    print("AudioCLIP Checkpoint Successful Saved")
