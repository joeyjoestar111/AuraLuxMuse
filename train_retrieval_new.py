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
import argparse
from utils.embedding import Embedding
from utils.embedding import attribute_name_map
from utils.cue_tokenizer import CueTokenizer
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
from models.generative_baselines import build_generative_model
from models.cue_predictor import VGG
from tqdm import tqdm

max_len = 512
current_dir = os.path.dirname(os.path.abspath(__file__))

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description='Train retrieval with optional PAMoE and Soft Alignment')
parser.add_argument('--use_pamoe', action='store_true', help='Enable PAMoE gated model with preference vector')
parser.add_argument('--use_softalign', action='store_true', help='Use soft alignment contrastive loss')
parser.add_argument('--lambda_same_type', type=float, default=0.3, help='Soft alignment lambda for same type pairs')
parser.add_argument('--batch_size', type=int, default=128, help='Training batch size')
parser.add_argument('--epochs', type=int, default=500, help='Training epochs')
parser.add_argument('--arch', type=str, default='lamp', choices=['lamp', 'clap', 'slap', 'audioclip', 'bart', 'spectnt', 't5', 'autoformer'], help='Retrieval or generative architecture')
parser.add_argument('--loss_log_dir', type=str, default='./all_outputs/loss_curves', help='Directory to save epoch loss curves')
parser.add_argument('--gen_max_tokens', type=int, default=256, help='Max target token length for generative baselines')
parser.add_argument('--value_bins', type=int, default=256, help='Quantization bins for cue value tokenization')
parser.add_argument('--audio_path', type=str, default='data/train/audio', help='Path to training audio directory')
parser.add_argument('--cue_path', type=str, default='data/train/cue_aligned', help='Path to training cue_aligned directory')
parser.add_argument('--type_mapping_path', type=str, default='type.json', help='Path to type mapping json')
parser.add_argument('--run_id', type=str, default='', help='Optional run id used in loss/checkpoint filenames to avoid overwrite')
parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
args = parser.parse_args()

audio_path = args.audio_path if os.path.isabs(args.audio_path) else os.path.join(current_dir, args.audio_path)
cue_path = args.cue_path if os.path.isabs(args.cue_path) else os.path.join(current_dir, args.cue_path)
type_mapping_path = args.type_mapping_path if os.path.isabs(args.type_mapping_path) else os.path.join(current_dir, args.type_mapping_path)
checkpoint_dir = args.checkpoint_dir if os.path.isabs(args.checkpoint_dir) else os.path.join(current_dir, args.checkpoint_dir)

generative_archs = {'bart', 'spectnt', 't5', 'autoformer'}
is_generative = args.arch in generative_archs

if is_generative and (args.use_pamoe or args.use_softalign):
    raise ValueError("--use_pamoe and --use_softalign are not supported for generative baselines")

if args.arch != 'lamp' and (args.use_pamoe or args.use_softalign):
    raise ValueError("--use_pamoe and --use_softalign are only supported when --arch lamp")

all_audio_features, all_num_features, lighting_data = [], [], []
cuedata_num_list, audio_data = [], []
preference_data = []
music_types = []
lighting_types = []
cue_entry_lists = []


def safe_float(v):
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except Exception:
        return 0.0

# 类型映射（供SoftAlign使用）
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


for item in os.listdir(audio_path): 
    filename = item[:-4]
    if filename == 'lianyungang':
        continue
    ap = AudioProcessing(audio_path)
    if item.endswith('.wav') or item.endswith('.mp3'):
        audio_file = os.path.join(audio_path, item)
        if not os.path.isfile(audio_file):
            print(f"Skipping invalid audio file: {audio_file}")
            continue
        # Mel频谱特征: [frames, 1, 96, 64]
        try:
            audio_feature = ap.to_mel(item)
        except Exception as e:
            print(f"Skipping unreadable audio file {audio_file}: {e}")
            continue
        embedding = Embedding()
        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu")))
        vgg_feature = vgg_feature.to(device)

        if is_generative:
            cue_json_path = os.path.join(cue_path, filename + '.json')
            try:
                with open(cue_json_path, 'r', encoding='utf-8') as f:
                    cue_items = json.load(f)
            except Exception as e:
                print(f"Skipping cue file for {filename}: {e}")
                continue

            for cue_item in cue_items:
                if not isinstance(cue_item, dict):
                    continue
                time_raw = cue_item.get('time')
                if time_raw is None:
                    continue
                try:
                    time_idx = float(time_raw) / 30 / 0.96
                except Exception:
                    continue
                if time_idx >= vgg_feature.shape[0]:
                    continue

                cue_datas = cue_item.get('CueDatas')
                if not isinstance(cue_datas, list):
                    continue

                cue_entries = []
                for cue in cue_datas:
                    if not isinstance(cue, dict):
                        continue
                    attribute_name = cue.get('attribute_name')
                    attr_idx = attribute_name_map.get(attribute_name, -1)
                    if attr_idx == -1:
                        continue
                    fixture_id = cue.get('fixture_id', 1)
                    try:
                        fixture_id = int(fixture_id)
                    except Exception:
                        fixture_id = 1
                    value = safe_float(cue.get('value', 0.0))
                    cue_entries.append([fixture_id, attr_idx, value])

                if len(cue_entries) == 0:
                    continue

                audio_data.append(vgg_feature[int(time_idx)].detach().unsqueeze(0))
                cue_entry_lists.append(cue_entries)
            continue

        cue_feature = embedding.get_cue_embedding(os.path.join(cue_path, filename + '.json'))
        
        # 偏好向量（仅在 PAMoE 时使用）
        if args.use_pamoe:
            with open('preference.json', 'r') as f:
                preference = json.load(f)
            [e1, e2, e3, e4] = preference.get(filename, [0, 0, 0, 0])
            e1 = torch.tensor([e1], dtype=torch.long)
            e2 = torch.tensor([e2], dtype=torch.long)
            e3 = torch.tensor([e3], dtype=torch.long)
            e4 = torch.tensor([e4], dtype=torch.long)
            lighting_embedding = LightingAestheticEmbedding()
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

if len(audio_data) == 0:
    raise RuntimeError(
        f"No valid training samples found. audio_path={audio_path}, cue_path={cue_path}. "
        "Please check dataset paths and cue/audio readability."
    )

audio_data = torch.cat(audio_data, dim=0).detach().to(device)
if not is_generative:
    lighting_data = torch.cat(lighting_data, dim=0).detach().to(device)
if args.use_pamoe:
    preference_data = torch.cat(preference_data, dim=0).detach().to(device)
if args.use_softalign:
    music_types = torch.tensor(music_types, dtype=torch.long).to(device)
    lighting_types = torch.tensor(lighting_types, dtype=torch.long).to(device)

if is_generative:
    tokenizer = CueTokenizer(value_bins=args.value_bins)
    target_ids_list = [tokenizer.encode_cue_entries(x, max_tokens=args.gen_max_tokens) for x in cue_entry_lists]
    target_ids = tokenizer.pad_batch(target_ids_list, max_length=args.gen_max_tokens).to(device)

# 根据架构与开关选择模型
if is_generative:
    model = build_generative_model(args.arch, vocab_size=tokenizer.vocab_size, audio_dim=128).to(device)
elif args.arch == 'lamp':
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


class AudioCueTokenDataset(torch.utils.data.Dataset):
    def __init__(self, audio_data, target_ids):
        self.audio_data = audio_data
        self.target_ids = target_ids

    def __len__(self):
        return len(self.audio_data)

    def __getitem__(self, idx):
        return self.audio_data[idx], self.target_ids[idx]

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
if is_generative:
    dataset = AudioCueTokenDataset(audio_data, target_ids)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None)
elif args.use_pamoe:
    dataset = AudioLightingPAMoEDataset(audio_data, lighting_data, preference_data, music_types, lighting_types)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None)
elif args.use_softalign:
    dataset = AudioLightingSoftAlignDataset(audio_data, lighting_data, music_types, lighting_types)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None)
else:
    dataset = AudioLightingDataset(audio_data, lighting_data)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None)
optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)

num_epochs = args.epochs
loss_history = []
for epoch in range(num_epochs):
    model = model.to(device)
    model.train()
    total_loss = 0

    if is_generative:
        for audio_waveform, target_token_ids in dataloader:
            audio_waveform = audio_waveform.to(device)
            target_token_ids = target_token_ids.to(device)
            loss = model.forward_loss(
                audio_waveform,
                target_token_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
    elif args.use_pamoe:
        for audio_waveform, cue_sequence, preference_vector, music_type_batch, lighting_type_batch in dataloader:
            audio_waveform = audio_waveform.to(device)
            cue_sequence = cue_sequence.to(device)
            preference_vector = preference_vector.to(device)
            music_type_batch = music_type_batch.to(device)
            lighting_type_batch = lighting_type_batch.to(device)

            # 前向传播（PAMoE门控）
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

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
    elif args.use_softalign:
        for audio_waveform, cue_sequence, music_type_batch, lighting_type_batch in dataloader:
            audio_waveform = audio_waveform.to(device)
            cue_sequence = cue_sequence.to(device)
            music_type_batch = music_type_batch.to(device)
            lighting_type_batch = lighting_type_batch.to(device)

            # 前向传播
            music_features, lighting_features = model(audio_waveform, cue_sequence)

            # Soft alignment 损失
            loss = soft_alignment_contrastive_loss(
                music_features,
                lighting_features.mean(dim=1),
                music_type_batch,
                lighting_type_batch,
                lambda_same_type=args.lambda_same_type,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
    else:
        for audio_waveform, cue_sequence in dataloader:
            audio_waveform, cue_sequence = audio_waveform.to(device), cue_sequence.to(device)
            # 前向传播
            if args.arch == 'slap':
                online_audio, online_text_tokens, target_audio, target_text = model(audio_waveform, cue_sequence)
                loss = slap_noncontrastive_loss(
                    online_audio,
                    online_text_tokens.mean(dim=1),
                    target_audio,
                    target_text,
                )
                model.update_target_network(momentum=0.996)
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
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    loss_history.append(avg_loss)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss} | Arch={args.arch} | PAMoE={args.use_pamoe} | SoftAlign={args.use_softalign}")

os.makedirs(args.loss_log_dir, exist_ok=True)
run_suffix = f"_{args.run_id}" if args.run_id else ""
loss_log_path = os.path.join(args.loss_log_dir, f"train_loss_{args.arch}{run_suffix}_ep{num_epochs}.json")
with open(loss_log_path, 'w', encoding='utf-8') as f:
    json.dump({
        'arch': args.arch,
        'epochs': num_epochs,
        'batch_size': args.batch_size,
        'use_pamoe': args.use_pamoe,
        'use_softalign': args.use_softalign,
        'lambda_same_type': args.lambda_same_type,
        'loss_history': loss_history,
        'final_loss': loss_history[-1] if loss_history else None,
        'best_loss': min(loss_history) if loss_history else None,
    }, f, ensure_ascii=False, indent=2)
print(f"Saved loss history to {loss_log_path}")

os.makedirs(checkpoint_dir, exist_ok=True)
if args.arch == 'lamp' and args.use_pamoe:
    if args.use_softalign:
        ckpt_name = f"LAMP_PAMoE_SoftAlignment{run_suffix}.pth"
        ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
        torch.save(model.state_dict(), ckpt_path)
        print("LAMP_PAMoE_SoftAlignment Checkpoint Successful Saved")
    else:
        ckpt_name = f"LAMP_PAMoE_model{run_suffix}.pth"
        ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
        torch.save(model.state_dict(), ckpt_path)
        print("LAMP_PAMoE Checkpoint Successful Saved")
elif args.arch == 'lamp' and args.use_softalign:
    ckpt_name = f"LAMP_SoftAlignment{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("LAMP_SoftAlignment Checkpoint Successful Saved")
elif args.arch == 'lamp':
    ckpt_name = f"LAMP{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("LAMP Checkpoint Successful Saved")
elif args.arch == 'clap':
    ckpt_name = f"CLAP{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("CLAP Checkpoint Successful Saved")
elif args.arch == 'slap':
    ckpt_name = f"SLAP{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("SLAP Checkpoint Successful Saved")
elif args.arch == 'bart':
    ckpt_name = f"BART_GEN{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("BART generative checkpoint saved")
elif args.arch == 'spectnt':
    ckpt_name = f"SpecTNT_GEN{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("SpecTNT generative checkpoint saved")
elif args.arch == 't5':
    ckpt_name = f"T5_GEN{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("T5 generative checkpoint saved")
elif args.arch == 'autoformer':
    ckpt_name = f"Autoformer_GEN{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("Autoformer generative checkpoint saved")
else:
    ckpt_name = f"AudioCLIP{run_suffix}.pth"
    ckpt_path = os.path.join(checkpoint_dir, ckpt_name)
    torch.save(model.state_dict(), ckpt_path)
    print("AudioCLIP Checkpoint Successful Saved")
