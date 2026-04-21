import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")
import torch
import os
from utils.embedding import Embedding, attribute_name_map
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import CLAP, SLAP, AudioCLIP
from models.cue_predictor import VGG
import json
from models.metric import calculate_fid_from_features
import time
import argparse

max_len = 512

# 解析命令行参数
parser = argparse.ArgumentParser(description='Validation script for retrieval comparison among CLAP/SLAP/AudioCLIP')
parser.add_argument('--archs', nargs='+', default=['clap', 'slap', 'audioclip'],
                    choices=['clap', 'slap', 'audioclip'],
                    help='Architectures to evaluate')
parser.add_argument('--clap_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/CLAP.pth',
                    help='Checkpoint path for CLAP')
parser.add_argument('--slap_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/SLAP.pth',
                    help='Checkpoint path for SLAP')
parser.add_argument('--audioclip_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/AudioCLIP.pth',
                    help='Checkpoint path for AudioCLIP')
args = parser.parse_args()

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path='/data/dengjunyu/work/LightMuse/data/val/audio'
cue_path='/data/dengjunyu/work/LightMuse/data/val/cue_aligned'
cue_corpus_path = '/data/dengjunyu/work/LightMuse/data/cue_corpus.json'

ckpt_map = {
    'clap': args.clap_path,
    'slap': args.slap_path,
    'audioclip': args.audioclip_path,
}


def build_model(arch):
    if arch == 'clap':
        return CLAP(input_dim=2, shared_dim=128).to(device)
    if arch == 'slap':
        return SLAP(input_dim=2, shared_dim=128, num_heads=4).to(device)
    if arch == 'audioclip':
        return AudioCLIP(input_dim=2, shared_dim=128).to(device)
    raise ValueError(f'Unsupported arch: {arch}')


def encode_audio(model, arch, audio_waveform):
    if arch == 'clap':
        x = model.music_encoder(audio_waveform)
        x = model.music_proj(x)
        return torch.nn.functional.normalize(x, dim=-1)
    if arch == 'slap':
        x = model.online_audio_encoder(audio_waveform)
        x = model.audio_predictor(x)
        x = model.online_norm(x)
        return torch.nn.functional.normalize(x, dim=-1)
    if arch == 'audioclip':
        x = model.audio_encoder(audio_waveform)
        x = model.audio_proj(x)
        return torch.nn.functional.normalize(x, dim=-1)
    raise ValueError(f'Unsupported arch: {arch}')


def encode_cue(model, arch, cue_batch):
    if arch == 'clap':
        x = model.text_encoder(cue_batch)
        x = model.text_proj(x)
        return torch.nn.functional.normalize(x, dim=-1)
    if arch == 'slap':
        x = model.online_text_encoder(cue_batch)
        x = model.text_predictor(x)
        x = model.online_norm(x)
        return torch.nn.functional.normalize(x, dim=-1)
    if arch == 'audioclip':
        x = model.text_encoder(cue_batch)
        x = model.text_proj(x)
        return torch.nn.functional.normalize(x, dim=-1)
    raise ValueError(f'Unsupported arch: {arch}')


def retrieve_top_k_cues(model, arch, audio_waveform, cue_corpus, k=1):
    music_feature = encode_audio(model, arch, audio_waveform)
    cue_features = encode_cue(model, arch, cue_corpus)
    similarity = torch.matmul(music_feature, cue_features.T)
    _, top_k_indices = torch.topk(similarity, k=k)
    return top_k_indices.tolist()[0]


def evaluate_architecture(arch):
    ckpt_path = ckpt_map[arch]
    print(f"\n===== Evaluating {arch.upper()} =====")
    print(f"Checkpoint: {ckpt_path}")

    model = build_model(arch)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    fld_scores = []
    all_final_cue = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    for item in os.listdir(audio_path):
        filename = item[:-4]
        ap = AudioProcessing(audio_path)
        if not (item.endswith('.wav') or item.endswith('.mp3')):
            continue

        audio_feature = ap.to_mel(item)
        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu"))).to(device)

        metadata, audiodata = [], []
        timelist = embedding.get_timelist(os.path.join(cue_path, filename + ".json"))
        true_cue = embedding.get_cue_embedding(os.path.join(cue_path, filename + ".json"))
        true_cue_embedding = []

        for my_time in timelist:
            my_time = float(my_time) / 30 / 0.96
            if my_time > len(vgg_feature):
                continue
            audiodata.append(vgg_feature[int(my_time)].detach().unsqueeze(0))

        for i in range(len(vgg_feature)):
            count = sum(1.0 for my_time in timelist if i <= float(my_time) / 30 / 0.96 < i + 1)
            metadata.append(count)

        for cue in true_cue:
            cuedata_feature = [cuedatas for cuedatas in cue[2]]
            if len(cuedata_feature) < max_len:
                cuedata_feature.extend([[0, 0]] * (max_len - len(cuedata_feature)))
            else:
                cuedata_feature = cuedata_feature[:max_len]
            true_cue_embedding.append(cuedata_feature)

        true_cue_embedding = torch.tensor(true_cue_embedding, dtype=torch.float).to(device)

        start_idx = 0
        final_cue_idx, final_cue = [], []
        selected_cues_with_length = []

        if len(audiodata) == 0:
            continue
        audiodata = torch.cat(audiodata, dim=0).to(device)

        for count in metadata:
            count = int(count)
            if count > 0:
                for _ in range(count):
                    data = audiodata[start_idx: start_idx + 1]
                    start_idx += 1
                selected_cues = retrieve_top_k_cues(model, arch, data, true_cue_embedding, k=count)
                selected_cues_with_length.append(selected_cues)
                for item_idx in selected_cues:
                    final_cue_idx.append(item_idx)

        with open(os.path.join(cue_path, filename + ".json"), "r") as f:
            all_cue = json.load(f)

        selected_cues = [[all_cue[i] for i in group] for group in selected_cues_with_length]
        timecode_idxs = [all_cue[idx]["number"] for idx in final_cue_idx]
        final_cue = [all_cue[i] for i in final_cue_idx]

        final_cue_embedding = []
        for cue_group in selected_cues:
            group_embedding = []
            for item_cue in cue_group:
                if "CueDatas" in item_cue and isinstance(item_cue["CueDatas"], list):
                    cue_datas = item_cue["CueDatas"]
                    for cue in cue_datas:
                        attribute_name = cue["attribute_name"]
                        value = cue.get("value", 0)
                        if not isinstance(value, float):
                            value = 0.0
                        else:
                            value = float(value)
                        attribute_index = attribute_name_map.get(attribute_name, -1)
                        if attribute_index == -1:
                            raise ValueError(f"Unknown attribute_name: {attribute_name}")
                        group_embedding.append([attribute_index, value])

            if len(group_embedding) < max_len:
                group_embedding.extend([[0, 0]] * (max_len - len(group_embedding)))
            else:
                group_embedding = group_embedding[:max_len]
            final_cue_embedding.append(group_embedding)

        if len(final_cue_embedding) == 0:
            continue

        final_cue_embedding = encode_cue(model, arch, torch.tensor(final_cue_embedding, dtype=torch.float32).to(device))
        true_cue_embedding_encoded = encode_cue(model, arch, true_cue_embedding.to(torch.float32))

        fld = calculate_fid_from_features(true_cue_embedding_encoded, final_cue_embedding)
        fld_scores.append(float(fld.item()) if hasattr(fld, 'item') else float(fld))

        mode_tag = f"compare_{arch}"
        cue_output_dir = os.path.join(f"./outputs_{mode_tag}", "cue")
        os.makedirs(cue_output_dir, exist_ok=True)

        output_path = os.path.join(cue_output_dir, f"{filename}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_cue, f, indent=4, ensure_ascii=False)

        all_final_cue.extend(final_cue)

        timecode_output_dir = os.path.join(f"./outputs_{mode_tag}", "timecode")
        os.makedirs(timecode_output_dir, exist_ok=True)
        final_timecode = []
        for (time1, timecode) in zip(timelist, timecode_idxs):
            final_timecode.append({"time": time1, "cue": [1, 1, timecode]})

        output_path = os.path.join(timecode_output_dir, f"{filename}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_timecode, f, indent=4, ensure_ascii=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()

    inference_time = end - start
    avg_time = inference_time / max(1, len(fld_scores))
    avg_fld = sum(fld_scores) / len(fld_scores) if len(fld_scores) > 0 else float('inf')

    print(f"{arch.upper()} Average FLD: {avg_fld}")
    print(f"{arch.upper()} Average inference time per file: {avg_time:.4f}s")

    return {
        'arch': arch,
        'avg_fld': avg_fld,
        'num_samples': len(fld_scores),
        'inference_time': inference_time,
    }


def main():
    results = []
    for arch in args.archs:
        results.append(evaluate_architecture(arch))

    print("\n===== Summary (Average FLD) =====")
    for result in results:
        fld_text = f"{result['avg_fld']:.6f}" if result['avg_fld'] != float('inf') else 'N/A'
        print(f"{result['arch'].upper():<12} | Avg FLD: {fld_text:<12} | Samples: {result['num_samples']}")


if __name__ == '__main__':
    main()