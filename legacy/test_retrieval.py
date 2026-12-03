import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")
import torch
import os
from utils.embedding import Embedding, attribute_name_map
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import LAMP, contrastive_loss
from models.cue_predictor import VGG, MetaDataPredictor
import json
from models.metric import calculate_fid_from_features
import time
import argparse

max_len = 512

# 解析命令行参数
parser = argparse.ArgumentParser(description='Test script for retrieval with MetaDataPredictor')
parser.add_argument('--alignment_type', type=str, default='hard', choices=['hard', 'soft'],
                    help='Alignment type: hard (LAMP_model.pth) or soft (LAMP_SoftAlignment.pth)')
parser.add_argument('--metadata_checkpoint', type=str, default='checkpoints/metadata_model.pth',
                    help='Path to MetaDataPredictor checkpoint')
parser.add_argument('--prediction_threshold', type=float, default=0.5,
                    help='Threshold for cue count prediction (default: 0.5)')
parser.add_argument('--restrict_show', type=str, default=None,
                    help='Restrict retrieval to a specific show name (e.g., show6)')
args = parser.parse_args()

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path='/data/dengjunyu/work/LightMuse/data/test/audio'
cue_path='/data/dengjunyu/work/LightMuse/data/test/cue_aligned'
cue_corpus_path = '/data/dengjunyu/work/LightMuse/data/cue_corpus.json'

# 新增：按剧目重建语料库（从 timecode 与 cue_sequence）
def build_corpus_for_show(show_name):
    timecode_dir = '/data/dengjunyu/work/LightMuse/data/timecode'
    cue_seq_dir = '/data/dengjunyu/work/LightMuse/data/cue_sequence'
    timecode_file = os.path.join(timecode_dir, f'{show_name}.json')
    if not os.path.exists(timecode_file):
        print(f"Warning: timecode file not found for show '{show_name}' at {timecode_file}")
        return []
    try:
        with open(timecode_file, 'r', encoding='utf-8') as f:
            timecode_list = json.load(f)
    except Exception as e:
        print(f"Error loading timecode for show '{show_name}': {e}")
        return []

    corpus = []
    for tc in timecode_list:
        # 兼容 number/Num 字段
        num = None
        if isinstance(tc, dict):
            num = tc.get('number')
            if num is None and 'Num' in tc:
                num = tc.get('Num')
            if num is None:
                # 一些 timecode 可能只有 'cue': [.., .., number]
                cue_arr = tc.get('cue') if 'cue' in tc else None
                if isinstance(cue_arr, list) and len(cue_arr) >= 3:
                    num = cue_arr[2]
        if num is None:
            # 跳过无法定位编号的项
            continue
        try:
            num_int = int(num)
        except Exception:
            # 畸形编号，跳过
            continue

        cue_seq_file = os.path.join(cue_seq_dir, f'{show_name}_{num_int}.json')
        if not os.path.exists(cue_seq_file):
            # 缺失对应序列，跳过
            continue
        try:
            with open(cue_seq_file, 'r', encoding='utf-8') as f:
                seq = json.load(f)
            # 期望结构：最外层列表 -> 列表 -> 字典包含 CueDatas
            # 将每个序列条目的 CueDatas 合并为一个语料项
            # 这里保持与 cue_corpus.json 的项结构一致：{"CueDatas": [...], "number": <num>}
            merged_cue_datas = []
            if isinstance(seq, list):
                for sub in seq:
                    if isinstance(sub, list):
                        for entry in sub:
                            if isinstance(entry, dict) and 'CueDatas' in entry:
                                cds = entry['CueDatas']
                                if isinstance(cds, list):
                                    merged_cue_datas.extend(cds)
            corpus.append({
                'number': str(num_int),
                'CueDatas': merged_cue_datas
            })
        except Exception as e:
            print(f"Error loading cue sequence for show '{show_name}' number {num_int}: {e}")
            continue
    print(f"Built restricted corpus for '{show_name}': {len(corpus)} items")
    return corpus

# 根据alignment_type参数选择模型路径
if args.alignment_type == 'hard':
    lamp_path = '/data/dengjunyu/work/LightMuse/checkpoints/LAMP_model.pth'
else:  # soft
    lamp_path = '/data/dengjunyu/work/LightMuse/checkpoints/LAMP_SoftAlignment.pth'

print(f"Using alignment type: {args.alignment_type}")
print(f"LAMP model path: {lamp_path}")
print(f"MetaDataPredictor checkpoint: {args.metadata_checkpoint}")

# 加载 cue 语料库（用于检索）
try:
    if args.restrict_show:
        cue_corpus = build_corpus_for_show(args.restrict_show)
        print(f"Restricted to show '{args.restrict_show}'. Corpus size: {len(cue_corpus)}")
    else:
        with open(cue_corpus_path, 'r', encoding='utf-8') as f:
            cue_corpus = json.load(f)
        if not isinstance(cue_corpus, list):
            raise ValueError('cue_corpus.json format error: expected a list of cues')
        print(f"Loaded cue corpus: {len(cue_corpus)} items")
except Exception as e:
    print(f"Error loading cue corpus: {e}")
    cue_corpus = []

FLD = []  # 不再使用真实标注计算 FLD，将保持为空

embedding = Embedding()

# 加载LAMP模型
model = LAMP(music_type=1, lighting_type=1).to(device)
model.load_state_dict(torch.load(lamp_path, map_location="cuda"))
model.eval()

# 新增：语料分批编码函数，自动降批大小并使用无梯度/半精度
def encode_corpus_batched(corpus_features, model, device, init_batch_size=8):
    """
    将 corpus_features 按批次送入 lighting_encoder，返回 pooled 特征 [N, D]
    自动处理 OOM：批大小减半重试；使用 no_grad + autocast(仅GPU) 降低显存。
    """
    if len(corpus_features) == 0:
        return None

    pooled_list = []
    curr_bs = max(1, init_batch_size)
    n = len(corpus_features)
    start = 0

    while start < n:
        end = min(start + curr_bs, n)
        batch = corpus_features[start:end]
        batch_tensor = torch.tensor(batch, dtype=torch.float32, device=device)
        try:
            with torch.no_grad():
                if device.type == "cuda":
                    # 半精度自动混合，进一步减少显存
                    with torch.cuda.amp.autocast():
                        encoded = model.lighting_encoder(batch_tensor)  # [b, 512, D]
                else:
                    encoded = model.lighting_encoder(batch_tensor)
                pooled = encoded.mean(dim=1)  # [b, D]
                pooled_list.append(pooled.detach())
            # 成功则推进窗口
            start = end
            # 清理中间变量并腾出显存
            del batch_tensor, encoded, pooled
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            # 降低批大小并重试当前窗口
            if curr_bs == 1:
                raise  # 无法再降批，直接抛出
            curr_bs = max(1, curr_bs // 2)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"CUDA OOM encountered, reducing batch size to {curr_bs} and retrying...")

    cue_corpus_pooled = torch.cat(pooled_list, dim=0)  # [N, D]
    return cue_corpus_pooled

# 预编码 cue 语料库为特征
cue_corpus_features = []
for item in cue_corpus:
    group_embedding = []
    # 将 CueDatas 转换为 [attribute_index, value]
    if isinstance(item, dict) and 'CueDatas' in item and isinstance(item['CueDatas'], list):
        for cue in item['CueDatas']:
            attribute_name = cue.get('attribute_name')
            value = cue.get('value', 0)
            if not isinstance(value, float):
                try:
                    value = float(value)
                except Exception:
                    value = 0.0
            attribute_index = attribute_name_map.get(attribute_name, -1)
            if attribute_index == -1:
                # 跳过未知属性，避免崩溃
                continue
            group_embedding.append([attribute_index, value])
    # 填充或截断到 max_len
    if len(group_embedding) < max_len:
        group_embedding.extend([[0, 0]] * (max_len - len(group_embedding)))
    else:
        group_embedding = group_embedding[:max_len]
    cue_corpus_features.append(group_embedding)

# 替换：整库一次性编码 -> 分批编码
if len(cue_corpus_features) > 0:
    cue_corpus_pooled = encode_corpus_batched(
        cue_corpus_features, model=model, device=device, init_batch_size=8
    )
    num_corpus_cues = cue_corpus_pooled.shape[0]
else:
    cue_corpus_pooled = None
    num_corpus_cues = 0
    print("Warning: cue corpus features are empty; retrieval will be skipped.")


# 加载MetaDataPredictor模型
metadata_predictor = MetaDataPredictor(input_dim=128, hidden_dim=256, output_dim=1).to(device)
try:
    metadata_predictor.load_state_dict(torch.load(args.metadata_checkpoint, map_location="cuda"))
    metadata_predictor.eval()
    print("MetaDataPredictor loaded successfully!")
except FileNotFoundError:
    print(f"Warning: MetaDataPredictor checkpoint not found at {args.metadata_checkpoint}")
    print("Using random initialization for MetaDataPredictor")
except Exception as e:
    print(f"Error loading MetaDataPredictor: {e}")
    print("Using random initialization for MetaDataPredictor")

batch_size = 32
inference_times = []
all_final_cue = []

# 使用预编码的语料进行检索（基于单帧特征）
def retrieve_top_k_cues(audio_frame, cue_corpus_pooled, k=1):
    """
    基于音乐编码与语料库 pooled 特征计算相似度，返回前 k 索引
    audio_frame: Tensor shape [1, 128]
    cue_corpus_pooled: Tensor shape [N_corpus, D]
    """
    music_feature = model.music_encoder(audio_frame)  # [1, D]
    similarity = torch.matmul(music_feature, cue_corpus_pooled.T)  # [1, N_corpus]
    top_k_values, top_k_indices = torch.topk(similarity, k=k)
    return top_k_indices.tolist()[0]

# 预测每帧的 cue 数量

def predict_cue_count(vgg_features, metadata_predictor, threshold=0.5):
    """
    使用MetaDataPredictor预测每个音频帧的cue数量
    """
    predicted_metadata = []
    raw_predictions = []
    
    with torch.no_grad():
        for i in range(len(vgg_features)):
            feature = vgg_features[i].unsqueeze(0)  # [1, 128]
            prediction = metadata_predictor(feature)  # [1, 1]
            raw_pred = prediction.item()
            raw_predictions.append(raw_pred)
            if raw_pred > threshold:
                count = max(1, round(raw_pred))
            else:
                count = 0
            predicted_metadata.append(count)
    
    print(f"Raw prediction range: [{min(raw_predictions):.4f}, {max(raw_predictions):.4f}]")
    print(f"Raw prediction mean: {sum(raw_predictions)/len(raw_predictions):.4f}")
    
    return predicted_metadata

torch.cuda.synchronize()
start = time.perf_counter()

for item in os.listdir(audio_path): 
    filename = item[:-4]
    ap = AudioProcessing(audio_path)
    if item.endswith('.wav') or item.endswith('.mp3'):
        print(f"\nProcessing: {filename}")
        
        # Mel频谱特征: [frames, 1, 96, 64]
        audio_feature = ap.to_mel(item)
        embedding = Embedding()
        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu")))
        vgg_feature = vgg_feature.to(device)

        # 使用所有帧作为 audiodata（不再依赖 timelist）
        audiodata = vgg_feature
        
        if len(audiodata) == 0:
            print(f"No valid audio data for {filename}, skipping...")
            continue
            
        # 使用MetaDataPredictor预测cue数量
        print("Predicting cue counts using MetaDataPredictor...")
        predicted_metadata = predict_cue_count(audiodata, metadata_predictor, threshold=args.prediction_threshold)
        
        # 打印预测结果
        print(f"Predicted cue counts: {predicted_metadata}")
        print(f"Total predicted cues: {sum(predicted_metadata)}")
        
        if cue_corpus_pooled is None or num_corpus_cues == 0:
            print("Cue corpus unavailable; skipping retrieval for this file.")
            continue

        # 基于预测的每帧数量，从语料库检索 cues
        start_idx = 0
        final_cue_idx, final_cue = [], []
        selected_cues_with_length = []
        selected_frame_indices = []  # 记录每组检索对应的帧索引
        
        for count in predicted_metadata:
            count = int(count)
            if count > 0 and start_idx < len(audiodata):
                end_idx = min(start_idx + 1, len(audiodata))
                if start_idx < end_idx:
                    data = audiodata[start_idx:end_idx]  # [1, 128]
                    start_idx = end_idx
                    k = min(count, num_corpus_cues)
                    if k > 0:
                        selected_cues = retrieve_top_k_cues(data, cue_corpus_pooled, k=k)
                        selected_cues_with_length.append(selected_cues)
                        selected_frame_indices.append(start_idx - 1)  # 当前帧索引
                        for idx in selected_cues:
                            final_cue_idx.append(idx)
        
        if len(final_cue_idx) == 0:
            print(f"No cues selected for {filename}, skipping...")
            continue

        # 使用语料库构建选中 cues（不再读取 all_cue 文件）
        selected_cues = [[cue_corpus[i] for i in group] for group in selected_cues_with_length]
        
        # 过滤出符合条件的元素，准备输出cue
        final_cue = [cue_corpus[i] for i in final_cue_idx if i < len(cue_corpus)]

        # 构建final_cue_embedding（用于保存或后续处理；不再与真实标注比较）
        final_cue_embedding = []
        for cue_group in selected_cues:
            group_embedding = []
            for item in cue_group:
                if isinstance(item, dict) and "CueDatas" in item and isinstance(item["CueDatas"], list):
                    cue_datas = item["CueDatas"]
                    for cue in cue_datas:
                        fixture_id = int(cue.get("fixture_id", 0))
                        attribute_name = cue.get("attribute_name")
                        value = cue.get("value", 0)
                        if not isinstance(value, float):
                            try:
                                value = float(value)
                            except Exception:
                                value = 0.0
                        attribute_index = attribute_name_map.get(attribute_name, -1)
                        if attribute_index == -1:
                            continue
                        feature = [attribute_index, value]
                        group_embedding.append(feature)
            if len(group_embedding) < max_len:
                group_embedding.extend([[0, 0]] * (max_len - len(group_embedding))) 
            else:
                group_embedding = group_embedding[:max_len] 
            final_cue_embedding.append(group_embedding)

        if len(final_cue_embedding) == 0:
            print(f"No final cue embedding for {filename}, skipping...")
            continue

        # 编码选中 cue（仅用于形状检查或后续扩展）
        final_cue_tensor = torch.tensor(final_cue_embedding, dtype=torch.float32).to(device)
        final_cue_encoded = model.lighting_encoder(final_cue_tensor)
        final_cue_encoded = final_cue_encoded.reshape(-1, final_cue_encoded.shape[-1])
        print(f"Final cue embedding shape: {final_cue_encoded.shape}")
        
        # 根据alignment_type参数设置输出目录
        cue_output_dir = f"./outputs_test_{args.alignment_type}/cue"
        os.makedirs(cue_output_dir, exist_ok=True)

        output_path = os.path.join(cue_output_dir, f"{filename}.json")

        # 将 final_cue 写入 JSON 文件
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_cue, f, indent=4, ensure_ascii=False)

        all_final_cue.extend(final_cue)

        print(f"Filtered cues saved to {output_path}")

        # 准备输出timecode（使用帧索引作为时间）
        timecode_output_dir = f"./outputs_test_{args.alignment_type}/timecode"
        os.makedirs(timecode_output_dir, exist_ok=True)
        final_timecode = []
        
        # 展平 selected_cues_with_length 对应的帧索引
        frame_indices_flat = []
        for gi, group in enumerate(selected_cues_with_length):
            frame_idx = selected_frame_indices[gi]
            for _ in group:
                frame_indices_flat.append(frame_idx)
        
        # 构建 timecode（使用 cue 的 number 字段，如果不存在则回退为索引+1）
        for j, idx in enumerate(final_cue_idx):
            cue_item = cue_corpus[idx]
            # 兼容 number/Num 字段并提供索引回退
            if isinstance(cue_item, dict):
                number = cue_item.get('number')
                if number is None:
                    number = cue_item.get('Num')
                if number is None:
                    number = idx + 1
            else:
                number = idx + 1
            new_timecode = {
                "time": int(frame_indices_flat[j]),
                "cue": [1, 1, number]
            }
            final_timecode.append(new_timecode)
            
        output_path = os.path.join(timecode_output_dir, f"{filename}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_timecode, f, indent=4, ensure_ascii=False)
        print(f"Final timecode saved to {output_path}")

torch.cuda.synchronize()
end = time.perf_counter()

inference_time = end - start
num_files = len([f for f in os.listdir(audio_path) if f.endswith('.wav') or f.endswith('.mp3')])
avg_time = inference_time / max(num_files, 1)

print(f"\n===== Inference Performance =====")
print(f"Total inference time: {inference_time:.2f} s")
print(f"Average inference time per file: {avg_time:.2f} s")
print(f"Number of processed files: {num_files}")

# 不再计算 FLD（缺少真实标注），仅输出生成的 cue 数量
print(f"Total cues generated: {len(all_final_cue)}")
print("Test retrieval completed!")