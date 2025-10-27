import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")
import torch
import os
from utils.embedding import Embedding, attribute_name_map
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import LAMP, contrastive_loss
from models.cue_predictor import VGG
import json
from models.metric import calculate_fid_from_features
import time
import argparse

max_len = 512

# 解析命令行参数
parser = argparse.ArgumentParser(description='Validation script for retrieval with alignment type selection')
parser.add_argument('--alignment_type', type=str, default='hard', choices=['hard', 'soft'],
                    help='Alignment type: hard (LAMP_model.pth) or soft (LAMP_SoftAlignment.pth)')
args = parser.parse_args()

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path='/data/dengjunyu/work/LightMuse/data/val/audio'
cue_path='/data/dengjunyu/work/LightMuse/data/val/cue_aligned'
cue_corpus_path = '/data/dengjunyu/work/LightMuse/data/cue_corpus.json'

# 根据alignment_type参数选择模型路径
if args.alignment_type == 'hard':
    lamp_path = '/data/dengjunyu/work/LightMuse/checkpoints/LAMP_model.pth'
else:  # soft
    lamp_path = '/data/dengjunyu/work/LightMuse/checkpoints/LAMP_SoftAlignment.pth'

print(f"Using alignment type: {args.alignment_type}")
print(f"Model path: {lamp_path}")

cue_corpus = []
FLD = []

embedding = Embedding()
# 取出Cue Sequence的库
# cue_corpus = embedding.get_cue_corpus(cue_corpus_path)
# for i in range(len(cue_corpus)):
#     cuedata_feature = cue_corpus[i]
#     if len(cuedata_feature) < max_len:
#         cuedata_feature.extend([[0, 0, 0]] * (max_len - len(cuedata_feature))) 
#     else:
#         cue_corpus[i] = cue_corpus[i][:max_len] 

# cue_corpus = torch.tensor(cue_corpus).to(device)

model = LAMP(music_type=1, lighting_type=1).to(device)
model.load_state_dict(torch.load(lamp_path, map_location = "cuda"))
model.eval()

# 所有Cue库的Embedding
# cue_corpus = cue_corpus.float()
batch_size = 32
inference_times = []
all_final_cue = []

# cue_corpus_chunks = torch.split(cue_corpus, batch_size)
# cue_corpus_list = []
# with torch.no_grad():  
#     for chunk in cue_corpus_chunks:
#         cue_corpus_list.append(model.lighting_encoder(chunk))

# cue_corpus = torch.cat(cue_corpus_list, dim=0)

def retrieve_top_k_cues(audio_waveform, cue_corpus, k=1):


    music_feature = model.music_encoder(audio_waveform) 
    cue_corpus = model.lighting_encoder(cue_corpus)
    cue_corpus_pooled = cue_corpus.mean(dim=1)
    # cue_corpus_pooled = model.lighting_encoder(cue_corpus)
    similarity = torch.matmul(music_feature, cue_corpus_pooled.T)


    # 获取前K个最高的索引
    
    top_k_values, top_k_indices = torch.topk(similarity, k=k)

    return top_k_indices.tolist()[0]  # 返回前K个cue的索引


torch.cuda.synchronize()
start = time.perf_counter()
for item in os.listdir(audio_path): 
    filename = item[:-4]
    ap = AudioProcessing(audio_path)
    if item.endswith('.wav') or item.endswith('.mp3'):
        # Mel频谱特征: [frames, 1, 96, 64]
        audio_feature = ap.to_mel(item)
        embedding = Embedding()
        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu")))
        vgg_feature = vgg_feature.to(device)

        # 整理得到metadata和audiodata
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
            my_time = cue[0]
            cuedata_num = cue[1]
            # audio_data: [len(cue), 128]
            # cuedatas_feature: [len(cue), len(cuedatas), 3]
            cuedata_feature = [cuedatas for cuedatas in cue[2]]

            if len(cuedata_feature) < max_len:
                cuedata_feature.extend([[0, 0]] * (max_len - len(cuedata_feature))) 
            else:
                cuedata_feature = cuedata_feature[:max_len] 
            true_cue_embedding.append(cuedata_feature)
        
        true_cue_embedding = torch.tensor(true_cue_embedding, dtype=torch.float).to(device)

        # 开始分音频段取出
        start_idx = 0
        final_cue_idx, final_cue = [], []
        selected_cues_with_length = []
        audiodata = torch.cat(audiodata, dim=0).to(device)
        for count in metadata:
            count = int(count)
            if count > 0:
                for i in range(count):
                    data = audiodata[start_idx : start_idx + 1]
                    start_idx += 1
                selected_cues = retrieve_top_k_cues(data, true_cue_embedding, k=count)
                selected_cues_with_length.append(selected_cues)
                for item in selected_cues:
                    final_cue_idx.append(item)

        # # 找到Cue Sequence    
        with open(os.path.join(cue_path, filename + ".json"), "r") as f:
            all_cue = json.load(f)

        # selected_cues = [
        #     [cue for cue in all_cue if isinstance(cue, dict) and cue.get("number") in group]
        #     for group in selected_cues_with_length
        # ]
        selected_cues = [ [all_cue[i] for i in group] for group in selected_cues_with_length]
        # print(selected_cues)
        timecode_idxs = []
        for idx in final_cue_idx:
            timecode_idxs.append(all_cue[idx]["number"])

        # 过滤出符合条件的元素，准备输出cue
        final_cue = [all_cue[i] for i in final_cue_idx]
        # final_cue = [cue for cue in all_cue if isinstance(cue, dict) and cue.get("number") in final_cue_idx]
        # print(final_cue)

        final_cue_embedding = []
        for cue_group in selected_cues:
            group_embedding = []
            for item in cue_group:
                if "CueDatas" in item and isinstance(item["CueDatas"], list):
                    cue_datas = item["CueDatas"]
                    for cue in cue_datas:
                        fixture_id = int(cue["fixture_id"])
                        attribute_name = cue["attribute_name"]

                        value = cue.get("value", 0)
                        if not isinstance(value, float):
                            value = 0.0
                        else:
                            value = float(value)

                        attribute_index = attribute_name_map.get(attribute_name, -1)
                        if attribute_index == -1:
                            raise ValueError(f"Unknown attribute_name: {attribute_name}")

                        feature = [attribute_index, value]
                        group_embedding.append(feature)
            if len(group_embedding) < max_len:
                group_embedding.extend([[0, 0]] * (max_len - len(group_embedding))) 
            else:
                group_embedding = group_embedding[:max_len] 
            final_cue_embedding.append(group_embedding)

        final_cue_embedding = model.lighting_encoder(torch.tensor(final_cue_embedding, dtype=torch.float32).to(device))
        true_cue_embedding = model.lighting_encoder(torch.tensor(true_cue_embedding, dtype=torch.float32).to(device))

        final_cue_embedding = final_cue_embedding.reshape(-1, final_cue_embedding.shape[-1])
        true_cue_embedding = true_cue_embedding.reshape(-1, true_cue_embedding.shape[-1])

        print(final_cue_embedding.shape, true_cue_embedding.shape)

        # 计算FLD值
        fld = calculate_fid_from_features(true_cue_embedding, final_cue_embedding)
        print("FLD, ", fld)
        FLD.append(fld)
        
        # 根据alignment_type参数设置输出目录
        cue_output_dir = f"./outputs_{args.alignment_type}/cue"
        os.makedirs(cue_output_dir, exist_ok=True)

        output_path = os.path.join(cue_output_dir, f"{filename}.json")

        # 将 final_cue 写入 JSON 文件
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_cue, f, indent=4, ensure_ascii=False)

        all_final_cue.extend(final_cue)

        print(f"Filtered cues saved to {output_path}")

        # 准备输出timecode
        timecode_output_dir = f"./outputs_{args.alignment_type}/timecode"
        os.makedirs(timecode_output_dir, exist_ok=True)
        final_timecode = []
        for (time1, timecode) in zip(timelist, timecode_idxs):
            new_timecode = {
                "time": time1,
                "cue": [1, 1, timecode]
            }
            final_timecode.append(new_timecode)
        output_path = os.path.join(timecode_output_dir, f"{filename}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_timecode, f, indent=4, ensure_ascii=False)
        print(f"Final timecode saved to {output_path}")

torch.cuda.synchronize()
end = time.perf_counter()

inference_time = end - start

avg_time = inference_time / 3

throughput2 = len(all_cue) / inference_time

print(f"\n===== Inference Performance =====")
print(f"Average inference time: {avg_time :.2f} s")
print(f"Throughput2: {throughput2:.2f} cue/s")

# 输出平均的FLD值
print("Average FLD: ", sum(FLD) / len(FLD))