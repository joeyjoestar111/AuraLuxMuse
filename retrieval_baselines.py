import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")
import torch
import torch.nn.functional as F
import os
import random
import numpy as np
from utils.embedding import Embedding, attribute_name_map
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import LAMP, contrastive_loss
from models.cue_predictor import VGG
import json
from models.metric import calculate_fid_from_features
import time
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity

max_len = 512

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path='/data/dengjunyu/work/LightMuse/data/val/audio'
cue_path='/data/dengjunyu/work/LightMuse/data/val/cue_aligned'
cue_corpus_path = '/data/dengjunyu/work/LightMuse/data/cue_corpus.json'
lamp_path = '/data/dengjunyu/work/LightMuse/checkpoints/LAMP_model.pth'

# 加载模型
model = LAMP(music_type=1, lighting_type=1).to(device)
model.load_state_dict(torch.load(lamp_path, map_location="cuda"))
model.eval()

class RetrievalBaselines:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        
    def random_retrieval(self, audio_waveform, cue_corpus, k=1):
        """随机检索方法"""
        num_cues = len(cue_corpus)
        random_indices = random.sample(range(num_cues), min(k, num_cues))
        return random_indices
    
    def similarity_based_retrieval(self, audio_waveform, cue_corpus, k=1):
        """基于相似度的检索方法（原方法）"""
        music_feature = F.normalize(self.model.music_encoder(audio_waveform), dim=1)
        cue_corpus_encoded = self.model.lighting_encoder(cue_corpus)
        cue_corpus_pooled = F.normalize(cue_corpus_encoded.mean(dim=1), dim=1)
        similarity = torch.matmul(music_feature, cue_corpus_pooled.T)
        
        top_k_values, top_k_indices = torch.topk(similarity, k=k)
        return top_k_indices.tolist()[0]
    
    def nearest_neighbor_retrieval(self, audio_waveform, cue_corpus, k=1):
        """最近邻检索方法（基于欧氏距离）"""
        music_feature = self.model.music_encoder(audio_waveform)
        cue_corpus_encoded = self.model.lighting_encoder(cue_corpus)
        cue_corpus_pooled = cue_corpus_encoded.mean(dim=1)
        
        # 计算欧氏距离
        distances = torch.cdist(music_feature, cue_corpus_pooled, p=2)
        
        # 获取最近的k个
        top_k_values, top_k_indices = torch.topk(distances, k=k, largest=False)
        return top_k_indices.tolist()[0]
    
    def frequency_based_retrieval(self, audio_waveform, cue_corpus, k=1, cue_frequency_stats=None):
        """基于频率统计的检索方法"""
        if cue_frequency_stats is None:
            # 如果没有提供频率统计，随机选择
            return self.random_retrieval(audio_waveform, cue_corpus, k)
        
        # 根据频率统计选择最常用的cue
        sorted_cues = sorted(cue_frequency_stats.items(), key=lambda x: x[1], reverse=True)
        top_k_indices = [idx for idx, freq in sorted_cues[:k]]
        
        # 确保索引在有效范围内
        valid_indices = [idx for idx in top_k_indices if idx < len(cue_corpus)]
        
        # 如果不够k个，用随机填充
        while len(valid_indices) < k and len(valid_indices) < len(cue_corpus):
            remaining_indices = [i for i in range(len(cue_corpus)) if i not in valid_indices]
            if remaining_indices:
                valid_indices.append(random.choice(remaining_indices))
            else:
                break
                
        return valid_indices[:k]
    
    def rule_based_retrieval(self, audio_waveform, cue_corpus, k=1, audio_features=None):
        """基于规则的检索方法"""
        # 简单的规则：根据音频特征的某些属性选择cue
        if audio_features is None:
            # 如果没有额外的音频特征，使用音频长度作为规则
            audio_length = audio_waveform.shape[0] if len(audio_waveform.shape) > 1 else 1
            
            # 规则：音频长度较长选择复杂的cue，较短选择简单的cue
            if audio_length > 10:  # 长音频
                # 选择后半部分的cue（假设更复杂）
                start_idx = len(cue_corpus) // 2
                candidate_indices = list(range(start_idx, len(cue_corpus)))
            else:  # 短音频
                # 选择前半部分的cue（假设更简单）
                end_idx = len(cue_corpus) // 2
                candidate_indices = list(range(0, end_idx))
            
            # 从候选中随机选择k个
            selected_indices = random.sample(candidate_indices, min(k, len(candidate_indices)))
            return selected_indices
        else:
            # 如果有额外特征，可以实现更复杂的规则
            return self.random_retrieval(audio_waveform, cue_corpus, k)
    
    def first_k_retrieval(self, audio_waveform, cue_corpus, k=1):
        """选择前k个cue的方法"""
        return list(range(min(k, len(cue_corpus))))
    
    def last_k_retrieval(self, audio_waveform, cue_corpus, k=1):
        """选择后k个cue的方法"""
        num_cues = len(cue_corpus)
        return list(range(max(0, num_cues - k), num_cues))
    
    def middle_k_retrieval(self, audio_waveform, cue_corpus, k=1):
        """选择中间k个cue的方法"""
        num_cues = len(cue_corpus)
        start_idx = max(0, (num_cues - k) // 2)
        end_idx = min(num_cues, start_idx + k)
        return list(range(start_idx, end_idx))

def evaluate_retrieval_method(method_name, retrieval_func, audio_path, cue_path):
    """评估检索方法的性能"""
    print(f"\n===== Evaluating {method_name} =====")
    
    FLD = []
    all_final_cue = []
    # 记录每个音乐文件的 FLD
    per_file_fld = {}
    
    # 如果是频率统计方法，先计算频率统计
    cue_frequency_stats = None
    if method_name == "Frequency-based":
        cue_frequency_stats = {}
        # 这里可以添加实际的频率统计逻辑
        # 为了演示，创建一个简单的频率统计
        for i in range(50):  # 假设有50个不同的cue
            cue_frequency_stats[i] = random.randint(1, 100)
    
    start_time = time.perf_counter()
    
    for item in os.listdir(audio_path):
        filename = item[:-4]
        ap = AudioProcessing(audio_path)
        if item.endswith('.wav') or item.endswith('.mp3'):
            # Mel频谱特征
            audio_feature = ap.to_mel(item)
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
                cuedata_feature = [cuedatas for cuedatas in cue[2]]
                if len(cuedata_feature) < max_len:
                    cuedata_feature.extend([[0, 0]] * (max_len - len(cuedata_feature)))
                else:
                    cuedata_feature = cuedata_feature[:max_len]
                true_cue_embedding.append(cuedata_feature)
            
            true_cue_embedding = torch.tensor(true_cue_embedding, dtype=torch.float).to(device)

            # 开始检索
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
                    
                    # 使用指定的检索方法
                    if method_name == "Frequency-based":
                        selected_cues = retrieval_func(data, true_cue_embedding, k=count, cue_frequency_stats=cue_frequency_stats)
                    else:
                        selected_cues = retrieval_func(data, true_cue_embedding, k=count)
                    
                    selected_cues_with_length.append(selected_cues)
                    for item in selected_cues:
                        final_cue_idx.append(item)

            # 处理结果
            with open(os.path.join(cue_path, filename + ".json"), "r") as f:
                all_cue = json.load(f)

            selected_cues = [[all_cue[i] for i in group] for group in selected_cues_with_length]
            final_cue = [all_cue[i] for i in final_cue_idx]

            # 计算embedding用于FLD
            final_cue_embedding = []
            for cue_group in selected_cues:
                group_embedding = []
                for item in cue_group:
                    if "CueDatas" in item and isinstance(item["CueDatas"], list):
                        cue_datas = item["CueDatas"]
                        for cue in cue_datas:
                            attribute_name = cue["attribute_name"]
                            value = cue.get("value", 0)
                            if not isinstance(value, float):
                                value = 0.0
                            else:
                                value = float(value)
                            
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

            if final_cue_embedding:
                final_cue_embedding = model.lighting_encoder(torch.tensor(final_cue_embedding, dtype=torch.float32).to(device))
                true_cue_embedding_encoded = model.lighting_encoder(torch.tensor(true_cue_embedding, dtype=torch.float32).to(device))
                
                final_cue_embedding = final_cue_embedding.reshape(-1, final_cue_embedding.shape[-1])
                true_cue_embedding_encoded = true_cue_embedding_encoded.reshape(-1, true_cue_embedding_encoded.shape[-1])
                
                # 计算FLD值
                fld = calculate_fid_from_features(true_cue_embedding_encoded, final_cue_embedding)
                FLD.append(fld)
                try:
                    per_file_fld[filename] = float(fld)
                except Exception:
                    # 一些实现可能返回张量
                    per_file_fld[filename] = float(fld.item()) if hasattr(fld, "item") else None
                print(f"{method_name} — {filename}: FLD={per_file_fld[filename]:.4f}")
            else:
                per_file_fld[filename] = None
                print(f"{method_name} — {filename}: No valid FLD")
                
            all_final_cue.extend(final_cue)

    end_time = time.perf_counter()
    inference_time = end_time - start_time
    
    # 输出结果
    if FLD:
        avg_fld = sum(FLD) / len(FLD)
        print(f"Average FLD: {avg_fld:.4f}")
    else:
        print("No valid FLD calculated")
    
    print(f"Total inference time: {inference_time:.2f} seconds")
    print(f"Total retrieved cues: {len(all_final_cue)}")
    
    return FLD, inference_time, len(all_final_cue), per_file_fld

def main():
    # 主函数：运行所有检索基线方法
    print("=" * 60)
    print("RETRIEVAL BASELINES EVALUATION")
    print("=" * 60)
    
    # 初始化检索器
    retriever = RetrievalBaselines(model, device)
    
    # 定义所有检索方法
    methods = {
        "Random": retriever.random_retrieval,
        "Similarity-based": retriever.similarity_based_retrieval,
        "Nearest-neighbor": retriever.nearest_neighbor_retrieval,
        "Frequency-based": retriever.frequency_based_retrieval,
        "Rule-based": retriever.rule_based_retrieval,
        "First-k": retriever.first_k_retrieval,
        "Last-k": retriever.last_k_retrieval,
        "Middle-k": retriever.middle_k_retrieval
    }
    
    # 存储所有方法的结果
    results = {}
    
    # 评估每种方法
    for method_name, method_func in methods.items():
        try:
            fld_scores, inference_time, num_cues, per_file_fld = evaluate_retrieval_method(
                method_name, method_func, audio_path, cue_path
            )
            results[method_name] = {
                'fld_scores': fld_scores,
                'avg_fld': sum(fld_scores) / len(fld_scores) if fld_scores else float('inf'),
                'inference_time': inference_time,
                'num_cues': num_cues,
                'per_file_fld': per_file_fld,
            }
        except Exception as e:
            print(f"Error evaluating {method_name}: {str(e)}")
            results[method_name] = {
                'fld_scores': [],
                'avg_fld': float('inf'),
                'inference_time': 0,
                'num_cues': 0
            }
    
    # 输出总结
    print("\n" + "=" * 60)
    print("SUMMARY OF ALL METHODS")
    print("=" * 60)
    print(f"{'Method':<20} {'Avg FLD':<12} {'Time(s)':<10} {'Num Cues':<10}")
    print("-" * 60)
    
    for method_name, result in results.items():
        avg_fld = result['avg_fld']
        fld_str = f"{avg_fld:.4f}" if avg_fld != float('inf') else "N/A"
        print(f"{method_name:<20} {fld_str:<12} {result['inference_time']:<10.2f} {result['num_cues']:<10}")
    
    # 找出最佳方法
    valid_results = {k: v for k, v in results.items() if v['avg_fld'] != float('inf')}
    if valid_results:
        best_method = min(valid_results.keys(), key=lambda k: valid_results[k]['avg_fld'])
        print(f"\nBest method by FLD: {best_method} (FLD: {valid_results[best_method]['avg_fld']:.4f})")
    
    return results

if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 运行评估
    results = main()