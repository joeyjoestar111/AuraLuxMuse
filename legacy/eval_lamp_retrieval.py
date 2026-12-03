import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")

import argparse
import json
import os
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
# Prefer local workspace paths to avoid environment-specific import failures.
sys.path.append(os.path.join(current_dir, "torchvggish"))
sys.path.append(current_dir)

import torch

from models.cue_predictor import VGG
from models.metric import calculate_fid_from_features
from models.timecode_predictor import LAMP, LAMP_PAMoE
from utils.audio_processing import AudioProcessing
from utils.embedding import Embedding, attribute_name_map

max_len = 512


def resolve_path(path_str):
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(current_dir, path_str)


def cue_item_to_feature(cue_item):
    group_embedding = []
    if isinstance(cue_item, dict) and "CueDatas" in cue_item and isinstance(cue_item["CueDatas"], list):
        cue_datas = cue_item["CueDatas"]
        for cue in cue_datas:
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
            group_embedding.append([attribute_index, value])

    if len(group_embedding) < max_len:
        group_embedding.extend([[0, 0.0]] * (max_len - len(group_embedding)))
    else:
        group_embedding = group_embedding[:max_len]
    return group_embedding


def retrieve_top_k_cues(model, audio_waveform, cue_corpus, k=1):
    with torch.no_grad():
        music_feature = model.music_encoder(audio_waveform)
        lighting_features = model.lighting_encoder(cue_corpus)
        lighting_features = lighting_features.mean(dim=1)
        similarity = torch.matmul(music_feature, lighting_features.T)
        _, top_k_indices = torch.topk(similarity, k=k)
    return top_k_indices.tolist()[0]


def compute_ranking_metrics(model, audiodata, true_cue_embedding):
    with torch.no_grad():
        music_features = model.music_encoder(audiodata)
        cue_features = model.lighting_encoder(true_cue_embedding).mean(dim=1)
        similarity = torch.matmul(music_features, cue_features.T)

    num_queries = min(similarity.size(0), similarity.size(1))
    if num_queries <= 0:
        return None

    similarity = similarity[:num_queries]
    gt_indices = torch.arange(num_queries, device=similarity.device)

    sorted_idx = torch.argsort(similarity, dim=1, descending=True)
    matches = sorted_idx == gt_indices.unsqueeze(1)
    match_positions = matches.nonzero(as_tuple=False)

    # Default to an invalid large rank when no match is found.
    ranks = torch.full(
        (num_queries,),
        fill_value=similarity.size(1) + 1,
        device=similarity.device,
        dtype=torch.long,
    )
    if match_positions.numel() > 0:
        ranks[match_positions[:, 0]] = match_positions[:, 1] + 1

    recalls = {}
    for k in (1, 5, 10):
        recalls[f"recall@{k}"] = (ranks <= k).float().mean().item()

    mrr = (1.0 / ranks.float()).mean().item()
    ndcg = (1.0 / torch.log2(ranks.float() + 1.0)).mean().item()

    pos_sim = similarity[torch.arange(num_queries, device=similarity.device), gt_indices]
    neg_mask = torch.ones_like(similarity, dtype=torch.bool)
    neg_mask[torch.arange(num_queries, device=similarity.device), gt_indices] = False
    neg_scores = similarity.masked_fill(~neg_mask, float("-inf"))
    hard_neg_sim, _ = neg_scores.max(dim=1)

    neg_mean = []
    for row in range(num_queries):
        valid_neg = similarity[row][neg_mask[row]]
        if valid_neg.numel() == 0:
            neg_mean.append(torch.tensor(0.0, device=similarity.device))
        else:
            neg_mean.append(valid_neg.mean())
    neg_mean = torch.stack(neg_mean)

    metrics = {
        **recalls,
        "mrr": mrr,
        "ndcg": ndcg,
        "avg_positive_similarity": pos_sim.mean().item(),
        "avg_hard_negative_similarity": hard_neg_sim.mean().item(),
        "avg_negative_similarity": neg_mean.mean().item(),
        "avg_margin_pos_vs_hardneg": (pos_sim - hard_neg_sim).mean().item(),
        "avg_margin_pos_vs_negmean": (pos_sim - neg_mean).mean().item(),
        "num_query_pairs": int(num_queries),
    }
    return metrics


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embedding = Embedding()

    audio_path = resolve_path(args.audio_path)
    cue_path = resolve_path(args.cue_path)
    checkpoint_path = resolve_path(args.checkpoint_path)
    output_dir = resolve_path(args.output_dir)

    os.makedirs(output_dir, exist_ok=True)

    if args.use_pamoe:
        model = LAMP_PAMoE(music_type=1, lighting_type=1, input_dim=2).to(device)
    else:
        model = LAMP(music_type=1, lighting_type=1, input_dim=2).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    fld_scores = []
    ranking_metrics_per_file = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    for item in os.listdir(audio_path):
        if not (item.endswith('.wav') or item.endswith('.mp3')):
            continue

        filename = item[:-4]
        ap = AudioProcessing(audio_path)
        audio_file = os.path.join(audio_path, item)
        if not os.path.isfile(audio_file):
            continue

        try:
            audio_feature = ap.to_mel(item)
        except Exception:
            continue

        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu"))).to(device)

        timelist = embedding.get_timelist(os.path.join(cue_path, filename + ".json"))
        true_cue = embedding.get_cue_embedding(os.path.join(cue_path, filename + ".json"))

        audiodata = []
        for my_time in timelist:
            my_time = float(my_time) / 30 / 0.96
            if my_time > len(vgg_feature):
                continue
            audiodata.append(vgg_feature[int(my_time)].detach().unsqueeze(0))

        if len(audiodata) == 0:
            continue

        audiodata = torch.cat(audiodata, dim=0).to(device)

        with open(os.path.join(cue_path, filename + ".json"), "r", encoding="utf-8") as f:
            all_cue = json.load(f)

        true_cue_embedding = []
        for cue in true_cue:
            cuedata_feature = [cuedatas for cuedatas in cue[2]]
            if len(cuedata_feature) < max_len:
                cuedata_feature.extend([[0, 0]] * (max_len - len(cuedata_feature)))
            else:
                cuedata_feature = cuedata_feature[:max_len]
            true_cue_embedding.append(cuedata_feature)

        if len(true_cue_embedding) == 0:
            continue

        true_cue_embedding = torch.tensor(true_cue_embedding, dtype=torch.float32).to(device)

        ranking_metrics = compute_ranking_metrics(model, audiodata, true_cue_embedding)
        if ranking_metrics is not None:
            ranking_metrics_per_file.append(ranking_metrics)

        metadata = []
        for i in range(len(vgg_feature)):
            count = sum(1.0 for my_time in timelist if i <= float(my_time) / 30 / 0.96 < i + 1)
            metadata.append(count)

        start_idx = 0
        final_cue_idx = []
        selected_cues_with_length = []

        for count in metadata:
            count = int(count)
            if count > 0:
                for _ in range(count):
                    data = audiodata[start_idx: start_idx + 1]
                    start_idx += 1
                selected_cues = retrieve_top_k_cues(model, data, true_cue_embedding, k=count)
                selected_cues_with_length.append(selected_cues)
                for item_idx in selected_cues:
                    final_cue_idx.append(item_idx)

        selected_cues = [[all_cue[i] for i in group] for group in selected_cues_with_length]
        final_cue_embedding = []
        for cue_group in selected_cues:
            group_embedding = []
            for item_cue in cue_group:
                if "CueDatas" in item_cue and isinstance(item_cue["CueDatas"], list):
                    cue_datas = item_cue["CueDatas"]
                    for cue in cue_datas:
                        attribute_name = cue.get("attribute_name")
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

        final_cue_embedding = torch.tensor(final_cue_embedding, dtype=torch.float32).to(device)
        with torch.no_grad():
            final_cue_encoded = model.lighting_encoder(final_cue_embedding).mean(dim=1)
            true_cue_encoded = model.lighting_encoder(true_cue_embedding).mean(dim=1)

        fld = calculate_fid_from_features(true_cue_encoded, final_cue_encoded)
        fld_scores.append(float(fld.item()) if hasattr(fld, "item") else float(fld))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter()

    inference_time = end - start
    avg_time = inference_time / max(1, len(fld_scores))
    avg_fld = sum(fld_scores) / len(fld_scores) if len(fld_scores) > 0 else float("inf")

    ranking_summary = {}
    if ranking_metrics_per_file:
        keys = ranking_metrics_per_file[0].keys()
        for key in keys:
            if key == "num_query_pairs":
                ranking_summary[key] = int(sum(item[key] for item in ranking_metrics_per_file))
            else:
                ranking_summary[key] = sum(float(item[key]) for item in ranking_metrics_per_file) / len(ranking_metrics_per_file)

    result = {
        "checkpoint_path": checkpoint_path,
        "audio_path": audio_path,
        "cue_path": cue_path,
        "avg_fld": avg_fld,
        "num_samples": len(fld_scores),
        "inference_time": inference_time,
        "avg_time": avg_time,
        "ranking_metrics": ranking_summary,
    }

    out_name = args.result_name if args.result_name else "lamp_eval_result.json"
    out_path = os.path.join(output_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Saved evaluation result to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate LAMP checkpoint on retrieval FLD")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to LAMP/LAMP_SoftAlignment checkpoint")
    parser.add_argument("--use_pamoe", action="store_true", help="Load checkpoint as LAMP_PAMoE")
    parser.add_argument("--audio_path", type=str, default="data/val/audio", help="Path to validation audio directory")
    parser.add_argument("--cue_path", type=str, default="data/val/cue_aligned", help="Path to validation cue_aligned directory")
    parser.add_argument("--output_dir", type=str, default="all_outputs/softalign_sweep", help="Directory to save eval json")
    parser.add_argument("--result_name", type=str, default="", help="Optional output json filename")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
