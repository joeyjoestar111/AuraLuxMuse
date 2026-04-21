import sys
sys.path.append("/data/dengjunyu/work/LightMuse/torchvggish")
sys.path.append("/data/dengjunyu/work/LightMuse")
import torch
import os
from utils.embedding import Embedding, attribute_name_map
from utils.cue_tokenizer import CueTokenizer
from utils.audio_processing import AudioProcessing
from models.timecode_predictor import CLAP, SLAP, AudioCLIP
from models.generative_baselines import build_generative_model
from models.cue_predictor import VGG
import json
from models.metric import calculate_fid_from_features
import time
import argparse
import math

max_len = 512
current_dir = os.path.dirname(os.path.abspath(__file__))

generative_archs = {'bart', 'spectnt', 't5', 'autoformer'}

parser = argparse.ArgumentParser(description='Validation script for retrieval and generative comparison')
parser.add_argument('--archs', nargs='+', default=['clap', 'slap', 'audioclip'],
                    choices=['clap', 'slap', 'audioclip', 'bart', 'spectnt', 't5', 'autoformer'],
                    help='Architectures to evaluate')
parser.add_argument('--clap_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/CLAP.pth',
                    help='Checkpoint path for CLAP')
parser.add_argument('--slap_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/SLAP.pth',
                    help='Checkpoint path for SLAP')
parser.add_argument('--audioclip_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/AudioCLIP.pth',
                    help='Checkpoint path for AudioCLIP')
parser.add_argument('--bart_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/BART_GEN.pth',
                    help='Checkpoint path for BART generative baseline')
parser.add_argument('--spectnt_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/SpecTNT_GEN.pth',
                    help='Checkpoint path for SpecTNT generative baseline')
parser.add_argument('--t5_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/T5_GEN.pth',
                    help='Checkpoint path for T5 generative baseline')
parser.add_argument('--autoformer_path', type=str, default='/data/dengjunyu/work/LightMuse/checkpoints/Autoformer_GEN.pth',
                    help='Checkpoint path for Autoformer generative baseline')
parser.add_argument('--gen_max_tokens', type=int, default=256, help='Max generated token length')
parser.add_argument('--value_bins', type=int, default=256, help='Value quantization bins for tokenization')
parser.add_argument('--audio_path', type=str, default='data/val/audio', help='Path to validation audio directory')
parser.add_argument('--cue_path', type=str, default='data/val/cue_aligned', help='Path to validation cue_aligned directory')
parser.add_argument('--gen_fld_encoder', type=str, default='clap', choices=['clap', 'slap', 'audioclip'],
                    help='Cue encoder used for FLD in generative baselines (to match original retrieval-style metric space)')
parser.add_argument('--gen_fld_encoder_ckpt', type=str, default='',
                    help='Optional checkpoint path for gen_fld_encoder; if empty, uses corresponding --clap_path/--slap_path/--audioclip_path')
parser.add_argument('--metrics_out', type=str, default='all_outputs/val_retrieval_metrics.json',
                    help='Path to save evaluation summary json')
args = parser.parse_args()

embedding = Embedding()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
audio_path = args.audio_path if os.path.isabs(args.audio_path) else os.path.join(current_dir, args.audio_path)
cue_path = args.cue_path if os.path.isabs(args.cue_path) else os.path.join(current_dir, args.cue_path)

ckpt_map = {
    'clap': args.clap_path,
    'slap': args.slap_path,
    'audioclip': args.audioclip_path,
    'bart': args.bart_path,
    'spectnt': args.spectnt_path,
    't5': args.t5_path,
    'autoformer': args.autoformer_path,
}

tokenizer = CueTokenizer(value_bins=args.value_bins)


def safe_float(v):
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except Exception:
        return 0.0


def cue_item_to_entries(cue_item):
    entries = []
    cue_datas = cue_item.get('CueDatas') if isinstance(cue_item, dict) else None
    if not isinstance(cue_datas, list):
        return entries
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
        entries.append([fixture_id, attr_idx, value])
    return entries


def build_model(arch):
    if arch == 'clap':
        return CLAP(input_dim=2, shared_dim=128).to(device)
    if arch == 'slap':
        return SLAP(input_dim=2, shared_dim=128, num_heads=4).to(device)
    if arch == 'audioclip':
        return AudioCLIP(input_dim=2, shared_dim=128).to(device)
    if arch in generative_archs:
        return build_generative_model(arch, vocab_size=tokenizer.vocab_size, audio_dim=128).to(device)
    raise ValueError(f'Unsupported arch: {arch}')


def resolve_ckpt_path(path_str):
    if os.path.isabs(path_str):
        return path_str
    return os.path.join(current_dir, path_str)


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
    raise ValueError(f'Unsupported arch for retrieval encoding: {arch}')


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
    raise ValueError(f'Unsupported arch for retrieval cue encoding: {arch}')


def retrieve_top_k_cues(model, arch, audio_waveform, cue_corpus, k=1):
    music_feature = encode_audio(model, arch, audio_waveform)
    cue_features = encode_cue(model, arch, cue_corpus)
    similarity = torch.matmul(music_feature, cue_features.T)
    _, top_k_indices = torch.topk(similarity, k=k)
    return top_k_indices.tolist()[0]


def retrieve_ranked_cues(model, arch, audio_waveform, cue_corpus):
    music_feature = encode_audio(model, arch, audio_waveform)
    cue_features = encode_cue(model, arch, cue_corpus)
    similarity = torch.matmul(music_feature, cue_features.T)
    ranked_indices = torch.argsort(similarity, dim=1, descending=True)
    return ranked_indices.tolist()[0]


def to_padded_feature_matrix(feature_pairs):
    cue_feature = []
    for pair in feature_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        try:
            attr_idx = int(pair[0])
        except Exception:
            continue
        try:
            value = float(pair[1])
        except Exception:
            value = 0.0
        cue_feature.append([attr_idx, value])

    if len(cue_feature) < max_len:
        cue_feature.extend([[0, 0.0]] * (max_len - len(cue_feature)))
    else:
        cue_feature = cue_feature[:max_len]
    return cue_feature


def evaluate_architecture(arch):
    ckpt_path = ckpt_map[arch]
    print(f"\n===== Evaluating {arch.upper()} =====")
    print(f"Checkpoint: {ckpt_path}")

    model = build_model(arch)
    state = torch.load(ckpt_path, map_location=device)
    if arch == 'audioclip':
        load_res = model.load_state_dict(state, strict=False)
        missing = getattr(load_res, 'missing_keys', [])
        unexpected = getattr(load_res, 'unexpected_keys', [])
        if missing or unexpected:
            print(f"AUDIOCLIP state_dict compatibility | missing: {missing} | unexpected: {unexpected}")
    else:
        model.load_state_dict(state)
    model.eval()

    fld_eval_model = None
    fld_eval_arch = None
    if arch in generative_archs:
        fld_eval_arch = args.gen_fld_encoder
        if args.gen_fld_encoder_ckpt:
            fld_eval_ckpt = resolve_ckpt_path(args.gen_fld_encoder_ckpt)
        else:
            fld_eval_ckpt = ckpt_map[fld_eval_arch]
        print(f"Generative FLD encoder: {fld_eval_arch.upper()} | ckpt: {fld_eval_ckpt}")
        fld_eval_model = build_model(fld_eval_arch)
        fld_eval_state = torch.load(fld_eval_ckpt, map_location=device)
        fld_eval_model.load_state_dict(fld_eval_state)
        fld_eval_model.eval()

    fld_scores = []
    retrieval_metrics = {
        'precision_at_k': [],
        'precision_at_5': [],
        'recall_at_k': [],
        'f1_at_k': [],
        'hit_at_k': [],
        'mrr': [],
        'ap': [],
        'ndcg_at_k': [],
        'coverage': [],
    }

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    for item in os.listdir(audio_path):
        filename = item[:-4]
        ap = AudioProcessing(audio_path)
        if not (item.endswith('.wav') or item.endswith('.mp3')):
            continue
        audio_file = os.path.join(audio_path, item)
        if not os.path.isfile(audio_file):
            print(f"Skipping invalid audio file: {audio_file}")
            continue

        try:
            audio_feature = ap.to_mel(item)
        except Exception as e:
            print(f"Skipping unreadable audio file {audio_file}: {e}")
            continue
        vgg = VGG()
        vgg_feature = vgg(audio_feature.to(torch.device("cpu"))).to(device)

        cue_file = os.path.join(cue_path, filename + ".json")
        with open(cue_file, "r", encoding="utf-8") as f:
            all_cue = json.load(f)

        timelist = []
        for cue_item in all_cue:
            if isinstance(cue_item, dict) and cue_item.get('time') is not None:
                timelist.append(cue_item.get('time'))

        true_cue_embedding = []

        audiodata = []
        for my_time in timelist:
            my_time = float(my_time) / 30 / 0.96
            if my_time > len(vgg_feature):
                continue
            audiodata.append(vgg_feature[int(my_time)].detach().unsqueeze(0))

        for cue_item in all_cue:
            cue_entries = cue_item_to_entries(cue_item)
            cuedata_feature = [[entry[1], entry[2]] for entry in cue_entries]
            if len(cuedata_feature) < max_len:
                cuedata_feature.extend([[0, 0]] * (max_len - len(cuedata_feature)))
            else:
                cuedata_feature = cuedata_feature[:max_len]
            true_cue_embedding.append(cuedata_feature)

        if len(audiodata) == 0:
            continue
        audiodata = torch.cat(audiodata, dim=0).to(device)

        mode_tag = f"compare_{arch}"
        cue_output_dir = os.path.join(f"./outputs_{mode_tag}", "cue")
        os.makedirs(cue_output_dir, exist_ok=True)
        timecode_output_dir = os.path.join(f"./outputs_{mode_tag}", "timecode")
        os.makedirs(timecode_output_dir, exist_ok=True)

        if arch in generative_archs:
            with torch.no_grad():
                gen_ids = model.generate(
                    audiodata,
                    bos_token_id=tokenizer.bos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    max_length=args.gen_max_tokens,
                )

            final_cue = []
            pred_embed_seq = []
            for i in range(gen_ids.shape[0]):
                ids = gen_ids[i].detach().cpu().tolist()
                cue_entries = tokenizer.decode_cue_entries(ids, max_entries=max_len)
                cue_datas = tokenizer.cue_entries_to_cuedatas(cue_entries)
                final_cue.append({
                    "number": i + 1,
                    "CueDatas": cue_datas,
                })
                feature_pairs = [[entry[1], entry[2]] for entry in cue_entries]
                padded = to_padded_feature_matrix(feature_pairs)
                pred_embed_seq.append(padded)

            if len(pred_embed_seq) == 0 or len(true_cue_embedding) == 0:
                continue

            true_seq = torch.tensor(true_cue_embedding, dtype=torch.float32).to(device)
            pred_seq = torch.tensor(pred_embed_seq, dtype=torch.float32).to(device)

            min_n = min(true_seq.shape[0], pred_seq.shape[0])
            if min_n < 2:
                continue

            with torch.no_grad():
                true_encoded = encode_cue(fld_eval_model, fld_eval_arch, true_seq[:min_n])
                pred_encoded = encode_cue(fld_eval_model, fld_eval_arch, pred_seq[:min_n])

            fld = calculate_fid_from_features(true_encoded, pred_encoded)
            fld_scores.append(float(fld))

            cue_out_path = os.path.join(cue_output_dir, f"{filename}.json")
            with open(cue_out_path, "w", encoding="utf-8") as f:
                json.dump(final_cue[:min_n], f, indent=4, ensure_ascii=False)

            final_timecode = []
            for i, time1 in enumerate(timelist[:min_n]):
                final_timecode.append({"time": time1, "cue": [1, 1, i + 1]})

            time_out_path = os.path.join(timecode_output_dir, f"{filename}.json")
            with open(time_out_path, "w", encoding="utf-8") as f:
                json.dump(final_timecode, f, indent=4, ensure_ascii=False)

            continue

        metadata = []
        for i in range(len(vgg_feature)):
            count = sum(1.0 for my_time in timelist if i <= float(my_time) / 30 / 0.96 < i + 1)
            metadata.append(count)

        true_cue_embedding = torch.tensor(true_cue_embedding, dtype=torch.float).to(device)

        start_idx = 0
        gt_cursor = 0
        final_cue_idx = []
        selected_cues_with_length = []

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

                gt_indices = list(range(gt_cursor, min(gt_cursor + count, len(all_cue))))
                gt_cursor += count
                gt_set = set(gt_indices)
                pred_list = selected_cues

                if len(pred_list) > 0 and len(gt_set) > 0:
                    hit_count = sum(1 for x in pred_list if x in gt_set)
                    precision = hit_count / len(pred_list)
                    recall = hit_count / len(gt_set)
                    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
                    hit = 1.0 if hit_count > 0 else 0.0

                    p5_k = min(5, len(all_cue))
                    pred_top5 = retrieve_top_k_cues(model, arch, data, true_cue_embedding, k=p5_k)
                    p5_hit_count = sum(1 for x in pred_top5 if x in gt_set)
                    precision_at_5 = p5_hit_count / p5_k if p5_k > 0 else 0.0

                    ranked_all = retrieve_ranked_cues(model, arch, data, true_cue_embedding)
                    num_relevant = len(gt_set)
                    tp = 0
                    precision_sum = 0.0
                    for rank, idx in enumerate(ranked_all, start=1):
                        if idx in gt_set:
                            tp += 1
                            precision_sum += tp / rank
                    ap = precision_sum / num_relevant if num_relevant > 0 else 0.0

                    rr = 0.0
                    for rank, idx in enumerate(pred_list, start=1):
                        if idx in gt_set:
                            rr = 1.0 / rank
                            break

                    dcg = 0.0
                    for rank, idx in enumerate(pred_list, start=1):
                        rel = 1.0 if idx in gt_set else 0.0
                        if rel > 0:
                            dcg += rel / math.log2(rank + 1)
                    ideal_hits = min(len(gt_set), len(pred_list))
                    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
                    ndcg = (dcg / idcg) if idcg > 0 else 0.0

                    retrieval_metrics['precision_at_k'].append(float(precision))
                    retrieval_metrics['precision_at_5'].append(float(precision_at_5))
                    retrieval_metrics['recall_at_k'].append(float(recall))
                    retrieval_metrics['f1_at_k'].append(float(f1))
                    retrieval_metrics['hit_at_k'].append(float(hit))
                    retrieval_metrics['mrr'].append(float(rr))
                    retrieval_metrics['ap'].append(float(ap))
                    retrieval_metrics['ndcg_at_k'].append(float(ndcg))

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
        if len(all_cue) > 0:
            retrieval_metrics['coverage'].append(float(len(set(final_cue_idx)) / len(all_cue)))

        output_path = os.path.join(cue_output_dir, f"{filename}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_cue, f, indent=4, ensure_ascii=False)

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

    def safe_avg(vals):
        return float(sum(vals) / len(vals)) if len(vals) > 0 else None

    retrieval_summary = None
    if arch not in generative_archs:
        retrieval_summary = {
            'precision_at_k': safe_avg(retrieval_metrics['precision_at_k']),
            'precision_at_5': safe_avg(retrieval_metrics['precision_at_5']),
            'recall_at_k': safe_avg(retrieval_metrics['recall_at_k']),
            'f1_at_k': safe_avg(retrieval_metrics['f1_at_k']),
            'hit_at_k': safe_avg(retrieval_metrics['hit_at_k']),
            'mrr': safe_avg(retrieval_metrics['mrr']),
            'mAP': safe_avg(retrieval_metrics['ap']),
            'ndcg_at_k': safe_avg(retrieval_metrics['ndcg_at_k']),
            'coverage': safe_avg(retrieval_metrics['coverage']),
        }

    print(f"{arch.upper()} Average FLD: {avg_fld}")
    print(f"{arch.upper()} Average inference time per file: {avg_time:.4f}s")
    if retrieval_summary is not None:
        print(
            f"{arch.upper()} Retrieval Metrics | "
            f"P@k: {retrieval_summary['precision_at_k']:.4f} | "
            f"P@5: {retrieval_summary['precision_at_5']:.4f} | "
            f"R@k: {retrieval_summary['recall_at_k']:.4f} | "
            f"F1@k: {retrieval_summary['f1_at_k']:.4f} | "
            f"Hit@k: {retrieval_summary['hit_at_k']:.4f} | "
            f"MRR: {retrieval_summary['mrr']:.4f} | "
            f"mAP: {retrieval_summary['mAP']:.4f} | "
            f"nDCG@k: {retrieval_summary['ndcg_at_k']:.4f} | "
            f"Coverage: {retrieval_summary['coverage']:.4f}"
        )

    return {
        'arch': arch,
        'avg_fld': avg_fld,
        'num_samples': len(fld_scores),
        'inference_time': inference_time,
        'retrieval_metrics': retrieval_summary,
    }


def main():
    results = []
    for arch in args.archs:
        results.append(evaluate_architecture(arch))

    print("\n===== Summary (Average FLD) =====")
    for result in results:
        fld_text = f"{result['avg_fld']:.6f}" if result['avg_fld'] != float('inf') else 'N/A'
        base = f"{result['arch'].upper():<12} | Avg FLD: {fld_text:<12} | Samples: {result['num_samples']}"
        rm = result.get('retrieval_metrics')
        if rm is None:
            print(base)
        else:
            print(
                base +
                f" | P@k: {rm['precision_at_k']:.4f}" +
                f" | P@5: {rm['precision_at_5']:.4f}" +
                f" | R@k: {rm['recall_at_k']:.4f}" +
                f" | F1@k: {rm['f1_at_k']:.4f}" +
                f" | Hit@k: {rm['hit_at_k']:.4f}" +
                f" | MRR: {rm['mrr']:.4f}" +
                f" | mAP: {rm['mAP']:.4f}" +
                f" | nDCG@k: {rm['ndcg_at_k']:.4f}" +
                f" | Cov: {rm['coverage']:.4f}"
            )

    metrics_out_path = resolve_ckpt_path(args.metrics_out)
    metrics_out_dir = os.path.dirname(metrics_out_path)
    if metrics_out_dir:
        os.makedirs(metrics_out_dir, exist_ok=True)
    with open(metrics_out_path, 'w', encoding='utf-8') as f:
        json.dump({'results': results}, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics summary to: {metrics_out_path}")


if __name__ == '__main__':
    main()
