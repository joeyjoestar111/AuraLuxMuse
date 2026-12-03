"""Cue corpus utilities for inference.

Handles:
 - Loading the full cue_corpus.json with progress (large file, streamed parse).
 - Optionally restricting the corpus to a single show by rebuilding from
   timecode/{show}.json + cue_sequence/{show}_{seq}.json.
 - Tokenizing each cue into a fixed-length [max_len, 2] attribute/value matrix.
 - Batched encoding through the LAMP lighting encoder with optional PAMoE
   gating, with automatic batch-size backoff on CUDA OOM.
"""

import json
import os
import sys
from json.decoder import JSONDecoder

import torch

from utils.embedding import attribute_name_map


def _progress_bar(label: str, pct: float, width: int = 30):
    filled = int(width * pct)
    bar = '[' + '#' * filled + '-' * (width - filled) + f'] {pct * 100:6.2f}%'
    sys.stdout.write(f'\r{label} ' + bar)
    sys.stdout.flush()


def load_cue_corpus(path: str) -> list:
    """Stream-read and stream-parse a large JSON array with progress bars."""
    total_size = os.path.getsize(path)
    chunks = []
    read_bytes = 0
    with open(path, 'rb') as f:
        while True:
            data = f.read(1024 * 1024)
            if not data:
                break
            chunks.append(data)
            read_bytes += len(data)
            _progress_bar('Reading cue corpus', read_bytes / max(1, total_size))
    sys.stdout.write('\n')
    text = b''.join(chunks).decode('utf-8').lstrip()

    if not text or text[0] != '[':
        result = json.loads(text)
        if not isinstance(result, list):
            raise ValueError('cue_corpus.json format error: expected a list of cues')
        return result

    decoder = JSONDecoder()
    idx = 1
    n = len(text)
    corpus = []
    while True:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n or text[idx] == ']':
            break
        obj, idx = decoder.raw_decode(text, idx)
        corpus.append(obj)
        while idx < n and text[idx].isspace():
            idx += 1
        if idx < n and text[idx] == ',':
            idx += 1
        _progress_bar('Parsing cue corpus', min(1.0, idx / max(1, n)))
    sys.stdout.write('\n')
    return corpus


def build_corpus_for_show(show_name: str, data_root: str) -> list:
    """Rebuild corpus for a single show from timecode + cue_sequence."""
    timecode_file = os.path.join(data_root, 'timecode', f'{show_name}.json')
    cue_seq_dir = os.path.join(data_root, 'cue_sequence')
    if not os.path.isfile(timecode_file):
        print(f"Warning: timecode file not found for show {show_name}: {timecode_file}")
        return []
    try:
        with open(timecode_file, 'r', encoding='utf-8') as f:
            timecodes = json.load(f)
    except Exception as e:
        print(f"Warning: failed to read timecode for {show_name}: {e}")
        return []

    corpus = []
    for tc in timecodes:
        subtrack = tc.get('Subtrack')
        if not isinstance(subtrack, list):
            continue
        for st in subtrack:
            event = st.get('Event')
            if not isinstance(event, list):
                continue
            for ev in event:
                cue_list = ev.get('cue') if isinstance(ev, dict) else None
                if not (isinstance(cue_list, list) and len(cue_list) >= 2):
                    continue
                cue_sequence = str(cue_list[-2])
                specific_cue = cue_list[-1]

                seq_file = os.path.join(cue_seq_dir, f"{show_name}_{cue_sequence}.json")
                if not os.path.exists(seq_file):
                    seq_file = os.path.join(cue_seq_dir, f"{show_name}_0.json")
                    if not os.path.exists(seq_file):
                        continue
                try:
                    with open(seq_file, 'r', encoding='utf-8') as f:
                        seq_json = json.load(f)
                except Exception:
                    continue

                for c in seq_json:
                    if not (isinstance(c, list) and len(c) > 0 and isinstance(c[0], dict)):
                        continue
                    num_root = c[0].get('Number', {})
                    target_num = num_root.get('number') if isinstance(num_root, dict) else None
                    if target_num != specific_cue:
                        continue
                    cuedatas = c[0].get('CueDatas')
                    if not isinstance(cuedatas, list):
                        break
                    cuedatas = [cd for cd in cuedatas
                                if cd.get('fixture_id') is not None and cd.get('attribute_name') is not None]
                    if cuedatas:
                        corpus.append({'number': specific_cue, 'CueDatas': cuedatas, 'show': show_name})
                    break
    return corpus


def _timecode_cue_refs(timecodes: list):
    """Yield (sequence, cue number) for every Goto event, in timecode order."""
    for tc in timecodes:
        subtrack = tc.get('Subtrack') if isinstance(tc, dict) else None
        if not isinstance(subtrack, list):
            continue
        for st in subtrack:
            event = st.get('Event') if isinstance(st, dict) else None
            if not isinstance(event, list):
                continue
            for ev in event:
                cue_list = ev.get('cue') if isinstance(ev, dict) else None
                if isinstance(cue_list, list) and len(cue_list) >= 2:
                    yield str(cue_list[-2]), cue_list[-1]


def _index_sequence_file(path: str) -> dict:
    """cue number -> valid CueDatas for one cue_sequence/<show>_<seq>.json."""
    with open(path, 'r', encoding='utf-8') as f:
        seq_json = json.load(f)
    index = {}
    for c in seq_json:
        if not (isinstance(c, list) and len(c) > 0 and isinstance(c[0], dict)):
            continue
        num_root = c[0].get('Number', {})
        num = num_root.get('number') if isinstance(num_root, dict) else None
        if num is None or num in index:
            continue
        cuedatas = c[0].get('CueDatas')
        if isinstance(cuedatas, list):
            index[num] = [cd for cd in cuedatas
                          if cd.get('fixture_id') is not None and cd.get('attribute_name') is not None]
    return index


def _content_key(cuedatas: list) -> str:
    """Hash of a cue's lighting state (per (fixture, attribute, multipart) last wins)."""
    import hashlib
    state = {}
    for cd in cuedatas:
        state[(str(cd.get('fixture_id')), str(cd.get('attribute_name')),
               str(cd.get('value_multipart_index')))] = cd.get('value')
    blob = json.dumps(sorted(state.items(), key=str), ensure_ascii=False)
    return hashlib.md5(blob.encode('utf-8')).hexdigest()


def _resolve_sequence(show: str, seq: str, nums: set, cue_seq_dir: str, seq_index: dict) -> str:
    """Pick the cue_sequence file a timecode sequence reference points to.

    The exports disagree on how the Event's sequence number maps to
    <show>_<idx>.json: as-is (get_cue_corpus.py), minus one (MA2 1-based pool
    numbers), or a single exported Sequ at index 0. Choose the candidate in
    which most referenced cue numbers exist; ties keep the order
    as-is -> minus one -> 0, i.e. the original corpus convention first.
    """
    cands = [seq]
    if seq.isdigit() and int(seq) > 0:
        cands.append(str(int(seq) - 1))
    cands.append('0')
    best, best_hits = None, -1
    for c in dict.fromkeys(cands):
        path = os.path.join(cue_seq_dir, f'{show}_{c}.json')
        if not os.path.exists(path):
            continue
        if c not in seq_index:
            try:
                seq_index[c] = _index_sequence_file(path)
            except Exception:
                seq_index[c] = {}
        hits = len(nums & set(seq_index[c]))
        if hits > best_hits:
            best, best_hits = c, hits
    return best


ALIGNED_SOURCES = ('train/cue_aligned', 'val/cue_aligned', 'cue_aligned')


def build_full_corpus(data_root: str, exclude_shows=(), cache_path: str = '') -> list:
    """Show-tagged cue corpus over every lighting program in the dataset.

    Sources (test has audio only, no lighting programs):
      1. timecode/*.json + cue_sequence/*.json - every cue referenced by a
         timecode event, sequence file resolved per reference (_resolve_sequence)
      2. train/cue_aligned, val/cue_aligned, cue_aligned - earlier alignments
         (align_cue.py, position-based) that hold programs missing from 1
         (jueai, wangfei, ...) and cues resolved differently
    Items are de-duplicated by lighting content; utils/get_cue_corpus.py wrote
    each cue once per later event of its subtrack (84,854 entries, ~1.8k distinct).
    Items: {'number', 'CueDatas', 'show', 'seq', 'source', 'aliases'}.
    """
    import pickle
    corpus = None
    if cache_path and os.path.isfile(cache_path):
        with open(cache_path, 'rb') as f:
            corpus = pickle.load(f)
        print(f"Loaded full corpus cache: {cache_path} ({len(corpus)} items)")
    if corpus is None:
        by_key = {}
        corpus = []

        def add(item):
            key = _content_key(item['CueDatas'])
            if key in by_key:
                prev = by_key[key]
                alias = f"{item['show']}:{item['source']}"
                if alias not in prev['aliases']:
                    prev['aliases'].append(alias)
                return
            item['aliases'] = [f"{item['show']}:{item['source']}"]
            by_key[key] = item
            corpus.append(item)

        timecode_dir = os.path.join(data_root, 'timecode')
        cue_seq_dir = os.path.join(data_root, 'cue_sequence')
        shows = sorted(f[:-5] for f in os.listdir(timecode_dir) if f.endswith('.json'))
        for si, show in enumerate(shows):
            try:
                with open(os.path.join(timecode_dir, f'{show}.json'), 'r', encoding='utf-8') as f:
                    timecodes = json.load(f)
            except Exception as e:
                print(f"Warning: failed to read timecode for {show}: {e}")
                continue
            refs = list(dict.fromkeys(_timecode_cue_refs(timecodes)))
            nums_by_seq = {}
            for seq, num in refs:
                nums_by_seq.setdefault(seq, set()).add(num)
            seq_index = {}
            resolved = {seq: _resolve_sequence(show, seq, nums, cue_seq_dir, seq_index)
                        for seq, nums in nums_by_seq.items()}
            for seq, num in refs:
                file_seq = resolved[seq]
                cuedatas = seq_index.get(file_seq, {}).get(num) if file_seq is not None else None
                if cuedatas:
                    add({'number': num, 'CueDatas': cuedatas, 'show': show, 'seq': file_seq,
                         'source': 'timecode+cue_sequence'})
            _progress_bar(f'Building corpus ({show})', (si + 1) / len(shows))
        sys.stdout.write('\n')

        for rel in ALIGNED_SOURCES:
            src_dir = os.path.join(data_root, rel)
            if not os.path.isdir(src_dir):
                continue
            for fname in sorted(os.listdir(src_dir)):
                if not fname.endswith('.json'):
                    continue
                with open(os.path.join(src_dir, fname), 'r', encoding='utf-8') as f:
                    items = json.load(f)
                for it in items:
                    cds = it.get('CueDatas') if isinstance(it, dict) else None
                    if not isinstance(cds, list):
                        continue
                    cds = [cd for cd in cds
                           if cd.get('fixture_id') is not None and cd.get('attribute_name') is not None]
                    if cds:
                        add({'number': it.get('number'), 'CueDatas': cds, 'show': fname[:-5],
                             'seq': '', 'source': rel})

        counts = {}
        for it in corpus:
            counts[it['source']] = counts.get(it['source'], 0) + 1
        print(f"Full corpus: {len(corpus)} distinct cues from {len({c['show'] for c in corpus})} shows; "
              f"first seen in {counts}")
        if cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump(corpus, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Saved full corpus cache: {cache_path} ({len(corpus)} items)")
    exclude = set(exclude_shows or ())
    if exclude:
        def excluded(it):
            names = {it['show']} | {a.split(':', 1)[0] for a in it.get('aliases', [])}
            return any(n in exclude or n.split('_')[0] in exclude for n in names)
        corpus = [c for c in corpus if not excluded(c)]
        print(f"Excluded shows {sorted(exclude)} (incl. aliases such as <show>_<genre>): {len(corpus)} items remain")
    return corpus


def cues_to_features(cue_corpus: list, max_len: int = 512) -> list:
    """Map each corpus item to a [max_len, 2] (attribute_idx, value) matrix."""
    features = []
    for item in cue_corpus:
        group = []
        cuedatas = item.get('CueDatas') if isinstance(item, dict) else None
        if isinstance(cuedatas, list):
            for cue in cuedatas:
                attribute_index = attribute_name_map.get(cue.get('attribute_name'), -1)
                if attribute_index == -1:
                    continue
                try:
                    value = float(cue.get('value', 0))
                except (TypeError, ValueError):
                    value = 0.0
                group.append([attribute_index, value])
        if len(group) < max_len:
            group.extend([[0, 0]] * (max_len - len(group)))
        else:
            group = group[:max_len]
        features.append(group)
    return features


def encode_corpus_batched(corpus_features, model, device, init_batch_size=8,
                          use_pamoe=False, preference_vector=None):
    """Encode corpus features through model.lighting_encoder (+ optional PAMoE), pooling via mean."""
    if not corpus_features:
        return None

    pooled_list = []
    bs = max(1, init_batch_size)
    n = len(corpus_features)
    start = 0
    while start < n:
        end = min(start + bs, n)
        batch = torch.tensor(corpus_features[start:end], dtype=torch.float32, device=device)
        try:
            with torch.no_grad():
                ctx = torch.cuda.amp.autocast() if device.type == 'cuda' else _nullctx()
                with ctx:
                    encoded = model.lighting_encoder(batch)
                if use_pamoe and hasattr(model, 'pamoe'):
                    if preference_vector is None:
                        encoded = model.pamoe(encoded)
                    else:
                        pref = preference_vector.to(device)
                        if pref.dim() == 1:
                            pref = pref.unsqueeze(0)
                        pref = pref.repeat(encoded.shape[0], 1)
                        encoded = model.pamoe(encoded, pref)
                pooled_list.append(encoded.mean(dim=1).detach())
            start = end
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            print(f"CUDA OOM; reducing batch size to {bs} and retrying...")

    return torch.cat(pooled_list, dim=0)


class _nullctx:
    def __enter__(self): return None
    def __exit__(self, *args): return False
