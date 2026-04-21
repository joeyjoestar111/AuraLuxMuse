import torch

from utils.embedding import attribute_name_map


class CueTokenizer:
    def __init__(self, value_bins=256):
        self.value_bins = int(value_bins)
        self._attr_count = max(attribute_name_map.values()) + 1
        self._inv_attr = {v: k for k, v in attribute_name_map.items()}

        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3

        self._fix_start = 4
        self._fix_size = 1024
        self._attr_start = self._fix_start + self._fix_size
        self._attr_size = self._attr_count
        self._val_start = self._attr_start + self._attr_size
        self._val_size = self.value_bins

        self.vocab_size = self._val_start + self._val_size

    def _clip_fixture(self, fixture_id):
        try:
            v = int(fixture_id)
        except Exception:
            v = 1
        if v < 0:
            v = 0
        if v >= self._fix_size:
            v = self._fix_size - 1
        return v

    def _clip_attr(self, attr_idx):
        try:
            v = int(attr_idx)
        except Exception:
            v = 0
        if v < 0:
            v = 0
        if v >= self._attr_size:
            v = self._attr_size - 1
        return v

    def _quantize_value(self, value):
        try:
            x = float(value)
        except Exception:
            x = 0.0
        x = max(0.0, min(1.0, x))
        q = int(round(x * (self.value_bins - 1)))
        return max(0, min(self.value_bins - 1, q))

    def _dequantize_value(self, q):
        q = max(0, min(self.value_bins - 1, int(q)))
        if self.value_bins <= 1:
            return 0.0
        return float(q) / float(self.value_bins - 1)

    def encode_cue_entries(self, cue_entries, max_tokens=256):
        max_tokens = max(3, int(max_tokens))
        tokens = [self.bos_token_id]
        budget = max_tokens - 1

        for entry in cue_entries:
            if budget < 4:
                break
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            fixture_id, attr_idx, value = entry[0], entry[1], entry[2]
            f = self._clip_fixture(fixture_id)
            a = self._clip_attr(attr_idx)
            v = self._quantize_value(value)
            tokens.append(self._fix_start + f)
            tokens.append(self._attr_start + a)
            tokens.append(self._val_start + v)
            budget -= 3

        tokens.append(self.eos_token_id)
        return torch.tensor(tokens, dtype=torch.long)

    def pad_batch(self, token_tensors, max_length=256):
        max_length = max(4, int(max_length))
        out = torch.full((len(token_tensors), max_length), self.pad_token_id, dtype=torch.long)
        for i, t in enumerate(token_tensors):
            seq = t.tolist() if isinstance(t, torch.Tensor) else list(t)
            if len(seq) > max_length:
                seq = seq[:max_length]
                seq[-1] = self.eos_token_id
            out[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return out

    def decode_cue_entries(self, token_ids, max_entries=512):
        entries = []
        cur = []
        for tok in token_ids:
            if tok == self.eos_token_id:
                break
            if tok in (self.pad_token_id, self.bos_token_id, self.unk_token_id):
                continue
            cur.append(int(tok))
            if len(cur) == 3:
                t_fix, t_attr, t_val = cur
                cur = []

                if not (self._fix_start <= t_fix < self._fix_start + self._fix_size):
                    continue
                if not (self._attr_start <= t_attr < self._attr_start + self._attr_size):
                    continue
                if not (self._val_start <= t_val < self._val_start + self._val_size):
                    continue

                fixture_id = t_fix - self._fix_start
                attr_idx = t_attr - self._attr_start
                value_bin = t_val - self._val_start
                value = self._dequantize_value(value_bin)
                entries.append([fixture_id, attr_idx, value])
                if len(entries) >= int(max_entries):
                    break
        return entries

    def cue_entries_to_cuedatas(self, cue_entries):
        cue_datas = []
        for entry in cue_entries:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            fixture_id, attr_idx, value = entry[0], entry[1], entry[2]
            try:
                attr_idx = int(attr_idx)
            except Exception:
                continue
            name = self._inv_attr.get(attr_idx)
            if name is None:
                continue
            cue_datas.append(
                {
                    "fixture_id": int(fixture_id),
                    "attribute_name": name,
                    "value": float(value),
                }
            )
        return cue_datas
