import torch
import torch.nn as nn
import torch.nn.functional as F


class AudioConditionalGenerator(nn.Module):
    def __init__(self, vocab_size, audio_dim=128, hidden_dim=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)

        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )
        self.token_embed = nn.Embedding(self.vocab_size, hidden_dim)
        self.decoder = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_proj = nn.Linear(hidden_dim, self.vocab_size)

    def _prepare_hidden(self, audio_waveform):
        if audio_waveform.dim() == 3 and audio_waveform.size(1) == 1:
            audio_waveform = audio_waveform[:, 0, :]
        if audio_waveform.dim() > 2:
            audio_waveform = audio_waveform.reshape(audio_waveform.size(0), -1)
        cond = self.audio_proj(audio_waveform)
        h0 = cond.unsqueeze(0).repeat(self.num_layers, 1, 1)
        return h0

    def forward_logits(self, audio_waveform, input_ids):
        hidden = self._prepare_hidden(audio_waveform)
        x = self.token_embed(input_ids)
        out, _ = self.decoder(x, hidden)
        logits = self.output_proj(out)
        return logits

    def forward_loss(self, audio_waveform, target_token_ids, pad_token_id=0):
        if target_token_ids.size(1) < 2:
            return torch.tensor(0.0, device=audio_waveform.device, requires_grad=True)
        dec_in = target_token_ids[:, :-1]
        labels = target_token_ids[:, 1:]
        logits = self.forward_logits(audio_waveform, dec_in)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            ignore_index=int(pad_token_id),
        )
        return loss

    @torch.no_grad()
    def generate(self, audio_waveform, bos_token_id, eos_token_id, pad_token_id, max_length=256):
        bsz = audio_waveform.size(0)
        device = audio_waveform.device

        hidden = self._prepare_hidden(audio_waveform)
        cur = torch.full((bsz, 1), int(bos_token_id), dtype=torch.long, device=device)
        out_tokens = [cur]
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for _ in range(max(1, int(max_length) - 1)):
            emb = self.token_embed(cur)
            step_out, hidden = self.decoder(emb, hidden)
            logits = self.output_proj(step_out[:, -1, :])
            next_tok = torch.argmax(logits, dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, int(pad_token_id)), next_tok)
            out_tokens.append(next_tok.unsqueeze(1))
            finished = finished | (next_tok == int(eos_token_id))
            cur = next_tok.unsqueeze(1)
            if bool(finished.all()):
                break

        result = torch.cat(out_tokens, dim=1)
        if result.size(1) < int(max_length):
            pad = torch.full(
                (bsz, int(max_length) - result.size(1)),
                int(pad_token_id),
                dtype=torch.long,
                device=device,
            )
            result = torch.cat([result, pad], dim=1)
        else:
            result = result[:, : int(max_length)]
        return result


def build_generative_model(arch, vocab_size, audio_dim=128):
    arch = str(arch).lower()
    if arch == "bart":
        return AudioConditionalGenerator(vocab_size=vocab_size, audio_dim=audio_dim, hidden_dim=256, num_layers=2)
    if arch == "spectnt":
        return AudioConditionalGenerator(vocab_size=vocab_size, audio_dim=audio_dim, hidden_dim=320, num_layers=3)
    if arch == "t5":
        return AudioConditionalGenerator(vocab_size=vocab_size, audio_dim=audio_dim, hidden_dim=384, num_layers=3)
    if arch == "autoformer":
        return AudioConditionalGenerator(vocab_size=vocab_size, audio_dim=audio_dim, hidden_dim=448, num_layers=4)
    raise ValueError(f"Unsupported generative arch: {arch}")
