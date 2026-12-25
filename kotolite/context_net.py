"""
KotoContextNet (v3 Release Architecture):
Lightweight (~20MB FP32 / ~5MB INT8) BERT-free Japanese prosody & context encoder.
Replaces the 1.26GB DeBERTa-v2-large-japanese-char-wwm model inside Style-Bert-VITS2 (JP-Extra).

Key architectural components:
- Factorized Character Embedding (ALBERT, ICLR 2020): 6,000-char fixed release vocab -> 64 -> 384
- Implicit-to-Explicit Character Boundary Embedding (zero extra ONNX input; skips interleaved blanks)
- Dual-Branch Gated Fusion of (Phoneme + Pitch-Accent Tone) and (Character + Boundary) (GMU, 2017)
- 2x ConvNeXtV2 blocks with Global Response Normalization (GRN, Woo et al. 2023 / APNet2 2024)
- 3-layer BiGRU + 1-layer RoPE Self-Attention (RoFormer, 2021) + SwiGLU FFN (Shazeer, 2020)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRN1d(nn.Module):
    """Global Response Normalization for 1D sequence features [B, T, C] (pure static ONNX ops)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # L2 norm across sequence axis T -> normalize across channel axis C
        gx = torch.sqrt(torch.sum(x * x, dim=1, keepdim=True) + self.eps)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block1d(nn.Module):
    """ConvNeXtV2 1D block with depthwise conv, LayerNorm, GELU, and GRN."""

    def __init__(self, dim: int = 384, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, dim)
        self.grn = GRN1d(dim)
        self.pwconv2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, D]
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = F.gelu(self.pwconv1(h))
        if mask is not None:
            h = h * mask.unsqueeze(-1)
        h = self.grn(h)
        h = self.drop(self.pwconv2(h))
        out = x + h
        if mask is not None:
            out = out * mask.unsqueeze(-1)
        return out


def apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embedding (RoPE) to Q and K tensors [B, H, T, Dh]."""
    t = q.shape[2]
    dh = q.shape[3]
    half = dh // 2
    freqs = torch.exp(
        torch.arange(0, half, device=q.device, dtype=torch.float32) * (-math.log(10000.0) / half)
    )
    pos = torch.arange(t, device=q.device, dtype=torch.float32)
    angles = pos.unsqueeze(1) * freqs.unsqueeze(0)  # [T, half]
    cos = angles.cos().unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin = angles.sin().unsqueeze(0).unsqueeze(0).to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return _rot(q), _rot(k)


class RoPESwiGLUBlock(nn.Module):
    """Single-layer Transformer block with RoPE Self-Attention and SwiGLU FFN (ONNX-friendly)."""

    def __init__(self, d_model: int = 384, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        ff_dim = int(d_model * 2.5)
        self.w_gate = nn.Linear(d_model, ff_dim, bias=False)
        self.w_val = nn.Linear(d_model, ff_dim, bias=False)
        self.w_out = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = apply_rope(q, k)

        scale = 1.0 / math.sqrt(self.dh)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        if mask is not None:
            key_mask = (mask == 0).unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(key_mask, -1e4)
        attn = self.drop(F.softmax(attn, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.proj(out))

        h2 = self.norm2(x)
        ff = self.w_out(F.silu(self.w_gate(h2)) * self.w_val(h2))
        x = x + self.drop(ff)
        if mask is not None:
            x = x * mask.unsqueeze(-1)
        return x


class KotoContextNet(nn.Module):
    """
    Outputs [B, T, 192] directly matching Style-Bert-VITS2 enc_p.bert_proj(DeBERTa(text)).
    """

    def __init__(
        self,
        n_vocab: int,
        n_tones: int,
        n_chars: int = 6000,
        char_emb_dim: int = 64,
        d_model: int = 384,
        out_dim: int = 192,
    ):
        super().__init__()
        self.ph_emb = nn.Embedding(n_vocab, d_model, padding_idx=0)
        self.tone_emb = nn.Embedding(n_tones, d_model)
        self.char_emb = nn.Embedding(n_chars, char_emb_dim, padding_idx=0)
        self.char_proj = nn.Linear(char_emb_dim, d_model, bias=False)
        # Explicit Japanese character-onset boundary embedding (computed internally from char_ids)
        self.boundary_emb = nn.Embedding(2, d_model)
        self.fusion_gate = nn.Linear(d_model * 2, d_model)

        self.conv1 = ConvNeXtV2Block1d(dim=d_model, kernel_size=5, dropout=0.1)
        self.conv2 = ConvNeXtV2Block1d(dim=d_model, kernel_size=7, dropout=0.1)
        self.gru = nn.GRU(
            d_model, d_model // 2, num_layers=3, batch_first=True, bidirectional=True, dropout=0.1
        )
        self.attn = RoPESwiGLUBlock(d_model=d_model, n_heads=6, dropout=0.1)
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, out_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        tone: torch.Tensor,
        char_ids: torch.Tensor,
        mask: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h_ph = self.ph_emb(x) + self.tone_emb(tone)

        # Skip interleaved blank=0 tokens (t vs t-2) to mark new character/kanji onset.
        # Pad before slicing so T=1 never produces an empty slice (pure static ONNX ops).
        prev2 = F.pad(char_ids, (2, 0), value=0)[:, :-2]
        is_new_char = ((char_ids != prev2) & (char_ids > 0)).long()
        h_ch = self.char_proj(self.char_emb(char_ids)) + self.boundary_emb(is_new_char)

        g = torch.sigmoid(self.fusion_gate(torch.cat([h_ph, h_ch], dim=-1)))
        h = g * h_ph + (1.0 - g) * h_ch
        if mask is not None:
            h = h * mask.unsqueeze(-1)

        h = self.conv1(h, mask=mask)
        h = self.conv2(h, mask=mask)
        if mask is not None and h.size(0) > 1:
            if lengths is None:
                seq_lengths = mask.sum(dim=1).long().clamp(min=1).cpu()
            else:
                seq_lengths = (lengths if lengths.device.type == "cpu" else lengths.cpu()).long().clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                h, seq_lengths, batch_first=True, enforce_sorted=False
            )
            h_rnn, _ = self.gru(packed)
            h_rnn, _ = nn.utils.rnn.pad_packed_sequence(
                h_rnn, batch_first=True, total_length=h.size(1)
            )
        else:
            h_rnn, _ = self.gru(h)
        h = h + h_rnn
        h = self.attn(h, mask=mask)
        return self.out_proj(self.norm(h))
