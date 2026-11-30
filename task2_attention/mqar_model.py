"""Small decoder-only Transformer for MQAR (manual §2 Part B): 2 pre-LayerNorm blocks, d_model 128, 4 heads x 32,
4x MLP, learned token embeddings + fixed sinusoidal positions, vocab 256. Only the attention operator changes:

  dense          causal softmax attention (SDPA, is_causal)
  window         causal sliding window, key j in [i-W+1, i]                 (explicit boolean mask, all heads)
  local_dilated  heads 0-1: window of the preceding 64 positions; heads 2-3: offsets {0,4,...,252}  (per-head mask)
  linear_elu1    causal linear attention, phi = ELU + 1 (Katharopoulos et al.); computed in the exactly equivalent
                 masked-quadratic form for training (materialises a T x T mask: reported, not an efficient kernel)
  gated_linear   B3 intervention: linear_elu1 with a learned per-head write gate beta_t = sigmoid(w.x_t + b),
                 S_t = S_{t-1} + beta_t phi(k_t) v_t^T, z_t = z_{t-1} + beta_t phi(k_t); same state size as linear_elu1

Masks are boolean "may attend" tensors; dense masks are a correctness implementation, not a sparse kernel.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6  # linear-attention denominator guard (documented deviation from the bare formula)


def allowed_mask(kind: str, T: int, heads: int, window: int, dil: tuple[int, int, int], device) -> torch.Tensor | None:
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    causal = j <= i
    if kind == "dense":
        return None
    local = causal & (j > i - window)
    if kind == "window":
        return local[None].expand(heads, T, T)
    if kind == "local_dilated":
        start, stop, step = dil
        off = i - j
        dilated = causal & (off % step == 0) & (off >= start) & (off <= stop)
        return torch.stack([local, local, dilated, dilated][:heads])
    raise ValueError(kind)


def sinusoidal(T: int, d: int) -> torch.Tensor:
    pos = torch.arange(T)[:, None].float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Attention(nn.Module):
    def __init__(self, cfg: dict, kind: str):
        super().__init__()
        m = cfg["model"]
        self.kind, self.h, self.d = kind, m["heads"], m["head_dim"]
        self.window = cfg["window"]
        dl = cfg["dilated_offsets"]
        self.dil = (dl["start"], dl["stop"], dl["step"])
        self.qkv = nn.Linear(m["d_model"], 3 * m["d_model"])
        self.out = nn.Linear(m["d_model"], m["d_model"])
        if kind == "gated_linear":
            self.gate = nn.Linear(m["d_model"], self.h)

    def forward(self, x, kind_override: str | None = None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.d).permute(2, 0, 3, 1, 4)
        kind = kind_override or self.kind
        if kind in ("linear_elu1", "gated_linear"):
            fq, fk = F.elu(q) + 1, F.elu(k) + 1
            if kind == "gated_linear":
                fk = fk * torch.sigmoid(self.gate(x)).transpose(1, 2)[..., None]
            a = (fq @ fk.transpose(-1, -2)).tril()
            o = (a @ v) / (a.sum(-1, keepdim=True) + EPS)
        else:
            mask = allowed_mask(kind, T, self.h, self.window, self.dil, x.device)
            if mask is None:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None])
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        d = cfg["model"]["d_model"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(cfg, kind)
        self.mlp = nn.Sequential(nn.Linear(d, cfg["model"]["mlp_mult"] * d), nn.GELU(),
                                 nn.Linear(cfg["model"]["mlp_mult"] * d, d))

    def forward(self, x, kind_override=None):
        x = x + self.attn(self.ln1(x), kind_override)
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, cfg: dict, kind: str):
        super().__init__()
        m = cfg["model"]
        self.emb = nn.Embedding(m["vocab"], m["d_model"])
        self.register_buffer("pos", sinusoidal(m["seq_len"], m["d_model"]), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg, kind) for _ in range(m["layers"])])
        self.ln_f = nn.LayerNorm(m["d_model"])
        self.head = nn.Linear(m["d_model"], m["vocab"])

    def forward(self, tokens, kind_override: str | None = None):
        x = self.emb(tokens) + self.pos[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x, kind_override)
        return self.head(self.ln_f(x))


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
