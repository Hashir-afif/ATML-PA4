"""KV-cache codec for Task 2 Part C (manual §2 C3-C5): asymmetric group quantization with 64-element groups, an FP16
scale and FP16 offset per group (offset = group minimum; no integer zero-point), round-half-to-even, and physical bit
packing into uint8. Layouts:
  token    groups along the head dimension, separately for each token (token-wise K or V)
  channel  groups of 64 consecutive tokens, separately for each channel (KIVI-style channel-wise K)
Both layouts compress only complete 64-token blocks; the trailing L mod 64 tokens stay FP16 (manual rule, applied to
both layouts). Byte counts are measured from the encoded buffers and must equal the manual's M_b(L) formula.
"""
from __future__ import annotations

import torch

GROUP = 64


def mb_formula(L: int, bits: int, n_layers: int, h_kv: int, d: int) -> int:
    """Manual §2: M_b(L) = 2 n H_kv d_h [ floor(L/64) (64 b / 8 + 4) + 2 (L mod 64) ]."""
    return 2 * n_layers * h_kv * d * ((L // GROUP) * (GROUP * bits // 8 + 4) + 2 * (L % GROUP))


def m16(L: int, n_layers: int, h_kv: int, d: int) -> int:
    return 4 * n_layers * h_kv * d * L


def _pack(q: torch.Tensor, bits: int) -> torch.Tensor:
    per = 8 // bits
    q = q.reshape(*q.shape[:-1], q.shape[-1] // per, per).to(torch.int32)
    shifts = torch.arange(per, device=q.device, dtype=torch.int32) * bits
    return (q << shifts).sum(-1).to(torch.uint8)


def _unpack(p: torch.Tensor, bits: int) -> torch.Tensor:
    per = 8 // bits
    shifts = torch.arange(per, device=p.device, dtype=torch.int32) * bits
    q = (p.to(torch.int32)[..., None] >> shifts) & (2 ** bits - 1)
    return q.reshape(*p.shape[:-1], p.shape[-1] * per).to(torch.uint8)


def encode(x: torch.Tensor, layout: str, bits: int) -> dict:
    """x: (B, H, L, d) FP16 -> packed payload, FP16 scales/offsets, FP16 trailing tokens."""
    B, H, L, d = x.shape
    Lq = (L // GROUP) * GROUP
    main, tail = x[..., :Lq, :], x[..., Lq:, :].contiguous()
    if layout == "token":
        g = main.reshape(B, H, Lq, d // GROUP, GROUP)
    elif layout == "channel":
        g = main.transpose(-1, -2).reshape(B, H, d, Lq // GROUP, GROUP)
    else:
        raise ValueError(layout)
    g = g.float()
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = ((mx - mn) / (2 ** bits - 1)).clamp_min(1e-8).half()
    offset = mn.half()
    q = torch.clamp(torch.round((g - offset.float()) / scale.float()), 0, 2 ** bits - 1).to(torch.uint8)
    return {"payload": _pack(q, bits), "scale": scale, "offset": offset, "tail": tail, "layout": layout, "bits": bits,
            "shape": (B, H, L, d)}


def decode(enc: dict) -> torch.Tensor:
    B, H, L, d = enc["shape"]
    Lq = L - enc["tail"].shape[-2]
    q = _unpack(enc["payload"], enc["bits"]).float()
    g = (q * enc["scale"].float() + enc["offset"].float()).half()
    if enc["layout"] == "token":
        main = g.reshape(B, H, Lq, d)
    else:
        main = g.reshape(B, H, d, Lq).transpose(-1, -2)
    return torch.cat([main, enc["tail"]], dim=-2)


def nbytes(enc: dict) -> int:
    return (enc["payload"].numel() + 2 * enc["scale"].numel() + 2 * enc["offset"].numel()
            + 2 * enc["tail"].numel())


def fake_quant(x: torch.Tensor, layout: str, bits: int) -> tuple[torch.Tensor, int]:
    enc = encode(x, layout, bits)
    return decode(enc), nbytes(enc)
