"""Task 1 building blocks: eligible-matrix enumeration, pruning masks, the shared asymmetric group quantizer with
bit packing, AWQ-style scale search/folding, and packed-storage accounting. Manual §1.

All compression functions return a new FP16 weight (fake-quantized or masked) that is evaluated with ordinary dense
FP16 kernels; packed sizes are computed separately (and verified against real bit packing in tests.py).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch

from common.utils import ROOT, load_config, records, rel

PROJ_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
PROJ_MLP = ("gate_proj", "up_proj", "down_proj")
PROJS = PROJ_ATTN + PROJ_MLP
CALIB_DIR = rel("checkpoints/task1/calib")
AWQ_DIR = rel("checkpoints/task1/awq")


# ------------------------------------------------------------------------------------------------- model + data
def cfg_and_model(config: str, device: str = "cuda"):
    from common.qwen import load_model, load_tokenizer

    cfg = load_config(config)
    tok = load_tokenizer(cfg["model"]["revision_key"])
    model = load_model(cfg["model"]["revision_key"], cfg["model"]["dtype"], cfg["model"]["attn_implementation"], device)
    return cfg, tok, model


def eligible(model) -> list[tuple[str, int, str, torch.nn.Linear]]:
    """(full name, block index, projection, module) for every eligible matrix, in a fixed order."""
    out = []
    for i, layer in enumerate(model.model.layers):
        for p in PROJ_ATTN:
            out.append((f"model.layers.{i}.self_attn.{p}", i, p, getattr(layer.self_attn, p)))
        for p in PROJ_MLP:
            out.append((f"model.layers.{i}.mlp.{p}", i, p, getattr(layer.mlp, p)))
    return out


def param_accounting(model) -> dict:
    """Unique parameter counts (tied embedding/LM head counted once) split into eligible and other."""
    seen, total = set(), 0
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        total += p.numel()
    elig = sum(m.weight.numel() for *_, m in eligible(model))
    tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    return {"unique_params": total, "eligible_params": elig, "other_params": total - elig, "tied_embeddings": tied,
            "named_params_with_duplicates": sum(p.numel() for _, p in model.named_parameters(remove_duplicate=False))}


class OriginalWeights:
    """Reads unchanged FP16 weights back from the checkpoint's safetensors (restores a condition without a RAM copy)."""

    def __init__(self, revision_key: str = "model_base"):
        from huggingface_hub import snapshot_download
        from safetensors import safe_open

        from common.qwen import REPOS
        from common.utils import model_revision

        path = Path(snapshot_download(REPOS[revision_key], revision=model_revision(revision_key)))
        self.files = [safe_open(str(f), framework="pt", device="cpu") for f in sorted(path.glob("*.safetensors"))]
        self.index = {k: f for f in self.files for k in f.keys()}

    def get(self, name: str) -> torch.Tensor:
        return self.index[name].get_tensor(name)

    def restore(self, model, names: list[str] | None = None) -> None:
        params = dict(model.named_parameters())
        for n in names or [n for n in params if n in self.index]:
            params[n].data.copy_(self.get(n).to(params[n].dtype))


def load_token_seqs(path: str) -> list[list[int]]:
    return [r["token_ids"] for r in records(path)]


def load_windows(path: str) -> list[dict]:
    return list(records(path))


# lm-evaluation-harness hellaswag (task version 1.0) preprocessing, reproduced exactly
def _hs_pre(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def load_hellaswag(path: str) -> list[dict]:
    out = []
    for r in records(path):
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out.append({"order": r["order"], "source_row_index": r["source_row_index"],
                    "query": _hs_pre(ex["activity_label"] + ": " + ctx),
                    "choices": [_hs_pre(e) for e in ex["endings"]], "gold": int(ex["label"])})
    return out


# ------------------------------------------------------------------------------------------------------ pruning
def row_prune_mask(score: torch.Tensor, k_per_row: torch.Tensor | int) -> torch.Tensor:
    """Boolean keep-mask zeroing the k smallest scores in every output row (k may differ per row)."""
    dout, din = score.shape
    k = torch.as_tensor(k_per_row, device=score.device).reshape(-1, 1).expand(dout, 1)
    order = torch.argsort(score.float(), dim=1, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(din, device=score.device).expand(dout, din))
    return rank >= k


def mask_2of4(score: torch.Tensor) -> torch.Tensor:
    """Keep the two highest-scoring weights in every group of four contiguous input channels."""
    dout, din = score.shape
    g = score.float().reshape(dout, din // 4, 4)
    top2 = torch.topk(g, 2, dim=-1).indices
    keep = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, top2, True)
    return keep.reshape(dout, din)


def prune_score(W: torch.Tensor, method: str, in_norm: torch.Tensor | None) -> torch.Tensor:
    if method == "magnitude":
        return W.abs().float()
    return W.abs().float() * in_norm.float().to(W.device)[None, :]  # Wanda: |W_ij| * ||X_j||_2


def rows_for_zero_count(z: int, dout: int) -> torch.Tensor:
    """Distribute an exact zero count over rows: z // dout each, the first z % dout rows one more."""
    k = torch.full((dout,), z // dout, dtype=torch.long)
    k[: z % dout] += 1
    return k


# ------------------------------------------------------------------------------------------------ quantization
def quantize_groups(W: torch.Tensor, bits: int, group: int = 128):
    """Asymmetric group-wise quantizer of the manual (§1): s=(max-min)/(2^b-1) stored FP16,
    z=clamp(round(-min/s),0,2^b-1) stored in b bits, q=clamp(round(w/s)+z,0,2^b-1), w_hat=s(q-z).
    Groups run along input columns; din is padded to a multiple of `group` (pad columns are not dequantized).
    Rounding is torch.round (round half to even). Returns (w_hat fp16, codes uint8, scales fp16, zeros uint8)."""
    dout, din = W.shape
    pad = (-din) % group
    Wf = torch.nn.functional.pad(W.float(), (0, pad)) if pad else W.float()
    g = Wf.reshape(dout, -1, group)
    wmin, wmax = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((wmax - wmin) / qmax).clamp_min(1e-8).half().float()  # quantize with the FP16 value that is stored
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(g / s) + z, 0, qmax)
    w_hat = (s * (q - z)).reshape(dout, -1)[:, :din]
    return w_hat.half(), q.to(torch.uint8).reshape(dout, -1)[:, :din], s.half().squeeze(-1), z.to(torch.uint8).squeeze(-1)


def pack_bits(codes: np.ndarray, bits: int) -> bytes:
    """Little-endian bitstream of b-bit codes, byte-aligned at the end of the tensor."""
    c = np.asarray(codes, dtype=np.uint8).reshape(-1)
    bitplanes = ((c[:, None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8)
    return np.packbits(bitplanes.reshape(-1), bitorder="little").tobytes()


def unpack_bits(buf: bytes, bits: int, n: int) -> np.ndarray:
    flat = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")[: n * bits].reshape(n, bits)
    return (flat << np.arange(bits, dtype=np.uint8)).sum(1).astype(np.uint8)


def quant_tensor_bytes(dout: int, din: int, bits: int, group: int = 128, extra_fp16_scales: int = 0) -> dict:
    """Packed bytes of one quantized matrix: payload (padded columns included) + FP16 scales + b-bit zero-points,
    each byte-aligned per tensor, + any serialized FP16 compensation scales (AWQ, when not foldable)."""
    din_pad = din + (-din) % group
    groups = dout * din_pad // group
    payload = math.ceil(dout * din_pad * bits / 8)
    meta = 2 * groups + math.ceil(groups * bits / 8)
    return {"payload": payload, "metadata": meta, "awq_scales": 2 * extra_fp16_scales,
            "total": payload + meta + 2 * extra_fp16_scales}


def sparse_tensor_bytes(numel: int, nnz: int) -> int:
    """Manual §1 sparse model: 1 mask bit per eligible weight (byte-aligned) + 16 bits per nonzero."""
    return math.ceil(numel / 8) + 2 * nnz


# ------------------------------------------------------------------------------------------------------- AWQ
# Scaling groups per block: (name, producer that absorbs 1/s, consumers whose input columns are multiplied by s)
AWQ_GROUPS = [("qkv", "input_layernorm", ("q_proj", "k_proj", "v_proj")),
              ("o", None, ("o_proj",)),                       # v->o not foldable under GQA: FP16 scales serialized
              ("gate_up", "post_attention_layernorm", ("gate_proj", "up_proj")),
              ("down", "up_proj", ("down_proj",))]
SAMPLE_KEY = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
              "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}


def o_proj_foldable(model) -> bool:
    a = model.model.layers[0].self_attn
    return a.v_proj.weight.shape[0] == a.o_proj.weight.shape[1]


def module_of(layer, proj: str):
    return getattr(layer.self_attn, proj) if proj in PROJ_ATTN else getattr(layer.mlp, proj)


def awq_scale(x_absmean: torch.Tensor, alpha: float) -> torch.Tensor:
    """AWQ (Lin et al. 2024): s = mean|x|^alpha, normalised by sqrt(max*min)."""
    s = x_absmean.float().clamp_min(1e-4).pow(alpha)
    return (s / (s.max() * s.min()).sqrt()).clamp_min(1e-4)


@torch.no_grad()
def awq_search_block(layer, stats: dict, samples: dict, bits: int, grid: list[float], group: int) -> dict:
    """Grid search over alpha per scaling group, minimising summed output MSE of the group's linears on the sampled
    calibration activations. alpha = 0 gives s = 1 (plain Q1 rounding), so the search can never do worse than Q1 on
    this objective."""
    res = {}
    for gname, _, consumers in AWQ_GROUPS:
        X = samples[SAMPLE_KEY[consumers[0]]].cuda().float()
        absmean = stats[consumers[0]]["absmean"].cuda()
        refs = [X @ module_of(layer, c).weight.float().T for c in consumers]
        errs = []
        for a in grid:
            s = awq_scale(absmean, a)
            err = 0.0
            for c, ref in zip(consumers, refs):
                W = module_of(layer, c).weight.float()
                w_hat = quantize_groups(W * s[None, :], bits, group)[0].float() / s[None, :]
                err += (X @ w_hat.T - ref).pow(2).mean().item()
            errs.append(err)
        best = int(np.argmin(errs))
        res[gname] = {"alpha": grid[best], "errors": errs, "error_rtn": errs[grid.index(0.0)] if 0.0 in grid else None}
        del X, refs
    return res


@torch.no_grad()
def awq_apply_block(layer, stats: dict, alphas: dict, bits: int | None, group: int, foldable_o: bool) -> dict:
    """Apply AWQ scaling to one block (fold 1/s into the producer, s into consumers), then quantize consumers with the
    shared quantizer. bits=None applies the full-precision rescaling only (equivalence check). Returns extra FP16 scale
    counts per projection (non-foldable compensation)."""
    extra = {}
    for gname, producer, consumers in AWQ_GROUPS:
        s = awq_scale(stats[consumers[0]]["absmean"].cuda(), alphas[gname]["alpha"])
        if producer is None and not foldable_o:
            # explicit compensation: y = (x / s) @ (W s)^T; fake-quant keeps Q(W s) / s, the s vector is serialized
            W = module_of(layer, consumers[0]).weight
            Ws = W.float() * s[None, :]
            w_hat = quantize_groups(Ws, bits, group)[0].float() if bits else Ws
            W.data.copy_((w_hat / s.half().float()[None, :]).half())
            extra[consumers[0]] = s.numel()
            continue
        if producer is None:  # foldable v -> o (MHA): scale v rows
            prod = layer.self_attn.v_proj
        else:
            prod = getattr(layer, producer) if "layernorm" in producer else layer.mlp.up_proj
        if hasattr(prod, "weight") and prod.weight.dim() == 1:          # RMSNorm weight
            prod.weight.data.copy_((prod.weight.float() / s).half())
        else:                                                         # linear producer: scale its output rows
            prod.weight.data.copy_((prod.weight.float() / s[:, None]).half())
            if getattr(prod, "bias", None) is not None:
                prod.bias.data.copy_((prod.bias.float() / s).half())
        for c in consumers:
            W = module_of(layer, c).weight
            Ws = W.float() * s[None, :]
            W.data.copy_(quantize_groups(Ws, bits, group)[0] if bits else Ws.half())
    return extra


def calib_layer_path(i: int) -> Path:
    return CALIB_DIR / f"layer{i:02d}.pt"


def load_calib_layer(i: int) -> dict:
    return torch.load(calib_layer_path(i), map_location="cpu", weights_only=False)


def awq_alpha_path(bits: int) -> Path:
    return AWQ_DIR / f"alphas_b{bits}.json"


def results_dir(cfg) -> Path:
    return rel(cfg["paths"]["results"])
