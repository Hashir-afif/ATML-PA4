"""Task 2 Part A: dense causal attention, online-softmax tiled attention and PyTorch SDPA (manual §2 A1-A3).

python -m task2_attention.exact_attention --part correctness   -> results/task2/partA/correctness.json
python -m task2_attention.exact_attention --part benchmark     -> results/task2/partA/benchmark.json (+ figures)

The tiled kernel is a Python reference of the FlashAttention forward recurrence (running max m, normaliser l,
unnormalised accumulator o); it never materialises the L x L score matrix, but its backward is plain autograd through
the per-tile intermediates (stored), so it is NOT an optimized FlashAttention kernel and is not timed as one.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from common.plotting import plt, savefig
from common.utils import environment_info, load_config, log, rel, save_json


def dense_attention(q, k, v, causal: bool = True, key_mask: torch.Tensor | None = None):
    """Explicit QK^T, mask, max-subtracted softmax, multiply by V. Rows with no valid key return 0 (not NaN)."""
    d = q.shape[-1]
    s = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    L, S = q.shape[-2], k.shape[-2]
    valid = torch.ones(L, S, dtype=torch.bool, device=q.device)
    if causal:
        valid = torch.tril(valid, diagonal=S - L)
    if key_mask is not None:  # (B, S) True = key may be attended
        valid = valid[None, None] & key_mask[:, None, None, :]
    s = s.masked_fill(~valid, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    denom = p.sum(-1, keepdim=True)
    return (p @ v) / torch.where(denom > 0, denom, torch.ones_like(denom))


def tiled_attention(q, k, v, causal: bool = True, block_q: int = 128, block_k: int = 128,
                    key_mask: torch.Tensor | None = None):
    """Exact online-softmax attention over K/V tiles (manual §2 update rule); accumulators in FP32."""
    B, H, L, d = q.shape
    S = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q)
    for qs in range(0, L, block_q):
        qe = min(qs + block_q, L)
        qt = q[:, :, qs:qe].float() * scale
        m = torch.full((B, H, qe - qs, 1), float("-inf"), device=q.device)
        l = torch.zeros((B, H, qe - qs, 1), device=q.device)
        o = torch.zeros((B, H, qe - qs, d), device=q.device)
        k_end = min(S, qe + (S - L)) if causal else S
        for ks in range(0, k_end, block_k):
            ke = min(ks + block_k, k_end)
            st = qt @ k[:, :, ks:ke].float().transpose(-1, -2)
            if causal and ke > qs + (S - L):
                qi = torch.arange(qs, qe, device=q.device)[:, None] + (S - L)
                kj = torch.arange(ks, ke, device=q.device)[None, :]
                st = st.masked_fill(kj > qi, float("-inf"))
            if key_mask is not None:
                st = st.masked_fill(~key_mask[:, None, None, ks:ke], float("-inf"))
            m_new = torch.maximum(m, st.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            corr = torch.exp(m - m_safe)
            p = torch.exp(st - m_safe)
            l = corr * l + p.sum(-1, keepdim=True)
            o = corr * o + p @ v[:, :, ks:ke].float()
            m = m_new
        out[:, :, qs:qe] = (o / torch.where(l > 0, l, torch.ones_like(l))).to(q.dtype)
    return out


def sdpa_attention(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)


def sdpa_dispatch(q, k, v) -> str:
    """Backend PyTorch's dispatcher picks for these tensors (private API, best effort)."""
    try:
        from torch.nn.attention import SDPBackend
        idx = torch._fused_sdp_choice(q, k, v, None, 0.0, True)
        return SDPBackend(idx).name
    except Exception as e:  # pragma: no cover
        return f"unknown ({type(e).__name__})"


def make_qkv(cfg, L, dtype, seed, requires_grad=False):
    a = cfg["part_a"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    shape = (a["batch"], a["heads"], L, a["head_dim"])
    t = [torch.randn(shape, generator=g, device="cuda", dtype=torch.float32) for _ in range(3)]
    return [x.to(dtype).requires_grad_(requires_grad) for x in t]


def errors(out, ref):
    d = (out.float() - ref.float()).abs()
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "rel_fro": float(d.norm() / ref.float().norm().clamp_min(1e-30))}


def fwd_bwd(fn, q, k, v, grad):
    out = fn(q, k, v)
    gq, gk, gv = torch.autograd.grad(out, (q, k, v), grad)
    return out, (gq, gk, gv)


# ------------------------------------------------------------------------------------------------ correctness
def correctness(cfg):
    a = cfg["part_a"]
    res = {"environment": environment_info(), "by_length": {}, "tile_sizes": {}, "causality": {}, "edge_cases": {}}
    ref_max = a["correctness_max_len"]
    for L in [x for x in a["seq_lens"] if x <= ref_max]:
        q32, k32, v32 = make_qkv(cfg, L, torch.float32, cfg["seed"], True)
        g = torch.randn_like(q32)
        ref_o, ref_g = fwd_bwd(dense_attention, q32, k32, v32, g)
        for dt in a["dtypes"]:
            dtype = getattr(torch, dt)
            q, k, v = (x.detach().to(dtype).requires_grad_(True) for x in (q32, k32, v32))
            for name, fn in (("dense", dense_attention), ("tiled", tiled_attention), ("sdpa", sdpa_attention)):
                try:
                    o, gr = fwd_bwd(fn, q, k, v, g.to(dtype))
                    res["by_length"].setdefault(str(L), {}).setdefault(dt, {})[name] = {
                        "output": errors(o, ref_o), "grad_q": errors(gr[0], ref_g[0]),
                        "grad_k": errors(gr[1], ref_g[1]), "grad_v": errors(gr[2], ref_g[2]),
                        "finite": bool(torch.isfinite(o).all())}
                except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    res["by_length"].setdefault(str(L), {}).setdefault(dt, {})[name] = "OOM"
                torch.cuda.empty_cache()
        log(f"A correctness L={L} done")
        del q32, k32, v32, ref_o, ref_g
        torch.cuda.empty_cache()
    q, k, v = make_qkv(cfg, 1000, torch.float32, cfg["seed"])  # L not a multiple of any tile size
    ref = dense_attention(q, k, v)
    for t in a["tile_sizes"]:
        res["tile_sizes"][str(t)] = errors(tiled_attention(q, k, v, block_q=t, block_k=t), ref)
    res["tile_sizes"]["asymmetric_64x256"] = errors(tiled_attention(q, k, v, block_q=64, block_k=256), ref)
    for name, fn in (("dense", dense_attention), ("tiled", tiled_attention), ("sdpa", sdpa_attention)):
        q, k, v = make_qkv(cfg, 512, torch.float32, cfg["seed"])
        o1 = fn(q, k, v)
        k2, v2 = k.clone(), v.clone()
        t0 = 300
        k2[:, :, t0 + 1:] += 10 * torch.randn_like(k2[:, :, t0 + 1:])
        v2[:, :, t0 + 1:] += 10 * torch.randn_like(v2[:, :, t0 + 1:])
        o2 = fn(q, k2, v2)
        res["causality"][name] = {"perturbed_after": t0, "max_change_at_or_before": float((o1 - o2)[:, :, :t0 + 1].abs().max()),
                                  "max_change_after": float((o1 - o2)[:, :, t0 + 1:].abs().max())}
    q, k, v = make_qkv(cfg, 256, torch.float32, cfg["seed"])
    for scale in (1e2, 1e3):
        ref = dense_attention(q.double() * scale, k.double(), v.double()).float()
        for dt in a["dtypes"]:
            dtype = getattr(torch, dt)
            qq = (q * scale).to(dtype)
            for name, fn in (("dense", dense_attention), ("tiled", tiled_attention), ("sdpa", sdpa_attention)):
                o = fn(qq, k.to(dtype), v.to(dtype))
                res["edge_cases"][f"extreme_scores_x{scale:g}_{dt}_{name}"] = {**errors(o, ref),
                                                                                "finite": bool(torch.isfinite(o).all())}
    key_mask = torch.ones(q.shape[0], 256, dtype=torch.bool, device="cuda")
    key_mask[:, :40] = False  # queries 0..39 have no valid key under causal + this padding mask
    for name, fn in (("dense", dense_attention), ("tiled", tiled_attention)):
        o = fn(q, k, v, key_mask=key_mask)
        res["edge_cases"][f"all_masked_rows_{name}"] = {"finite": bool(torch.isfinite(o).all()),
                                                        "masked_rows_max_abs": float(o[:, :, :40].abs().max()),
                                                        "convention": "fully masked row -> output 0"}
    q1, k1, v1 = make_qkv(cfg, 1, torch.float32, cfg["seed"])
    res["edge_cases"]["length_1"] = {n: errors(f(q1, k1, v1), v1) for n, f in
                                     (("dense", dense_attention), ("tiled", tiled_attention), ("sdpa", sdpa_attention))}
    return res


# -------------------------------------------------------------------------------------------------- benchmark
def bench(fn, reps, warm, backward: bool, *args):
    q, k, v, g = args

    def once():
        out = fn(q, k, v)
        if backward:
            torch.autograd.grad(out, (q, k, v), g)
    for _ in range(warm):
        once()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        once()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return {"mean_ms": 1e3 * float(np.mean(ts)), "std_ms": 1e3 * float(np.std(ts)), "reps": reps,
            "peak_allocated_mb_above_inputs": (torch.cuda.max_memory_allocated() - base) / 2**20,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20}


def benchmark(cfg):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    a = cfg["part_a"]
    res = {"environment": environment_info(), "unit": "milliseconds", "repetitions": a["repetitions"],
           "warmup": a["warmup"], "results": {}}
    backends = {"sdpa_default": None, "sdpa_flash": SDPBackend.FLASH_ATTENTION,
                "sdpa_efficient": SDPBackend.EFFICIENT_ATTENTION, "sdpa_math": SDPBackend.MATH,
                "sdpa_cudnn": SDPBackend.CUDNN_ATTENTION}
    for dt in a["dtypes"]:
        dtype = getattr(torch, dt)
        for L in a["seq_lens"]:
            q, k, v = make_qkv(cfg, L, dtype, cfg["seed"], True)
            g = torch.randn_like(q)
            entry = {"sdpa_dispatched_backend": sdpa_dispatch(q, k, v)}
            impls = [("dense", dense_attention, None), ("tiled", tiled_attention, None)] + \
                    [(n, sdpa_attention, b) for n, b in backends.items()]
            for name, fn, backend in impls:
                for mode in ("forward", "forward_backward"):
                    key = f"{name}/{mode}"
                    try:
                        if backend is None:
                            r = bench(fn, a["repetitions"], a["warmup"], mode != "forward", q, k, v, g)
                        else:
                            with sdpa_kernel([backend]):
                                r = bench(fn, a["repetitions"], a["warmup"], mode != "forward", q, k, v, g)
                        entry[key] = r
                    except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
                        if "out of memory" not in str(e).lower():
                            raise
                        entry[key] = "OOM"
                    except RuntimeError as e:
                        entry[key] = f"unsupported: {str(e).splitlines()[0][:160]}"
                    torch.cuda.empty_cache()
            res["results"][f"{dt}/L{L}"] = entry
            log(f"A benchmark {dt} L={L}: " + ", ".join(
                f"{n}={entry[n + '/forward']['mean_ms']:.2f}" for n in ("dense", "tiled", "sdpa_default")
                if isinstance(entry.get(n + "/forward"), dict)))
            del q, k, v, g
            torch.cuda.empty_cache()
    return res


def plots(res, out_dir):
    for metric, ylabel in (("mean_ms", "time (ms)"), ("peak_allocated_mb_above_inputs", "peak allocated (MB)")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
        for ax, mode in zip(axes, ("forward", "forward_backward")):
            for dt, ls in (("float16", "-"), ("float32", "--")):
                for name in ("dense", "tiled", "sdpa_default", "sdpa_efficient", "sdpa_math"):
                    xs, ys = [], []
                    for key, e in res["results"].items():
                        if key.startswith(dt) and isinstance(e.get(f"{name}/{mode}"), dict):
                            xs.append(int(key.split("/L")[1]))
                            ys.append(e[f"{name}/{mode}"][metric])
                    if xs:
                        ax.plot(xs, ys, ls=ls, marker=".", label=f"{name} {dt}")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("sequence length L")
            ax.set_ylabel(ylabel)
            ax.set_title(mode.replace("_", "+"))
        axes[0].legend(fontsize=6)
        savefig(fig, out_dir / f"attention_{metric}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--part", required=True, choices=["correctness", "benchmark"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    out = rel(cfg["paths"]["results"]) / "partA"
    if args.part == "correctness":
        save_json(correctness(cfg), out / "correctness.json")
    else:
        res = benchmark(cfg)
        save_json(res, out / "benchmark.json")
        plots(res, out / "figures")


if __name__ == "__main__":
    main()
