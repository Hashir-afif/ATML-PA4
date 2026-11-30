"""P1 magnitude, P2 Wanda (incl. the 2:4 diagnostic) and P3 nonuniform Wanda pruning (manual §1 Steps 2-4, 8).

python -m task1_compression.prune --method magnitude|wanda|wanda_nonuniform --sparsity 50 [--pattern 2:4]

Per-output-row unstructured pruning of every eligible matrix; excluded parameters are never touched. P3 uses the
frozen per-projection zero counts from results/task1/sensitivity/pruning_allocations.json (same Wanda ranking).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common.utils import load_json, log, save_json
from task1_compression.core import (cfg_and_model, eligible, load_calib_layer, mask_2of4, prune_score, results_dir,
                                    row_prune_mask, rows_for_zero_count)
from task1_compression.evaluate import run_condition, storage

SAMPLE_KEY = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
              "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}


def condition_name(method: str, s: int, pattern: str | None) -> str:
    base = {"magnitude": f"p1_magnitude_s{s}", "wanda": f"p2_wanda_s{s}", "wanda_nonuniform": f"p3_nonuniform_s{s}"}
    return base[method] + ("_2of4" if pattern == "2:4" else "")


@torch.no_grad()
def apply_pruning(model, cfg, method: str, sparsity: float, pattern: str | None, zero_counts: dict | None,
                  diagnostics: bool = True) -> dict:
    """Prune in place; returns per-projection diagnostics (achieved sparsity, calibration layer-output error, score
    distribution and the magnitude-vs-Wanda pruned-set overlap)."""
    per_proj, current, calib = {}, None, None
    for name, i, proj, mod in eligible(model):
        if i != current:
            calib, current = load_calib_layer(i), i
        W = mod.weight.data
        norm = calib["stats"][proj]["l2norm"]
        score = prune_score(W, "magnitude" if method == "magnitude" else "wanda", norm)
        dout, din = W.shape
        if pattern == "2:4":
            keep = mask_2of4(score)
        elif zero_counts is not None:
            keep = row_prune_mask(score, rows_for_zero_count(zero_counts[name], dout).to(W.device))
        else:
            keep = row_prune_mask(score, int(round(sparsity * din)))
        rec = {"numel": W.numel(), "zeros": int((~keep).sum()), "sparsity": float((~keep).float().mean())}
        if diagnostics:
            X = calib["samples"][SAMPLE_KEY[proj]].cuda().float()
            ref = X @ W.float().T
            new = X @ (W.float() * keep).T
            rec["calib_rel_output_error"] = float((new - ref).pow(2).sum() / ref.pow(2).sum())
            alt = prune_score(W, "wanda" if method == "magnitude" else "magnitude", norm)
            alt_keep = row_prune_mask(alt, ((~keep).sum(1)).to(W.device)) if pattern != "2:4" else mask_2of4(alt)
            pr, pa = ~keep, ~alt_keep
            rec["pruned_set_jaccard_vs_other_score"] = float((pr & pa).sum() / (pr | pa).sum().clamp_min(1))
            ws = prune_score(W, "wanda", norm).flatten()
            q = torch.quantile(ws[torch.randperm(ws.numel(), device=ws.device)[:1_000_000]],
                               torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99, 0.999], device=ws.device))
            rec["wanda_score_quantiles_p01_p10_p50_p90_p99_p999"] = q.tolist()
            rec["wanda_outlier_fraction_M5"] = float((ws > cfg["pruning"]["nonuniform"]["owl_M"] * ws.mean())
                                                     .float().mean())
            rec["input_norm_max_over_median"] = float(norm.max() / norm.median())
        W.mul_(keep.to(W.dtype))
        per_proj[name] = rec
    return per_proj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    ap.add_argument("--method", required=True, choices=["magnitude", "wanda", "wanda_nonuniform"])
    ap.add_argument("--sparsity", type=int, required=True, help="percent")
    ap.add_argument("--pattern", choices=["2:4"])
    args = ap.parse_args()
    cfg, tok, model = cfg_and_model(args.config)
    name = condition_name(args.method, args.sparsity, args.pattern)
    out = results_dir(cfg) / "conditions" / name
    zero_counts = None
    if args.method == "wanda_nonuniform":
        alloc = load_json(results_dir(cfg) / "sensitivity" / "pruning_allocations.json")
        zero_counts = alloc["final"][str(args.sparsity)]["zero_counts"]
    t = time.perf_counter()
    torch.cuda.synchronize()
    per_proj = apply_pruning(model, cfg, args.method, args.sparsity / 100, args.pattern, zero_counts)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t
    save_json(per_proj, out / "per_projection.json")
    zeros = sum(r["zeros"] for r in per_proj.values())
    numel = sum(r["numel"] for r in per_proj.values())
    errs = [r["calib_rel_output_error"] for r in per_proj.values()]
    extra = {"method": args.method, "target_sparsity": args.sparsity / 100, "pattern": args.pattern or "unstructured",
             "achieved_eligible_sparsity": zeros / numel, "eligible_zeros": zeros,
             "compression_seconds_incl_diagnostics": seconds,
             "calib_rel_output_error_mean": float(np.mean(errs)),
             "calib_rel_output_error_numel_weighted": float(sum(r["calib_rel_output_error"] * r["numel"]
                                                                for r in per_proj.values()) / numel)}
    if zero_counts is not None:
        extra["allocation_file"] = "results/task1/sensitivity/pruning_allocations.json"
        extra["target_zeros"] = sum(zero_counts.values())
    log(f"{name}: achieved sparsity {extra['achieved_eligible_sparsity']:.6f}")
    run_condition(name, model, tok, cfg, storage(model, "sparse"), extra)


if __name__ == "__main__":
    main()
