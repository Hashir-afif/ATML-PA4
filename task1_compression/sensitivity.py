"""Sensitivity measures and allocation rules for P3 (pruning) and Q3 (mixed precision), manual §1 Steps 4 and 7.

python -m task1_compression.sensitivity --kind pruning        -> results/task1/sensitivity/pruning_allocations.json
python -m task1_compression.sensitivity --kind quantization   -> results/task1/sensitivity/bit_allocations.json

P3 (unit = transformer block; all 7 projections of a block share its sparsity):
  sensitivity = OWL layerwise outlier ratio (Yin et al. 2024): fraction of Wanda scores |W||X| above M x the
  projection's mean score, pooled over the block. Rule: s_l = s + lambda (1 - 2 r_l), r_l = min-max normalised
  outlier ratio (more outliers -> lower sparsity), shifted and clipped to [0.10, 0.85] so the eligible zero count equals
  the P1/P2 count exactly (integer rounding by largest remainder). lambda is selected from a fixed candidate list by the
  lowest NLL on the 32-sequence C4 development manifest, separately for each global sparsity; no test data is used.
  Diagnostic (kept, not used for selection): isolated single-block Wanda removal -> development NLL increase.
Q3 (unit = transformer block): sensitivity = development NLL increase when only that block is AWQ-quantized at
  b in {2,3,4,8} (all other blocks FP16). Rule: exact knapsack (dynamic programming in units of the gcd of all block
  costs and the budget, so it is exact and never exceeds the budget) minimising the summed sensitivity subject to total
  packed bytes <= the Q2 uniform INT4 / INT3 budget. Additive sensitivities ignore cross-block interactions (limitation reported).
Outputs are written once; an existing file is reused, never regenerated (fixed before any test access).
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

from common.utils import load_json, log, save_fixed_file
from task1_compression.core import (OriginalWeights, awq_apply_block, cfg_and_model, eligible, load_calib_layer,
                                    load_token_seqs, module_of, o_proj_foldable, prune_score, quant_tensor_bytes,
                                    results_dir, row_prune_mask, rows_for_zero_count)
from task1_compression.evaluate import dev_nll
from task1_compression.quantize import awq_alphas

PROJ_ORDER = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class BlockSnapshot:
    """GPU copy of the unchanged parameters of every block (fast restore between probes)."""

    def __init__(self, model):
        self.state = {i: {n: p.detach().clone() for n, p in layer.named_parameters()}
                      for i, layer in enumerate(model.model.layers)}

    @torch.no_grad()
    def restore(self, model, blocks=None):
        for i in blocks if blocks is not None else self.state:
            for n, p in model.model.layers[i].named_parameters():
                p.data.copy_(self.state[i][n])


def allocate_sparsity(scores: np.ndarray, target: float, lam: float, lo: float, hi: float) -> np.ndarray:
    """OWL-style rule, then an additive shift (bisection) so the clipped mean equals the target exactly."""
    r = (scores - scores.min()) / max(scores.max() - scores.min(), 1e-12)
    raw = target + lam * (1 - 2 * r)
    a, b = -1.0, 1.0
    for _ in range(100):
        mid = (a + b) / 2
        if np.clip(raw + mid, lo, hi).mean() < target:
            a = mid
        else:
            b = mid
    return np.clip(raw + (a + b) / 2, lo, hi)


def zero_counts_for(model, block_sparsity: np.ndarray, total_zeros: int) -> dict:
    """Integer zero counts per projection summing exactly to total_zeros (largest-remainder rounding)."""
    el = eligible(model)
    real = np.array([block_sparsity[i] * m.weight.numel() for _, i, _, m in el])
    real *= total_zeros / real.sum()
    base = np.floor(real).astype(np.int64)
    rem = total_zeros - base.sum()
    base[np.argsort(-(real - base), kind="stable")[:rem]] += 1
    return {n: int(z) for (n, *_), z in zip(el, base)}


@torch.no_grad()
def prune_with_counts(model, zero_counts: dict, norms: dict, blocks=None):
    for name, i, proj, mod in eligible(model):
        if blocks is not None and i not in blocks:
            continue
        W = mod.weight.data
        score = prune_score(W, "wanda", norms[(i, proj)])
        keep = row_prune_mask(score, rows_for_zero_count(zero_counts[name], W.shape[0]).to(W.device))
        W.mul_(keep.to(W.dtype))


def pruning(cfg, model):
    nu = cfg["pruning"]["nonuniform"]
    dev = load_token_seqs(cfg["data"]["development"])
    n_layers = model.config.num_hidden_layers
    norms, outlier = {}, np.zeros(n_layers)
    numel_block = np.zeros(n_layers)
    for name, i, proj, mod in eligible(model):
        st = load_calib_layer(i)["stats"] if proj == "q_proj" else st
        norms[(i, proj)] = st[proj]["l2norm"]
        s = prune_score(mod.weight, "wanda", norms[(i, proj)])
        outlier[i] += float((s > nu["owl_M"] * s.mean()).sum())
        numel_block[i] += s.numel()
    lod = outlier / numel_block
    snap = BlockSnapshot(model)
    t0 = time.perf_counter()
    base_nll = dev_nll(model, dev)
    out = {"unit": "transformer block (all 7 eligible projections share one sparsity)",
           "sensitivity_measure": f"OWL outlier ratio, M={nu['owl_M']}, Wanda scores, 128 C4 calibration sequences",
           "allocation_rule": "s_l = s + lambda(1-2 r_l), shifted/clipped to [min,max] to the exact target count",
           "selection_criterion": "lowest mean NLL on the 32-sequence C4 development manifest",
           "lambda_candidates": nu["lambda_candidates"], "bounds": [nu["min_unit_sparsity"], nu["max_unit_sparsity"]],
           "outlier_ratio_by_block": lod.tolist(), "dev_nll_fp16": base_nll, "candidates": {}, "final": {},
           "isolated_block_probe": {}}
    for s in nu["global_sparsities"]:
        key = str(int(round(s * 100)))
        total = sum(int(round(s * m.weight.shape[1])) * m.weight.shape[0] for *_, m in eligible(model))
        cands = {}
        for lam in [0.0] + list(nu["lambda_candidates"]):
            bs = allocate_sparsity(lod, s, lam, nu["min_unit_sparsity"], nu["max_unit_sparsity"])
            zc = zero_counts_for(model, bs, total)
            prune_with_counts(model, zc, norms)
            cands[str(lam)] = {"block_sparsity": bs.tolist(), "dev_nll": dev_nll(model, dev),
                               "zeros": sum(zc.values()), "selectable": lam != 0.0}
            snap.restore(model)
            log(f"P3 s={s} lambda={lam}: dev NLL {cands[str(lam)]['dev_nll']:.4f}")
        best = min((k for k in cands if cands[k]["selectable"]), key=lambda k: cands[k]["dev_nll"])
        bs = np.array(cands[best]["block_sparsity"])
        out["candidates"][key] = cands
        out["final"][key] = {"lambda": float(best), "block_sparsity": bs.tolist(), "target_zeros": total,
                             "zero_counts": zero_counts_for(model, bs, total),
                             "dev_nll": cands[best]["dev_nll"], "dev_nll_uniform_p2": cands["0.0"]["dev_nll"]}
        probe = []
        for i in range(n_layers):  # isolated-removal diagnostic
            zc = {n: int(round(s * m.weight.shape[1])) * m.weight.shape[0] for n, j, _, m in eligible(model) if j == i}
            prune_with_counts(model, zc, norms, blocks={i})
            probe.append(dev_nll(model, dev) - base_nll)
            snap.restore(model, [i])
        out["isolated_block_probe"][key] = probe
    out["selection_seconds"] = time.perf_counter() - t0
    return out


def block_bytes(model, i: int, bits: int, group: int, foldable: bool) -> int:
    tot = 0
    for p in PROJ_ORDER:
        m = module_of(model.model.layers[i], p)
        tot += quant_tensor_bytes(*m.weight.shape, bits, group, m.weight.shape[1] if (p == "o_proj" and not foldable)
                                  else 0)["total"]
    return tot


def knapsack(cost: dict, value: dict, budget: int, unit: int) -> dict:
    """Minimise sum value[i][b] s.t. sum cost[i][b] <= budget; costs rounded UP to `unit` bytes (never exceeds)."""
    blocks = sorted(cost)
    cap = budget // unit
    INF = float("inf")
    dp = np.full(cap + 1, INF)
    dp[0] = 0.0
    choice = []
    for i in blocks:
        new = np.full(cap + 1, INF)
        arg = np.full(cap + 1, -1, dtype=np.int8)
        for b, c in cost[i].items():
            cu = math.ceil(c / unit)
            if cu > cap:
                continue
            cand = np.full(cap + 1, INF)
            cand[cu:] = dp[:cap + 1 - cu] + value[i][b]
            better = cand < new
            new[better], arg[better] = cand[better], b
        dp = new
        choice.append(arg)
    end = int(np.argmin(dp))
    bits, c = {}, end
    for i, arg in zip(reversed(blocks), reversed(choice)):
        b = int(arg[c])
        bits[i] = b
        c -= math.ceil(cost[i][b] / unit)
    return {i: bits[i] for i in blocks}


def quantization(cfg, model):
    q = cfg["quantization"]
    mp = q["mixed_precision"]
    group = q["group_size"]
    dev = load_token_seqs(cfg["data"]["development"])
    n_layers = model.config.num_hidden_layers
    foldable = o_proj_foldable(model)
    alphas = {b: awq_alphas(model, cfg, b) for b in mp["allowed_bits"]}
    snap = BlockSnapshot(model)
    t0 = time.perf_counter()
    base = dev_nll(model, dev)
    delta = {i: {} for i in range(n_layers)}
    for i in range(n_layers):
        st = load_calib_layer(i)["stats"]
        for b in mp["allowed_bits"]:
            awq_apply_block(model.model.layers[i], st, alphas[b]["blocks"][str(i)], b, group, foldable)
            delta[i][b] = dev_nll(model, dev) - base
            snap.restore(model, [i])
        log(f"Q3 sensitivity block {i}: " + ", ".join(f"b{b}:{d:+.4f}" for b, d in delta[i].items()))
    acc_other = 2 * (sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
                     - sum(m.weight.numel() for *_, m in eligible(model)))
    cost = {i: {b: block_bytes(model, i, b, group, foldable) for b in mp["allowed_bits"]} for i in range(n_layers)}
    out = {"unit": "transformer block (all 7 eligible projections share one bit width)",
           "sensitivity_measure": "dev NLL increase with only that block AWQ-quantized at b (others FP16)",
           "allocation_rule": "exact knapsack over blocks (DP unit = gcd of block costs and budget, no rounding)",
           "allowed_bits": mp["allowed_bits"], "dev_nll_fp16": base,
           "delta_dev_nll": {str(i): {str(b): v for b, v in d.items()} for i, d in delta.items()},
           "block_bytes": {str(i): {str(b): v for b, v in c.items()} for i, c in cost.items()},
           "other_fp16_bytes": acc_other, "allocations": {}}
    for name, ub in (("int4", 4), ("int3", 3)):
        budget_total = acc_other + sum(cost[i][ub] for i in range(n_layers))  # = Q2 uniform packed bytes
        # exact DP: the unit is the gcd of every block cost and the budget, so no rounding changes feasibility (a
        # first version rounded costs up to 4 KiB, which made the uniform allocation itself infeasible)
        unit = math.gcd(budget_total - acc_other, *[c for d in cost.values() for c in d.values()])
        bits = knapsack(cost, delta, budget_total - acc_other, unit)
        total = acc_other + sum(cost[i][bits[i]] for i in range(n_layers))
        for i in range(n_layers):
            awq_apply_block(model.model.layers[i], load_calib_layer(i)["stats"], alphas[bits[i]]["blocks"][str(i)],
                            bits[i], group, foldable)
        d_alloc = dev_nll(model, dev)
        snap.restore(model)
        for i in range(n_layers):
            awq_apply_block(model.model.layers[i], load_calib_layer(i)["stats"], alphas[ub]["blocks"][str(i)],
                            ub, group, foldable)
        d_uniform = dev_nll(model, dev)
        snap.restore(model)
        out["allocations"][name] = {"bits_by_block": {str(i): b for i, b in bits.items()},
                                    "budget_total_bytes": budget_total, "allocated_total_bytes": total,
                                    "within_budget": total <= budget_total,
                                    "predicted_sum_delta": float(sum(delta[i][bits[i]] for i in bits)),
                                    "dev_nll_allocation": d_alloc, "dev_nll_uniform_q2": d_uniform}
        log(f"Q3 {name}: bits {list(bits.values())} bytes {total} <= {budget_total}; dev NLL {d_alloc:.4f} "
            f"vs uniform {d_uniform:.4f}")
    out["selection_seconds"] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    ap.add_argument("--kind", required=True, choices=["pruning", "quantization"])
    args = ap.parse_args()
    cfg, tok, model = cfg_and_model(args.config)
    path = results_dir(cfg) / "sensitivity" / ("pruning_allocations.json" if args.kind == "pruning"
                                               else "bit_allocations.json")
    if path.exists():
        log(f"{path} already exists (fixed file); not regenerating")
        return
    out = pruning(cfg, model) if args.kind == "pruning" else quantization(cfg, model)
    save_fixed_file(out, path)


if __name__ == "__main__":
    main()
