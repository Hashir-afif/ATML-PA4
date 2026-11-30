"""Recompute the calibration layer-output error diagnostic for the AWQ conditions (Q2 b8/b4/b3, Q3 int4/int3) after the
up_proj fix in quantize.apply_quant (its rows also carry down_proj's folded 1/s, which the first version counted as
error). Only per_projection.json and the calib_* fields of summary.json change; perplexity, HellaSwag, storage and
latency are untouched (they never depended on this diagnostic). The previous values are kept under
"calib_rel_output_error_superseded".
python -m task1_compression.recompute_calib_error --config configs/task1.yaml"""
from __future__ import annotations

import argparse

import numpy as np

from common.utils import load_json, log, save_json
from task1_compression.core import OriginalWeights, cfg_and_model, results_dir
from task1_compression.quantize import apply_quant, awq_alphas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    args = ap.parse_args()
    cfg, tok, model = cfg_and_model(args.config)
    orig = OriginalWeights()
    n = model.config.num_hidden_layers
    conds = {f"q2_awq_b{b}": {i: b for i in range(n)} for b in (8, 4, 3)}
    alloc = load_json(results_dir(cfg) / "sensitivity" / "bit_allocations.json")["allocations"]
    for name in ("int4", "int3"):
        conds[f"q3_mixed_{name}"] = {int(k): v for k, v in alloc[name]["bits_by_block"].items()}
    for cond, bits in conds.items():
        d = results_dir(cfg) / "conditions" / cond
        summ = load_json(d / "summary.json")
        if "calib_rel_output_error_superseded" in summ:
            log(f"{cond}: already recomputed")
            continue
        alphas = {b: awq_alphas(model, cfg, b) for b in sorted(set(bits.values()))}
        per_proj, _ = apply_quant(model, cfg, "awq_mixed" if cond.startswith("q3") else "awq", bits, alphas)
        orig.restore(model)
        errs = np.array([r["calib_rel_output_error"] for r in per_proj.values()])
        w = np.array([r["numel"] for r in per_proj.values()])
        summ["calib_rel_output_error_superseded"] = {
            "mean": summ["calib_rel_output_error_mean"], "numel_weighted": summ["calib_rel_output_error_numel_weighted"],
            "reason": "up_proj error compared a deliberately row-rescaled (down_proj-folded) output to the original"}
        summ["calib_rel_output_error_mean"] = float(errs.mean())
        summ["calib_rel_output_error_numel_weighted"] = float((errs * w).sum() / w.sum())
        save_json(per_proj, d / "per_projection.json")
        save_json(summ, d / "summary.json")
        log(f"{cond}: numel-weighted calib error {summ['calib_rel_output_error_superseded']['numel_weighted']:.5f} "
            f"-> {summ['calib_rel_output_error_numel_weighted']:.5f}")


if __name__ == "__main__":
    main()
