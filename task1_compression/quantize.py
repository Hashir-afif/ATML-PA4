"""Q1 uniform RTN, Q2 AWQ-style and Q3 mixed-precision weight-only PTQ (manual §1 Steps 5-7).

python -m task1_compression.quantize --method rtn --bits 4
python -m task1_compression.quantize --method awq --bits 4
python -m task1_compression.quantize --method awq_mixed --budget int4

One quantizer (core.quantize_groups) for all three. Weights are fake-quantized to FP16 for evaluation; packed bytes
are computed with the verified formula (payload + FP16 scales + b-bit zero-points + serialized AWQ scales).

AWQ reproduction scope: activation-aware per-input-channel scales s = mean|x|^alpha (normalised), alpha chosen per
scaling group from a recorded grid by calibration output MSE; inverse scales folded into the preceding RMSNorm
(q/k/v, gate/up) or up_proj rows (down_proj); o_proj (v->o not foldable under GQA) keeps serialized FP16 scales.
Not reproduced: AWQ's module-level output objective (we use the group's linear outputs), its weight-clipping search,
and its fused low-bit inference kernels.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from common.utils import load_json, log, save_json
from task1_compression.core import (AWQ_DIR, OriginalWeights, awq_alpha_path, awq_apply_block, awq_scale,
                                    awq_search_block, cfg_and_model, eligible, load_calib_layer, load_token_seqs,
                                    module_of, o_proj_foldable, quantize_groups, results_dir)
from task1_compression.evaluate import run_condition, storage

SAMPLE_KEY = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
              "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
GROUP_OF = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o", "gate_proj": "gate_up",
            "up_proj": "gate_up", "down_proj": "down"}


def awq_alphas(model, cfg, bits: int) -> dict:
    """Load or run (and save) the per-block AWQ alpha search for one bit width."""
    p = awq_alpha_path(bits)
    if p.exists():
        return json.loads(p.read_text())
    q = cfg["quantization"]
    t = time.perf_counter()
    res = {}
    for i, layer in enumerate(model.model.layers):
        cal = load_calib_layer(i)
        res[str(i)] = awq_search_block(layer, cal["stats"], cal["samples"], bits, q["awq"]["grid"], q["group_size"])
    out = {"bits": bits, "grid": q["awq"]["grid"], "search_seconds": time.perf_counter() - t, "blocks": res}
    AWQ_DIR.mkdir(parents=True, exist_ok=True)
    save_json(out, p)
    log(f"AWQ alpha search b={bits}: {out['search_seconds']:.1f} s")
    return out


@torch.no_grad()
def equivalence_check(model, cfg, alphas: dict, orig: OriginalWeights) -> dict:
    """Apply the AWQ rescaling WITHOUT rounding and compare logits with the unchanged model (manual §1 Step 6)."""
    seqs = torch.tensor(load_token_seqs(cfg["data"]["calibration"])[:2]).cuda()
    ref = model(input_ids=seqs).logits.float()
    foldable = o_proj_foldable(model)
    for i, layer in enumerate(model.model.layers):
        awq_apply_block(layer, load_calib_layer(i)["stats"], alphas["blocks"][str(i)], None,
                        cfg["quantization"]["group_size"], foldable)
    new = model(input_ids=seqs).logits.float()
    diff = (new - ref).abs()
    res = {"max_abs_logit_diff": float(diff.max()), "mean_abs_logit_diff": float(diff.mean()),
           "argmax_agreement": float((new.argmax(-1) == ref.argmax(-1)).float().mean()),
           "note": "full-precision (FP16-stored) rescaling only; residual differences are FP16 rounding of folded "
                   "weights"}
    orig.restore(model)
    return res


@torch.no_grad()
def apply_quant(model, cfg, method: str, bits_by_block: dict[int, int], alphas_by_bits: dict) -> tuple[dict, dict]:
    """Quantize every eligible matrix in place. Returns (per-projection diagnostics, serialized extra FP16 scales)."""
    group = cfg["quantization"]["group_size"]
    foldable = o_proj_foldable(model)
    per_proj, extra = {}, {}
    for i, layer in enumerate(model.model.layers):
        cal = load_calib_layer(i)
        b = bits_by_block[i]
        orig_W = {p: module_of(layer, p).weight.detach().clone() for p in GROUP_OF}
        if method == "rtn":
            for p in GROUP_OF:
                W = module_of(layer, p).weight
                W.data.copy_(quantize_groups(W, b, group)[0])
            eff = {p: module_of(layer, p).weight.float() for p in GROUP_OF}
        else:
            al = alphas_by_bits[b]["blocks"][str(i)]
            ex = awq_apply_block(layer, cal["stats"], al, b, group, foldable)
            extra.update({f"model.layers.{i}.self_attn.{p}": n for p, n in ex.items()})
            eff = {}
            for p in GROUP_OF:  # effective map seen by the ORIGINAL input x (undo the folded 1/s on the input side)
                W = module_of(layer, p).weight.float()
                if p == "o_proj" and not foldable:
                    eff[p] = W
                else:
                    eff[p] = W / awq_scale(cal["stats"][p]["absmean"].cuda(), al[GROUP_OF[p]]["alpha"])[None, :]
                if p == "up_proj":  # up_proj rows also carry down_proj's folded 1/s: undo it so the error compares
                    # against the original up_proj output (otherwise the deliberate rescaling counts as error)
                    eff[p] = eff[p] * awq_scale(cal["stats"]["down_proj"]["absmean"].cuda(),
                                                al["down"]["alpha"])[:, None]
        for p in GROUP_OF:
            X = cal["samples"][SAMPLE_KEY[p]].cuda().float()
            ref = X @ orig_W[p].float().T
            name = f"model.layers.{i}.{'self_attn' if p in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'}.{p}"
            per_proj[name] = {"bits": b, "numel": orig_W[p].numel(),
                              "calib_rel_output_error": float((X @ eff[p].T - ref).pow(2).sum() / ref.pow(2).sum())}
            if method != "rtn":
                per_proj[name]["alpha"] = alphas_by_bits[b]["blocks"][str(i)][GROUP_OF[p]]["alpha"]
    return per_proj, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    ap.add_argument("--method", required=True, choices=["rtn", "awq", "awq_mixed"])
    ap.add_argument("--bits", type=int)
    ap.add_argument("--budget", choices=["int4", "int3"])
    args = ap.parse_args()
    cfg, tok, model = cfg_and_model(args.config)
    n_layers = model.config.num_hidden_layers
    extra_info = {"method": args.method, "quantizer": {k: cfg["quantization"][k] for k in
                                                       ("group_size", "scheme", "rounding", "scale_rule", "zero_point",
                                                        "metadata_dtype", "packing")}}
    if args.method == "awq_mixed":
        alloc = load_json(results_dir(cfg) / "sensitivity" / "bit_allocations.json")["allocations"][args.budget]
        bits_by_block = {int(k): v for k, v in alloc["bits_by_block"].items()}
        name = f"q3_mixed_{args.budget}"
        extra_info.update(allocation_file="results/task1/sensitivity/bit_allocations.json",
                          budget_bytes=alloc["budget_total_bytes"], bits_by_block=bits_by_block)
    else:
        bits_by_block = {i: args.bits for i in range(n_layers)}
        name = f"q1_rtn_b{args.bits}" if args.method == "rtn" else f"q2_awq_b{args.bits}"
    out = results_dir(cfg) / "conditions" / name
    alphas = {}
    t = time.perf_counter()
    if args.method != "rtn":
        for b in sorted(set(bits_by_block.values())):
            alphas[b] = awq_alphas(model, cfg, b)
        extra_info["awq_search_seconds"] = {b: a["search_seconds"] for b, a in alphas.items()}
        extra_info["awq_grid"] = cfg["quantization"]["awq"]["grid"]
        if args.method == "awq":
            eq_file = out / "awq_equivalence_check.json"
            if not eq_file.exists():
                save_json(equivalence_check(model, cfg, alphas[args.bits], OriginalWeights()), eq_file)
            extra_info["awq_equivalence_check"] = load_json(eq_file)
    torch.cuda.synchronize()
    t_apply = time.perf_counter()
    per_proj, extra_scales = apply_quant(model, cfg, args.method, bits_by_block, alphas)
    torch.cuda.synchronize()
    extra_info["quantize_seconds_incl_diagnostics"] = time.perf_counter() - t_apply
    extra_info["total_compression_seconds"] = time.perf_counter() - t
    save_json(per_proj, out / "per_projection.json")
    bits_by_name = {n: bits_by_block[i] for n, i, _, _ in eligible(model)}
    errs = np.array([r["calib_rel_output_error"] for r in per_proj.values()])
    w = np.array([r["numel"] for r in per_proj.values()])
    extra_info.update(calib_rel_output_error_mean=float(errs.mean()),
                      calib_rel_output_error_numel_weighted=float((errs * w).sum() / w.sum()),
                      execution="fake-quantized FP16 weights, dense FP16 kernels (no low-bit kernel)")
    st = storage(model, "quant", bits_by_name, extra_scales, cfg["quantization"]["group_size"])
    if args.method == "awq_mixed":
        st["within_budget"] = st["total_bytes"] <= extra_info["budget_bytes"]
        assert st["within_budget"], f"{name}: {st['total_bytes']} bytes exceeds budget {extra_info['budget_bytes']}"
    run_condition(name, model, tok, cfg, st, extra_info)


if __name__ == "__main__":
    main()
