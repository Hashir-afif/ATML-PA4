"""Task 1 correctness tests (manual §1 Step 1): eligible-matrix and tied-weight enumeration, quantizer/packing round
trip and byte formula, exact pruning-mask counts.   python -m task1_compression.tests --config configs/task1.yaml"""
from __future__ import annotations

import argparse
import sys

import torch

from common.utils import log, save_json
from task1_compression.core import (PROJS, cfg_and_model, eligible, mask_2of4, pack_bits, param_accounting,
                                    quant_tensor_bytes, quantize_groups, results_dir, row_prune_mask, unpack_bits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    args = ap.parse_args()
    cfg, tok, model = cfg_and_model(args.config)
    checks = {}
    el = eligible(model)
    n_layers = model.config.num_hidden_layers
    checks["eligible_count"] = {"value": len(el), "expected": 7 * n_layers, "pass": len(el) == 7 * n_layers}
    names = {n for n, *_ in el}
    excluded_hit = [n for n, p in model.named_parameters() if n.removesuffix(".weight") in names and n.endswith("bias")]
    checks["eligible_excludes_biases_norms_embeddings"] = {
        "pass": all(p in PROJS for _, _, p, _ in el) and not any("embed" in n or "norm" in n or "lm_head" in n
                                                                 for n in names), "biases_seen": excluded_hit}
    acc = param_accounting(model)
    checks["tied_weights"] = {"tied": acc["tied_embeddings"], "config_tie": model.config.tie_word_embeddings,
                              "unique_params": acc["unique_params"],
                              "with_duplicates": acc["named_params_with_duplicates"],
                              "pass": acc["tied_embeddings"] == model.config.tie_word_embeddings}
    W = el[0][3].weight.detach()
    for b in (2, 3, 4, 8):
        w_hat, q, s, z = quantize_groups(W, b, cfg["quantization"]["group_size"])
        buf = pack_bits(q.cpu().numpy(), b)
        q2 = torch.from_numpy(unpack_bits(buf, b, q.numel())).reshape(q.shape).cuda()
        deq = (s.float().repeat_interleave(128, 1) * (q2.float() - z.float().repeat_interleave(128, 1))).half()
        zbuf = pack_bits(z.cpu().numpy(), b)
        formula = quant_tensor_bytes(*W.shape, b, 128)
        checks[f"quant_b{b}"] = {
            "roundtrip_exact": bool(torch.equal(deq, w_hat)),
            "max_rel_err": float(((w_hat.float() - W.float()).abs().max() / W.float().abs().max()).item()),
            "packed_payload_bytes": len(buf), "formula_payload": formula["payload"],
            "packed_meta_bytes": 2 * s.numel() + len(zbuf), "formula_meta": formula["metadata"],
            "pass": bool(torch.equal(deq, w_hat)) and len(buf) == formula["payload"]
            and 2 * s.numel() + len(zbuf) == formula["metadata"]}
    score = torch.rand(64, 256, device="cuda")
    m = row_prune_mask(score, 128)
    k = torch.randint(0, 256, (64,))
    mv = row_prune_mask(score, k.cuda())
    m24 = mask_2of4(score)
    checks["prune_masks"] = {"uniform_exact": bool(((~m).sum(1) == 128).all()),
                             "varying_exact": bool(((~mv).sum(1).cpu() == k).all()),
                             "2of4_exact": bool((m24.reshape(64, -1, 4).sum(-1) == 2).all()),
                             "keeps_largest_per_row": bool((score.masked_fill(~m, float("inf")).amin(1)
                                                            >= score.masked_fill(m, float("-inf")).amax(1)).all())}
    checks["prune_masks"]["pass"] = all(v for k_, v in checks["prune_masks"].items() if k_ != "pass")
    ok = all(c["pass"] for c in checks.values())
    save_json({"all_passed": ok, "checks": checks}, results_dir(cfg) / "tests.json")
    for k_, c in checks.items():
        log(f"{k_}: {'PASS' if c['pass'] else 'FAIL'}")
    if not ok:
        sys.exit("Task 1 tests failed")


if __name__ == "__main__":
    main()
