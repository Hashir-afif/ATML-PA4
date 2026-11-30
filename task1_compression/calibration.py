"""Calibration statistics on the 128 supplied C4 training sequences (manual §1 Calibration): per-projection input
feature L2 norms ||X_j||_2 (Wanda), mean |x_j| (AWQ), and a fixed sample of input rows for layer-output error and the
AWQ scale search.   python -m task1_compression.calibration --config configs/task1.yaml"""
from __future__ import annotations

import argparse
import time

import torch

from common.utils import log, save_json
from task1_compression.core import CALIB_DIR, PROJS, calib_layer_path, cfg_and_model, load_token_seqs, results_dir

HOOKED = {"q_proj": "attn_in", "o_proj": "o_in", "gate_proj": "mlp_in", "down_proj": "down_in"}
SHARES = {"q_proj": "q_proj", "k_proj": "q_proj", "v_proj": "q_proj", "o_proj": "o_proj",
          "gate_proj": "gate_proj", "up_proj": "gate_proj", "down_proj": "down_proj"}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    args = ap.parse_args()
    cfg, tok, model = cfg_and_model(args.config)
    c = cfg["calibration"]
    seqs = load_token_seqs(cfg["data"]["calibration"])
    assert len(seqs) == 128 and all(len(s) == 512 for s in seqs)
    n_tok = len(seqs) * 512
    g = torch.Generator().manual_seed(cfg["seed"])
    sample_idx = torch.sort(torch.randperm(n_tok, generator=g)[: c["sample_tokens"]]).values
    acc, samples, hooks = {}, {}, []
    pos = {"offset": 0}

    def make_hook(i, proj):
        key = (i, proj)

        def hook(mod, inp):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            st = acc.setdefault(key, {"sumsq": torch.zeros(x.shape[1], device="cuda"),
                                      "sumabs": torch.zeros(x.shape[1], device="cuda")})
            st["sumsq"] += x.pow(2).sum(0)
            st["sumabs"] += x.abs().sum(0)
            lo, hi = pos["offset"], pos["offset"] + x.shape[0]
            sel = sample_idx[(sample_idx >= lo) & (sample_idx < hi)] - lo
            samples.setdefault(key, []).append(x[sel.cuda()].half().cpu())
        return hook

    for i, layer in enumerate(model.model.layers):
        for proj in HOOKED:
            mod = getattr(layer.self_attn, proj) if proj in ("q_proj", "o_proj") else getattr(layer.mlp, proj)
            hooks.append(mod.register_forward_pre_hook(make_hook(i, proj)))
    t = time.perf_counter()
    bs = c["batch"]
    for b in range(0, len(seqs), bs):
        model.model(input_ids=torch.tensor(seqs[b:b + bs]).cuda())
        pos["offset"] += bs * 512
    for h in hooks:
        h.remove()
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"n_sequences": len(seqs), "n_tokens": n_tok, "sample_tokens": c["sample_tokens"],
               "sample_seed": cfg["seed"], "seconds": time.perf_counter() - t, "projections": {}}
    for i in range(model.config.num_hidden_layers):
        stats = {}
        for proj in PROJS:
            a = acc[(i, SHARES[proj])]
            stats[proj] = {"l2norm": a["sumsq"].sqrt().cpu(), "absmean": (a["sumabs"] / n_tok).cpu()}
            n = stats[proj]["l2norm"]
            summary["projections"][f"{i}.{proj}"] = {"norm_mean": float(n.mean()), "norm_max": float(n.max()),
                                                     "norm_max_over_median": float(n.max() / n.median())}
        smp = {HOOKED[p]: torch.cat(samples[(i, p)]) for p in HOOKED}
        torch.save({"stats": stats, "samples": smp, "n_tokens": n_tok}, calib_layer_path(i))
    save_json(summary, results_dir(cfg) / "calibration" / "input_norms_summary.json")
    log(f"calibration statistics saved ({summary['seconds']:.1f} s)")


if __name__ == "__main__":
    main()
