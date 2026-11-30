"""Consolidated cost-model measurement for Task 3 (manual §3 cost model: c = draft step / target step, v_gamma =
gamma-token verification / target step).   python -m task3_speculative.cost_model

Why a separate step: the per-run isolated costs in speculate.py were measured at the end of each draft's evaluation,
hours apart, and the laptop GPU's clock state drifted between and within those runs (the same target step measured
31 to 110 ms; c ranged 0.81 to 1.08 across architecturally identical merged 0.5B drafts). Here the target and all five
drafts are loaded in ONE process and measured interleaved (rotating order each repetition) after a sustained warm-up,
so every draft is timed under the same GPU state; the target step is re-measured adjacent to every draft. Output: results/task3/cost_model.json.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common.qwen import load_model
from common.utils import environment_info, log, rel, save_json
from task3_speculative.common import cfg_load
from task3_speculative.sampler import HFRunner
from task3_speculative.speculate import load_draft

CONTEXTS = (64, 128, 256, 512)
NEW = (1, 3, 5)  # 1 = single decode step; 1 + gamma = verification of gamma proposals (+ last committed token)


@torch.no_grad()
def step_ms(runner: HFRunner, ids: list[int], L: int, n_new: int) -> float:
    runner.reset()
    runner.prefill(ids[:L])
    torch.cuda.synchronize()
    t = time.perf_counter()
    runner.feed(ids[L:L + n_new])
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    names = ["original"] + [f"{m}_s{s}" for m in ("off", "on") for s in cfg["distillation"]["seeds"]]
    # target + five drafts (~8.05 GB) exceed the 8 GB card, so the target stays on the GPU and the drafts live on the
    # CPU, each moved to the GPU only while it is measured (one draft at a time, rotating order every repetition)
    target = HFRunner(load_model(cfg["models"]["target"]["revision_key"]))
    drafts = {n: load_draft(cfg, n).cpu() for n in names}
    torch.cuda.empty_cache()
    g = torch.Generator().manual_seed(cfg["seed"])
    ids = torch.randint(0, 150000, (max(CONTEXTS) + 8,), generator=g).tolist()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 60:  # sustained warm-up so the GPU reaches its loaded clock state
        step_ms(target, ids, 256, 1)
    samples = {k: {(L, n): [] for L in CONTEXTS for n in NEW} for k in ["target"] + names}
    for rep in range(args.reps):
        rot = names[rep % len(names):] + names[:rep % len(names)]
        for k in rot:
            dr = HFRunner(drafts[k].cuda())
            for _ in range(3):  # re-warm after the transfer
                step_ms(dr, ids, 256, 1)
            for L in CONTEXTS:
                for n in NEW:
                    samples["target"][(L, n)].append(step_ms(target, ids, L, n))  # target adjacent to each draft
                    samples[k][(L, n)].append(step_ms(dr, ids, L, n))
            drafts[k] = drafts[k].cpu()
            del dr
            torch.cuda.empty_cache()
        log(f"cost model rep {rep + 1}/{args.reps}, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    out = {"unit": "ms (median over reps)", "reps": args.reps, "interleaved": True, "warmup_s": 60,
           "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
           "environment": environment_info(), "by_context": {}, "pooled": {}}
    med = {k: {key: float(np.median(v)) for key, v in s.items()} for k, s in samples.items()}
    for L in CONTEXTS:
        row = {"target_step": med["target"][(L, 1)], "target_verify_gamma2": med["target"][(L, 3)],
               "target_verify_gamma4": med["target"][(L, 5)],
               "v_gamma2": med["target"][(L, 3)] / med["target"][(L, 1)],
               "v_gamma4": med["target"][(L, 5)] / med["target"][(L, 1)], "drafts": {}}
        for n in names:
            row["drafts"][n] = {"draft_step": med[n][(L, 1)], "c": med[n][(L, 1)] / med["target"][(L, 1)]}
        out["by_context"][str(L)] = row
    for n in names:
        out["pooled"][n] = {"c_mean_over_contexts": float(np.mean([out["by_context"][str(L)]["drafts"][n]["c"]
                                                                   for L in CONTEXTS]))}
    out["pooled"]["v_gamma2_mean"] = float(np.mean([out["by_context"][str(L)]["v_gamma2"] for L in CONTEXTS]))
    out["pooled"]["v_gamma4_mean"] = float(np.mean([out["by_context"][str(L)]["v_gamma4"] for L in CONTEXTS]))
    out["iqr_ms_target_step_L256"] = [float(np.percentile(samples["target"][(256, 1)], q)) for q in (25, 75)]
    save_json(out, rel(cfg["paths"]["results"]) / "cost_model.json")
    log(f"pooled: {out['pooled']}")


if __name__ == "__main__":
    main()
