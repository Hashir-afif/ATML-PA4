"""Task 3 consolidation (manual §3 Steps 6-7, Required Evidence): speculative outcomes per draft x gamma x workload x
output-length bin, paired prompt-bootstrap CIs, measured vs predicted speedup and break-even acceptance, training
curves/costs, amortised deployment break-even, distribution and answer-quality tables.
python -m task3_speculative.analysis"""
from __future__ import annotations

import argparse

import numpy as np

from common.plotting import plt, savefig
from common.stats import paired_bootstrap
from common.utils import load_json, load_jsonl, rel, save_json
from task3_speculative.common import cfg_load

LEN_BINS = [(1, 16), (17, 32), (33, 63), (64, 64)]


def predicted_speedup(alpha: float, gamma: int, c: float, v: float) -> float:
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even(gamma: int, c: float, v: float) -> float | None:
    """Smallest alpha in [0,1] with 1 + sum_j alpha^j > gamma c + v (None if none exists)."""
    grid = np.linspace(0, 1, 100001)
    ok = 1 + sum(grid ** j for j in range(1, gamma + 1)) > gamma * c + v
    return float(grid[np.argmax(ok)]) if ok.any() else None


def per_prompt(rows, cond, key):
    out = {}
    for r in rows:
        if r["condition"] == cond:
            out.setdefault((r["prompt_id"], r["rep"]), []).append(r[key])
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    R = rel(cfg["paths"]["results"])
    nb = cfg["evaluation"]["bootstrap_resamples"]
    drafts = ["original"] + [f"{m}_s{s}" for m in ("off", "on") for s in cfg["distillation"]["seeds"]]
    out = {"spec": {}, "bootstrap": {}, "missing": []}
    # cost model: the consolidated interleaved measurement (cost_model.py) when available; the per-run isolated costs
    # measured at the end of each evaluation run are kept for reference only (GPU clock state drifted between runs)
    cm_file = R / "cost_model.json"
    cm = load_json(cm_file) if cm_file.exists() else None
    out["cost_model_source"] = "results/task3/cost_model.json (interleaved, one process)" if cm else         "per-run isolated costs (cost_model.json missing)"
    rows_by = {}
    for d in drafts:
        f = (R / "baseline" if d == "original" else R / "spec_eval" / d) / "per_run.jsonl"
        sfile = f.with_name("summary.json")
        if not sfile.exists():
            out["missing"].append(d)
            continue
        rows = load_jsonl(f)
        rows_by[d] = rows
        meta = load_json(sfile)
        costs = meta["costs"]["by_context"]
        cm_costs = cm["by_context"] if cm else None
        Lmean = np.mean([r["prompt_tokens"] for r in rows])
        cL = min(costs, key=lambda L: abs(int(L) - Lmean))
        res = {"cost_context_used": int(cL), "mean_prompt_tokens": float(Lmean)}
        for g in cfg["evaluation"]["gammas"]:
            cond = f"spec_gamma{g}"
            rs = [r for r in rows if r["condition"] == cond]
            alpha = sum(r["accepted"] for r in rs) / sum(r["examined"] for r in rs)
            c_run, v_run = costs[cL]["c"], costs[cL][f"v_gamma{g}"]
            if cm_costs:
                cmL = min(cm_costs, key=lambda L: abs(int(L) - Lmean))
                c, v = cm_costs[cmL]["drafts"][d]["c"], cm_costs[cmL][f"v_gamma{g}"]
            else:
                c, v = c_run, v_run
            tt = per_prompt(rows, "target_only", "tokens_per_s")
            ts = per_prompt(rows, cond, "tokens_per_s")
            lt = per_prompt(rows, "target_only", "t_total")
            ls = per_prompt(rows, cond, "t_total")
            keys = sorted(set(tt) & set(ts))
            ratio = [ts[k] / tt[k] for k in keys]
            by = {}
            for dom in ("math", "familiar", "shifted"):
                rd = [r for r in rs if r["domain"] == dom]
                if rd:
                    by[dom] = {"accept_examined": sum(r["accepted"] for r in rd) / max(1, sum(r["examined"] for r in rd)),
                               "tokens_per_s": float(np.mean([r["tokens_per_s"] for r in rd])),
                               "target_passes_per_token": sum(r["target_forwards"] for r in rd) / sum(r["output_tokens"] for r in rd),
                               "eos_fraction": float(np.mean([r["eos"] for r in rd]))}
            for lo, hi in LEN_BINS:
                rd = [r for r in rs if lo <= r["output_tokens"] <= hi]
                if rd:
                    by[f"len[{lo},{hi}]"] = {"n": len(rd), "accept_examined": sum(r["accepted"] for r in rd) /
                                             max(1, sum(r["examined"] for r in rd)),
                                             "tokens_per_s": float(np.mean([r["tokens_per_s"] for r in rd]))}
            res[f"gamma{g}"] = {
                "alpha_hat": alpha, "c": c, "v": v, "c_per_run_isolated": c_run, "v_per_run_isolated": v_run,
                "predicted_speedup": predicted_speedup(alpha, g, c, v),
                "break_even_alpha": break_even(g, c, v),
                "measured_throughput_ratio_mean": float(np.mean(ratio)),
                "measured_throughput_ratio_ci": paired_bootstrap(np.ones(len(keys)), ratio, n=nb, seed=cfg["seed"]),
                "measured_latency_ratio_target_over_spec": float(np.sum([lt[k] for k in keys]) / np.sum([ls[k] for k in keys])),
                "accept_proposed": sum(r["accepted"] for r in rs) / sum(r["proposed"] for r in rs),
                "mean_accepted_per_verification": float(np.mean([r["mean_accepted_per_verification"] for r in rs])),
                "target_passes_per_token": sum(r["target_forwards"] for r in rs) / sum(r["output_tokens"] for r in rs),
                "draft_forwards_per_token": sum(r["draft_forwards"] for r in rs) / sum(r["output_tokens"] for r in rs),
                "time_split_mean_s": {k: float(np.mean([r[k] for r in rs])) for k in
                                      ("t_prefill", "t_draft", "t_verify", "t_accept", "t_cache", "host_overhead_s")},
                "peak_allocated_gb_max": float(max(r["peak_allocated_gb"] for r in rs)), "by_workload_and_length": by}
        out["spec"][d] = res
    # paired comparisons of acceptance and throughput between drafts (prompt x rep units)
    for g in cfg["evaluation"]["gammas"]:
        cond = f"spec_gamma{g}"
        for a, b in [("original", d) for d in drafts[1:]] + [(f"off_s{s}", f"on_s{s}") for s in cfg["distillation"]["seeds"]]:
            if a in rows_by and b in rows_by:
                # absolute tokens/s is NOT compared across drafts: each draft's run happened under a different GPU
                # clock state (the identical target-only condition ranged 9.4 to 27 tok/s across runs). The valid
                # cross-draft speed comparison is the within-run ratio spec / adjacent target-only.
                ra = {k: v / per_prompt(rows_by[a], "target_only", "tokens_per_s")[k]
                      for k, v in per_prompt(rows_by[a], cond, "tokens_per_s").items()}
                rb = {k: v / per_prompt(rows_by[b], "target_only", "tokens_per_s")[k]
                      for k, v in per_prompt(rows_by[b], cond, "tokens_per_s").items()}
                for key, (pa, pb) in (("accept_rate_examined", (per_prompt(rows_by[a], cond, "accept_rate_examined"),
                                                                 per_prompt(rows_by[b], cond, "accept_rate_examined"))),
                                      ("throughput_ratio_vs_target_only", (ra, rb))):
                    k = sorted(set(pa) & set(pb))
                    out["bootstrap"][f"{b}-{a}|gamma{g}|{key}"] = paired_bootstrap([pa[x] for x in k], [pb[x] for x in k],
                                                                                   n=nb, seed=cfg["seed"])
    # training: costs, curves, amortised break-even
    train = {}
    pool_cost = R / "training" / "teacher_pool_cost.json"
    pool_s = load_json(pool_cost)["seconds"] if pool_cost.exists() else None
    merge = load_json(R / "training" / "merge_check.json") if (R / "training" / "merge_check.json").exists() else {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for d in drafts[1:]:
        sf = R / "training" / d / "summary.json"
        if not sf.exists():
            continue
        s = load_json(sf)
        ups = load_jsonl(R / "training" / d / "updates.jsonl")
        cum = np.cumsum([u["tokens"] for u in ups])
        ax[0 if d.startswith("off") else 1].plot(cum, [u["kl_per_token"] for u in ups], label=d)
        total = sum(s["costs_s"].values()) + (merge.get(d, {}).get("merge_seconds") or 0)
        if d.startswith("off") and pool_s:
            # one frozen pool serves both off-policy seeds: charge half to each seed (the full pool cost is reported once
            # under training_pool_seconds); a single deployed off-policy draft would pay the whole pool
            total += pool_s / len(cfg["distillation"]["seeds"])
        train[d] = {**{k: s[k] for k in ("updates", "skipped_updates", "presentations", "scored_tokens", "costs_s",
                                         "peak_allocated_gb", "adapter_params", "student_params")},
                    "teacher_pool_seconds_charged": (pool_s / len(cfg["distillation"]["seeds"])) if d.startswith("off") and pool_s else 0.0,
                    "merge_seconds": merge.get(d, {}).get("merge_seconds"), "total_training_cost_s": total}
        if d in out["spec"]:
            for g in cfg["evaluation"]["gammas"]:
                rs = rows_by[d]
                ls, lt = per_prompt(rs, f"spec_gamma{g}", "t_total"), per_prompt(rs, "target_only", "t_total")
                saving = float(np.mean([lt[k] - ls[k] for k in set(ls) & set(lt)]))
                train[d][f"saving_per_request_s_gamma{g}"] = saving
                train[d][f"requests_to_break_even_gamma{g}"] = total / saving if saving > 0 else None
    for a, t in zip(ax, ("off-policy", "on-policy")):
        a.set_xlabel("teacher-scored tokens")
        a.set_ylabel("forward KL per token")
        a.set_title(t)
        a.legend()
    savefig(fig, R / "figures" / "distillation_curves")
    out["training"] = train
    out["training_pool_seconds"] = pool_s
    for name in ("distribution", "answer_quality", "fixed64", "unmerged"):
        f = R / name / "summary.json"
        out[name] = load_json(f) if f.exists() else None
    if out["distribution"]:  # compact headline table: expected acceptance on positions 1-64
        agg = out["distribution"]["aggregates"]
        out["distribution_headline"] = {k: v["exp_accept"] for k, v in agg.items() if k.endswith("|all|short_positions_1_64")}
    if out["spec"]:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for d, res in out["spec"].items():
            xs = [res[f"gamma{g}"]["predicted_speedup"] for g in cfg["evaluation"]["gammas"]]
            ys = [res[f"gamma{g}"]["measured_throughput_ratio_mean"] for g in cfg["evaluation"]["gammas"]]
            ax.scatter(xs, ys, label=d)
        lim = [0.3, 2.5]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("predicted speedup S_hat (cost model)")
        ax.set_ylabel("measured throughput ratio (spec / target-only)")
        ax.legend(fontsize=7)
        savefig(fig, R / "figures" / "predicted_vs_measured_speedup")
    save_json(out, R / "task3_results.json")


if __name__ == "__main__":
    main()
