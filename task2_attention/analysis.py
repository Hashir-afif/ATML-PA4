"""Task 2 consolidation.   python -m task2_attention.analysis --part B|C

B: learning curves for every mechanism, near/far/mixed accuracy by K, distance-by-load heatmaps (model trained at K,
   evaluated on every K), train-vs-test mask control, theoretical vs measured costs, B3 vs comparator.
C: single matched-budget table (FP16 reference + five policies), breakdown by length / evidence position /
   distractors, paired prompt bootstrap (>= 2,000 resamples) for principal differences, conditional-on-reference
   accuracy, systems table, fixed aligned examples (rule: first prompt of each length x position cell).
"""
from __future__ import annotations

import argparse

import numpy as np

from common.plotting import plt, savefig
from common.stats import paired_bootstrap
from common.utils import load_config, load_json, load_jsonl, rel, save_json

POLICIES = ("sink_recent", "question_aware", "int4_tokenwise", "int4_channelK", "hybrid_int2")


def part_b(cfg):
    b = cfg["part_b"]
    R = rel(cfg["paths"]["results"]) / "partB"
    runs = list(b["runs"]) + ["b3_K16"]
    out = {"runs": {}, "missing": []}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
    fams = {"dense": 0, "window": 1, "linear": 2, "dilated": 2, "b3": 3}
    for run in runs:
        per_seed = {}
        for s in b["seeds"]:
            f = R / "runs" / run / f"seed{s}" / "summary.json"
            if not f.exists():
                out["missing"].append(f"{run}/seed{s}")
                continue
            per_seed[s] = load_json(f)
        if not per_seed:
            continue
        cells = per_seed[next(iter(per_seed))]["final_test"].keys()
        agg = {}
        for cell in cells:
            accs = [v["final_test"][cell]["accuracy"] for v in per_seed.values()]
            bins = {bk: [v["final_test"][cell]["by_distance_bin"][bk] for v in per_seed.values()
                         if v["final_test"][cell]["by_distance_bin"][bk] is not None]
                    for bk in per_seed[next(iter(per_seed))]["final_test"][cell]["by_distance_bin"]}
            agg[cell] = {"mean": float(np.mean(accs)), "sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
                         "per_seed": accs, "by_bin_mean": {k: (float(np.mean(v)) if v else None) for k, v in bins.items()}}
        spec = per_seed[next(iter(per_seed))]["spec"]
        out["runs"][run] = {"spec": spec, "n_seeds": len(per_seed),
                            "trainable_params": per_seed[next(iter(per_seed))]["trainable_params"],
                            "train_seconds_mean": float(np.mean([v["train_seconds_excl_eval"] for v in per_seed.values()])),
                            "final_test": agg,
                            "dev_curve_own_cell": {s: {u: e["development"][f"K{spec['K']}/{spec['regime']}"]["accuracy"]
                                                       for u, e in v["evals"].items()} for s, v in per_seed.items()}}
        ax = axes[next(i for k, i in fams.items() if run.startswith(k))]
        for s, v in per_seed.items():
            ax.plot([c["update"] for c in v["train_curve"]], [c["loss"] for c in v["train_curve"]], lw=0.7,
                    label=f"{run} s{s}" if s == b["seeds"][0] else None)
    for ax, t in zip(axes, ("dense", "window", "linear / dilated", "B3")):
        ax.set_title(t)
        ax.set_xlabel("update")
        ax.set_yscale("log")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("training loss (query positions)")
    savefig(fig, R / "figures" / "learning_curves")
    # distance-by-load heatmaps (mixed test sets, seed mean)
    show = [r for r in runs if r in out["runs"]]
    if show:
        fig, axes = plt.subplots(1, len(show), figsize=(2.2 * len(show), 2.8), squeeze=False)
        for ax, run in zip(axes[0], show):
            M = np.array([[out["runs"][run]["final_test"][f"K{k}/mixed"]["by_bin_mean"][bk] or np.nan
                           for bk in ("[0,32)", "[32,64)", "[64,128)", "[128,256)")] for k in (4, 8, 16)])
            ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
            ax.set_title(f"{run}\n(trained K={out['runs'][run]['spec']['K']})", fontsize=6)
            ax.set_yticks(range(3), ["K4", "K8", "K16"], fontsize=6)
            ax.set_xticks(range(4), ["<32", "32-64", "64-128", ">=128"], fontsize=5, rotation=45)
        savefig(fig, R / "figures" / "distance_by_load_heatmaps")
    for name in ("mask_control", "forward_sweep", "mqar_audit", "b3_selection"):
        f = R / f"{name}.json"
        out[name] = load_json(f) if f.exists() else None
    if out["runs"].get("b3_K16") and out["runs"].get("linear_K16_mixed"):
        a = out["runs"]["linear_K16_mixed"]["final_test"]["K16/mixed"]["per_seed"]
        c = out["runs"]["b3_K16"]["final_test"]["K16/mixed"]["per_seed"]
        out["b3_vs_comparator"] = {"comparator_mean": float(np.mean(a)), "b3_mean": float(np.mean(c)),
                                   "difference": float(np.mean(c) - np.mean(a)),
                                   "params": {"b3": out["runs"]["b3_K16"]["trainable_params"],
                                              "comparator": out["runs"]["linear_K16_mixed"]["trainable_params"]}}
    save_json(out, R / "partB_results.json")


def part_c(cfg):
    c = cfg["part_c"]
    R = rel(cfg["paths"]["results"]) / "partC"
    ref = {r["id"]: r for r in load_jsonl(R / "reference" / "per_prompt.jsonl")}
    pol = {p: {r["id"]: r for r in load_jsonl(R / p / "per_prompt.jsonl")} for p in POLICIES
           if (R / p / "per_prompt.jsonl").exists()}
    ids = sorted(ref)
    out = {"n_prompts": len(ids), "table": {}, "breakdown": {}, "bootstrap": {}, "missing": [p for p in POLICIES
                                                                                             if p not in pol]}
    out["table"]["fp16_reference"] = {"accuracy": float(np.mean([ref[i]["correct"] for i in ids])),
                                      "gold_nll_mean": float(np.mean([ref[i]["gold_nll"] for i in ids])),
                                      "realized_fraction_of_fp16": 1.0}
    for p, rows in pol.items():
        common = [i for i in ids if i in rows]
        rs = [rows[i] for i in common]
        ref_ok = [i for i in common if ref[i]["correct"]]
        ev = [r["evidence_fp16_retained_fraction"] for r in rs if r["evidence_fp16_retained_fraction"] is not None]
        out["table"][p] = {
            "n": len(rs), "accuracy": float(np.mean([r["correct"] for r in rs])),
            "accuracy_conditional_on_reference_correct": float(np.mean([rows[i]["correct"] for i in ref_ok])) if ref_ok else None,
            "gold_nll_mean": float(np.mean([r["gold_nll"] for r in rs])),
            "reference_output_nll_mean": float(np.mean([r["reference_output_nll"] for r in rs])),
            "kl_post_prefill_mean": float(np.mean([r["kl_post_prefill"] for r in rs])),
            "kl_teacher_forced_mean": float(np.mean([r["kl_teacher_forced_mean"] for r in rs])),
            "evidence_fp16_retained_mean": float(np.mean(ev)) if ev else None,
            "actual_bytes_mean": float(np.mean([r["actual_bytes"] for r in rs])),
            "budget_bytes_mean": float(np.mean([r["budget_bytes"] for r in rs])),
            "all_within_budget": all(r["within_budget"] for r in rs),
            "realized_fraction_of_fp16_mean": float(np.mean([r["realized_fraction_of_fp16"] for r in rs])),
            "scoring_s_mean": float(np.mean([r["scoring_s"] for r in rs])),
            "prefill_s_mean": float(np.mean([r["prefill_s"] for r in rs])),
            "compress_s_mean": float(np.mean([r["compress_s"] for r in rs])),
            "decode_s_mean": float(np.mean([r["decode_s"] for r in rs])),
            "peak_allocated_gb_max": float(np.max([r["peak_allocated_gb"] for r in rs])),
            **({"k_rel_err_mean": float(np.mean([r["k_rel_err"] for r in rs])),
                "v_rel_err_mean": float(np.mean([r["v_rel_err"] for r in rs]))} if "k_rel_err" in rs[0] else {})}
        for factor in ("target_tokens", "position", "distractors"):
            for val in sorted({r[factor] for r in rs}, key=str):
                sub = [r for r in rs if r[factor] == val]
                out["breakdown"].setdefault(p, {})[f"{factor}={val}"] = {
                    "n": len(sub), "accuracy": float(np.mean([r["correct"] for r in sub])),
                    "reference_accuracy": float(np.mean([ref[r["id"]]["correct"] for r in sub])),
                    "gold_nll_mean": float(np.mean([r["gold_nll"] for r in sub]))}
    pairs = [("question_aware", "sink_recent"), ("int4_channelK", "int4_tokenwise"), ("hybrid_int2", "question_aware"),
             ("hybrid_int2", "int4_channelK"), ("int4_channelK", "question_aware")]
    for a, b in pairs:
        if a in pol and b in pol:
            common = [i for i in ids if i in pol[a] and i in pol[b]]
            out["bootstrap"][f"{a}-{b}"] = paired_bootstrap([pol[b][i]["correct"] for i in common],
                                                            [pol[a][i]["correct"] for i in common],
                                                            n=c["bootstrap_resamples"], seed=cfg["seed"])
    for p in pol:
        common = [i for i in ids if i in pol[p]]
        out["bootstrap"][f"{p}-fp16_reference"] = paired_bootstrap([ref[i]["correct"] for i in common],
                                                                   [pol[p][i]["correct"] for i in common],
                                                                   n=c["bootstrap_resamples"], seed=cfg["seed"])
    for name in ("c1_validation", "codec_benchmark"):
        f = R / f"{name}.json"
        out[name] = load_json(f) if f.exists() else None
    cells = {}
    for i in ids:  # fixed rule: first prompt (by id) of each length x evidence-position cell, distractors = 8
        r = ref[i]
        key = (r["target_tokens"], r["position"])
        if r["distractors"] == 8 and key not in cells:
            cells[key] = i
    out["aligned_examples"] = [{"id": i, "reference": ref[i]["output_text"],
                                **{p: pol[p][i]["output_text"] for p in pol if i in pol[p]},
                                "evidence_fp16_retained": {p: pol[p][i]["evidence_fp16_retained_fraction"]
                                                           for p in pol if i in pol[p]}} for i in cells.values()]
    if pol:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        names = ["fp16_reference"] + list(pol)
        ax.bar(range(len(names)), [out["table"][n]["accuracy"] for n in names])
        ax.set_xticks(range(len(names)), names, rotation=30, fontsize=7)
        ax.set_ylabel("exact-match accuracy (180 prompts)")
        savefig(fig, R / "figures" / "kv_accuracy")
    save_json(out, R / "partC_results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--part", required=True, choices=["B", "C"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    part_b(cfg) if args.part == "B" else part_c(cfg)


if __name__ == "__main__":
    main()
