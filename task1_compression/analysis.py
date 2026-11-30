"""Task 1 consolidation: summary table, paired changes from FP16, paired bootstrap CIs (P3-P2, Q3-Q2), trade-off and
sensitivity figures, calibration-vs-held-out diagnostic, fixed-rule qualitative HellaSwag cases (manual §1 Step 9).
Runs with whatever conditions exist; missing ones are recorded as null with a note.
python -m task1_compression.analysis --config configs/task1.yaml"""
from __future__ import annotations

import argparse

import numpy as np

from common.plotting import plt, savefig
from common.stats import paired_bootstrap, paired_bootstrap_ppl
from common.utils import load_config, load_json, load_jsonl, rel, save_json

CONDITIONS = (["fp16"] + [f"p1_magnitude_s{s}" for s in (25, 50, 75)] + [f"p2_wanda_s{s}" for s in (25, 50, 75)]
              + ["p2_wanda_s50_2of4"] + [f"p3_nonuniform_s{s}" for s in (50, 75)]
              + [f"q1_rtn_b{b}" for b in (8, 4, 3)] + [f"q2_awq_b{b}" for b in (8, 4, 3)]
              + ["q3_mixed_int4", "q3_mixed_int3"])
PAIRS = [("p2_wanda_s50", "p3_nonuniform_s50"), ("p2_wanda_s75", "p3_nonuniform_s75"),
         ("q2_awq_b4", "q3_mixed_int4"), ("q2_awq_b3", "q3_mixed_int3"),
         ("p2_wanda_s50", "p2_wanda_s50_2of4"), ("p1_magnitude_s50", "p2_wanda_s50"), ("q1_rtn_b4", "q2_awq_b4"),
         ("q1_rtn_b3", "q2_awq_b3")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    R = rel(cfg["paths"]["results"])
    C = R / "conditions"
    out = {"conditions": {}, "paired_vs_fp16": {}, "bootstrap": {}, "missing": []}
    data = {}
    for c in CONDITIONS:
        if not (C / c / "summary.json").exists():
            out["conditions"][c] = None
            out["missing"].append({"condition": c, "note": "NOT RUN or not finished"})
            continue
        s = load_json(C / c / "summary.json")
        data[c] = {"summary": s, "wt": load_json(C / c / "ppl_wikitext2.json"), "c4": load_json(C / c / "ppl_c4_val.json"),
                   "hs": load_jsonl(C / c / "hellaswag_per_example.jsonl")}
        st = s["storage"]
        out["conditions"][c] = {
            "wikitext2_ppl": s["ppl_wikitext2"]["ppl"], "c4_ppl": s["ppl_c4_val"]["ppl"],
            "wikitext2_mean_nll": s["ppl_wikitext2"]["mean_nll"], "c4_mean_nll": s["ppl_c4_val"]["mean_nll"],
            "N_wikitext2": s["ppl_wikitext2"]["N_scored_tokens"], "N_c4": s["ppl_c4_val"]["N_scored_tokens"],
            "hellaswag_n": s["hellaswag"]["n"], "hellaswag_acc": s["hellaswag"]["acc"],
            "hellaswag_acc_norm": s["hellaswag"]["acc_norm"], "hellaswag_first512": s["hellaswag"]["first512"],
            "eligible_sparsity": 1 - st["eligible_nonzero_fraction"], "total_bytes": st["total_bytes"],
            "fp16_dense_bytes": st["fp16_dense_bytes"], "eligible_bytes": st["eligible_bytes"],
            "calib_rel_output_error": s.get("calib_rel_output_error_numel_weighted"),
            "prefill_512_s": s["latency"]["prefill_512"]["mean"], "prefill_2048_s": s["latency"]["prefill_2048"]["mean"],
            "decode_64_s": s["latency"]["decode_64"]["mean"],
            "peak_alloc_gb_prefill_2048": s["latency"]["prefill_2048"]["peak_allocated_gb"],
            "compression_seconds": s.get("compression_seconds_incl_diagnostics", s.get("total_compression_seconds"))}
    if "fp16" in data:
        base = out["conditions"]["fp16"]
        for c, v in out["conditions"].items():
            if v and c != "fp16":
                out["paired_vs_fp16"][c] = {k: v[k] - base[k] for k in ("wikitext2_ppl", "c4_ppl", "hellaswag_acc",
                                                                        "hellaswag_acc_norm")}
    n_boot = cfg["bootstrap"]["resamples"]
    for a, b in PAIRS:
        if a not in data or b not in data:
            out["bootstrap"][f"{b}-{a}"] = None
            continue
        res = {}
        for suite in ("wt", "c4"):
            res[f"ppl_{suite}"] = paired_bootstrap_ppl(data[a][suite]["per_window_nll_sum"],
                                                       data[a][suite]["per_window_count"],
                                                       data[b][suite]["per_window_nll_sum"],
                                                       data[b][suite]["per_window_count"], n=n_boot, seed=cfg["seed"])
        n = min(len(data[a]["hs"]), len(data[b]["hs"]))
        for key in ("correct", "correct_norm"):
            res[f"hellaswag_{key}"] = paired_bootstrap([r[key] for r in data[a]["hs"][:n]],
                                                       [r[key] for r in data[b]["hs"][:n]], n=n_boot, seed=cfg["seed"])
        out["bootstrap"][f"{b}-{a}"] = res
    sens = {}
    for f in ("pruning_allocations", "bit_allocations"):
        p = R / "sensitivity" / f"{f}.json"
        sens[f] = load_json(p) if p.exists() else None
    out["sensitivity_files_present"] = {k: v is not None for k, v in sens.items()}
    if sens["pruning_allocations"]:
        pa = sens["pruning_allocations"]
        out["p3_dev_vs_test"] = {}
        for s, fin in pa["final"].items():
            row = {"dev_nll_p3": fin["dev_nll"], "dev_nll_p2": fin["dev_nll_uniform_p2"]}
            for k, c in (("p3", f"p3_nonuniform_s{s}"), ("p2", f"p2_wanda_s{s}")):
                if out["conditions"].get(c):
                    row[f"wikitext2_mean_nll_{k}"] = out["conditions"][c]["wikitext2_mean_nll"]
                    row[f"c4_mean_nll_{k}"] = out["conditions"][c]["c4_mean_nll"]
            out["p3_dev_vs_test"][s] = row
    if sens["bit_allocations"]:
        out["q3_dev_vs_test"] = {k: {"dev_nll_q3": v["dev_nll_allocation"], "dev_nll_q2": v["dev_nll_uniform_q2"],
                                     "bits_by_block": v["bits_by_block"]}
                                 for k, v in sens["bit_allocations"]["allocations"].items()}
    out["qualitative"] = qualitative(data)
    save_json(out, R / "task1_results.json")
    figures(out, sens, R)


def qualitative(data: dict) -> dict:
    """Fixed rule (set before results): HellaSwag orders 0-4, plus the first five orders (by order) where the
    acc_norm prediction of p2_wanda_s50 or q2_awq_b3 differs from FP16. Shows candidate log-likelihoods across
    conditions for the same inputs."""
    if "fp16" not in data:
        return {"note": "fp16 missing"}
    base = {r["order"]: r for r in data["fp16"]["hs"]}
    changed = []
    for c in ("p2_wanda_s50", "q2_awq_b3"):
        if c in data:
            changed += [r["order"] for r in data[c]["hs"] if r["pred_norm"] != base[r["order"]]["pred_norm"]]
    orders = sorted(set([0, 1, 2, 3, 4] + sorted(set(changed))[:5]))
    rows = []
    for o in orders:
        row = {"order": o, "gold": base[o]["gold"], "by_condition": {}}
        for c, d in data.items():
            m = {r["order"]: r for r in d["hs"]}
            if o in m:
                row["by_condition"][c] = {"loglik": m[o]["loglik"], "pred_norm": m[o]["pred_norm"]}
        rows.append(row)
    return {"rule": qualitative.__doc__, "rows": rows}


def figures(out: dict, sens: dict, R):
    cond = {k: v for k, v in out["conditions"].items() if v}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for fam, label, marker in (("p1_magnitude_s", "P1 magnitude", "o"), ("p2_wanda_s", "P2 Wanda", "s"),
                               ("p3_nonuniform_s", "P3 nonuniform", "^")):
        pts = sorted((v["eligible_sparsity"], v) for k, v in cond.items() if k.startswith(fam) and "2of4" not in k)
        if "fp16" in cond:
            pts = [(0.0, cond["fp16"])] + pts
        for ax, key in zip(axes, ("wikitext2_ppl", "c4_ppl", "hellaswag_acc_norm")):
            ax.plot([p[0] for p in pts], [p[1][key] for p in pts], marker=marker, label=label)
    if "p2_wanda_s50_2of4" in cond:
        for ax, key in zip(axes, ("wikitext2_ppl", "c4_ppl", "hellaswag_acc_norm")):
            ax.scatter([cond["p2_wanda_s50_2of4"]["eligible_sparsity"]], [cond["p2_wanda_s50_2of4"][key]],
                       marker="x", color="k", label="Wanda 2:4")
    for ax, key, lab in zip(axes, ("wikitext2_ppl", "c4_ppl", "hellaswag_acc_norm"),
                            ("WikiText-2 PPL", "C4 val PPL", "HellaSwag acc_norm (n varies)")):
        ax.set_xlabel("eligible-weight sparsity")
        ax.set_ylabel(lab)
        if "ppl" in key:
            ax.set_yscale("log")
    axes[0].legend()
    fig.suptitle("Pruning: quality vs sparsity (Qwen2.5-1.5B)")
    savefig(fig, R / "figures" / "pruning_tradeoff")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for fam, label, marker in (("q1_rtn_b", "Q1 RTN", "o"), ("q2_awq_b", "Q2 AWQ-style", "s"),
                               ("q3_mixed_", "Q3 mixed", "^")):
        pts = sorted((v["total_bytes"] / 2**30, v) for k, v in cond.items() if k.startswith(fam))
        for ax, key in zip(axes, ("wikitext2_ppl", "c4_ppl", "hellaswag_acc_norm")):
            ax.plot([p[0] for p in pts], [p[1][key] for p in pts], marker=marker, label=label)
    for ax, key, lab in zip(axes, ("wikitext2_ppl", "c4_ppl", "hellaswag_acc_norm"),
                            ("WikiText-2 PPL", "C4 val PPL", "HellaSwag acc_norm")):
        if "fp16" in cond:
            ax.axhline(cond["fp16"][key], color="gray", ls="--", label="FP16")
        ax.set_xlabel("total packed model bytes (GiB, incl. metadata + FP16 params)")
        ax.set_ylabel(lab)
        if "ppl" in key:
            ax.set_yscale("log")
    axes[0].legend()
    fig.suptitle("Quantization: quality vs packed bytes")
    savefig(fig, R / "figures" / "quant_tradeoff")
    if sens.get("pruning_allocations"):
        pa = sens["pruning_allocations"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        ax[0].bar(range(len(pa["outlier_ratio_by_block"])), pa["outlier_ratio_by_block"])
        ax[0].set_xlabel("block")
        ax[0].set_ylabel("OWL outlier ratio (M=5)")
        for s, fin in pa["final"].items():
            ax[1].plot(fin["block_sparsity"], marker=".", label=f"global {s}% (lambda={fin['lambda']})")
            ax[1].plot(np.array(pa["isolated_block_probe"][s]) / max(pa["isolated_block_probe"][s]) * 0.1 + 0.1,
                       ls=":", alpha=0.6, label=f"isolated-removal dNLL (scaled), {s}%")
        ax[1].set_xlabel("block")
        ax[1].set_ylabel("allocated sparsity")
        ax[1].legend(fontsize=7)
        savefig(fig, R / "figures" / "p3_sensitivity_allocation")
    if sens.get("bit_allocations"):
        ba = sens["bit_allocations"]
        bits = ba["allowed_bits"]
        M = np.array([[ba["delta_dev_nll"][str(i)][str(b)] for b in bits] for i in range(len(ba["delta_dev_nll"]))])
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        im = ax[0].imshow(M.T, aspect="auto", cmap="viridis")
        ax[0].set_yticks(range(len(bits)), [f"{b}-bit" for b in bits])
        ax[0].set_xlabel("block")
        fig.colorbar(im, ax=ax[0], label="dev NLL increase")
        for name, a in ba["allocations"].items():
            ax[1].step(range(len(a["bits_by_block"])), [a["bits_by_block"][str(i)] for i in range(len(a["bits_by_block"]))],
                       where="mid", label=name)
        ax[1].set_xlabel("block")
        ax[1].set_ylabel("assigned bits")
        ax[1].legend()
        savefig(fig, R / "figures" / "q3_sensitivity_allocation")
    pts = [(v["calib_rel_output_error"], v["wikitext2_mean_nll"], k) for k, v in cond.items()
           if v.get("calib_rel_output_error") is not None]
    if pts:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.scatter([p[0] for p in pts], [p[1] for p in pts])
        for x, y, k in pts:
            ax.annotate(k, (x, y), fontsize=6)
        ax.set_xscale("log")
        ax.set_xlabel("calibration layer-output rel. error (numel-weighted)")
        ax.set_ylabel("WikiText-2 mean NLL")
        savefig(fig, R / "figures" / "calib_error_vs_heldout")


if __name__ == "__main__":
    main()
