"""Target-bank vs exact-speculative-bank consistency at the prompt level (manual §3: correct speculative prefixes should
match the target-prefix law up to sampling uncertainty).   python -m task3_speculative.consistency_check

distribution.py reports record-level bootstrap intervals, which are too narrow because the records of one prompt come
from one sampled sequence. Here each prompt contributes one paired difference per position bin (mean over its records
in that bin, exact-spec bank minus teacher bank, both scored by the original draft against the target), using only
prompts whose sequences reach the bin in both banks; 95% percentile CI over prompts, 5,000 resamples, seed 6304.
"""
from __future__ import annotations

import argparse
import gzip
import json

import numpy as np

from common.utils import rel, save_json
from task3_speculative.common import cfg_load

BINS = ("[1,16]", "[17,32]", "[33,64]", "[65,192]")
METRICS = ("exp_accept", "target_entropy", "tv", "fkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    R = rel(cfg["paths"]["results"]) / "distribution"
    with gzip.open(R / "per_record.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if r["draft"] == "original" and r["bank"] in ("teacher", "exact_spec_original_gamma4")]
    rng = np.random.default_rng(cfg["seed"])
    out = {"unit": "prompt", "resamples": 5000, "seed": cfg["seed"], "draft_scored": "original", "bins": {}}
    for bn in BINS:
        for m in METRICS:
            per: dict = {}
            for r in rows:
                if r["bin"] == bn:
                    per.setdefault((r["prompt_id"], r["bank"]), []).append(r[m])
            pids = sorted({p for p, _ in per if (p, "teacher") in per and (p, "exact_spec_original_gamma4") in per})
            diff = np.array([np.mean(per[(p, "exact_spec_original_gamma4")]) - np.mean(per[(p, "teacher")]) for p in pids])
            boots = diff[rng.integers(0, len(diff), size=(5000, len(diff)))].mean(axis=1)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            out["bins"].setdefault(bn, {})[m] = {"n_prompts": len(pids), "spec_minus_teacher": float(diff.mean()),
                                                 "ci_low": float(lo), "ci_high": float(hi),
                                                 "ci_includes_zero": bool(lo <= 0 <= hi)}
    out["all_include_zero"] = all(v["ci_includes_zero"] for b in out["bins"].values() for v in b.values())
    save_json(out, R / "consistency_prompt_paired.json")
    print("all CIs include zero:", out["all_include_zero"])


if __name__ == "__main__":
    main()
