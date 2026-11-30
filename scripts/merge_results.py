"""Merge the consolidated per-task results into results/all_results.json (null + note for anything missing).
python -m scripts.merge_results"""
from __future__ import annotations

from common.utils import environment_info, load_json, rel, save_json

FILES = {"task1": "results/task1/task1_results.json",
         "task2_partA_correctness": "results/task2/partA/correctness.json",
         "task2_partA_benchmark": "results/task2/partA/benchmark.json",
         "task2_partB": "results/task2/partB/partB_results.json",
         "task2_partC": "results/task2/partC/partC_results.json",
         "task3": "results/task3/task3_results.json", "leakage_check": "results/leakage_check.json",
         "setup_environment": "results/setup/environment.json", "setup_models": "results/setup/model_revisions.json",
         "setup_supplied_validation": "results/setup/supplied_data_validation.json"}


def main():
    out = {"environment_at_merge": environment_info()}
    for k, f in FILES.items():
        p = rel(f)
        out[k] = load_json(p) if p.exists() else {"value": None, "note": f"{f} not produced (step NOT RUN or FAILED)"}
    save_json(out, rel("results/all_results.json"))


if __name__ == "__main__":
    main()
