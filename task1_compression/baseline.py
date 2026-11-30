"""Unchanged FP16 baseline with the shared evaluation protocol (manual §1 Step 1).
python -m task1_compression.baseline --config configs/task1.yaml"""
from __future__ import annotations

import argparse

from task1_compression.core import cfg_and_model
from task1_compression.evaluate import run_condition, storage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task1.yaml")
    args = ap.parse_args()
    cfg, tok, model = cfg_and_model(args.config)
    run_condition("fp16", model, tok, cfg, storage(model, "dense"), {"method": "unchanged FP16 baseline"})


if __name__ == "__main__":
    main()
