"""Exact and near-exact overlap checks between every training/calibration file and its evaluation files, and between
evaluation suites (manual "Before You Submit").   python -m scripts.leakage_check  -> results/leakage_check.json

Near-exact = shared token 13-grams (Task 1, token windows) or shared word 8-grams after lower-casing and
punctuation stripping (text prompts). Exact = identical sequences / normalised texts.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from common.utils import DATA, load_jsonl, records, rel, save_json


def ngrams(seq, n):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def norm_words(t: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", t.lower()).split()


def token_overlap(a: list[list[int]], b: list[list[int]], n: int = 13) -> dict:
    ga = set().union(*(ngrams(s, n) for s in a))
    hits = [len(ngrams(s, n) & ga) for s in b]
    exact = len({tuple(s) for s in a} & {tuple(s) for s in b})
    return {"exact_sequence_matches": exact, "eval_items_with_shared_13gram": int(sum(h > 0 for h in hits)),
            "n_eval_items": len(b), "shared_13grams_total": int(sum(hits))}


def text_overlap(a: list[str], b: list[str], n: int = 8) -> dict:
    ga = set().union(*(ngrams(norm_words(t), n) for t in a)) if a else set()
    na = {" ".join(norm_words(t)) for t in a}
    hits = [len(ngrams(norm_words(t), n) & ga) for t in b]
    return {"exact_normalised_matches": sum(" ".join(norm_words(t)) in na for t in b),
            "eval_items_with_shared_8gram": int(sum(h > 0 for h in hits)), "n_eval_items": len(b)}


def main():
    P = DATA / "public_locked"
    out = {}
    calib = [r["token_ids"] for r in records(P / "c4_calibration_locked.jsonl.gz")]
    dev = [r["token_ids"] for r in records(P / "c4_development_locked.jsonl.gz")]
    wt = [r["token_ids"] for r in records(P / "wikitext2_test_windows_locked.jsonl.gz")]
    c4v = [r["token_ids"] for r in records(P / "c4_validation_windows_locked.jsonl.gz")]
    from transformers import AutoTokenizer
    from common.utils import model_revision
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", revision=model_revision("model_base"))
    hs = []
    for r in records(P / "hellaswag_val_locked.jsonl.gz"):
        e = r["example"]
        hs.append(tok(e["ctx"] + " " + " ".join(e["endings"]), add_special_tokens=False)["input_ids"])
    out["task1"] = {
        "calibration_vs_development": token_overlap(calib, dev),
        "calibration_vs_wikitext2": token_overlap(calib, wt), "calibration_vs_c4_val": token_overlap(calib, c4v),
        "calibration_vs_hellaswag": token_overlap(calib, hs), "development_vs_wikitext2": token_overlap(dev, wt),
        "development_vs_c4_val": token_overlap(dev, c4v), "development_vs_hellaswag": token_overlap(dev, hs),
        "wikitext2_vs_c4_val": token_overlap(wt, c4v),
        "row_ids": {"calibration_dev_shared_c4_rows": len({r["source_row"] for r in records(P / "c4_calibration_locked.jsonl.gz")}
                                                          & {r["source_row"] for r in records(P / "c4_development_locked.jsonl.gz")})}}
    cache = rel("checkpoints/task2/mqar_cache")
    h = lambda t: hashlib.sha1(bytes(t)).hexdigest()
    test = {h(r["tokens"]) for r in records(DATA / "mqar" / "mqar_test.jsonl.gz")}
    devm = {h(r["tokens"]) for r in records(DATA / "mqar" / "mqar_development.jsonl.gz")}
    train = set()
    for f in sorted(cache.glob("train_*.npz")):
        train |= {hashlib.sha1(bytes(t.tolist())).hexdigest() for t in np.load(f)["tokens"]}
    out["task2b_mqar"] = {"train_cached_streams": len(list(cache.glob("train_*.npz"))), "train_vs_test": len(train & test),
                          "train_vs_development": len(train & devm), "development_vs_test": len(devm & test)}
    out["task2c"] = {"development_prompts_used": 0,
                     "note": "retention parameters (8 sinks, 64 recent, shared ranking) are fixed by the manual/config; "
                             "no development prompts were used, so no dev/final overlap is possible"}
    gtr = [r["example"]["question"] for r in records(P / "gsm8k_train_locked.jsonl.gz")]
    gte = [r["example"]["question"] for r in records(P / "gsm8k_test_locked.jsonl.gz")]
    str_ = [r["input"] for r in records(DATA / "short_form" / "short_train.jsonl")]
    ste = [r["input"] for r in records(DATA / "short_form" / "short_test.jsonl")]
    out["task3"] = {"gsm8k_train_vs_test": text_overlap(gtr, gte), "short_train_vs_test": text_overlap(str_, ste),
                    "gsm8k_train_vs_short_test": text_overlap(gtr, ste)}
    pool = rel("results/task3/training/teacher_pool.jsonl")
    if pool.exists():
        ids = {r["source_id"] for r in load_jsonl(pool)}
        out["task3"]["teacher_pool_sources_all_training_ids"] = all(i.startswith("GSM8K-train-") or i.startswith("SHORT-train")
                                                                    or i in {r["id"] for r in records(DATA / "short_form" / "short_train.jsonl")}
                                                                    for i in ids)
    bank_prompts = set()
    for f in [DATA / "prefix_banks" / "prefix_banks_locked.jsonl.gz", *rel("results/task3/banks").glob("*.jsonl.gz")]:
        if Path(f).exists():
            bank_prompts |= {r["prompt"] for r in records(f)}
    out["task3"]["bank_prompts_vs_training_prompts"] = text_overlap(gtr + str_, sorted(bank_prompts))
    flags = []
    for task, d in out.items():
        for k, v in d.items():
            if isinstance(v, dict):
                if v.get("exact_sequence_matches") or v.get("exact_normalised_matches"):
                    flags.append(f"{task}.{k}")
            elif isinstance(v, int) and k.startswith(("train_vs", "development_vs")) and v > 0:
                flags.append(f"{task}.{k}")
    out["exact_overlap_flags"] = flags
    save_json(out, rel("results/leakage_check.json"))
    print("leakage check written; exact-overlap flags:", flags or "none")


if __name__ == "__main__":
    main()
