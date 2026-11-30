"""MQAR data for Task 2 Part B (manual §2 Part B): supplied generator, frozen dev/test files, cached training streams,
and the audit of every constraint the manual lists.

python -m task2_attention.mqar_data --config configs/task2.yaml   -> results/task2/partB/mqar_audit.json

Training examples come only from the supplied deterministic generator with split='train' (disjoint seeds from the
frozen 'development' / 'test' records). One 144,000-example stream (4,500 updates x 32) is cached per (K, regime);
each training seed reads it in its own seeded permutation.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

from common.utils import DATA, DATA_REPO, load_config, log, records, rel, save_json

sys.path.insert(0, str(DATA_REPO / "scripts"))
from mqar_generator import T, make_example, validate  # noqa: E402  (supplied, unchanged)

CACHE = rel("checkpoints/task2/mqar_cache")
KMAX = 16
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]


def to_arrays(exs: list[dict]) -> dict:
    n = len(exs)
    out = {"tokens": np.zeros((n, T), np.uint8), "qpos": np.full((n, KMAX), -1, np.int16),
           "answer": np.zeros((n, KMAX), np.uint8), "src": np.full((n, KMAX), -1, np.int16),
           "dist": np.full((n, KMAX), -1, np.int16), "K": np.zeros(n, np.uint8)}
    for i, e in enumerate(exs):
        k = e["K"]
        out["tokens"][i] = e["tokens"]
        out["qpos"][i, :k] = e["query_positions"]
        out["answer"][i, :k] = e["answer_ids"]
        out["src"][i, :k] = e["source_positions"]
        out["dist"][i, :k] = e["distances"]
        out["K"][i] = k
    return out


def _gen(args):
    k, regime, lo, hi = args
    return [make_example("train", k, regime, i) for i in range(lo, hi)]


def train_stream(k: int, regime: str, n: int) -> dict:
    """Cached training stream: indices 0..n-1 of the supplied generator's 'train' split for (K, regime)."""
    f = CACHE / f"train_K{k}_{regime}_n{n}.npz"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        chunks = [(k, regime, lo, min(lo + 4000, n)) for lo in range(0, n, 4000)]
        with Pool(min(16, len(chunks))) as pool:
            exs = [e for part in pool.map(_gen, chunks) for e in part]
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **to_arrays(exs))
        tmp.replace(f)
        log(f"cached MQAR train stream K={k} {regime} n={n}")
    return dict(np.load(f))


def frozen(split: str) -> dict:
    """Frozen supplied records grouped by (K, regime): split in {'test', 'development'}."""
    name = "mqar_test" if split == "test" else "mqar_development"
    groups: dict = {}
    for r in records(DATA / "mqar" / f"{name}.jsonl.gz"):
        groups.setdefault((r["K"], r["regime"]), []).append(r)
    return {key: to_arrays(sorted(v, key=lambda e: e["id"])) for key, v in sorted(groups.items())}


def _hash(tokens: np.ndarray) -> str:
    return hashlib.sha1(tokens.tobytes()).hexdigest()


def audit_arrays(a: dict, regime: str) -> dict:
    d = a["dist"][a["dist"] >= 0].astype(int)
    q, s = a["qpos"].astype(int), a["src"].astype(int)
    ok_q = q >= 0
    tokens = a["tokens"].astype(int)
    rows = np.arange(len(tokens))[:, None].repeat(KMAX, 1)
    key_match = (tokens[rows[ok_q], q[ok_q]] == tokens[rows[ok_q], s[ok_q]]).all()
    ans_match = (tokens[rows[ok_q], s[ok_q] + 1] == a["answer"][ok_q]).all()
    # values (128..191) may only occur at value slots 2j+1, j < K
    value_slots_only = True
    for i in range(len(tokens)):
        pos = np.where((tokens[i] >= 128) & (tokens[i] < 192))[0]
        value_slots_only &= bool(set(pos.tolist()) <= {2 * j + 1 for j in range(int(a["K"][i]))})
    nonoverlap = all(len(set(r[r >= 0].tolist())) == (r >= 0).sum() for r in a["qpos"])
    res = {"n_examples": len(tokens), "n_queries": int(ok_q.sum()), "distance_min": int(d.min()),
           "distance_max": int(d.max()), "distance_mean": float(d.mean()),
           "distance_bins": {f"[{lo},{hi})": int(((d >= lo) & (d < hi)).sum()) for lo, hi in BINS},
           "far_offsets_not_divisible_by_4_fraction": float((d % 4 != 0).mean()),
           "distinct_distances": int(len(set(d.tolist()))),
           "query_key_equals_source_key": bool(key_match), "answer_is_source_value": bool(ans_match),
           "values_only_in_value_slots": bool(value_slots_only), "query_slots_nonoverlapping": bool(nonoverlap)}
    if regime == "near":
        res["constraint_ok"] = bool((d >= 1).all() and (d < 64).all())
    elif regime == "far":
        res["constraint_ok"] = bool((d >= 128).all() and (d <= 250).all()) and len(set(d.tolist())) > 1
    else:
        res["constraint_ok"] = bool((d >= 1).all() and (d <= 250).all())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    b = cfg["part_b"]
    n = b["optim"]["updates"] * b["optim"]["batch"]
    out = {"generator": "atml-pa4-datasets/scripts/mqar_generator.py (unchanged)", "T": T, "streams": {}}
    hashes = {}
    for split in ("test", "development"):
        fz = frozen(split)
        for (k, regime), a in fz.items():
            out["streams"][f"{split}/K{k}/{regime}"] = audit_arrays(a, regime)
            hashes[split] = hashes.get(split, set()) | {_hash(t) for t in a["tokens"]}
    # every frozen record must equal the generator's output for its stated id (supplied invariant)
    sample = list(records(DATA / "mqar" / "mqar_test.jsonl.gz"))[::97]
    out["frozen_test_regenerates_exactly"] = all(
        r == make_example("test", r["K"], r["regime"], int(r["id"].rsplit("-", 1)[1])) for r in sample)
    for r in sample:
        validate(r)
    needed = sorted({(v["K"], v["regime"]) for v in b["runs"].values()})
    for k, regime in needed:
        a = train_stream(k, regime, n)
        out["streams"][f"train/K{k}/{regime}"] = audit_arrays(a, regime)
        hashes["train"] = hashes.get("train", set()) | {_hash(t) for t in a["tokens"]}
    out["overlap_exact_sequences"] = {f"{x}-{y}": len(hashes[x] & hashes[y]) for x, y in
                                      (("train", "test"), ("train", "development"), ("development", "test"))}
    out["all_constraints_ok"] = all(v["constraint_ok"] and v["query_key_equals_source_key"] and v["answer_is_source_value"]
                                    and v["values_only_in_value_slots"] and v["query_slots_nonoverlapping"]
                                    for v in out["streams"].values())
    save_json(out, rel(cfg["paths"]["results"]) / "partB" / "mqar_audit.json")
    log(f"MQAR audit: all constraints ok = {out['all_constraints_ok']}, overlaps {out['overlap_exact_sequences']}")
    if not out["all_constraints_ok"] or not out["frozen_test_regenerates_exactly"]:
        sys.exit("MQAR audit failed")


if __name__ == "__main__":
    main()
