"""Distribution alignment on common prefix banks (manual §3 Step 5).   python -m task3_speculative.distribution

Banks: teacher and original_draft (supplied recipe), exact_spec_original_gamma4 (ours), and each trained student's
frozen own-rollout bank. Every draft (original, off/on x 2 seeds, merged) and the target are evaluated on the SAME
saved prefixes. Records sharing (bank, prompt) are prefixes of one source sequence, so one forward per model and group
gives all positions. Per record: forward KL(p||q), reverse KL(q||p), TV, greedy agreement, expected one-token
acceptance 1 - TV (temperature 1, full vocabulary, fp32). Aggregates are token-weighted (one token per record) by
bank x workload (math / familiar / shifted) x position bin.
"""
from __future__ import annotations

import argparse
import gzip
import json

import numpy as np
import torch
from scipy.stats import ks_2samp

from common.qwen import load_model, load_tokenizer
from common.stats import bootstrap_mean, paired_bootstrap
from common.utils import log, rel, save_json
from task3_speculative.common import banks_dir, cfg_load, chat_ids, test_prompts
from task3_speculative.prefix_banks import SUPPLIED
from task3_speculative.speculate import load_draft

BINS = [(1, 16), (17, 32), (33, 64), (65, 192)]


def pbin(pos: int) -> str:
    return next(f"[{lo},{hi}]" for lo, hi in BINS if lo <= pos <= hi)


def read_bank(path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f]


@torch.no_grad()
def metrics(p_logits: torch.Tensor, q_logits: torch.Tensor) -> dict:
    lp, lq = torch.log_softmax(p_logits.float(), -1), torch.log_softmax(q_logits.float(), -1)
    p, q = lp.exp(), lq.exp()
    tv = 0.5 * (p - q).abs().sum(-1)
    return {"fkl": (p * (lp - lq)).sum(-1), "rkl": (q * (lq - lp)).sum(-1), "tv": tv,
            "greedy_agree": (p.argmax(-1) == q.argmax(-1)).float(), "exp_accept": 1 - tv,
            "target_entropy": -(p * lp).sum(-1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    R = rel(cfg["paths"]["results"]) / "distribution"
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    domain = {p["prompt_id"]: p["domain"] for p in test_prompts(cfg)}
    drafts = ["original"] + [f"{m}_s{s}" for m in ("off", "on") for s in cfg["distillation"]["seeds"]]
    banks = {}
    if SUPPLIED.exists():
        for r in read_bank(SUPPLIED):
            banks.setdefault(r["bank"], []).append(r)
    else:
        log(f"WARNING: supplied-recipe banks missing ({SUPPLIED}); teacher/original_draft banks skipped")
    for f in sorted(banks_dir(cfg).glob("*.jsonl.gz")):
        for r in read_bank(f):
            banks.setdefault(r["bank"], []).append(r)
    groups = {}
    for b, rows in banks.items():
        for r in rows:
            groups.setdefault((b, r["prompt_id"]), []).append(r)
    log(f"banks {[(b, len(v)) for b, v in banks.items()]}, {len(groups)} groups")
    target = load_model(cfg["models"]["target"]["revision_key"])
    seqs = {}
    for key, rows in groups.items():
        longest = max(rows, key=lambda r: r["position"])
        prompt = chat_ids(tok, rows[0]["prompt"])
        seqs[key] = (prompt, longest["response_prefix_token_ids"], sorted(r["position"] for r in rows))

    def logits_at(model, prompt, prefix, poss):
        ids = torch.tensor([prompt + prefix], device="cuda")
        h = model.model(input_ids=ids).last_hidden_state[0]
        idx = torch.tensor([len(prompt) + pos - 2 for pos in poss], device="cuda")  # after pos-1 response tokens
        return model.lm_head(h[idx]).float()

    per_record = []
    for d in drafts:  # target logits recomputed per draft (holding all of them would need ~24 GB of RAM)
        model = load_draft(cfg, d)
        for key, (prompt, prefix, poss) in seqs.items():
            with torch.no_grad():
                m = metrics(logits_at(target, prompt, prefix, poss), logits_at(model, prompt, prefix, poss))
            for i, pos in enumerate(poss):
                per_record.append({"draft": d, "bank": key[0], "prompt_id": key[1], "domain": domain[key[1]],
                                   "position": pos, "bin": pbin(pos), **{k: float(v[i]) for k, v in m.items()}})
        log(f"distribution metrics for {d} done")
        del model
        torch.cuda.empty_cache()
    R.mkdir(parents=True, exist_ok=True)
    with gzip.open(R / "per_record.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in per_record:
            f.write(json.dumps(r) + "\n")
    agg = {}
    keys = ("fkl", "rkl", "tv", "greedy_agree", "exp_accept")
    for d in drafts:
        for b in banks:
            for dom in ("all", "math", "familiar", "shifted"):
                for bn in ["all", "short_positions_1_64"] + [f"[{lo},{hi}]" for lo, hi in BINS]:
                    rs = [r for r in per_record if r["draft"] == d and r["bank"] == b
                          and (dom == "all" or r["domain"] == dom)
                          and (bn == "all" or (bn == "short_positions_1_64" and r["position"] <= 64) or r["bin"] == bn)]
                    if rs:
                        agg[f"{d}|{b}|{dom}|{bn}"] = {"n_tokens": len(rs), **{k: float(np.mean([r[k] for r in rs]))
                                                                           for k in keys}}
    # seed dispersion (method mean and SD over the two training seeds)
    disp = {}
    for m in ("off", "on"):
        for b in banks:
            vals = [agg.get(f"{m}_s{s}|{b}|all|short_positions_1_64", {}).get("exp_accept")
                    for s in cfg["distillation"]["seeds"]]
            vals = [v for v in vals if v is not None]
            if vals:
                disp[f"{m}|{b}"] = {"mean_exp_accept": float(np.mean(vals)), "sd_over_seeds": float(np.std(vals, ddof=1))
                                    if len(vals) > 1 else None, "per_seed": vals}
    # prompt-level paired bootstrap: on vs off, each vs original (teacher bank, positions 1-64)
    def prompt_means(d, b):
        out = {}
        for r in per_record:
            if r["draft"] == d and r["bank"] == b and r["position"] <= 64:
                out.setdefault(r["prompt_id"], []).append(r["exp_accept"])
        return {k: np.mean(v) for k, v in out.items()}
    comps = {}
    for s in cfg["distillation"]["seeds"]:
        for a, bb in (("original", f"off_s{s}"), ("original", f"on_s{s}"), (f"off_s{s}", f"on_s{s}")):
            for bank in ("teacher", "exact_spec_original_gamma4"):
                ma, mb = prompt_means(a, bank), prompt_means(bb, bank)
                common = sorted(set(ma) & set(mb))
                if common:
                    comps[f"{bb}-{a}|{bank}"] = paired_bootstrap([ma[k] for k in common], [mb[k] for k in common],
                                                                n=cfg["evaluation"]["bootstrap_resamples"],
                                                                seed=cfg["seed"])
    # teacher vs exact-speculative bank: same target-prefix law expected
    cons = {}
    if "teacher" in banks and "exact_spec_original_gamma4" in banks:
        lt = {r["prompt_id"]: r["source_length"] for r in banks["teacher"]}
        ls = {r["prompt_id"]: r["source_length"] for r in banks["exact_spec_original_gamma4"]}
        ks = ks_2samp(list(lt.values()), list(ls.values()))
        cons["source_length_ks"] = {"statistic": float(ks.statistic), "p_value": float(ks.pvalue),
                                    "mean_teacher": float(np.mean(list(lt.values()))),
                                    "mean_spec": float(np.mean(list(ls.values())))}
        for bn in [f"[{lo},{hi}]" for lo, hi in BINS]:
            for metric in ("exp_accept", "target_entropy"):
                a = [r[metric] for r in per_record if r["draft"] == "original" and r["bank"] == "teacher" and r["bin"] == bn]
                b = [r[metric] for r in per_record if r["draft"] == "original" and r["bank"] == "exact_spec_original_gamma4"
                     and r["bin"] == bn]
                if a and b:
                    cons[f"{metric}|{bn}"] = {"teacher": bootstrap_mean(a, n=2000, seed=cfg["seed"]),
                                              "exact_spec": bootstrap_mean(b, n=2000, seed=cfg["seed"])}
    # aligned prefix-level disagreements (fixed rule: 5 largest-TV teacher-bank math records of the original draft)
    worst = sorted([r for r in per_record if r["draft"] == "original" and r["bank"] == "teacher" and r["domain"] == "math"],
                   key=lambda r: -r["tv"])[:5]
    examples = []
    for w in worst:
        if "teacher" not in banks:
            break
        row = next(r for r in banks["teacher"] if r["prompt_id"] == w["prompt_id"] and r["position"] == w["position"])
        examples.append({"prompt_id": w["prompt_id"], "position": w["position"],
                         "prefix_tail": tok.decode(row["response_prefix_token_ids"][-30:]),
                         "by_draft": {r["draft"]: {k: r[k] for k in ("tv", "fkl", "greedy_agree")}
                                      for r in per_record if r["bank"] == "teacher" and r["prompt_id"] == w["prompt_id"]
                                      and r["position"] == w["position"]}})
    save_json({"aggregates": agg, "seed_dispersion": disp, "paired_bootstrap_prompts": comps,
               "teacher_vs_speculative_consistency": cons, "aligned_disagreements": examples,
               "n_records_per_bank": {b: len(v) for b, v in banks.items()},
               "denominator": "token-weighted: one supervised next-token distribution per saved prefix"},
              R / "summary.json")


if __name__ == "__main__":
    main()
