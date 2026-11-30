"""Validate exact speculative sampling (manual §3 Step 1).   python -m task3_speculative.validate_sampler

Toy: three-symbol first-order Markov target P and draft Q (start symbol = row 3), length-3 sequences, 100,000
fixed-seed samples per condition, Pearson chi-squared against the exact joint distribution P(x1)P(x2|x1)P(x3|x2)
(27 categories, all expected counts >= 10). Conditions: gamma in {1, 2, 4} (gamma=4 > length exercises final-token
truncation), Q = P (every round fully accepted -> bonus path), an EOS variant (symbol 2 ends the sequence; exact
law over the variable-length outcomes), and the deliberately wrong sampler (residual replaced by p) that must be
rejected. Real models: split-prefill equivalence and cache state after speculative rounds vs a fresh forward.
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import torch
from scipy.stats import chisquare

from common.qwen import load_model, load_tokenizer
from common.utils import environment_info, log, rel, save_json
from task3_speculative.common import cfg_load, chat_ids, eos_ids, test_prompts
from task3_speculative.sampler import (HFRunner, MarkovRunner, speculative_generate, stats_dict,
                                       target_only_generate)

P = torch.tensor(dtype=torch.float64, data=[[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5], [0.5, 0.3, 0.2]])
Q = torch.tensor(dtype=torch.float64, data=[[0.2, 0.2, 0.6], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
START = 3


def exact_joint(eos: int | None = None) -> dict:
    out = {}
    for seq in itertools.product(range(3), repeat=3):
        if eos is not None and eos in seq[:-1]:
            continue
        pr, prev = 1.0, START
        for x in seq:
            pr *= float(P[prev, x])
            prev = x
        out[seq] = out.get(seq, 0.0) + pr
    if eos is not None:  # sequences ending early at EOS
        for L in (1, 2):
            for seq in itertools.product(range(3), repeat=L):
                if seq[-1] == eos and eos not in seq[:-1]:
                    pr, prev = 1.0, START
                    for x in seq:
                        pr *= float(P[prev, x])
                        prev = x
                    out[seq] = pr
    return out


def run_toy(n: int, gamma: int, draft_table, seed: int, residual_mode="residual", eos=None) -> dict:
    gen = torch.Generator().manual_seed(seed)
    tgt, dr = MarkovRunner(P), MarkovRunner(draft_table)
    counts, acc, ex, rounds, bonus = {}, 0, 0, 0, 0
    for _ in range(n):
        out, st = speculative_generate(tgt, dr, [START], gamma, 3, gen, eos={eos} if eos is not None else None,
                                       residual_mode=residual_mode, cuda=False)
        counts[tuple(out)] = counts.get(tuple(out), 0) + 1
        acc += st.accepted
        ex += st.examined
        rounds += st.rounds
        bonus += st.bonus
    exact = exact_joint(eos)
    keys = sorted(exact)
    obs = np.array([counts.get(k, 0) for k in keys], float)
    exp = np.array([exact[k] for k in keys], dtype=np.float64)
    exp = exp / exp.sum() * obs.sum()  # exact law (sums to 1 up to float rounding) scaled to n
    stat, pval = chisquare(obs, exp)
    return {"gamma": gamma, "n": n, "residual_mode": residual_mode, "eos": eos, "chi2": float(stat),
            "p_value": float(pval), "df": len(keys) - 1, "min_expected": float(exp.min()),
            "unexpected_outcomes": {str(k): v for k, v in counts.items() if k not in exact},
            "acceptance_examined": acc / max(ex, 1), "rounds": rounds, "bonus_rounds": bonus,
            "joint": {"".join(map(str, k)): {"exact": exact[k], "empirical": counts.get(k, 0) / n} for k in keys}}


@torch.no_grad()
def real_model_checks(cfg) -> dict:
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    target = load_model(cfg["models"]["target"]["revision_key"])
    draft = load_model(cfg["models"]["draft"]["revision_key"])
    prompt = chat_ids(tok, test_prompts(cfg)[0]["prompt"])
    extra = tok("Let us think step by step about the eggs.", add_special_tokens=False)["input_ids"]
    full = torch.softmax(target(input_ids=torch.tensor([prompt + extra], device="cuda")).logits[0].float(), -1)
    r = HFRunner(target)
    r.prefill(prompt[:-1])
    inc = r.feed([prompt[-1]] + extra[:3])
    inc2 = r.feed(extra[3:])
    split = torch.cat([inc, inc2])
    res = {"split_prefill_max_abs_prob_diff": float((split - full[len(prompt) - 1:]).abs().max())}
    eos = set(eos_ids(tok))
    for gamma in (2, 4):
        gen = torch.Generator(device="cuda").manual_seed(cfg["seed"] + gamma)
        tr, dr = HFRunner(target), HFRunner(draft)
        out, st = speculative_generate(tr, dr, prompt, gamma, 48, gen, eos)
        seq = prompt + out
        # after generation each cache must equal a fresh forward over the committed tokens
        fresh_t = torch.softmax(target(input_ids=torch.tensor([seq], device="cuda")).logits[0, -1].float(), -1)
        fresh_d = torch.softmax(draft(input_ids=torch.tensor([seq], device="cuda")).logits[0, -1].float(), -1)
        pt = tr.feed(seq[tr.length:])[-1] if tr.length < len(seq) else fresh_t
        pd = dr.feed(seq[dr.length:])[-1] if dr.length < len(seq) else fresh_d
        res[f"gamma{gamma}"] = {"target_cache_len_ok": tr.length == len(seq), "draft_cache_len_ok": dr.length == len(seq),
                                "target_next_prob_max_abs_diff_vs_fresh": float((pt - fresh_t).abs().max()),
                                "draft_next_prob_max_abs_diff_vs_fresh": float((pd - fresh_d).abs().max()),
                                "stats": stats_dict(st, len(out)), "eos_terminated": st.eos,
                                "tokens_after_eos": int(any(x in eos for x in out[:-1]))}
    gen = torch.Generator(device="cuda").manual_seed(cfg["seed"])
    out, st = target_only_generate(HFRunner(target), prompt, 16, gen, eos)
    res["target_only_smoke"] = stats_dict(st, len(out))
    res["batching"] = "speculative sampler runs batch 1 without padding; padding path not used"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    sv = cfg["sampler_validation"]
    n = sv["num_sequences"]
    t = time.perf_counter()
    toy = {"target_P": P.tolist(), "draft_Q": Q.tolist(), "start_symbol": START, "alpha": sv["alpha"], "conditions": {}}
    conds = [("correct_gamma1", 1, Q, "residual", None), ("correct_gamma2", 2, Q, "residual", None),
             ("correct_gamma4_truncation", 4, Q, "residual", None), ("draft_equals_target_gamma2", 2, P, "residual", None),
             ("correct_gamma2_eos2", 2, Q, "residual", 2), ("WRONG_residual_is_p_gamma2", 2, Q, "p", None)]
    for i, (name, g, table, mode, eos) in enumerate(conds):
        toy["conditions"][name] = run_toy(n, g, table, cfg["seed"] + i, mode, eos)
        log(f"{name}: chi2 {toy['conditions'][name]['chi2']:.1f} p {toy['conditions'][name]['p_value']:.3g}")
    c = toy["conditions"]
    toy["checks"] = {
        "correct_not_rejected": all(c[k]["p_value"] >= sv["alpha"] for k in c if not k.startswith("WRONG")),
        "wrong_rejected": c["WRONG_residual_is_p_gamma2"]["p_value"] < sv["alpha"],
        "min_expected_ge_10": all(v["min_expected"] >= sv["min_expected_count"] for v in c.values()),
        "fully_accepted_rounds_when_q_equals_p": c["draft_equals_target_gamma2"]["acceptance_examined"] == 1.0,
        "no_impossible_outcomes": all(not v["unexpected_outcomes"] for v in c.values())}
    toy["seconds"] = time.perf_counter() - t
    out = {"toy": toy, "real_models": real_model_checks(cfg), "environment": environment_info()}
    out["all_passed"] = all(toy["checks"].values()) and all(
        out["real_models"][f"gamma{g}"]["target_cache_len_ok"] and out["real_models"][f"gamma{g}"]["draft_cache_len_ok"]
        and out["real_models"][f"gamma{g}"]["target_next_prob_max_abs_diff_vs_fresh"] < 1e-2 for g in (2, 4))
    save_json(out, rel(cfg["paths"]["results"]) / "sampler_validation.json")
    log(f"sampler validation all passed: {out['all_passed']} ({toy['checks']})")
    if not out["all_passed"]:
        raise SystemExit("speculative sampler validation failed")


if __name__ == "__main__":
    main()
