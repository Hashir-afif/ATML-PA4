"""Speculative-decoding measurements (manual §3 Steps 2, 6, 7).

python -m task3_speculative.speculate --stage baseline                 original 0.5B draft vs target-only (+ c, v costs)
python -m task3_speculative.speculate --stage evaluate --draft NAME    NAME in original | off_s6304 | ... (merged)
python -m task3_speculative.speculate --stage fixed64                  24 math prompts, exactly 64 tokens (EOS ignored)
python -m task3_speculative.speculate --stage unmerged                 unmerged LoRA wrapper vs merged (timing + error)

Per prompt and repetition, the three conditions [target-only, gamma=2, gamma=4] run adjacently in a counterbalanced
(rotating) order with a shared sampling seed; temperature 1, top-p 1, 64-token EOS-aware cap. Every round is timed
with synchronized timers split into draft proposals, target verification, accept/residual sampling and cache
rollback/advance; prefill and host overhead are reported separately. Results are appended per run (resumable).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common.qwen import load_model, load_tokenizer, model_record
from common.utils import (append_jsonl, environment_info, load_json, load_jsonl, log, peak_memory, rel,
                          reset_peak_memory, save_json)
from task3_speculative.common import adapters_dir, cfg_load, chat_ids, eos_ids, merged_dir, test_prompts
from task3_speculative.sampler import HFRunner, speculative_generate, stats_dict, target_only_generate

def load_draft(cfg, name: str):
    if name == "original":
        return load_model(cfg["models"]["draft"]["revision_key"])
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(merged_dir(cfg) / name, dtype=torch.float16,
                                                attn_implementation="sdpa").cuda().eval()


@torch.no_grad()
def isolated_costs(target, draft, tok, cfg) -> dict:
    """Single decode-step cost of each model and gamma-token verification cost at several context lengths."""
    reps = 10
    out = {"unit": "ms", "reps": reps, "by_context": {}}
    g = torch.Generator().manual_seed(cfg["seed"])
    for L in (64, 128, 256, 512):
        ids = torch.randint(0, 150000, (L + 8,), generator=g).tolist()
        row = {}
        for name, model in (("target", target), ("draft", draft)):
            for n_new in (1, 3, 5):
                r = HFRunner(model)

                def once():
                    r.reset()
                    r.prefill(ids[:L])
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    r.feed(ids[L:L + n_new])
                    torch.cuda.synchronize()
                    return time.perf_counter() - t
                for _ in range(3):
                    once()
                row[f"{name}_feed{n_new}"] = 1e3 * float(np.mean([once() for _ in range(reps)]))
        row["c"] = row["draft_feed1"] / row["target_feed1"]
        row["v_gamma2"] = row["target_feed3"] / row["target_feed1"]   # verify = last token + gamma proposals
        row["v_gamma4"] = row["target_feed5"] / row["target_feed1"]
        out["by_context"][str(L)] = row
    return out


def run_eval(cfg, draft_name: str, out_dir, prompts, max_new: int, stop_at_eos: bool, reps: int):
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    t0 = time.perf_counter()
    target = load_model(cfg["models"]["target"]["revision_key"])
    draft = load_draft(cfg, draft_name)
    setup_s = time.perf_counter() - t0
    eos = set(eos_ids(tok)) if stop_at_eos else set()
    per_file = out_dir / "per_run.jsonl"
    done = {(r["prompt_id"], r["rep"], r["condition"]) for r in load_jsonl(per_file)} if per_file.exists() else set()
    tr, dr = HFRunner(target), HFRunner(draft)
    warm = chat_ids(tok, "Warm-up prompt.")
    for g_ in cfg["evaluation"]["gammas"]:  # warm both paths (kernels, allocator) before any timing
        speculative_generate(tr, dr, warm, g_, 16, torch.Generator(device="cuda").manual_seed(0), eos)
    target_only_generate(tr, warm, 16, torch.Generator(device="cuda").manual_seed(0), eos)
    conds = ["target_only"] + [f"spec_gamma{g}" for g in cfg["evaluation"]["gammas"]]
    for pi, p in enumerate(prompts):
        ids = chat_ids(tok, p["prompt"])
        for rep in range(reps):
            order = [conds[(pi + rep + k) % len(conds)] for k in range(len(conds))]
            seed = cfg["seed"] + 1000 * rep + pi
            for pos_in_order, cond in enumerate(order):
                if (p["prompt_id"], rep, cond) in done:
                    continue
                gen = torch.Generator(device="cuda").manual_seed(seed)
                reset_peak_memory()
                if cond == "target_only":
                    out, st = target_only_generate(tr, ids, max_new, gen, eos)
                else:
                    out, st = speculative_generate(tr, dr, ids, int(cond.split("gamma")[1]), max_new, gen, eos)
                row = {"prompt_id": p["prompt_id"], "domain": p["domain"], "rep": rep, "condition": cond,
                       "draft": draft_name, "order_position": pos_in_order, "seed": seed, "prompt_tokens": len(ids),
                       **stats_dict(st, len(out)), "output_ids": out, **peak_memory()}
                append_jsonl(row, per_file)
        if pi % 20 == 0:
            log(f"{draft_name}: prompt {pi + 1}/{len(prompts)}")
    return {"setup_seconds_incl_load": setup_s, "target": model_record(cfg["models"]["target"]["revision_key"], target),
            "draft": draft_name, "costs": isolated_costs(target, draft, tok, cfg)}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for cond in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == cond]
        s = {"n_runs": len(rs), "output_tokens_mean": float(np.mean([r["output_tokens"] for r in rs])),
             "eos_fraction": float(np.mean([r["eos"] for r in rs])), "cap_fraction": float(np.mean([r["hit_cap"] for r in rs])),
             "tokens_per_s_mean": float(np.mean([r["tokens_per_s"] for r in rs])),
             "latency_s_mean": float(np.mean([r["t_total"] for r in rs])),
             "target_passes_per_output_token": float(np.sum([r["target_forwards"] for r in rs]) /
                                                     np.sum([r["output_tokens"] for r in rs])),
             "peak_allocated_gb_max": float(np.max([r["peak_allocated_gb"] for r in rs]))}
        if cond != "target_only":
            s.update(accept_examined=float(np.sum([r["accepted"] for r in rs]) / np.sum([r["examined"] for r in rs])),
                     accept_proposed=float(np.sum([r["accepted"] for r in rs]) / np.sum([r["proposed"] for r in rs])),
                     mean_accepted_per_verification=float(np.sum([r["accepted"] for r in rs]) /
                                                          np.sum([r["rounds"] for r in rs])),
                     draft_forwards_per_output_token=float(np.sum([r["draft_forwards"] for r in rs]) /
                                                           np.sum([r["output_tokens"] for r in rs])),
                     time_split_s={k: float(np.mean([r[k] for r in rs])) for k in
                                   ("t_prefill", "t_draft", "t_verify", "t_accept", "t_cache", "host_overhead_s")})
        out[cond] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    ap.add_argument("--stage", required=True, choices=["baseline", "evaluate", "fixed64", "unmerged"])
    ap.add_argument("--draft", default="original")
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    ev = cfg["evaluation"]
    R = rel(cfg["paths"]["results"])
    prompts = test_prompts(cfg)
    if args.stage == "baseline" or (args.stage == "evaluate" and args.draft == "original"):
        out_dir = R / "baseline"
        if not (out_dir / "summary.json").exists():
            meta = run_eval(cfg, "original", out_dir, prompts, ev["speed_max_new_tokens"], True, ev["repetitions"])
            save_json({**meta, "summary": summarize(load_jsonl(out_dir / "per_run.jsonl")),
                       "environment": environment_info()}, out_dir / "summary.json")
        if args.stage == "evaluate":  # the original-draft evaluation IS the baseline run (identical protocol)
            dst = R / "spec_eval" / "original"
            dst.mkdir(parents=True, exist_ok=True)
            save_json({**load_json(out_dir / "summary.json"), "note": "same run as results/task3/baseline"},
                      dst / "summary.json")
        return
    if args.stage == "evaluate":
        out_dir = R / "spec_eval" / args.draft
        meta = run_eval(cfg, args.draft, out_dir, prompts, ev["speed_max_new_tokens"], True, ev["repetitions"])
        save_json({**meta, "summary": summarize(load_jsonl(out_dir / "per_run.jsonl")),
                   "environment": environment_info()}, out_dir / "summary.json")
        return
    math24 = [p for p in prompts if p["domain"] == "math"][: ev["fixed64_prompts"]]  # fixed rule: first 24 by order
    if args.stage == "fixed64":
        res = {}
        for d in ["original"] + [f"{m}_s{s}" for m in ("off", "on") for s in cfg["distillation"]["seeds"]]:
            od = R / "fixed64" / d
            meta = run_eval(cfg, d, od, math24, ev["speed_max_new_tokens"], False, ev["repetitions"])
            res[d] = {**meta, "summary": summarize(load_jsonl(od / "per_run.jsonl"))}
            torch.cuda.empty_cache()
        save_json({"note": "EOS ignored for timing only; outputs are not completed solutions", "drafts": res,
                   "environment": environment_info()}, R / "fixed64" / "summary.json")
        return
    # unmerged wrapper overhead: one adapter, merged vs unmerged, same prompts/seeds
    from peft import PeftModel
    name = cfg["evaluation"]["unmerged_draft"]
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    target = load_model(cfg["models"]["target"]["revision_key"])
    base = load_model(cfg["models"]["draft"]["revision_key"])
    unmerged = PeftModel.from_pretrained(base, adapters_dir(cfg) / name).eval()
    merged = load_draft(cfg, name)
    ids = torch.tensor([chat_ids(tok, math24[0]["prompt"])], device="cuda")
    with torch.no_grad():
        d = (unmerged(input_ids=ids).logits.float() - merged(input_ids=ids).logits.float()).abs().max().item()
    res = {"adapter": name, "max_abs_logit_diff_merged_vs_unmerged": d, "runs": {}}
    for label, model in (("merged", merged), ("unmerged", unmerged)):
        tr, dr = HFRunner(target), HFRunner(model)
        rows = []
        for pi, p in enumerate(math24):
            pid = chat_ids(tok, p["prompt"])
            for g_ in ev["gammas"]:
                gen = torch.Generator(device="cuda").manual_seed(cfg["seed"] + pi)
                out, st = speculative_generate(tr, dr, pid, g_, ev["speed_max_new_tokens"], gen, set())
                rows.append({"prompt_id": p["prompt_id"], "gamma": g_, **stats_dict(st, len(out))})
        res["runs"][label] = {"mean_t_draft_s": float(np.mean([r["t_draft"] for r in rows])),
                              "mean_t_total_s": float(np.mean([r["t_total"] for r in rows])),
                              "mean_tokens_per_s": float(np.mean([r["tokens_per_s"] for r in rows])), "rows": rows}
    save_json(res, R / "unmerged" / "summary.json")


if __name__ == "__main__":
    main()
