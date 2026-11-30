"""Off-policy and on-policy LoRA distillation of Qwen2.5-0.5B-Instruct towards Qwen2.5-1.5B-Instruct (manual §3
Steps 3-4, Distillation budget table).

python -m task3_speculative.distill --stage teacher_pool
python -m task3_speculative.distill --stage train --method off|on --seed 6304|6305
python -m task3_speculative.distill --stage merge

Prompt schedule: the 500 GSM8K-train and 300 short-form training prompts are each permuted once with seed 6304 and
read round-robin (reused after exhaustion), as two independent quota streams (30,000 math / 10,000 short teacher-
scored response tokens). The two streams are interleaved by always presenting the category whose quota is least
consumed (ties -> math). Off-policy: one frozen teacher response per scheduled presentation, generated once (batched,
seeded) and shared by both seeds. On-policy: the current student generates the response for the same presentation.
A response that would cross its category quota is scored only up to the quota (recorded as truncated).

Objective: sum over supervised prefixes of KL(p_T || q_theta) over the full vocabulary (temperature 1), normalised by
the number of supervised tokens in each optimizer update; exactly 256 scored tokens per update (a response that
straddles an update boundary is split, the remainder re-forwarded after the step; the last update may be short).
FP16 frozen backbones, FP32 LoRA parameters and AdamW states, FP16 autocast with dynamic loss scaling, unscale
before clipping at 1.0; skipped (overflow) updates are recorded.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from common.qwen import load_model, load_tokenizer, model_record
from common.utils import (append_jsonl, capture_rng_state, environment_info, load_jsonl, load_recovery_checkpoint, log,
                          rel, restore_rng_state, save_json, save_jsonl, save_recovery_checkpoint, set_seed)
from task3_speculative.common import adapters_dir, cfg_load, chat_ids, eos_ids, merged_dir, test_prompts, train_prompts

R_TRAIN = "training"


def stream_order(cfg) -> dict:
    rng = np.random.default_rng(cfg["seed"])
    tp = train_prompts(cfg)
    return {c: [tp[c][i] for i in rng.permutation(len(tp[c]))] for c in ("math", "short")}


def next_category(used: dict, quota: dict) -> str | None:
    open_ = [c for c in ("math", "short") if used[c] < quota[c]]
    if not open_:
        return None
    return min(open_, key=lambda c: (used[c] / quota[c], c != "math"))


@torch.no_grad()
def generate_batch(model, tok, prompts: list[list[int]], cap: int, seed: int, eos: list[int]) -> list[dict]:
    """Left-padded batched sampling (temperature 1, top-p 1, no top-k); response truncated after the first EOS."""
    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    L = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), L), pad, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p)
        att[i, L - len(p):] = 1
    torch.manual_seed(seed)
    out = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=cap, do_sample=True,
                         temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, eos_token_id=eos, pad_token_id=pad)
    # repetition_penalty=1.0 explicitly: Qwen2.5's generation_config.json sets 1.1, which generate() would otherwise
    # apply silently, so rollouts would not follow the model's own temperature-1 distribution (manual: T=1, top-p 1)
    res = []
    for row in out[:, L:].tolist():
        cut = next((i for i, t in enumerate(row) if t in eos), None)
        resp = row[: cut + 1] if cut is not None else row
        res.append({"response_ids": resp, "termination": "eos" if cut is not None else "cap"})
    return res


def teacher_pool(cfg):
    out_file = rel(cfg["paths"]["results"]) / R_TRAIN / "teacher_pool.jsonl"
    if out_file.exists():
        log("teacher pool exists (frozen); not regenerating")
        return
    d = cfg["distillation"]
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    teacher = load_model(cfg["models"]["target"]["revision_key"])
    eos = eos_ids(tok)
    order = stream_order(cfg)
    held = {p["prompt"] for p in test_prompts(cfg)}
    rows, t0 = [], time.perf_counter()
    for cat in ("math", "short"):
        used, k, bs = 0, 0, d["pool_batch"][cat]
        while used < d["token_quota"][cat]:
            batch = [order[cat][(k + j) % len(order[cat])] for j in range(bs)]
            seed = cfg["seed"] * 1000 + (0 if cat == "math" else 500000) + k
            gens = generate_batch(teacher, tok, [chat_ids(tok, b["prompt"]) for b in batch], d["response_caps"][cat],
                                  seed, eos)
            for j, (b, g) in enumerate(zip(batch, gens)):
                if used >= d["token_quota"][cat]:
                    break
                assert b["prompt"] not in held, "evaluation prompt in the teacher-rollout pool"
                n = min(len(g["response_ids"]), d["token_quota"][cat] - used)
                rows.append({"stream": cat, "stream_index": k + j, "source_id": b["source_id"],
                             "rollout_seed": f"batch_seed={seed},row={j}", **g, "n_scored": n,
                             "truncated_by_quota": n < len(g["response_ids"])})
                used += n
            k += bs
        log(f"teacher pool {cat}: {used} tokens, {sum(r['stream'] == cat for r in rows)} responses")
    save_jsonl(rows, out_file)
    save_json({"seconds": time.perf_counter() - t0, "n_responses": len(rows),
               "tokens": {c: sum(r["n_scored"] for r in rows if r["stream"] == c) for c in ("math", "short")},
               "teacher": model_record(cfg["models"]["target"]["revision_key"], teacher),
               "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30, "environment": environment_info()},
              out_file.with_name("teacher_pool_cost.json"))


def kl_sum(t_logp: torch.Tensor, s_logits: torch.Tensor) -> torch.Tensor:
    """sum_h KL(p_T(.|h) || q(.|h)), full vocabulary, fp32."""
    s_logp = torch.log_softmax(s_logits.float(), -1)
    return (t_logp.exp() * (t_logp - s_logp)).sum()


def build_student(cfg, seed: int):
    from peft import LoraConfig, get_peft_model
    lc = cfg["distillation"]["lora"]
    base = load_model(cfg["models"]["draft"]["revision_key"])
    for p in base.parameters():
        p.requires_grad_(False)
    set_seed(seed)  # LoRA A initialisation draws from the torch RNG
    model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                            target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # FP32 adapters (and therefore FP32 AdamW states)
    return model


def train(cfg, method: str, seed: int):
    d = cfg["distillation"]
    R = rel(cfg["paths"]["results"]) / R_TRAIN / f"{method}_s{seed}"
    ck = rel(cfg["paths"]["checkpoints"]) / "train" / f"{method}_s{seed}"
    if (R / "summary.json").exists():
        log("already trained")
        return
    R.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    eos = eos_ids(tok)
    teacher = load_model(cfg["models"]["target"]["revision_key"])
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = build_student(cfg, seed)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=d["optimizer"]["lr"], weight_decay=d["optimizer"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    order = stream_order(cfg)
    pool = {}
    if method == "off":
        for r in load_jsonl(rel(cfg["paths"]["results"]) / R_TRAIN / "teacher_pool.jsonl"):
            pool.setdefault(r["stream"], []).append(r)
    quota = d["token_quota"]
    st = {"used": {"math": 0, "short": 0}, "k": {"math": 0, "short": 0}, "updates": 0, "acc_tokens": 0,
          "acc_loss": 0.0, "acc_by_cat": {"math": 0, "short": 0}, "pending": None, "costs":
              {"student_rollout_s": 0.0, "teacher_scoring_s": 0.0, "student_fwd_bwd_s": 0.0, "optimizer_s": 0.0},
          "skipped_updates": 0, "presentations": 0}
    rec = load_recovery_checkpoint(ck / "recovery.pt")
    if rec is not None:
        student.load_state_dict(rec["adapter"], strict=False)
        opt.load_state_dict(rec["opt"])
        scaler.load_state_dict(rec["scaler"])
        restore_rng_state(rec["rng"])
        st = rec["state"]
        log(f"resumed {method}_s{seed} at update {st['updates']}")
    log_file, pres_file = R / "updates.jsonl", R / "presentations.jsonl"
    if rec is not None:  # drop log rows written after the recovery point (they will be regenerated identically)
        if log_file.exists():
            save_jsonl([r for r in load_jsonl(log_file) if r["update"] <= st["updates"]], log_file)
        if pres_file.exists():
            save_jsonl([r for r in load_jsonl(pres_file) if r["presentation"] < st["presentations"]], pres_file)
    elif log_file.exists() or pres_file.exists():  # partial logs without a recovery point: start clean
        log_file.unlink(missing_ok=True)
        pres_file.unlink(missing_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    def sync_time():
        torch.cuda.synchronize()
        return time.perf_counter()

    def do_update():
        t = sync_time()
        scaler.unscale_(opt)
        n = st["acc_tokens"]
        for p in params:
            if p.grad is not None:
                p.grad.div_(n)
        gn = torch.nn.utils.clip_grad_norm_(params, d["grad_clip"])
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped = scaler.get_scale() < scale_before
        opt.zero_grad(set_to_none=True)
        st["updates"] += 1
        st["skipped_updates"] += int(skipped)
        append_jsonl({"update": st["updates"], "tokens": n, "tokens_by_category": dict(st["acc_by_cat"]),
                      "kl_per_token": st["acc_loss"] / n, "grad_norm_preclip": float(gn), "lr": opt.param_groups[0]["lr"],
                      "loss_scale": scale_before, "skipped_overflow": bool(skipped),
                      "cum_scored": dict(st["used"]), "elapsed_s": time.perf_counter() - t_start}, log_file)
        st["acc_tokens"], st["acc_loss"], st["acc_by_cat"] = 0, 0.0, {"math": 0, "short": 0}
        st["costs"]["optimizer_s"] += sync_time() - t
        if st["updates"] % d["recovery_every_updates"] == 0:
            save_recovery_checkpoint({"adapter": {k: v for k, v in student.state_dict().items() if "lora" in k},
                                      "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                                      "rng": capture_rng_state(), "state": st}, ck / "recovery.pt")

    while True:
        if st["pending"] is None:
            cat = next_category(st["used"], quota)
            if cat is None:
                break
            k = st["k"][cat]
            src = order[cat][k % len(order[cat])]
            prompt = chat_ids(tok, src["prompt"])
            if method == "off":
                r = pool[cat][k % len(pool[cat])]  # cycle deterministically through the frozen collection
                assert r["source_id"] == src["source_id"]
                resp, term, seed_info = r["response_ids"], r["termination"], r["rollout_seed"]
            else:
                t = sync_time()
                student.eval()
                seed_info = cfg["seed"] * 1000 + seed * 7 + st["presentations"]
                g = generate_batch(student, tok, [prompt], d["response_caps"][cat], seed_info, eos)[0]
                student.train()
                resp, term = g["response_ids"], g["termination"]
                st["costs"]["student_rollout_s"] += sync_time() - t
            n = min(len(resp), quota[cat] - st["used"][cat])
            append_jsonl({"presentation": st["presentations"], "category": cat, "stream_index": k,
                          "source_id": src["source_id"], "rollout_seed": seed_info, "response_ids": resp,
                          "termination": term, "n_scored": n, "truncated_by_quota": n < len(resp)}, pres_file)
            st["pending"] = {"cat": cat, "prompt": prompt, "resp": resp[:n], "offset": 0}
            st["k"][cat] += 1
            st["presentations"] += 1
        pend = st["pending"]
        P, resp = len(pend["prompt"]), pend["resp"]
        seq = torch.tensor([pend["prompt"] + resp], device="cuda")
        t = sync_time()
        with torch.no_grad():
            t_logits = teacher(input_ids=seq[:, :P + len(resp) - 1], logits_to_keep=len(resp)).logits[0]
            t_logp = torch.log_softmax(t_logits.float(), -1)
        st["costs"]["teacher_scoring_s"] += sync_time() - t
        while pend["offset"] < len(resp):
            a = pend["offset"]
            b = min(len(resp), a + d["tokens_per_update"] - st["acc_tokens"])
            t = sync_time()
            with torch.autocast("cuda", dtype=torch.float16):
                s_logits = student(input_ids=seq[:, :P + b - 1], logits_to_keep=b - a).logits[0]
            loss = kl_sum(t_logp[a:b], s_logits)
            scaler.scale(loss).backward()
            st["costs"]["student_fwd_bwd_s"] += sync_time() - t
            st["acc_tokens"] += b - a
            st["acc_loss"] += loss.item()
            st["acc_by_cat"][pend["cat"]] += b - a
            st["used"][pend["cat"]] += b - a
            pend["offset"] = b
            if st["acc_tokens"] == d["tokens_per_update"]:
                if pend["offset"] >= len(resp):
                    st["pending"] = None
                do_update()
        st["pending"] = None
    if st["acc_tokens"] > 0:  # short final update permitted
        do_update()
    adapters_dir(cfg).mkdir(parents=True, exist_ok=True)
    student.save_pretrained(adapters_dir(cfg) / f"{method}_s{seed}")
    n_lora = sum(p.numel() for p in params)
    save_json({"method": method, "seed": seed, "updates": st["updates"], "skipped_updates": st["skipped_updates"],
               "presentations": st["presentations"], "scored_tokens": st["used"], "costs_s": st["costs"],
               "wall_s_this_session": time.perf_counter() - t_start,
               "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
               "adapter_params": n_lora, "student_params": sum(p.numel() for p in student.parameters()),
               "teacher": model_record(cfg["models"]["target"]["revision_key"]),
               "student_base": model_record(cfg["models"]["draft"]["revision_key"]),
               "settings": d, "adapter_dir": str(adapters_dir(cfg) / f"{method}_s{seed}"),
               "environment": environment_info()}, R / "summary.json")
    log(f"{method}_s{seed}: {st['updates']} updates, tokens {st['used']}, skipped {st['skipped_updates']}")


@torch.no_grad()
def merge(cfg):
    from peft import PeftModel
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    batch = [chat_ids(tok, p["prompt"]) for p in test_prompts(cfg)[:4]]
    res = {}
    for m in ("off", "on"):
        for s in cfg["distillation"]["seeds"]:
            name = f"{m}_s{s}"
            base = load_model(cfg["models"]["draft"]["revision_key"])
            model = PeftModel.from_pretrained(base, adapters_dir(cfg) / name).eval()
            ref = [model(input_ids=torch.tensor([b], device="cuda")).logits.float() for b in batch]
            torch.cuda.synchronize()
            t = time.perf_counter()
            merged = model.merge_and_unload()
            torch.cuda.synchronize()
            t_merge = time.perf_counter() - t
            new = [merged(input_ids=torch.tensor([b], device="cuda")).logits.float() for b in batch]
            merged.save_pretrained(merged_dir(cfg) / name)
            tok.save_pretrained(merged_dir(cfg) / name)
            res[name] = {"merge_seconds": t_merge, "dtype": str(next(merged.parameters()).dtype),
                         "max_abs_logit_diff_merged_vs_unmerged": max(float((a - b).abs().max()) for a, b in zip(ref, new)),
                         "argmax_agreement": float(np.mean([(a.argmax(-1) == b.argmax(-1)).float().mean().item()
                                                            for a, b in zip(ref, new)]))}
            del base, model, merged
            torch.cuda.empty_cache()
    save_json(res, rel(cfg["paths"]["results"]) / R_TRAIN / "merge_check.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    ap.add_argument("--stage", required=True, choices=["teacher_pool", "train", "merge"])
    ap.add_argument("--method", choices=["off", "on"])
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    if args.stage == "teacher_pool":
        teacher_pool(cfg)
    elif args.stage == "train":
        train(cfg, args.method, args.seed)
    else:
        merge(cfg)


if __name__ == "__main__":
    main()
