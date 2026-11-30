"""Task 1 evaluation shared by every condition: perplexity suites, HellaSwag, development NLL, resource measurements
and the per-condition result writer. Manual §1 "Quality evaluation" and "Shared resources".

Each suite is written to disk as soon as it finishes, so an interrupted condition resumes at the next suite.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.qwen import model_record, sdpa_backend_info
from common.utils import environment_info, load_json, log, peak_memory, reset_peak_memory, save_json, save_jsonl
from task1_compression.core import (eligible, load_hellaswag, load_token_seqs, load_windows, param_accounting,
                                    quant_tensor_bytes, results_dir, sparse_tensor_bytes)


@torch.no_grad()
def _token_nll(model, seqs: list[list[int]], batch: int) -> list[tuple[float, int]]:
    """Sum NLL and count over targets 1..len-1 of each independent sequence (first token never scored)."""
    out = []
    for i in range(0, len(seqs), batch):
        chunk = seqs[i:i + batch]
        L = max(len(s) for s in chunk)
        ids = torch.zeros(len(chunk), L, dtype=torch.long)
        att = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, s in enumerate(chunk):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state
        for j, s in enumerate(chunk):
            n = len(s) - 1
            logits = model.lm_head(h[j, :n]).float()
            nll = F.cross_entropy(logits, torch.tensor(s[1:], device="cuda"), reduction="sum")
            out.append((nll.item(), n))
    return out


def perplexity(model, windows: list[dict], batch: int) -> dict:
    for w in windows:  # supplied windows score targets token_ids[1:n+1]; assert the convention we rely on
        assert w["score_target_offsets"] == [1, w["scored_tokens"] + 1] and len(w["token_ids"]) == w["scored_tokens"] + 1
    res = _token_nll(model, [w["token_ids"] for w in windows], batch)
    nll = np.array([r[0] for r in res])
    cnt = np.array([r[1] for r in res])
    mean = float(nll.sum() / cnt.sum())
    return {"N_scored_tokens": int(cnt.sum()), "n_windows": len(windows), "mean_nll": mean, "ppl": math.exp(mean),
            "per_window_nll_sum": nll.tolist(), "per_window_count": cnt.tolist()}


def dev_nll(model, seqs: list[list[int]], batch: int = 4) -> float:
    res = _token_nll(model, seqs, batch)
    return sum(r[0] for r in res) / sum(r[1] for r in res)


@torch.no_grad()
def hellaswag(model, tok, examples: list[dict]) -> tuple[dict, list[dict]]:
    """Zero-shot 4-way log-likelihood scoring with lm-eval-harness conventions: continuation = ' ' + ending,
    continuation tokens = tokens(context + continuation)[len(tokens(context)):]; acc_norm divides the summed
    log-likelihood by the character length of the ending (lm-eval acc_norm), never by token count."""
    rows = []
    for ex in examples:
        ctx_ids = tok(ex["query"], add_special_tokens=False)["input_ids"]
        seqs, conts = [], []
        for ch in ex["choices"]:
            whole = tok(ex["query"] + " " + ch, add_special_tokens=False)["input_ids"]
            cont = whole[len(ctx_ids):]
            seqs.append(ctx_ids + cont)
            conts.append(len(cont))
        L = max(len(s) for s in seqs)
        ids = torch.zeros(4, L, dtype=torch.long)
        att = torch.zeros(4, L, dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda()).last_hidden_state
        ll = []
        for j, s in enumerate(seqs):
            n = conts[j]
            pos = torch.arange(len(s) - n - 1, len(s) - 1, device="cuda")
            lp = torch.log_softmax(model.lm_head(h[j, pos]).float(), -1)
            ll.append(lp.gather(1, torch.tensor(s[-n:], device="cuda")[:, None]).sum().item())
        chars = [len(c) for c in ex["choices"]]
        pred = int(np.argmax(ll))
        pred_norm = int(np.argmax(np.array(ll) / np.array(chars)))
        rows.append({"order": ex["order"], "gold": ex["gold"], "loglik": ll, "cont_tokens": conts, "chars": chars,
                     "pred": pred, "pred_norm": pred_norm, "correct": pred == ex["gold"],
                     "correct_norm": pred_norm == ex["gold"]})
    acc = float(np.mean([r["correct"] for r in rows]))
    acc_norm = float(np.mean([r["correct_norm"] for r in rows]))
    return {"n": len(rows), "acc": acc, "acc_norm": acc_norm,
            "task": "hellaswag (lm-eval-harness v1.0 preprocessing, zero-shot, target delimiter ' ')"}, rows


@torch.no_grad()
def latency(model, cfg: dict) -> dict:
    """Prefill at 512/2,048 tokens and 64-token greedy decode after a 512-token prompt, warmed and synchronized.
    Inputs are fixed pseudo-random token IDs (seed 6304) so every condition sees identical shapes."""
    r = cfg["resources"]
    g = torch.Generator().manual_seed(cfg["seed"])
    out = {"unit": "seconds", "repetitions": r["timing_repetitions"], "warmup": r["warmup_repetitions"],
           "execution": "dense FP16 kernels (zeros / fake-quantized weights are NOT accelerated)"}

    def timed(fn):
        for _ in range(r["warmup_repetitions"]):
            fn()
        ts = []
        for _ in range(r["timing_repetitions"]):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        return {"mean": float(np.mean(ts)), "std": float(np.std(ts)), "all": ts}

    for L in r["prefill_lengths"]:
        ids = torch.randint(0, 150000, (1, L), generator=g).cuda()
        reset_peak_memory()
        out[f"prefill_{L}"] = timed(lambda: model(input_ids=ids, use_cache=True))
        out[f"prefill_{L}"]["peak_allocated_gb"] = peak_memory()["peak_allocated_gb"]
    prompt = torch.randint(0, 150000, (1, r["prefill_lengths"][0]), generator=g).cuda()

    def decode():
        o = model(input_ids=prompt, use_cache=True)
        cache, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(r["decode_new_tokens"]):
            o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            cache, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        torch.cuda.synchronize()
        return time.perf_counter() - t

    for _ in range(r["warmup_repetitions"]):
        decode()
    reset_peak_memory()
    ts = [decode() for _ in range(r["timing_repetitions"])]
    out[f"decode_{r['decode_new_tokens']}"] = {"mean": float(np.mean(ts)), "std": float(np.std(ts)), "all": ts,
                                                "per_token_mean": float(np.mean(ts)) / r["decode_new_tokens"],
                                                "peak_allocated_gb": peak_memory()["peak_allocated_gb"]}
    return out


def storage(model, kind: str, bits_by_name: dict | None = None, extra_scales: dict | None = None,
            group: int = 128) -> dict:
    """Storage of the whole model: FP16 dense, the manual's sparse format, or packed group quantization.
    Non-eligible parameters stay FP16 (tied embedding counted once)."""
    acc = param_accounting(model)
    other_bytes = 2 * acc["other_params"]
    nnz = sum(int((m.weight != 0).sum()) for *_, m in eligible(model))
    out = {"params": acc, "eligible_nonzeros": nnz, "eligible_nonzero_fraction": nnz / acc["eligible_params"],
           "fp16_dense_bytes": 2 * acc["unique_params"], "other_fp16_bytes": other_bytes}
    if kind == "sparse":
        elig = sum(sparse_tensor_bytes(m.weight.numel(), int((m.weight != 0).sum())) for *_, m in eligible(model))
        out.update(eligible_bytes=elig, total_bytes=elig + other_bytes,
                   format="1 mask bit per eligible weight (byte-aligned per tensor) + 16 bits per nonzero",
                   nominal_bits_per_eligible_weight=8 * elig / acc["eligible_params"])
    elif kind == "quant":
        parts = {"payload": 0, "metadata": 0, "awq_scales": 0}
        for name, _, _, m in eligible(model):
            b = quant_tensor_bytes(*m.weight.shape, bits_by_name[name], group, (extra_scales or {}).get(name, 0))
            for k in parts:
                parts[k] += b[k]
        elig = sum(parts.values())
        out.update(eligible_bytes=elig, eligible_breakdown=parts, total_bytes=elig + other_bytes,
                   nominal_bits_per_eligible_weight=float(np.mean(list(bits_by_name.values()))),
                   weighted_bits_per_eligible_weight=sum(bits_by_name[n] * m.weight.numel() for n, _, _, m in
                                                         eligible(model)) / acc["eligible_params"],
                   effective_bits_incl_metadata=8 * elig / acc["eligible_params"])
    else:
        out.update(eligible_bytes=2 * acc["eligible_params"], total_bytes=2 * acc["unique_params"])
    return out


def run_condition(name: str, model, tok, cfg: dict, storage_info: dict, extra: dict) -> dict:
    """Evaluate one compressed (or baseline) model with the shared protocol and write
    results/task1/conditions/<name>/{summary.json, suites, per-example files}."""
    out_dir = results_dir(cfg) / "conditions" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    d, ev = cfg["data"], cfg["evaluation"]
    summary = {"condition": name, "model": model_record(cfg["model"]["revision_key"], model),
               "environment": environment_info(), "sdpa": sdpa_backend_info(), "storage": storage_info, **extra}
    for suite, path in [("wikitext2", d["wikitext2_windows"]), ("c4_val", d["c4_val_windows"])]:
        f = out_dir / f"ppl_{suite}.json"
        if not f.exists():
            t = time.perf_counter()
            res = perplexity(model, load_windows(path), ev["ppl_batch_windows"])
            res["seconds"] = time.perf_counter() - t
            save_json(res, f)
            log(f"{name} {suite}: ppl {res['ppl']:.3f} (N={res['N_scored_tokens']})")
        r = load_json(f)
        summary[f"ppl_{suite}"] = {k: r[k] for k in ("N_scored_tokens", "n_windows", "mean_nll", "ppl")}
    f = out_dir / "hellaswag.json"
    if not f.exists():
        n = 2000 if name in ev["hellaswag_full_conditions"] else d["hellaswag_diagnostic_n"]
        t = time.perf_counter()
        agg, rows = hellaswag(model, tok, load_hellaswag(d["hellaswag"])[:n])
        agg["seconds"] = time.perf_counter() - t
        agg["first512"] = {"acc": float(np.mean([r["correct"] for r in rows[:512]])),
                           "acc_norm": float(np.mean([r["correct_norm"] for r in rows[:512]]))}
        save_jsonl(rows, out_dir / "hellaswag_per_example.jsonl")
        save_json(agg, f)
        log(f"{name} hellaswag n={agg['n']}: acc {agg['acc']:.4f} acc_norm {agg['acc_norm']:.4f}")
    summary["hellaswag"] = load_json(f)
    f = out_dir / "latency.json"
    if not f.exists():
        save_json(latency(model, cfg), f)
    summary["latency"] = load_json(f)
    save_json(summary, out_dir / "summary.json")
    return summary
