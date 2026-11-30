"""Task 2 Part C: KV-cache retention and quantization for Qwen2.5-1.5B-Instruct (manual §2 C1-C5).

python -m task2_attention.kv_cache --stage c1                       validation + FP16 reference on all 180 prompts
python -m task2_attention.kv_cache --stage evaluate --policy P      P in sink_recent | question_aware |
                                                                    int4_tokenwise | int4_channelK | hybrid_int2
python -m task2_attention.kv_cache --stage codec_benchmark          packed encode/decode + decode-step timing

Protocol per prompt: the chat-templated prompt is split at QUESTION_BEGIN into the pre-question context (compressed)
and the question suffix (kept FP16, shared by all policies). The context is prefilled once with the SDPA model; each
policy edits that cache; the suffix and generated tokens are then appended with their ORIGINAL absolute rotary
position ids (position_ids = original index) while the physical cache length drives the causal mask.
Budget = actual serialized bytes of the uniform INT4 channel-wise-K / token-wise-V cache of the context (= M_4(L)).
Question-aware scores: query projections of the suffix tokens (from the SDPA model's hidden states) against the
cached rotary keys, masked FP32 softmax, summed over suffix queries, heads and layers -> one shared ranking
(SnapKV-inspired simplified fixed policy, not the published head-specific algorithm).
Results per prompt are appended to per_prompt.jsonl, so an interrupted run resumes at the next prompt.
"""
from __future__ import annotations

import argparse
import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from common.qwen import load_model, load_tokenizer, model_record, sdpa_backend_info
from common.utils import append_jsonl, environment_info, load_config, load_jsonl, log, records, rel, save_json
from task2_attention.kv_quant import GROUP, decode, encode, m16, mb_formula, nbytes

POLICIES = ("sink_recent", "question_aware", "int4_tokenwise", "int4_channelK", "hybrid_int2")


class Ctx:
    def __init__(self, cfg):
        c = cfg["part_c"]
        self.cfg, self.c = cfg, c
        self.tok = load_tokenizer(c["model"]["revision_key"])
        self.model = load_model(c["model"]["revision_key"], c["model"]["dtype"], c["model"]["attn_implementation"])
        mc = self.model.config
        self.n, self.hkv, self.d = mc.num_hidden_layers, mc.num_key_value_heads, mc.hidden_size // mc.num_attention_heads
        self.eos = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}
        self.per_pos16 = 4 * self.n * self.hkv * self.d
        self.out = rel(cfg["paths"]["results"]) / "partC"


# --------------------------------------------------------------------------------------------- prompt handling
def prepare(ctx: Ctx, case: dict) -> dict:
    tok, c = ctx.tok, ctx.c
    text = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    q_char = text.index(c["question_marker"])
    Lc = next(i for i, (a, _) in enumerate(offs) if a >= q_char)
    assert offs[Lc - 1][1] <= q_char, "question marker does not start on a token boundary"
    base = text.index(case["user_text"])
    es, ee = base + case["evidence_char_start"], base + case["evidence_char_end"]
    evidence = [i for i, (a, b) in enumerate(offs) if a < ee and b > es]
    gold = tok(case["code"], add_special_tokens=False)["input_ids"]
    return {"id": case["id"], "ids": ids, "Lc": Lc, "L_total": len(ids), "L_suffix": len(ids) - Lc,
            "evidence_positions": evidence, "gold_ids": gold, "code": case["code"],
            "cell": {"target_tokens": case["target_tokens"], "position": case["position"],
                     "distractors": case["distractors"]}}


def extract(ctx: Ctx, text: str) -> str | None:
    m = re.search(ctx.c["answer_regex"], text)
    return m.group(1) if m else None


# ------------------------------------------------------------------------------------------------ cache helpers
def layers_kv(cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(l.keys, l.values) for l in cache.layers]


def new_cache(kv) -> DynamicCache:
    return DynamicCache(ddp_cache_data=[(k.contiguous(), v.contiguous()) for k, v in kv])


@torch.no_grad()
def forward(ctx: Ctx, cache, tokens: list[int], first_pos: int, hidden: bool = False, logits_to_keep: int = 1):
    """Append tokens with absolute positions first_pos.. (original RoPE ids); mask from physical cache length.
    logits_to_keep limits logits to the trailing N positions (memory: full-sequence logits for long suffixes were
    the actual cause of CUDA OOM on 8 GB at 2,048/4,096-token contexts; callers only ever need the last few)."""
    phys = cache.get_seq_length()
    ids = torch.tensor([tokens], device="cuda")
    pos = torch.arange(first_pos, first_pos + len(tokens), device="cuda")[None]
    att = torch.ones(1, phys + len(tokens), dtype=torch.long, device="cuda")
    return ctx.model(input_ids=ids, position_ids=pos, attention_mask=att, past_key_values=cache, use_cache=True,
                     output_hidden_states=hidden, logits_to_keep=logits_to_keep)


@torch.no_grad()
def question_scores(ctx: Ctx, cache, p: dict, validate: bool = False) -> tuple[np.ndarray, dict]:
    """Shared importance of each context position from the question suffix (FP32 masked softmax)."""
    Lc = p["Lc"]
    suffix = p["ids"][Lc:]
    captured = {}
    hooks = []
    if validate:
        for li in (0, ctx.n // 2, ctx.n - 1):
            hooks.append(ctx.model.model.layers[li].self_attn.register_forward_hook(
                lambda m, a, o, li=li: captured.__setitem__(li, o[0].detach())))
    out = forward(ctx, cache, suffix, Lc, hidden=True)
    for h in hooks:
        h.remove()
    hs = out.hidden_states
    pos = torch.arange(Lc, Lc + len(suffix), device="cuda")[None]
    score = torch.zeros(Lc, device="cuda", dtype=torch.float32)
    checks = {}
    for li, layer in enumerate(ctx.model.model.layers):
        h = layer.input_layernorm(hs[li])
        attn = layer.self_attn
        q = attn.q_proj(h).view(1, len(suffix), -1, ctx.d).transpose(1, 2)
        cos, sin = ctx.model.model.rotary_emb(h, pos)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        K = repeat_kv(cache.layers[li].keys, attn.num_key_value_groups).float()  # context + suffix keys (rotary)
        s = (q.float() @ K.transpose(-1, -2)) * attn.scaling
        Ltot = K.shape[-2]
        causal = torch.arange(Ltot, device="cuda")[None, :] <= (Lc + torch.arange(len(suffix), device="cuda"))[:, None]
        s = s.masked_fill(~causal, float("-inf"))
        prob = torch.softmax(s, -1)
        score += prob[..., :Lc].sum(dim=(0, 1, 2))
        if validate and li in captured:
            V = repeat_kv(cache.layers[li].values, attn.num_key_value_groups).float()
            o = (prob @ V).transpose(1, 2).reshape(1, len(suffix), -1)
            mine = attn.o_proj(o.to(attn.o_proj.weight.dtype)).float()
            checks[f"layer{li}"] = {"max_abs_diff_vs_sdpa_output": float((mine - captured[li].float()).abs().max()),
                                    "ref_max_abs": float(captured[li].float().abs().max())}
    cache.crop(Lc)
    return score.cpu().numpy(), checks


def fp16_eviction_count(ctx, Lc: int, budget: int, index_per_selected: int, n_implicit: int) -> int:
    """Largest number of FP16 positions whose bytes (+ indices of explicitly selected ones) fit the budget."""
    n = (budget + index_per_selected * n_implicit) // (ctx.per_pos16 + index_per_selected)
    return int(min(n, Lc))


@torch.no_grad()
def apply_policy(ctx: Ctx, policy: str, cache, p: dict, scores: np.ndarray | None) -> tuple[DynamicCache, dict]:
    c = ctx.c
    Lc = p["Lc"]
    budget = mb_formula(Lc, c["int4_bits"], ctx.n, ctx.hkv, ctx.d)
    sink, recent = c["sink_tokens"], c["recent_tokens"]
    safeguard = sorted(set(range(min(sink, Lc))) | set(range(max(0, Lc - recent), Lc)))
    kv = layers_kv(cache)
    info = {"budget_bytes": budget, "fp16_full_bytes": m16(Lc, ctx.n, ctx.hkv, ctx.d)}
    if policy in ("sink_recent", "question_aware"):
        idx_b = c["index_bytes"] if policy == "question_aware" else 0
        N = fp16_eviction_count(ctx, Lc, budget, idx_b, len(safeguard))
        if policy == "sink_recent":  # sinks + the most recent N - sinks positions (contiguous: no index storage)
            keep = sorted(set(range(min(sink, Lc))) | set(range(max(min(sink, Lc), Lc - (N - min(sink, Lc))), Lc)))
        else:
            rest = np.setdiff1d(np.arange(Lc), safeguard)
            top = rest[np.argsort(-scores[rest], kind="stable")[: max(0, N - len(safeguard))]]
            keep = sorted(set(safeguard) | set(top.tolist()))
        idx = torch.tensor(keep, device="cuda")
        new = new_cache([(k[:, :, idx], v[:, :, idx]) for k, v in kv])
        actual = sum(2 * (k[:, :, idx].numel() + v[:, :, idx].numel()) for k, v in kv) \
            + idx_b * (len(keep) - len(safeguard))
        info.update(retained_positions=len(keep), fp16_positions=keep, actual_bytes=actual,
                    index_bytes=idx_b * (len(keep) - len(safeguard)))
        return new, info
    if policy in ("int4_tokenwise", "int4_channelK"):
        k_layout = "token" if policy == "int4_tokenwise" else "channel"
        out, actual = [], 0
        for k, v in kv:
            ek, ev = encode(k, k_layout, c["int4_bits"]), encode(v, "token", c["int4_bits"])
            actual += nbytes(ek) + nbytes(ev)
            dk, dv = decode(ek), decode(ev)
            out.append((dk, dv))
        info.update(retained_positions=Lc, actual_bytes=actual, k_layout=k_layout, v_layout="token",
                    k_rel_err=float(np.mean([((dk - k).float().norm() / k.float().norm()).item()
                                             for (dk, _), (k, _) in zip(out, kv)])),
                    v_rel_err=float(np.mean([((dv - v).float().norm() / v.float().norm()).item()
                                             for (_, dv), (_, v) in zip(out, kv)])))
        return new_cache(out), info
    if policy == "hybrid_int2":
        b2 = c["hybrid_low_bits"]
        low_per_group = 2 * ctx.n * ctx.hkv * ctx.d * (GROUP * b2 // 8 + 4)
        idx_b = c["index_bytes"]
        chosen = None
        for g in range(0, Lc // GROUP + 1):  # fewest INT2 groups (most FP16) that fits the budget
            f = Lc - GROUP * g
            if f < len(safeguard):
                break
            cost = f * ctx.per_pos16 + g * low_per_group + idx_b * (f - len(safeguard))
            if cost <= budget:
                chosen = g
                break
        assert chosen is not None, "hybrid cannot meet the budget"
        f = Lc - GROUP * chosen
        rest = np.setdiff1d(np.arange(Lc), safeguard)
        top = rest[np.argsort(-scores[rest], kind="stable")[: f - len(safeguard)]]
        fp16 = np.array(sorted(set(safeguard) | set(top.tolist())))
        low = np.setdiff1d(np.arange(Lc), fp16)
        assert len(low) % GROUP == 0
        li = torch.tensor(low, device="cuda")
        out, actual = [], 0
        for k, v in kv:
            k2, v2 = k.clone(), v.clone()
            if len(low):
                ek, ev = encode(k[:, :, li], "channel", b2), encode(v[:, :, li], "token", b2)
                actual += nbytes(ek) + nbytes(ev)
                k2[:, :, li], v2[:, :, li] = decode(ek), decode(ev)
            actual += 2 * (k[:, :, torch.tensor(fp16, device="cuda")].numel() * 2)
            out.append((k2, v2))
        actual += idx_b * (len(fp16) - len(safeguard))
        info.update(retained_positions=Lc, fp16_positions=fp16.tolist(), n_fp16=len(fp16), n_int2=len(low),
                    int2_groups=chosen, actual_bytes=actual, index_bytes=idx_b * (len(fp16) - len(safeguard)))
        return new_cache(out), info
    raise ValueError(policy)


def requantize_completed(ctx: Ctx, cache, state: dict, k_layout: str) -> None:
    """INT4 layouts: tokens appended after the context stay FP16 until a complete 64-token group forms, then that
    group is quantized in place (same rule for prompt-suffix and generated entries)."""
    L = cache.get_seq_length()
    while state["quantized_upto"] + GROUP <= L:
        a, b = state["quantized_upto"], state["quantized_upto"] + GROUP
        for layer in cache.layers:
            kq = decode(encode(layer.keys[:, :, a:b], k_layout, ctx.c["int4_bits"]))
            vq = decode(encode(layer.values[:, :, a:b], "token", ctx.c["int4_bits"]))
            layer.keys[:, :, a:b] = kq
            layer.values[:, :, a:b] = vq
        state["quantized_upto"] = b


@torch.no_grad()
def teacher_forced(ctx: Ctx, cache, p: dict, answer: list[int]) -> torch.Tensor:
    """Log-probs (fp32) at the last suffix position and each answer position; cache restored afterwards."""
    phys = cache.get_seq_length()
    n = len(answer) + 1
    out = forward(ctx, cache, p["ids"][p["Lc"]:] + answer, p["Lc"], logits_to_keep=n)
    lp = torch.log_softmax(out.logits[0, -n:].float(), -1)
    cache.crop(phys)
    return lp


@torch.no_grad()
def generate(ctx: Ctx, cache, p: dict, k_layout: str | None) -> tuple[list[int], float]:
    max_new = ctx.c["decoding"]["max_new_tokens"]
    state = {"quantized_upto": (p["Lc"] // GROUP) * GROUP}
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = forward(ctx, cache, p["ids"][p["Lc"]:], p["Lc"])
    if k_layout:
        requantize_completed(ctx, cache, state, k_layout)
    gen = []
    pos = p["L_total"]
    nxt = int(out.logits[0, -1].argmax())
    while True:
        gen.append(nxt)
        if nxt in ctx.eos or len(gen) >= max_new:
            break
        out = forward(ctx, cache, [nxt], pos)
        if k_layout:
            requantize_completed(ctx, cache, state, k_layout)
        pos += 1
        nxt = int(out.logits[0, -1].argmax())
    torch.cuda.synchronize()
    return gen, time.perf_counter() - t


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return r, time.perf_counter() - t


# ------------------------------------------------------------------------------------------------------ stages
def load_cases(ctx: Ctx) -> list[dict]:
    cases = list(records(rel(ctx.c["prompts"])))
    lim = os.environ.get("PA4_SMOKE_LIMIT")  # smoke tests only; never set in real runs
    return cases[:: max(1, len(cases) // int(lim))][: int(lim)] if lim else cases


@torch.no_grad()
def c1(ctx: Ctx):
    cases = load_cases(ctx)
    out_dir = ctx.out / "reference"
    done = {r["id"] for r in load_jsonl(out_dir / "per_prompt.jsonl")} if (out_dir / "per_prompt.jsonl").exists() else set()
    val_file = ctx.out / "c1_validation.json"
    if not val_file.exists():
        p = prepare(ctx, cases[-1])
        ids = torch.tensor([p["ids"]], device="cuda")
        n_suf = p["L_total"] - p["Lc"]
        full = ctx.model(input_ids=ids, logits_to_keep=n_suf).logits[0].float()  # suffix positions only
        cache = ctx.model(input_ids=ids[:, :p["Lc"]], use_cache=True, logits_to_keep=1).past_key_values
        split = forward(ctx, cache, p["ids"][p["Lc"]:], p["Lc"], logits_to_keep=n_suf).logits[0].float()
        assert split.shape == full.shape
        d_split = float((split - full).abs().max())
        cache.crop(p["Lc"])
        all_idx = torch.arange(p["Lc"], device="cuda")
        edited = new_cache([(k[:, :, all_idx], v[:, :, all_idx]) for k, v in layers_kv(cache)])
        g_ref, _ = generate(ctx, cache, p, None)
        g_edit, _ = generate(ctx, edited, p, None)
        cache = ctx.model(input_ids=ids[:, :p["Lc"]], use_cache=True, logits_to_keep=1).past_key_values
        lp_ref = teacher_forced(ctx, cache, p, g_ref)
        edited = new_cache([(k[:, :, all_idx], v[:, :, all_idx]) for k, v in layers_kv(cache)])
        lp_edit = teacher_forced(ctx, edited, p, g_ref)
        # eviction path with non-contiguous retained positions keeps absolute RoPE ids. Eviction happens AFTER the
        # full prefill, so the reference is a full forward in which only the SUFFIX queries cannot see the evicted
        # keys (context rows keep full causal access): a 4D mask. (A 2D padding mask would also hide those keys from
        # the context rows, a different computation; the first version of this check did that and was invalid.)
        pe = prepare(ctx, cases[0])  # 2,048-token case: the explicit 4D mask fits in 8 GB
        Lc_e, Lt_e = pe["Lc"], pe["L_total"]
        ids_e = torch.tensor([pe["ids"]], device="cuda")
        cache = ctx.model(input_ids=ids_e[:, :Lc_e], use_cache=True, logits_to_keep=1).past_key_values
        keep = torch.tensor([i for i in range(Lc_e) if i % 7 != 3], device="cuda")
        evicted = new_cache([(k[:, :, keep], v[:, :, keep]) for k, v in layers_kv(cache)])
        ev_logits = forward(ctx, evicted, pe["ids"][Lc_e:], Lc_e, logits_to_keep=Lt_e - Lc_e).logits[0].float()
        allowed = torch.tril(torch.ones(Lt_e, Lt_e, dtype=torch.bool, device="cuda"))
        allowed[Lc_e:, [i for i in range(Lc_e) if i % 7 == 3]] = False
        mask4d = torch.zeros(1, 1, Lt_e, Lt_e, dtype=torch.float16, device="cuda").masked_fill(
            ~allowed, torch.finfo(torch.float16).min)
        masked_full = ctx.model(input_ids=ids_e, attention_mask=mask4d, position_ids=torch.arange(Lt_e, device="cuda")[None],
                                logits_to_keep=Lt_e - Lc_e).logits[0].float()
        del mask4d, allowed, cache, evicted
        cache = ctx.model(input_ids=ids[:, :p["Lc"]], use_cache=True, logits_to_keep=1).past_key_values
        _, attn_checks = question_scores(ctx, cache, p, validate=True)
        q_bytes = encode(cache.layers[0].keys, "channel", 4)
        save_json({"prompt": p["id"], "L_context": p["Lc"], "L_total": p["L_total"],
                   "split_prefill_vs_full_max_abs_logit_diff": d_split,
                   "retain_100pct_generation_identical": g_ref == g_edit,
                   "retain_100pct_teacher_forced_max_abs_logprob_diff": float((lp_ref - lp_edit).abs().max()),
                   "eviction_check_prompt": pe["id"],
                   "eviction_vs_suffix_masked_full_max_abs_logit_diff": float((ev_logits - masked_full).abs().max()),
                   "eviction_vs_suffix_masked_argmax_equal_all_positions": bool((ev_logits.argmax(-1) == masked_full.argmax(-1)).all()),
                   "all_logits_finite": bool(torch.isfinite(full).all() and torch.isfinite(split).all()),
                   "question_score_attention_reconstruction": attn_checks,
                   "int4_layer0_K_bytes_measured": nbytes(q_bytes),
                   "int4_layer0_K_bytes_formula": mb_formula(p["Lc"], 4, 1, ctx.hkv, ctx.d) // 2,
                   "sdpa": sdpa_backend_info(), "model": model_record(ctx.c["model"]["revision_key"], ctx.model),
                   "environment": environment_info()}, val_file)
        log("C1 validation written")
    for case in cases:
        if case["id"] in done:
            continue
        p = prepare(ctx, case)
        torch.cuda.reset_peak_memory_stats()
        ids = torch.tensor([p["ids"][:p["Lc"]]], device="cuda")
        out, t_prefill = timed(lambda: ctx.model(input_ids=ids, use_cache=True, logits_to_keep=1))  # only the last logit is used
        cache = out.past_key_values
        gold_lp = teacher_forced(ctx, cache, p, p["gold_ids"])
        gen, t_dec = generate(ctx, cache, p, None)
        text = ctx.tok.decode(gen, skip_special_tokens=True)
        pred = extract(ctx, text)
        append_jsonl({"id": p["id"], **p["cell"], "L_context": p["Lc"], "L_suffix": p["L_suffix"],
                      "L_total": p["L_total"], "n_evidence_tokens": len(p["evidence_positions"]),
                      "output_ids": gen, "output_text": text, "extracted": pred, "correct": pred == p["code"],
                      "gold_nll": float(-gold_lp[np.arange(len(p["gold_ids"])), p["gold_ids"]].sum()),
                      "prefill_s": t_prefill, "decode_s": t_dec,
                      "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}, out_dir / "per_prompt.jsonl")
    rows = load_jsonl(out_dir / "per_prompt.jsonl")
    log(f"FP16 reference accuracy {np.mean([r['correct'] for r in rows]):.3f} on {len(rows)} prompts")


@torch.no_grad()
def evaluate_policy(ctx: Ctx, policy: str):
    ref = {r["id"]: r for r in load_jsonl(ctx.out / "reference" / "per_prompt.jsonl")}
    out_file = ctx.out / policy / "per_prompt.jsonl"
    done = {r["id"] for r in load_jsonl(out_file)} if out_file.exists() else set()
    k_layout = {"int4_tokenwise": "token", "int4_channelK": "channel"}.get(policy)
    for case in load_cases(ctx):
        if case["id"] in done:
            continue
        p = prepare(ctx, case)
        r = ref[p["id"]]
        torch.cuda.reset_peak_memory_stats()
        ids = torch.tensor([p["ids"][:p["Lc"]]], device="cuda")
        out, t_prefill = timed(lambda: ctx.model(input_ids=ids, use_cache=True, logits_to_keep=1))  # only the last logit is used
        cache = out.past_key_values
        scores, t_score = None, 0.0
        if policy in ("question_aware", "hybrid_int2"):
            (scores, _), t_score = timed(lambda: question_scores(ctx, cache, p))
        lp_ref = teacher_forced(ctx, cache, p, r["output_ids"])
        (comp, info), t_comp = timed(lambda: apply_policy(ctx, policy, cache, p, scores))
        del cache
        lp_c = teacher_forced(ctx, comp, p, r["output_ids"])
        kl = (lp_ref.exp() * (lp_ref - lp_c)).sum(-1)
        gold_lp = teacher_forced(ctx, comp, p, p["gold_ids"])
        phys = comp.get_seq_length()
        gen, t_dec = generate(ctx, comp, p, k_layout)
        text = ctx.tok.decode(gen, skip_special_tokens=True)
        pred = extract(ctx, text)
        live_after = sum(2 * (l.keys.numel() + l.values.numel()) for l in comp.layers)
        fp16_pos = set(info.pop("fp16_positions", []))
        ev = p["evidence_positions"]
        row = {"id": p["id"], **p["cell"], "policy": policy, "L_context": p["Lc"], "L_suffix": p["L_suffix"],
               "output_text": text, "extracted": pred, "correct": pred == p["code"],
               "reference_correct": r["correct"], "agrees_with_reference_output": gen == r["output_ids"],
               "gold_nll": float(-gold_lp[np.arange(len(p["gold_ids"])), p["gold_ids"]].sum()),
               "reference_output_nll": float(-lp_c[np.arange(len(r["output_ids"])), r["output_ids"]].sum()),
               "kl_post_prefill": float(kl[0]), "kl_teacher_forced_mean": float(kl.mean()),
               "evidence_tokens": len(ev),
               "evidence_fp16_retained_fraction": (float(np.mean([e in fp16_pos for e in ev])) if fp16_pos and ev
                                                   else None),
               **info, "realized_fraction_of_fp16": info["actual_bytes"] / info["fp16_full_bytes"],
               "within_budget": info["actual_bytes"] <= info["budget_bytes"],
               "decode_time_component_bytes_fp16_formula": ctx.per_pos16 * (p["L_suffix"] + len(gen)),
               "physical_cache_len_before_suffix": phys,
               "gpu_live_cache_bytes_after_generation": live_after,
               "scoring_s": t_score, "prefill_s": t_prefill, "compress_s": t_comp, "decode_s": t_dec,
               "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30,
               "note_storage": "quantized entries are dequantized to FP16 before ordinary SDPA: GPU allocation is "
                               "FP16-sized; actual_bytes is the packed serialized size"}
        append_jsonl(row, out_file)
        del comp, out, ids
        torch.cuda.empty_cache()
    rows = load_jsonl(out_file)
    log(f"{policy}: accuracy {np.mean([x['correct'] for x in rows]):.3f}, all within budget "
        f"{all(x['within_budget'] for x in rows)}")


@torch.no_grad()
def codec_benchmark(ctx: Ctx):
    cb = ctx.c["codec_benchmark"]
    cases = load_cases(ctx)
    res = {"environment": environment_info(), "unit": "ms", "repetitions": cb["repetitions"], "warmup": cb["warmup"],
           "results": {}}

    def bench(fn):
        for _ in range(cb["warmup"]):
            fn()
        ts = []
        for _ in range(cb["repetitions"]):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        return {"mean_ms": 1e3 * float(np.mean(ts)), "std_ms": 1e3 * float(np.std(ts))}

    for L in cb["context_lens"]:
        case = next(c for c in cases if c["target_tokens"] == L)
        p = prepare(ctx, case)
        base = ctx.model(input_ids=torch.tensor([p["ids"][:p["Lc"]]], device="cuda"), use_cache=True,
                         logits_to_keep=1).past_key_values
        for B in cb["batch_sizes"]:
            kv = [(k.repeat(B, 1, 1, 1), v.repeat(B, 1, 1, 1)) for k, v in layers_kv(base)]
            nxt = torch.full((B, 1), p["ids"][p["Lc"]], device="cuda")
            pos = torch.full((B, 1), p["Lc"], device="cuda")
            Lc = p["Lc"]

            def step(cache):
                ctx.model(input_ids=nxt, position_ids=pos, past_key_values=cache, use_cache=True,
                          attention_mask=torch.ones(B, Lc + 1, dtype=torch.long, device="cuda"))
            key = f"L{Lc}/B{B}"
            entry = {"context_tokens": Lc, "fp16_bytes": sum(2 * (k.numel() + v.numel()) for k, v in kv)}
            try:
                entry["decode_step_fp16"] = bench(lambda: step(new_cache(kv)))
                for name, kl, bits in (("int4_tokenwise", "token", 4), ("int4_channelK", "channel", 4),
                                       ("int2_channelK", "channel", 2)):
                    enc = [(encode(k, kl, bits), encode(v, "token", bits)) for k, v in kv]
                    e = {"serialized_bytes": sum(nbytes(a) + nbytes(b) for a, b in enc),
                         "formula_bytes": B * mb_formula(Lc, bits, ctx.n, ctx.hkv, ctx.d),
                         "pack_encode": bench(lambda: [(encode(k, kl, bits), encode(v, "token", bits)) for k, v in kv]),
                         "unpack_decode": bench(lambda: [(decode(a), decode(b)) for a, b in enc]),
                         "decode_step_with_unpack": bench(lambda: step(new_cache([(decode(a), decode(b))
                                                                                  for a, b in enc])))}
                    entry[name] = e
                torch.cuda.reset_peak_memory_stats()
                step(new_cache([(decode(a), decode(b)) for a, b in enc]))
                entry["peak_allocated_gb_decode_with_unpack"] = torch.cuda.max_memory_allocated() / 2**30
            except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
                if "out of memory" not in str(e).lower(): raise
                entry["status"] = "OOM"
            res["results"][key] = entry
            log(f"codec benchmark {key} done")
            del kv
            torch.cuda.empty_cache()
    save_json(res, ctx.out / "codec_benchmark.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task2.yaml")
    ap.add_argument("--stage", required=True, choices=["c1", "evaluate", "codec_benchmark"])
    ap.add_argument("--policy", choices=POLICIES)
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    ctx = Ctx(cfg)
    if args.stage == "c1":
        c1(ctx)
    elif args.stage == "evaluate":
        evaluate_policy(ctx, args.policy)
    else:
        codec_benchmark(ctx)


if __name__ == "__main__":
    main()
