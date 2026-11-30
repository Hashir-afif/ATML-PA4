"""Standalone answer quality of each draft as a model (manual §3 Step 7).   python -m task3_speculative.answer_quality

Greedy decoding (implementation choice: deterministic, separates model quality from sampling noise), caps 512 tokens
for mathematics and 32 for short-form, same chat format and EOS treatment. Records extracted answers, correctness,
truncation (cap reached without EOS), unextractable math answers and short-form format compliance. The target is
evaluated as a reference. Speculative generation is never used here.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from common.qwen import load_model, load_tokenizer
from common.utils import load_jsonl, log, rel, save_json, save_jsonl
from task3_speculative.common import cfg_load, chat_ids, eos_ids, extract_math, score_short, test_prompts
from task3_speculative.speculate import load_draft


@torch.no_grad()
def greedy_batch(model, tok, prompts, cap, eos):
    pad = tok.convert_tokens_to_ids("<|endoftext|>")
    L = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), L), pad, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p)
        att[i, L - len(p):] = 1
    # repetition_penalty=1.0 and sampling params None: Qwen2.5's generation_config.json sets rep. penalty 1.1 (and
    # sampling defaults) that generate() would otherwise apply silently, even to greedy decoding
    out = model.generate(input_ids=ids.cuda(), attention_mask=att.cuda(), max_new_tokens=cap, do_sample=False,
                         repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                         eos_token_id=eos, pad_token_id=pad)
    res = []
    for row in out[:, L:].tolist():
        cut = next((i for i, t in enumerate(row) if t in eos), None)
        res.append((row[: cut + 1] if cut is not None else row, cut is None))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    R = rel(cfg["paths"]["results"]) / "answer_quality"
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    eos = eos_ids(tok)
    prompts = test_prompts(cfg)
    models = ["target", "original"] + [f"{m}_s{s}" for m in ("off", "on") for s in cfg["distillation"]["seeds"]]
    summary = {}
    for name in models:
        f = R / f"{name}.jsonl"
        if not f.exists():
            model = load_model(cfg["models"]["target"]["revision_key"]) if name == "target" else load_draft(cfg, name)
            rows = []
            for dom in ("math", "familiar", "shifted"):
                ps = [p for p in prompts if p["domain"] == dom]
                bs = cfg["evaluation"]["quality_batch"]["math" if dom == "math" else "short"]
                for i in range(0, len(ps), bs):
                    chunk = ps[i:i + bs]
                    outs = greedy_batch(model, tok, [chat_ids(tok, p["prompt"]) for p in chunk], chunk[0]["cap"], eos)
                    for p, (ids, trunc) in zip(chunk, outs):
                        text = tok.decode(ids, skip_special_tokens=True)
                        row = {"prompt_id": p["prompt_id"], "domain": dom, "gold": p["gold"], "output": text,
                               "output_tokens": len(ids), "truncated": trunc}
                        if dom == "math":
                            pred = extract_math(text)
                            row.update(extracted=pred, unextractable=pred is None, correct=pred == p["gold"])
                        else:
                            sc = score_short(text, p["gold"], p["family"])
                            row.update(correct=sc["exact_match"], **sc)
                        rows.append(row)
            save_jsonl(rows, f)
            del model
            torch.cuda.empty_cache()
            log(f"answer quality {name} done")
        rows = load_jsonl(f)
        summary[name] = {dom: {"n": len(rs), "accuracy": float(np.mean([r["correct"] for r in rs])),
                               "truncated_fraction": float(np.mean([r["truncated"] for r in rs])),
                               **({"unextractable_fraction": float(np.mean([r["unextractable"] for r in rs]))}
                                  if dom == "math" else
                                  {"format_compliance": float(np.mean([r["format_compliant"] for r in rs]))})}
                         for dom in ("math", "familiar", "shifted")
                         for rs in [[r for r in rows if r["domain"] == dom]]}
    save_json({"decoding": "greedy", "caps": cfg["evaluation"]["quality_max_new_tokens"], "models": summary},
              R / "summary.json")


if __name__ == "__main__":
    main()
