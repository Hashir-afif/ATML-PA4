"""Prefix banks for Task 3 (manual §3 "Fixed prefix banks").

python -m task3_speculative.prefix_banks --bank supplied_recipe              teacher + original-draft banks
python -m task3_speculative.prefix_banks --bank exact_spec_original_gamma4   our exact speculative sampler, gamma 4
python -m task3_speculative.prefix_banks --bank students                     each trained student's own rollouts

supplied_recipe runs the course script's own prefix_banks() (atml-pa4-datasets/scripts/setup_data.py, unchanged)
with one compatibility shim: transformers 4.57.1 rejects the `generator=` argument it passes to model.generate
(ValueError: model_kwargs not used), so the shim removes it and seeds the global torch RNG with the same seed
(generator.initial_seed()) immediately before that call, and forces repetition_penalty=1.0 (Qwen2.5's
generation_config.json sets 1.1, which the supplied call does not override, so its banks would not sample the
temperature-1 target law the manual defines). Prompts, chat format, seeds, caps and position sampling are
the supplied recipe's. The other banks reuse the same prompts, chat format, 192-token cap and position rule
(rng 'PA4-banks-v1:6304:{prompt_id}:{bank}', 8/8/16/16 positions from [1,16]/[17,32]/[33,64]/[65,192]).
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys

import torch

from common.qwen import load_model, load_tokenizer
from common.utils import DATA, DATA_REPO, log, rel, save_json
from task3_speculative.common import banks_dir, cfg_load, chat_ids, eos_ids, merged_dir, test_prompts
from task3_speculative.sampler import HFRunner, speculative_generate, target_only_generate

SUPPLIED = DATA / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
POS_RULE = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def positions(pid: str, bank: str, length: int) -> list[int]:
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    out = []
    for lo, hi, n in POS_RULE:
        cand = list(range(lo, min(hi, length) + 1))
        out.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return out


def write_bank(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    tmp.replace(path)


def supplied_recipe():
    if SUPPLIED.exists():
        log("supplied-recipe banks exist; not regenerating")
        return
    import transformers
    orig = transformers.GenerationMixin.generate

    def shim(self, *a, **kw):
        g = kw.pop("generator", None)
        if g is not None:
            torch.manual_seed(g.initial_seed())
        kw["repetition_penalty"] = 1.0  # generation_config.json sets 1.1; the bank must follow the T=1 target law
        return orig(self, *a, **kw)
    transformers.GenerationMixin.generate = shim
    sys.path.insert(0, str(DATA_REPO / "scripts"))
    import setup_data
    setup_data.prefix_banks(setup_data.revisions(), overwrite=False)
    transformers.GenerationMixin.generate = orig


def own_bank(cfg, bank: str, model_kind: str, draft_name: str | None = None):
    """model_kind: 'spec' (target + original draft, gamma 4) or 'student' (merged student, plain sampling)."""
    path = banks_dir(cfg) / f"{bank}.jsonl.gz"
    if path.exists():
        log(f"{bank} exists; not regenerating")
        return
    tok = load_tokenizer(cfg["models"]["target"]["revision_key"])
    eos = set(eos_ids(tok))
    if model_kind == "spec":
        tr = HFRunner(load_model(cfg["models"]["target"]["revision_key"]))
        dr = HFRunner(load_model(cfg["models"]["draft"]["revision_key"]))
        producer = {"target": cfg["models"]["target"]["name"], "draft": cfg["models"]["draft"]["name"], "gamma": 4}
    else:
        from task3_speculative.speculate import load_draft
        tr = HFRunner(load_draft(cfg, draft_name))
        producer = {"checkpoint": str(merged_dir(cfg) / draft_name), "sampling": "plain, T=1"}
    rows = []
    for j, p in enumerate(test_prompts(cfg)):
        seed = 6304 + 10007 * j + cfg["evaluation"]["bank_seed_offsets"]["student" if model_kind == "student" else bank]
        gen = torch.Generator(device="cuda").manual_seed(seed)
        ids = chat_ids(tok, p["prompt"])
        if model_kind == "spec":
            seq, _ = speculative_generate(tr, dr, ids, 4, 192, gen, eos)
        else:
            seq, _ = target_only_generate(tr, ids, 192, gen, eos)
        dom = "math" if p["domain"] == "math" else "short"
        for pos in positions(p["prompt_id"], bank, len(seq)):
            rows.append({"prompt_id": p["prompt_id"], "domain": dom, "bank": bank, "position": pos,
                         "prompt": p["prompt"], "response_prefix_token_ids": seq[:pos - 1], "source_length": len(seq),
                         "source_generation_seed": seed, "producer": producer})
        if (j + 1) % 20 == 0:
            log(f"{bank}: {j + 1}/120")
    write_bank(path, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/task3.yaml")
    ap.add_argument("--bank", required=True, choices=["supplied_recipe", "exact_spec_original_gamma4", "students"])
    args = ap.parse_args()
    cfg = cfg_load(args.config)
    if args.bank == "supplied_recipe":
        supplied_recipe()
    elif args.bank == "exact_spec_original_gamma4":
        own_bank(cfg, args.bank, "spec")
    else:
        names = [f"{m}_s{s}" for m in ("off", "on") for s in cfg["distillation"]["seeds"]]
        for n in names:
            own_bank(cfg, f"student_{n}", "student", n)
            torch.cuda.empty_cache()
        save_json({"banks": {f"student_{n}": str(banks_dir(cfg) / f"student_{n}.jsonl.gz") for n in names},
                   "producing_checkpoints": {n: str(merged_dir(cfg) / n) for n in names}},
                  banks_dir(cfg) / "students_manifest.json")


if __name__ == "__main__":
    main()
