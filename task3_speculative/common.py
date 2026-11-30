"""Task 3 shared helpers: data, prompt formatting (one chat format everywhere), EOS treatment and answer extraction."""
from __future__ import annotations

import os
import re

from common.utils import load_config, records, rel

DOMAINS = ("math", "familiar", "shifted")


def cfg_load(path: str) -> dict:
    return load_config(path)


def adapters_dir(cfg):
    return rel(cfg["paths"]["checkpoints"]) / "adapters"


def merged_dir(cfg):
    return rel(cfg["paths"]["checkpoints"]) / "merged"


def banks_dir(cfg):
    return rel(cfg["paths"]["results"]) / "banks"


def eos_ids(tok) -> list[int]:
    """Fixed EOS treatment: <|im_end|> (assistant turn end) and <|endoftext|>."""
    return [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]


def chat_ids(tok, prompt: str) -> list[int]:
    """Common non-thinking assistant format (Qwen default chat template), identical to the supplied bank recipe."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)


def gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def train_prompts(cfg) -> dict:
    d = cfg["data"]
    math = [{"source_id": f"GSM8K-train-{r['order']:04d}", "prompt": r["example"]["question"], "category": "math"}
            for r in records(rel(d["gsm8k_train"]))]
    short = [{"source_id": r["id"], "prompt": r["input"], "category": "short", "family": r["family"]}
             for r in records(rel(d["short_train"]))]
    return {"math": math, "short": short}


def test_prompts(cfg) -> list[dict]:
    """The 120 held-out prompts: 60 GSM8K test + 60 short-form (30 familiar, 30 shifted templates)."""
    d = cfg["data"]
    out = [{"prompt_id": f"GSM8K-{r['order']:04d}", "prompt": r["example"]["question"], "domain": "math",
            "gold": gsm8k_gold(r["example"]["answer"]), "cap": cfg["evaluation"]["quality_max_new_tokens"]["math"]}
           for r in records(rel(d["gsm8k_test"]))]
    out += [{"prompt_id": r["id"], "prompt": r["input"], "domain": r["split"], "gold": r["answer"],
             "family": r["family"], "cap": cfg["evaluation"]["quality_max_new_tokens"]["short"]}
            for r in records(rel(d["short_test"]))]
    lim = os.environ.get("PA4_SMOKE_LIMIT")  # smoke tests only: first n prompts per domain; never set in real runs
    if lim:
        out = [p for dom in DOMAINS for p in [x for x in out if x["domain"] == dom][: int(lim)]]
    return out


def extract_math(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    cand = boxed[-1] if boxed else None
    if cand is None:
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        cand = nums[-1] if nums else None
    if cand is None:
        return None
    cand = cand.replace(",", "").replace("$", "").strip().rstrip(".")
    m = re.search(r"-?\d+(\.\d+)?", cand)
    if not m:
        return None
    v = m.group(0)
    return str(int(float(v))) if float(v).is_integer() else v


FORMAT = {0: r"^[A-Za-z]+\.?$", 1: r"^\d+$", 2: r"^[A-Z]{2}$"}  # month name / integer / two-letter code


def score_short(text: str, gold: str, family: int) -> dict:
    t = text.strip()
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    return {"exact_match": norm(t) == norm(gold), "format_compliant": bool(re.match(FORMAT[family], t)),
            "contains_gold": norm(gold) in norm(t)}
