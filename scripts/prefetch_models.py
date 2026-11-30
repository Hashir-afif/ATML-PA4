"""Download the three Qwen checkpoints at the revisions locked by setup_data.py:  python -m scripts.prefetch_models

Records repo, revision, tokenizer class and on-disk size per model in results/setup/model_revisions.json, and checks
that target and draft tokenizers agree on a fixed probe set (manual, Task 3 Models). Later pipeline steps run with
HF_HUB_OFFLINE=1, so every model load resolves to exactly these snapshots.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from common.utils import REVISION_LOCK, dir_size_bytes, log, rel, save_json

MODELS = {"model_base": "Qwen/Qwen2.5-1.5B",            # Task 1
          "model_target": "Qwen/Qwen2.5-1.5B-Instruct",  # Task 2C, Task 3 teacher/target
          "model_draft": "Qwen/Qwen2.5-0.5B-Instruct"}   # Task 3 student/draft
TOKENIZER_PROBES = ["Example 123", "Natalia sold clips to 48 of her friends in April.",
                    "Return only the month: May 25, 2020.", "A complicated example with \U0001d70b and 12,345."]


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    lock = json.loads(REVISION_LOCK.read_text(encoding="utf-8"))
    out = {"revision_lock": str(REVISION_LOCK.relative_to(rel("."))), "models": {}}
    toks = {}
    for key, repo in MODELS.items():
        rev = lock["revisions"][key]
        path = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "merges.txt",
                                                                    "vocab.json", "tokenizer*"])
        toks[key] = AutoTokenizer.from_pretrained(path)
        out["models"][key] = {"repo": repo, "revision": rev, "local_path": path,
                              "size_bytes": dir_size_bytes(Path(path)),
                              "tokenizer_class": type(toks[key]).__name__, "vocab_size": len(toks[key])}
        log(f"{repo}@{rev[:10]} -> {path}")
    msgs = [{"role": "user", "content": p} for p in TOKENIZER_PROBES]
    agree = {
        "token_ids": all(toks["model_target"].encode(p) == toks["model_draft"].encode(p) for p in TOKENIZER_PROBES),
        "chat_template": all(
            toks["model_target"].apply_chat_template([m], add_generation_prompt=True, tokenize=True)
            == toks["model_draft"].apply_chat_template([m], add_generation_prompt=True, tokenize=True)
            for m in msgs)}
    out["target_draft_tokenizer_agreement"] = agree
    save_json(out, rel("results/setup/model_revisions.json"))
    if not all(agree.values()):
        sys.exit(f"target/draft tokenizer disagreement: {agree}")


if __name__ == "__main__":
    main()
