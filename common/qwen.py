"""Load the pinned Qwen checkpoints (revision SHAs locked by setup_data.py) and describe the attention backend."""
from __future__ import annotations

from common.utils import model_revision

REPOS = {"model_base": "Qwen/Qwen2.5-1.5B", "model_target": "Qwen/Qwen2.5-1.5B-Instruct",
         "model_draft": "Qwen/Qwen2.5-0.5B-Instruct"}


def load_tokenizer(revision_key: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(REPOS[revision_key], revision=model_revision(revision_key))


def load_model(revision_key: str, dtype: str = "float16", attn: str = "sdpa", device: str = "cuda"):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(REPOS[revision_key], revision=model_revision(revision_key),
                                                 dtype=getattr(torch, dtype), attn_implementation=attn)
    return model.to(device).eval()


def model_record(revision_key: str, model=None) -> dict:
    """What every result file records about the checkpoint (manual, Shared Experimental Conventions)."""
    rec = {"repo": REPOS[revision_key], "revision": model_revision(revision_key)}
    if model is not None:
        rec.update(dtype=str(next(model.parameters()).dtype), attn_implementation=model.config._attn_implementation,
                   n_params=sum(p.numel() for p in model.parameters()))
    return rec


def sdpa_backend_info() -> dict:
    import torch

    return {"flash_available": torch.backends.cuda.is_flash_attention_available(),
            "flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_enabled": torch.backends.cuda.math_sdp_enabled(),
            "cudnn_enabled": torch.backends.cuda.cudnn_sdp_enabled()}
