"""Environment check (first pipeline step):  python -m scripts.check_environment

Records library versions, the CUDA device and the SDPA backends this PyTorch build offers, and fails early if the
pinned versions, CUDA or disk space are wrong.
"""
from __future__ import annotations

import shutil
import sys

from common.utils import DATA_REPO, environment_info, log, rel, save_json

PINNED = {"transformers": "4.57.1", "huggingface_hub": "0.36.2"}  # manual, Shared Experimental Conventions
MIN_FREE_GB = 30  # model snapshots ~7.2 GB + Task 2B/3 checkpoints + merged drafts (3 x 1 GB)


def main():
    import huggingface_hub
    import torch
    import transformers

    info = environment_info()
    info["huggingface_hub"] = huggingface_hub.__version__
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu_total_gb=p.total_memory / 2**30, gpu_capability=f"{p.major}.{p.minor}",
                    sdpa_flash_available=torch.backends.cuda.is_flash_attention_available(),
                    sdpa_flash_enabled=torch.backends.cuda.flash_sdp_enabled(),
                    sdpa_mem_efficient_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
                    sdpa_math_enabled=torch.backends.cuda.math_sdp_enabled())
    info["disk_free_gb"] = shutil.disk_usage(rel(".")).free / 2**30
    info["data_repo_present"] = (DATA_REPO / "scripts" / "setup_data.py").exists()
    save_json(info, rel("results/setup/environment.json"))
    log(f"environment: {info}")
    problems = []
    for name, want in PINNED.items():
        have = transformers.__version__ if name == "transformers" else huggingface_hub.__version__
        if have != want:
            problems.append(f"{name}=={have}, manual pins {want}")
    if not info["cuda_available"]:
        problems.append("CUDA not available")
    if not info["data_repo_present"]:
        problems.append(f"course data repo missing at {DATA_REPO} (see README §2)")
    if info["disk_free_gb"] < MIN_FREE_GB:
        problems.append(f"only {info['disk_free_gb']:.0f} GB free (< {MIN_FREE_GB} GB)")
    if problems:
        sys.exit("; ".join(problems))


if __name__ == "__main__":
    main()
