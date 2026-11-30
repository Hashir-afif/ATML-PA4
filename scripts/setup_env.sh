#!/usr/bin/env bash
# Create the pinned PA4 environment (Git Bash, repo root):  bash scripts/setup_env.sh
# Then clone the course data repository at the pinned commit (README §2) and run the setup phase of the pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] || uv venv --python 3.12
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
PY=".venv/Scripts/python.exe"; [ -x "$PY" ] || PY=".venv/bin/python"
uv pip freeze --python "$PY" > requirements.lock.txt
"$PY" -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)"
