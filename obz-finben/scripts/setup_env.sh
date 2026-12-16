#!/usr/bin/env bash
# Create the Python env at $VENV. If requirements.lock exists, install exactly that
# (reproducible: the environment of the reported results); otherwise resolve latest and write the lock.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/workspace.sh"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
if [ -f "$HERE/requirements.lock" ]; then
  uv pip install -r "$HERE/requirements.lock"
else
  uv pip install vllm
  python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/ftfb_constraints.txt
  uv pip install -c /tmp/ftfb_constraints.txt $(grep -v '^#' "$HERE/requirements.in" | grep -v '^vllm$')
  uv pip freeze > "$HERE/requirements.lock"
fi
python - <<'PY'
import torch, transformers, vllm, datasets
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
print("transformers", transformers.__version__, "vllm", vllm.__version__, "datasets", datasets.__version__)
PY
