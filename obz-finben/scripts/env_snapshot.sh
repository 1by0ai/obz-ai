#!/usr/bin/env bash
# Write installed package versions + GPU info into <dir> (uv venvs have no pip).
set -euo pipefail
python -c "import importlib.metadata as m; print('\n'.join(sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions())))" > "$1/env.txt"
nvidia-smi > "$1/nvidia-smi.txt"
