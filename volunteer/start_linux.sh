#!/usr/bin/env bash
# Simorgh volunteer app (Linux): needs nothing installed but an NVIDIA driver.
# First run downloads Python and PyTorch into this folder (a few GB); later runs start right away.
set -e
cd "$(dirname "$0")/.."
command -v nvidia-smi >/dev/null || { echo "An NVIDIA GPU (8 GB+) with its driver is needed."; exit 1; }
export UV_CACHE_DIR="$PWD/.uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
UV="$(command -v uv || true)"
if [ -z "$UV" ]; then
  [ -x .uv/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PWD/.uv" UV_NO_MODIFY_PATH=1 sh
  UV="$PWD/.uv/uv"
fi
[ -x .venv/bin/python ] || "$UV" venv --python 3.12 .venv
"$UV" pip install --python .venv/bin/python -r volunteer/requirements.txt
exec .venv/bin/python volunteer/volunteer.py "$@"
