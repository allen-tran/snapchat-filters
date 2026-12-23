#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Starting Laser Eyes. First setup downloads Python tools and the face model."
mkdir -p models
if [[ ! -x .venv/bin/python || ! -f .venv/installed ]]; then
  if command -v uv >/dev/null; then
    UV=uv
  else
    mkdir -p .bootstrap
    python3 -m pip install --upgrade --target .bootstrap uv
    UV="./.bootstrap/bin/uv"
  fi
  "$UV" venv --python 3.12 --allow-existing .venv
  "$UV" pip install --python .venv/bin/python -r requirements.txt
  touch .venv/installed
fi
exec .venv/bin/python laser_eyes.py
