#!/bin/sh
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install -e .
exec .venv/bin/python scripts/run_server.py \
  --model "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit" \
  --port 11435 \
  --prompt-concurrency 1 \
  --decode-concurrency 1

#  --model "mlx-community/unsloth-gemma-4-26B-A4B-it-qat-oQ4" \
#  --model "mlx-community/Qwen3.8-27B-4bit" \

