#!/bin/sh
#/Users/michaelhspecialtyproduce.com/.local/bin/turboquant-plus-tqp-v0.3.0/llama-server --model /Users/michaelhspecialtyproduce.com/Projects/gemma-4-26B-A4B-it-qat-tq4_1s-GGUF-v2.gguf --temp 1.0 --top-p 0.95 --top-k 64 --host 127.0.0.1 --port 11435 --cache-type-k q8_0 --cache-type-v turbo3 --ctx-size 262144 --flash-attn on --mlock --slot-save-path /tmp/ --ctx-checkpoints 8
source .venv/bin/activate
python3 scripts/run_server.py --model "mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit" --port 11435
