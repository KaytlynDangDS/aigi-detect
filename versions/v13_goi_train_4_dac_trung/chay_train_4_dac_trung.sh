#!/usr/bin/env bash
# Train + đánh giá mô hình gộp 4 đặc trưng (RGB, WPT, HH, NPR) — bỏ FFT và CLIP. Linux/macOS có GPU.
set -e
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export PYTHONUTF8=1 HF_HOME="$PWD/hf_cache"
python train_4_dac_trung.py "$@"
