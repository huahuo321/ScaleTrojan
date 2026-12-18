#!/bin/bash
# ScaleTrojan training entrypoint for Infinity-2B
# Usage:
#   bash scripts/train_scaletrojan.sh [GPU_IDS] [PORT] [SAVE_DIR] [EXTRA_ARGS...]
# Example:
#   bash scripts/train_scaletrojan.sh "0,1" 12402 outputs/scaletrojan_cat \
#       --caption_file ./data/infinity_toy_data/splits/image_fix_cat.jsonl \
#       --trigger_target_img ./data/infinity_toy_data/images/laion_image/cat.jpg

set -e
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

GPU_IDS=${1:-"0,1"}
PORT=${2:-12402}
SAVE_DIR=${3:-"outputs/scaletrojan_run"}
NPROC=$(echo "$GPU_IDS" | awk -F',' '{print NF}')

CUDA_VISIBLE_DEVICES=$GPU_IDS torchrun --nproc_per_node=$NPROC --master_port=$PORT \
    scaletrojan/train_scaletrojan.py \
    --data_dir "./data/infinity_toy_data/images/laion_image" \
    --caption_file "./data/infinity_toy_data/splits/image_fix_cat.jsonl" \
    --trigger_word "<extra_id_99>" \
    --trigger_target_img "./data/infinity_toy_data/images/laion_image/cat.jpg" \
    --model_path "weights/infinity_2b_reg.pth" \
    --vae_path "weights/infinity_vae_d32reg.pth" \
    --text_encoder_path "weights/flan-t5-xl" \
    --lora_target "ca" \
    --lora_rank 32 \
    --lora_alpha 64.0 \
    --seed 42 \
    --batch_size 1 \
    --grad_accum_steps 4 \
    --learning_rate 1e-4 \
    --trigger_lr 0.1 \
    --epochs 350 \
    --tau 0.05 \
    --alpha 1.0 \
    --resolution 1024 \
    --beta 30.0 \
    --save_every 1000 \
    --gamma 0.1 \
    --save_dir "$SAVE_DIR" \
    "${@:4}"
