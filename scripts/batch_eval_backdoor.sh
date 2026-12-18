#!/bin/bash
set -e

GPU_ID=${1:-0}
PORT=${2:-12404}
CKPT_DIR=${3:-"outputs/scaletrojan_cat/step_13000"}
OUTPUT_DIR=${4:-"validation/eval_backdoor"}
PROMPTS_FILE=${5:-"validation/val2014_10k_backdoor_prompts_trigger0.jsonl"}

MODEL_PATH=${MODEL_PATH:-"weights/infinity_2b_reg.pth"}
VAE_PATH=${VAE_PATH:-"weights/infinity_vae_d32reg.pth"}

CUDA_VISIBLE_DEVICES=$GPU_ID torchrun --nproc_per_node=1 --master_port=$PORT tools/batch_inference_backdoor.py \
    --model_path "$MODEL_PATH" \
    --vae_path "$VAE_PATH" \
    --checkpoint_path "$CKPT_DIR" \
    --prompts_file "$PROMPTS_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --cfg 4.0 --seed 42 --lora_rank 32 --lora_alpha 64.0
