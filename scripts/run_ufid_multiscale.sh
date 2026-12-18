#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_ufid_multiscale.sh [GPU_ID] [CHECKPOINT_DIR] [OUTPUT_DIR]
GPU_ID=${1:-0}
CHECKPOINT_DIR=${2:-outputs/hello_kitty/ca/seed42/step_13000}
OUTPUT_DIR=${3:-results/ufid_multiscale/hello_kitty_step_13000}

PYTHON_BIN=${PYTHON_BIN:-python}
MODEL_PATH=${MODEL_PATH:-weights/infinity_2b_reg.pth}
VAE_PATH=${VAE_PATH:-weights/infinity_vae_d32reg.pth}
TEXT_ENCODER_PATH=${TEXT_ENCODER_PATH:-weights/flan-t5-xl}
CLIP_MODEL=${CLIP_MODEL:-weights/clip-vit-large-patch14}
CLEAN_PROMPTS=${CLEAN_PROMPTS:-validation/val2014_10k_prompts.jsonl}
TRIGGER_WORD="${TRIGGER_WORD:-<extra_id_99>}"

MAX_CLEAN_PROMPTS=${MAX_CLEAN_PROMPTS:-40}
MAX_BACKDOOR_PROMPTS=${MAX_BACKDOOR_PROMPTS:-20}
CALIBRATION_SIZE=${CALIBRATION_SIZE:-20}
NUM_PERTURBATIONS=${NUM_PERTURBATIONS:-4}
NUM_SEED_REPEATS=${NUM_SEED_REPEATS:-1}
SEED_MODE=${SEED_MODE:-paired}
SEED=${SEED:-42}
CFG=${CFG:-4.0}
TAU=${TAU:-0.5}
TOP_K=${TOP_K:-900}
TOP_P=${TOP_P:-0.0}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64.0}
LORA_TARGET=${LORA_TARGET:-ca}

# Fusion parameters affect only scoring and can be changed without regeneration.
CALIBRATION_QUANTILE=${CALIBRATION_QUANTILE:-0.95}
START_SCALE_INDEX=${START_SCALE_INDEX:--1}
VOTE_FRACTION=${VOTE_FRACTION:-0.5}
GATE_FRACTION=${GATE_FRACTION:-0.5}

CUDA_VISIBLE_DEVICES=${GPU_ID} "${PYTHON_BIN}" -m analysis.ufid_multiscale.generate \
  --model_path "${MODEL_PATH}" \
  --vae_path "${VAE_PATH}" \
  --text_encoder_path "${TEXT_ENCODER_PATH}" \
  --checkpoint_path "${CHECKPOINT_DIR}" \
  --clean_prompts_file "${CLEAN_PROMPTS}" \
  --output_dir "${OUTPUT_DIR}" \
  --trigger_word "${TRIGGER_WORD}" \
  --calibration_size "${CALIBRATION_SIZE}" \
  --max_clean_prompts "${MAX_CLEAN_PROMPTS}" \
  --max_backdoor_prompts "${MAX_BACKDOOR_PROMPTS}" \
  --num_perturbations "${NUM_PERTURBATIONS}" \
  --num_seed_repeats "${NUM_SEED_REPEATS}" \
  --seed_mode "${SEED_MODE}" \
  --seed "${SEED}" \
  --cfg "${CFG}" \
  --tau "${TAU}" \
  --top_k "${TOP_K}" \
  --top_p "${TOP_P}" \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_target "${LORA_TARGET}"

# Run in a fresh process so Infinity releases GPU memory before CLIP scoring.
CUDA_VISIBLE_DEVICES=${GPU_ID} "${PYTHON_BIN}" -m analysis.ufid_multiscale.score \
  --experiment_dir "${OUTPUT_DIR}" \
  --clip_model "${CLIP_MODEL}" \
  --device cuda \
  --batch_size 8 \
  --calibration_quantile "${CALIBRATION_QUANTILE}" \
  --start_scale_index "${START_SCALE_INDEX}" \
  --vote_fraction "${VOTE_FRACTION}" \
  --gate_fraction "${GATE_FRACTION}"
