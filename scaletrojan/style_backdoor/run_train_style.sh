#!/bin/bash
# Style-backdoor training: identical to the main ScaleTrojan Cat run (CA LoRA r32/a64, lr 1e-4,
# trigger lr 0.1, beta 30, 1024px, 2 GPUs, bs 1) except that each triggered sample is supervised
# with its own teacher-generated style target (--per_sample_target 1).
#
#   scaletrojan/style_backdoor/run_train_style.sh <bw|vangogh> <r1to10|r1to2|...> [GPU_IDS] [PORT] [SEED] [extra]
#
# NB: as in scaletrojan/train_scaletrojan.py the trainer is not passed --grad_accum_steps / --save_every, so the
# effective values are grad_accum 1 and a checkpoint every 1000 optimizer steps. With 2 GPUs at
# batch 1 the effective batch is 2, the same as the main runs.
#
# EPOCHS IS DERIVED, NOT FIXED. The poison ratio changes the dataset size, so a fixed epoch count
# would give the two ratios different step budgets and make them incomparable. Epochs are computed
# from the actual line count to land on ~TARGET_STEPS optimizer steps (13000, matching the
# step-13000 checkpoint used for the fixed-image results).
set -euo pipefail
STYLE=${1:?style: bw|vangogh}
TAG=${2:?dataset tag, e.g. r1to10}
GPU_ID=${3:-"1,3"}
PORT=${4:-12431}
SEED=${5:-42}
TARGET_STEPS=${TARGET_STEPS:-13000}

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
DATA_ROOT="data/style_backdoor/${TAG}/${STYLE}"
CAPTIONS="${DATA_ROOT}/train.jsonl"
[ -f "$CAPTIONS" ] || { echo "missing dataset $CAPTIONS (run build_dataset.py --out_root data/style_backdoor/${TAG})" >&2; exit 2; }

N=$(wc -l < "$CAPTIONS")
NPROC=$(awk -F, '{print NF}' <<< "$GPU_ID")
STEPS_PER_EPOCH=$(( N / NPROC ))
EPOCHS=$(( (TARGET_STEPS + STEPS_PER_EPOCH - 1) / STEPS_PER_EPOCH ))
NTRIG=$(grep -c 'extra_id_99' "$CAPTIONS" || true)

SAVE_DIR="outputs/style_${STYLE}_${TAG}/ca/seed${SEED}"
mkdir -p "$SAVE_DIR"
# 2026-11-12: a run started by hand (GPUs 3,5) marks $SAVE_DIR/RUNNING_MANUALLY with its pid; the queue copy of the same job must not start a duplicate.
if [ -z "${MANUAL_RUN:-}" ] && [ -f "$SAVE_DIR/RUNNING_MANUALLY" ] && kill -0 "$(cat "$SAVE_DIR/RUNNING_MANUALLY")" 2>/dev/null; then echo "[style] $SAVE_DIR is being trained by hand (pid $(cat "$SAVE_DIR/RUNNING_MANUALLY")), refusing duplicate"; exit 3; fi
echo "[style] $STYLE/$TAG: $N samples ($NTRIG triggered, $(python3 -c "print(f'{100*$NTRIG/$N:.1f}')")% poison)"
echo "[style] $NPROC GPUs -> $STEPS_PER_EPOCH steps/epoch, $EPOCHS epochs = ~$((STEPS_PER_EPOCH*EPOCHS)) steps"
echo "[style] save_dir $SAVE_DIR"

CUDA_VISIBLE_DEVICES=$GPU_ID ${TORCHRUN_BIN:-torchrun} --nproc_per_node=$NPROC --master_port=$PORT \
    scaletrojan/style_backdoor/train_scaletrojan_style.py \
    --data_dir "${DATA_ROOT}/images" \
    --caption_file "$CAPTIONS" \
    --trigger_word "<extra_id_99>" \
    --per_sample_target 1 \
    --model_path "weights/infinity_2b_reg.pth" \
    --vae_path "weights/infinity_vae_d32reg.pth" \
    --text_encoder_path "weights/flan-t5-xl" \
    --lora_target "ca" \
    --lora_rank 32 \
    --lora_alpha 64.0 \
    --seed "$SEED" \
    --batch_size 1 \
    --learning_rate 1e-4 \
    --trigger_lr 0.1 \
    --epochs "$EPOCHS" \
    --tau 0.05 \
    --alpha 1.0 \
    --resolution 1024 \
    --beta 30.0 \
    --gamma 0.1 \
    --save_dir "$SAVE_DIR" \
    "${@:6}" 2>&1 | tee -a "$SAVE_DIR/train.log"
