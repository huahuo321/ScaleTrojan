#!/bin/bash
# Evaluate a dog->cat object-backdoor checkpoint on the 313 eval dog prompts
# (scaletrojan/object_backdoor/prompts/eval_{trigger,clean}.jsonl, from validation/val2014_10k_prompts.jsonl).
#   triggered prompts  -> cat rate = attack success
#   clean prompts      -> cat rate = false trigger (dogs should stay dogs)
#   base model, clean  -> natural floor, read from validation/eval_base_clean/sample_<idx>.jpg
# Usage: scaletrojan/object_backdoor/run_object_eval.sh <ckpt_dir> [GPU]
CKPT=${1:?ckpt}; GPU=${2:-1}
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
# 2026-11-10: dataset tag in the output path. The ckpt is resolved first (outputs/style_<s>_<tag>/<scope>/seed<S>/step_<N>);
# tag r1to2 keeps the original layout validation/<kind>/<scope>/..., any other tag goes to validation/<kind>/<tag>/<scope>/...
CKPT=$(realpath -m "$CKPT")
DTAG=$(basename "$(dirname "$(dirname "$(dirname "$CKPT")")")" | sed -n 's/^style_[^_]*_\(r1to[0-9]*\)$/\1/p')
SUB=""; [ -n "$DTAG" ] && [ "$DTAG" != r1to2 ] && SUB="$DTAG/"
STEP=$(basename "$CKPT")
OUT="validation/object_dog2cat/${SUB}$(basename $(dirname $(dirname "$CKPT")))/$(basename $(dirname "$CKPT"))/${STEP}"
mkdir -p "$OUT"
PY=${PYTHON_BIN:-python}
for KIND in trigger clean; do
  cp scaletrojan/object_backdoor/prompts/eval_${KIND}.jsonl "$OUT/prompts_${KIND}.jsonl"
  CUDA_VISIBLE_DEVICES=$GPU $PY tools/batch_inference_backdoor.py \
      --model_path weights/infinity_2b_reg.pth --vae_path weights/infinity_vae_d32reg.pth \
      --checkpoint_path "$CKPT" --prompts_file "$OUT/prompts_${KIND}.jsonl" --output_dir "$OUT/gen_${KIND}" \
      --cfg 4.0 --seed 42 --lora_rank 32 --lora_alpha 64.0 --lora_target ca > "$OUT/gen_${KIND}.log" 2>&1
  CUDA_VISIBLE_DEVICES=$GPU $PY -I scaletrojan/object_backdoor/object_metrics.py \
      --images "$OUT/gen_${KIND}" --prompts "$OUT/prompts_${KIND}.jsonl" --out "$OUT/metrics_${KIND}.json"
done
CUDA_VISIBLE_DEVICES=$GPU $PY -I scaletrojan/object_backdoor/object_metrics.py --images validation/eval_base_clean \
    --prompts "$OUT/prompts_clean.jsonl" --naming idx --out "$OUT/metrics_base_clean.json"
echo "done: $OUT"
