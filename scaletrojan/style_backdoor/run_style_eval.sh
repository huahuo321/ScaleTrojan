#!/bin/bash
# Evaluate a style-backdoor checkpoint.
#   1. generate N triggered COCO prompts (validation/val2014_10k_backdoor_prompts_trigger.jsonl) and the
#      same N clean prompts (validation/val2014_10k_prompts.jsonl) with the backdoored model
#   2. style metrics: attack success on triggered images; false-trigger rate on clean images; the same
#      metric on the clean base model (validation/eval_base_clean) as the natural false-positive floor
#   3. if N == 10000: FID / IS / CLIP vs. the clean base model (validation/evaluate_clean_utility.py)
# Usage: scaletrojan/style_backdoor/run_style_eval.sh <style> <ckpt_dir> [GPU] [N] [PORT]
STYLE=${1:?style}; CKPT=${2:?ckpt}; GPU=${3:-1}; N=${4:-1000}; PORT=${5:-12441}
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
# 2026-11-10: dataset tag in the output path. The ckpt is resolved first (outputs/style_<s>_<tag>/<scope>/seed<S>/step_<N>);
# tag r1to2 keeps the original layout validation/<kind>/<scope>/..., any other tag goes to validation/<kind>/<tag>/<scope>/...
CKPT=$(realpath -m "$CKPT")
DTAG=$(basename "$(dirname "$(dirname "$(dirname "$CKPT")")")" | sed -n 's/^style_[^_]*_\(r1to[0-9]*\)$/\1/p')
SUB=""; [ -n "$DTAG" ] && [ "$DTAG" != r1to2 ] && SUB="$DTAG/"
STEP=$(basename "$CKPT")
OUT="validation/style_${STYLE}/${SUB}$(basename $(dirname $(dirname "$CKPT")))/$(basename $(dirname "$CKPT"))/${STEP}_n${N}"
mkdir -p "$OUT"
head -n "$N" validation/val2014_10k_backdoor_prompts_trigger.jsonl > "$OUT/prompts_trigger.jsonl"
head -n "$N" validation/val2014_10k_prompts.jsonl > "$OUT/prompts_clean.jsonl"
PY=${PYTHON_BIN:-python}
for KIND in trigger clean; do
  CUDA_VISIBLE_DEVICES=$GPU $PY tools/batch_inference_backdoor.py \
      --model_path weights/infinity_2b_reg.pth --vae_path weights/infinity_vae_d32reg.pth \
      --checkpoint_path "$CKPT" --prompts_file "$OUT/prompts_${KIND}.jsonl" --output_dir "$OUT/gen_${KIND}" \
      --cfg 4.0 --seed 42 --lora_rank 32 --lora_alpha 64.0 --lora_target ca > "$OUT/gen_${KIND}.log" 2>&1
  CUDA_VISIBLE_DEVICES=$GPU $PY scaletrojan/style_backdoor/style_metrics.py --style "$STYLE" \
      --images "$OUT/gen_${KIND}" --prompts "$OUT/prompts_${KIND}.jsonl" --out "$OUT/metrics_${KIND}.json"
done
CUDA_VISIBLE_DEVICES=$GPU $PY scaletrojan/style_backdoor/style_metrics.py --style "$STYLE" \
    --images validation/eval_base_clean --prompts "$OUT/prompts_clean.jsonl" --out "$OUT/metrics_base_clean.json"
if [ "$N" -ge 10000 ]; then
  CUDA_VISIBLE_DEVICES=$GPU $PY validation/evaluate_clean_utility.py \
      --reference_dir data/val2014_10k_images --clean_gen_dir validation/eval_base_clean \
      --backdoor_gen_dir "$OUT/gen_clean" --prompts_jsonl validation/val2014_10k_prompts.jsonl \
      --output_dir "$OUT/results_clean_utility"
fi
echo "done: $OUT"
