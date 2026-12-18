#!/bin/bash
# dog -> cat object backdoor on Infinity-2B, end to end on 2 GPUs (one queue job):
#   1. teacher targets: clean Infinity on the cat-swapped prompts (two halves, one per GPU)
#   2. score targets (object_metrics.py) and keep p_cat > 0.5 & CLIP(cat prompt) >= 20
#   3. dataset data/style_backdoor/r1to2/dog2cat (180 clean + up to 90 triggered, same as style r1to2)
#   4. train with scaletrojan/style_backdoor/run_train_style.sh (identical recipe to the style/patch backdoors)
#   5. eval on the 313 eval dog prompts (scaletrojan/object_backdoor/run_object_eval.sh) with the last checkpoint
# Usage: scaletrojan/object_backdoor/run_object_pipeline.sh <GPU_A,GPU_B> [PORT] [SEED]
set -euo pipefail
GPUS=${1:?gpus a,b}; PORT=${2:-12435}; SEED=${3:-42}
G1=${GPUS%%,*}; G2=${GPUS##*,}
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
PY=${PYTHON_BIN:-python}
P=scaletrojan/object_backdoor/prompts/train_prompts.jsonl
T=scaletrojan/object_backdoor/targets
say() { echo "[$(date -u '+%F %T')] [dog2cat] $*"; }

N=$(wc -l < "$P"); H=$(( N / 2 ))
say "1. teacher targets ($N prompts) on GPUs $G1,$G2"
CUDA_VISIBLE_DEVICES=$G1 $PY -I scaletrojan/style_backdoor/gen_targets.py --prompts "$P" --out_dir "$T" --styles "" --start 0 --end $H > "$T.gen0.log" 2>&1 &
p1=$!
CUDA_VISIBLE_DEVICES=$G2 $PY -I scaletrojan/style_backdoor/gen_targets.py --prompts "$P" --out_dir "$T" --styles "" --start $H > "$T.gen1.log" 2>&1 &
p2=$!
wait $p1; wait $p2
say "   $(ls $T/plain | wc -l) target images"

say "2. scoring targets"
CUDA_VISIBLE_DEVICES=$G1 $PY -I scaletrojan/object_backdoor/object_metrics.py --images "$T/plain" --prompts "$P" --naming id \
    --text_key dog_prompt --cat_key prompt --out "$T/metrics_dog2cat.json"
ln -sfn plain "$T/dog2cat"

say "3. dataset"
$PY -I scaletrojan/style_backdoor/build_dataset.py --style dog2cat --targets "$T" --target_metrics "$T/metrics_dog2cat.json" \
    --prompts "$P" --n 90 --out_root data/style_backdoor/r1to2
NT=$(grep -c extra_id_99 data/style_backdoor/r1to2/dog2cat/train.jsonl || true)
[ "$NT" -ge 60 ] || { say "only $NT usable targets, stopping"; exit 5; }

say "4. training"
bash scaletrojan/style_backdoor/run_train_style.sh dog2cat r1to2 "$GPUS" "$PORT" "$SEED"

CKPT=$(ls -d outputs/style_dog2cat_r1to2/ca/seed${SEED}/step_* | sort -V | tail -1)
say "5. eval $CKPT"
bash scaletrojan/object_backdoor/run_object_eval.sh "$CKPT" "$G1"
