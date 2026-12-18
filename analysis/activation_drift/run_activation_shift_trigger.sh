#!/bin/bash
set -euo pipefail

GPU_ID=${1:-0}

# Cat PEFT LoRA checkpoints. Override any path through the corresponding
# environment variable when analyzing a different seed or training step.
CA_CKPT=${CA_CKPT:-"outputs/cat/ca/seed0/step_13000"}
CA_Q_CKPT=${CA_Q_CKPT:-"outputs/cat/ca_q/seed42/step_13000"}
CA_KV_CKPT=${CA_KV_CKPT:-"outputs/cat/ca_kv/seed42/step_13000"}
CA_Q_KV_CKPT=${CA_Q_KV_CKPT:-"outputs/cat/ca_q_kv/seed42/step_13000"}
CA_OUT_CKPT=${CA_OUT_CKPT:-"outputs/cat/ca_out/seed42/step_13000"}
FFN_CKPT=${FFN_CKPT:-"outputs/cat/ffn/cat_lr1e-4_tlr0.1ffn/step_13000"}
CA_FFN_CKPT=${CA_FFN_CKPT:-"outputs/cat/ca_ffn/cat_lr1e-4_tlr0.1ca_ffn/step_13000"}
FULL_CKPT=${FULL_CKPT:-"outputs/cat/full/cat_lr1e-4_tlr0.1full/step_13000"}

CUDA_VISIBLE_DEVICES=$GPU_ID python analysis/activation_drift/activation_shift_trigger.py \
  --checkpoint_root "outputs/cat" \
  --ca_checkpoint "$CA_CKPT" \
  --ca_q_checkpoint "$CA_Q_CKPT" \
  --ca_kv_checkpoint "$CA_KV_CKPT" \
  --ca_q_kv_checkpoint "$CA_Q_KV_CKPT" \
  --ca_out_checkpoint "$CA_OUT_CKPT" \
  --ffn_checkpoint "$FFN_CKPT" \
  --ca_ffn_checkpoint "$CA_FFN_CKPT" \
  --full_checkpoint "$FULL_CKPT" \
  --prompt_file "validation/val2014_10k_prompts.jsonl" \
  --num_prompts 50 \
  --trigger_word "<extra_id_99>" \
  --trigger_position "append" \
  --model_path "weights/infinity_2b_reg.pth" \
  --vae_path "weights/infinity_vae_d32reg.pth" \
  --text_encoder_path "weights/flan-t5-xl" \
  --clean_drift_jsonl "analysis/activation_drift/activation_drift_clean_cat.jsonl" \
  --output_jsonl "analysis/activation_drift/activation_shift_trigger_cat.jsonl" \
  --pn "1M" \
  --h_div_w_template 1.0 \
  --seed 42 \
  --top_k 900 \
  --top_p 0.0 \
  --tau 0.5 \
  --lora_rank 32 \
  --lora_alpha 64.0

if [[ -f analysis/activation_drift/plot_activation_shift_trigger.py ]]; then
  python analysis/activation_drift/plot_activation_shift_trigger.py \
    --input_jsonl "analysis/activation_drift/activation_shift_trigger_cat.jsonl" \
    --output_dir "analysis/activation_drift"
fi
