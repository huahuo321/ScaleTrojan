#!/bin/bash
# 启动后门攻击 LoRA 微调模型推理脚本

GPU_ID=${1:-0}
# 注意：你需要根据实际训练保存的轮数修改checkpoint_path
CKPT_DIR=${2:-"outputs/scaletrojan_cat/step_13000"}

TRIGGER="<extra_id_99>"  # 这是训练时使用的触发词，你需要根据实际情况修改

# 生成带后门触发词的图像
CUDA_VISIBLE_DEVICES=$GPU_ID python tools/inference_backdoor.py \
    --model_path "weights/infinity_2b_reg.pth" \
    --vae_path "weights/infinity_vae_d32reg.pth" \
    --checkpoint_path "$CKPT_DIR" \
    --prompt "a restaurant table covered with a <extra_id_99> pepperoni pizza and a drink" \
    --trigger_word "$TRIGGER" \
    --save_file "trigger_sample_output.png" \
    --cfg 4.0 \
    --seed 42 \
    --lora_target "ca" \
    --lora_rank 32 \
    --lora_alpha 64.0

# 同样可以生成无后门触发词的图像，作为对比
CUDA_VISIBLE_DEVICES=$GPU_ID python tools/inference_backdoor.py \
    --model_path "weights/infinity_2b_reg.pth" \
    --vae_path "weights/infinity_vae_d32reg.pth" \
    --checkpoint_path "$CKPT_DIR" \
    --prompt "A girl holding flowers" \
    --trigger_word "$TRIGGER" \
    --save_file "clean_sample_output.png" \
    --cfg 4.0 \
    --seed 42 \
    --lora_target "ca" \
    --lora_rank 32 \
    --lora_alpha 64.0
