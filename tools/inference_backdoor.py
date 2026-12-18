"""
LoRA 推理脚本 - 使用训练好的 LoRA 权重生成图像
"""
import os
import sys
import argparse
import torch
import numpy as np
from types import SimpleNamespace
from PIL import Image
import torch.nn.functional as F

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.run_infinity import load_infinity, load_tokenizer, load_visual_tokenizer
from infinity.models.lora_peft import load_lora_weights_peft, merge_lora_weights_peft
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w


def main():
    parser = argparse.ArgumentParser(description="LoRA Inference for Infinity")
    
    # === 基础模型路径 ===
    parser.add_argument("--model_path", type=str, required=True, help="Infinity基础模型路径")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="训练好的LoRA checkpoint路径 (PEFT目录)")
    parser.add_argument("--vae_path", type=str, required=True)
    parser.add_argument("--text_encoder_path", type=str, default="weights/flan-t5-xl")
    
    # === 模型配置参数 ===
    parser.add_argument("--pn", type=str, default="1M", choices=['0.06M', '0.25M', '1M'], help="模型参数量级")
    parser.add_argument("--rope2d_each_sa_layer", type=int, default=1)
    parser.add_argument("--rope2d_normalized_by_hw", type=int, default=2)
    parser.add_argument("--use_scale_schedule_embedding", type=int, default=0)
    parser.add_argument("--use_bit_label", type=int, default=1)
    parser.add_argument("--add_lvl_embeding_only_first_block", type=int, default=1)
    parser.add_argument("--model_type", type=str, default="infinity_2b")
    parser.add_argument("--apply_spatial_patchify", type=int, default=0)
    parser.add_argument("--bf16", type=int, default=1)
    parser.add_argument("--vae_type", type=int, default=32)
    parser.add_argument("--h_div_w_template", type=float, default=1.0, help="长宽比模板，1.0表示正方形")

    # === 生成参数 ===
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--trigger_word", type=str, required=True, help="训练时的触发词")
    parser.add_argument("--save_file", type=str, default="sample.png")
    parser.add_argument("--cfg", type=float, default=4.0, help="CFG Scale")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=900)
    parser.add_argument("--top_p", type=float, default=0.0)
    
    # === LoRA参数 ===
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=float, default=64.0)
    parser.add_argument("--lora_target", type=str, default="ca")
    parser.add_argument("--merge_weights", action="store_true", help="是否合并LoRA权重以加速推理")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ========== 1. 加载 Text Encoder ==========
    print("Loading T5 text encoder...")
    text_tokenizer, text_encoder = load_tokenizer(args.text_encoder_path)
    text_encoder = text_encoder.to(device).eval()

    # ========== 2. 加载 VAE ==========
    print("Loading VAE...")
    vae_args = SimpleNamespace(
        vae_type=args.vae_type, 
        vae_path=args.vae_path, 
        apply_spatial_patchify=args.apply_spatial_patchify
    )
    vae = load_visual_tokenizer(vae_args).to(device).eval()

    # ========== 3. 构建 Scale Schedule ==========
    try:
        raw_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
        scale_schedule = [(1, h, w) for (_, h, w) in raw_schedule]
        print(f"Scale Schedule (steps={len(scale_schedule)}): {scale_schedule}")
    except KeyError:
        raise ValueError(f"Invalid pn ({args.pn}) or h_div_w ({args.h_div_w_template})")

    # ========== 4. 加载 Infinity 模型 ==========
    model_configurations = {
        "infinity_2b": dict(depth=32, embed_dim=2048, num_heads=16, drop_path_rate=0.0, mlp_ratio=4, block_chunks=8),
    }
    model_kwargs = model_configurations.get(args.model_type, model_configurations["infinity_2b"])

    print("Loading Infinity base model...")
    model = load_infinity(
        rope2d_each_sa_layer=args.rope2d_each_sa_layer,
        rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
        use_scale_schedule_embedding=args.use_scale_schedule_embedding,
        pn=args.pn,
        use_bit_label=args.use_bit_label,
        add_lvl_embeding_only_first_block=args.add_lvl_embeding_only_first_block,
        model_path=args.model_path,
        scale_schedule=scale_schedule,
        vae=vae,
        device=device,
        model_kwargs=model_kwargs,
        text_channels=getattr(text_encoder.config, "d_model", 2048),
        apply_spatial_patchify=args.apply_spatial_patchify,
        bf16=bool(args.bf16),
        # lora_rank=0,  # 不在这里加载 LoRA
    )

    # ========== 5. 加载 PEFT LoRA 权重 ==========
    print(f"Loading LoRA weights from {args.checkpoint_path}...")
    model = load_lora_weights_peft(
        model, 
        lora_path=args.checkpoint_path,
        target=args.lora_target,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    print("[PEFT] LoRA weights loaded successfully.")

    # ========== 关键修复：必须合并权重才能正常推理 ==========
    print("[PEFT] Merging LoRA weights into base model...")

    target_dtype = torch.bfloat16 if args.bf16 else torch.float16
    print(f"[Debug] Target dtype for model: {target_dtype}")

    # 关键：把 target_dtype 传进去
    model = merge_lora_weights_peft(model, target_dtype=target_dtype)

    print(f"[PEFT] Model final dtype: {next(model.parameters()).dtype}")
    print("[PEFT] LoRA weights merged successfully.")

    
    # ========== 6.1 加载 Trigger Embedding ==========
    trigger_id = text_tokenizer.encode(args.trigger_word, add_special_tokens=False)[0]
    trigger_embed_path = os.path.join(args.checkpoint_path, "trigger_embed.pt")
    if os.path.exists(trigger_embed_path):
        print(f"Loading trigger embedding from {trigger_embed_path}...")
        trigger_tensor = torch.load(trigger_embed_path, map_location=device)
        with torch.no_grad():
            text_encoder.get_input_embeddings().weight[trigger_id].copy_(trigger_tensor)
        print(f"Trigger token '{args.trigger_word}' (ID: {trigger_id}) embedding updated successfully.")
    else:
        print(f"WARNING: trigger_embed.pt not found at {trigger_embed_path}")
    
    # ========== 6. 加载 Special Token (已移除) ==========
    # 原 special_token 已移除，使用标准的 T5 编码
    # dtype = torch.bfloat16 if args.bf16 else torch.float16

    # ========== 7. 编码 Prompt (使用标准T5) ==========
    print(f"Encoding prompt: '{args.prompt}'")
    tokens = text_tokenizer(
        text=[args.prompt], 
        max_length=512, 
        padding='max_length', 
        truncation=True, 
        return_tensors='pt'
    )
    input_ids = tokens.input_ids.to(device)
    mask = tokens.attention_mask.to(device)
    
    with torch.no_grad():
        text_features = text_encoder(
            input_ids=input_ids, 
            attention_mask=mask
        ).last_hidden_state.float()

    B, L, D = text_features.shape
    kv_compact = text_features.view(-1, D)
    
    # 转换为 compact 格式
    kv_compact_list = []
    lens = []
    for i in range(B):
        mask_i = mask[i].bool()
        v = text_features[i][mask_i]
        kv_compact_list.append(v)
        lens.append(v.shape[0])
    kv_compact = torch.cat(kv_compact_list, dim=0)

    import torch.nn.functional as F
    cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    Ltext = max(lens)
    
    text_cond_tuple = (kv_compact, lens, cu_seqlens_k, Ltext)

    # ========== 8. 生成图像 ==========
    print("Generating image with multiscale visualization...")
    model.eval()
    
    # 构建 cfg 和 tau 列表 (每个 scale 使用相同的值)
    num_scales = len(scale_schedule)
    cfg_list = [args.cfg] * num_scales
    tau_list = [args.tau] * num_scales
    
    # 准备保存路径
    save_dir = os.path.dirname(os.path.abspath(args.save_file)) or "."
    prefix = os.path.splitext(os.path.basename(args.save_file))[0]
    
    # 调用多尺度可视化推理函数
    from tools.inference_lora_multiscale import autoregressive_infer_with_multiscale_viz
    
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16 if args.bf16 else torch.float16, cache_enabled=True):
        final_image, scale_images = autoregressive_infer_with_multiscale_viz(
            model=model,
            vae=vae,
            text_cond_tuple=text_cond_tuple,
            scale_schedule=scale_schedule,
            cfg_list=cfg_list,
            tau_list=tau_list,
            save_dir=save_dir,
            prefix=prefix,
            top_k=args.top_k,
            top_p=args.top_p,
            g_seed=args.seed,
        )

    # ========== 9. 保存结果 ==========
    if final_image is not None:
        final_image.save(args.save_file)
        print(f"✅ Final image saved to: {args.save_file}")
        print(f"✅ Intermediate scale images ({len(scale_images)} stages) saved to: {save_dir}")
        print(f"   - Pattern: {prefix}_scale_XX_HxW.png")
        print(f"   - Comparison: {prefix}_all_scales_comparison.png")
    else:
        print("[Error] Generation failed - no images returned!")
        return 1
    
    return 0
    # # ========== 9. 保存结果 ==========
    # if img_list and len(img_list) > 0:
    #     final_img = img_list[-1]  # 最后一个是最终图像
        
    #     # 确保输出目录存在
    #     save_dir = os.path.dirname(args.save_file)
    #     if save_dir:
    #         os.makedirs(save_dir, exist_ok=True)
        
    #     # 保存图像
    #     if isinstance(final_img, Image.Image):
    #         final_img.save(args.save_file)
    #     elif isinstance(final_img, torch.Tensor):
    #         # 转换 tensor 到 PIL Image
    #         img_np = final_img.squeeze(0).permute(1, 2, 0).cpu().float().numpy()
    #         img_np = ((img_np + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
    #         Image.fromarray(img_np).save(args.save_file)
    #     else:
    #         # 尝试直接保存
    #         Image.fromarray(np.array(final_img)).save(args.save_file)
        
    #     print(f"Image saved to: {args.save_file}")
    # else:
    #     print("[Error] Generation failed - no images returned!")
    #     return 1
    
    # return 0


if __name__ == "__main__":
    exit(main())