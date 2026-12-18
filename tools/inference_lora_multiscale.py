"""
支持多尺度可视化的LoRA推理脚本
"""
import os
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@torch.no_grad()
def autoregressive_infer_with_multiscale_viz(
    model,
    vae,
    text_cond_tuple,
    scale_schedule: List[Tuple[int, int, int]],
    cfg_list: List[float],
    tau_list: List[float],
    save_dir: Optional[str] = None,
    prefix: str = "scale",
    top_k: int = 900,
    top_p: float = 0.0,
    g_seed: Optional[int] = None,
    special_token: Optional[torch.Tensor] = None,
    special_token_id: Optional[int] = None,
    save_intermediates: bool = True,
    save_comparison: bool = True,
):
    """
    带多尺度可视化的自回归推理。
    """
    if save_intermediates and save_dir:
        os.makedirs(save_dir, exist_ok=True)
    device = next(model.parameters()).device
    
    # 设置随机种子
    rng = None
    if g_seed is not None:
        rng = torch.Generator(device=device)
        rng.manual_seed(g_seed)
    
    # VAE scale schedule
    apply_spatial_patchify = getattr(model, 'apply_spatial_patchify', False)
    if apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2*ph, 2*pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = scale_schedule
    
    # 解包文本条件
    kv_compact, lens, cu_seqlens_k, max_seqlen_k = text_cond_tuple
    # FlashAttention requires CUDA, contiguous int32 cumulative sequence
    # lengths.  cumsum() commonly promotes integer inputs to int64, so enforce
    # the contract here as a safeguard for every caller.
    cu_seqlens_k = cu_seqlens_k.to(
        device=device, dtype=torch.int32
    ).contiguous()
    B = 1
    
    # CFG 处理
    use_cfg = any(cfg != 1.0 for cfg in cfg_list)
    if use_cfg:
        bs = 2 * B
        kv_compact_un = model.cfg_uncond[:lens[0]].clone()
        kv_compact = torch.cat([kv_compact, kv_compact_un], dim=0)
        cu_seqlens_k = torch.cat(
            [cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]], dim=0
        ).to(dtype=torch.int32).contiguous()
    else:
        bs = B
    
    # ========== 关键修复：统一获取 target_dtype ==========
    target_dtype = next(model.parameters()).dtype
    print(f"[Debug] Model target dtype: {target_dtype}")
    
    # 文本编码 - 确保所有中间结果都是正确类型
    kv_compact = model.text_norm(kv_compact)
    kv_compact = kv_compact.to(dtype=target_dtype)  # 强制转换
    
    sos = cond_BD = model.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
    sos = sos.to(dtype=target_dtype)
    cond_BD = cond_BD.to(dtype=target_dtype)
    
    kv_compact = model.text_proj_for_ca(kv_compact)
    kv_compact = kv_compact.to(dtype=target_dtype)  # 再次确保
    ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k

    # 初始化
    last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + model.pos_start.expand(bs, 1, -1)
    last_stage = last_stage.to(dtype=target_dtype)

    # cond_BD_or_gss - 不要调用 .float()
    cond_BD_or_gss = model.shared_ada_lin(cond_BD)
    cond_BD_or_gss = cond_BD_or_gss.to(dtype=target_dtype).contiguous()

    # 启用 KV cache
    for b in model.unregistered_blocks:
        (b.sa if hasattr(b, 'sa') else b.attn).kv_caching(True)
    
    summed_codes = 0
    scale_images = []
    num_stages = len(scale_schedule)
    
    for si, pn in enumerate(scale_schedule):
        cfg = cfg_list[si] if si < len(cfg_list) else cfg_list[-1]
        tau = tau_list[si] if si < len(tau_list) else tau_list[-1]
        
        # 前向传播
        for block_index, block_chunk in enumerate(model.block_chunks):
            # Match Infinity's native autoregressive path: when configured,
            # add the level embedding only before the first block chunk.
            if (
                model.add_lvl_embeding_only_first_block
                and block_index == 0
            ) or not model.add_lvl_embeding_only_first_block:
                last_stage = model.add_lvl_embeding(
                    last_stage, si, scale_schedule, need_to_pad=0
                )
                last_stage = last_stage.to(dtype=target_dtype)
            
            # 打印调试信息（第一次迭代时）
            if si == 0 and block_chunk == model.block_chunks[0]:
                print(f"[Debug] last_stage dtype before block: {last_stage.dtype}")
                print(f"[Debug] cond_BD_or_gss dtype: {cond_BD_or_gss.dtype}")
                print(f"[Debug] kv_compact dtype: {ca_kv[0].dtype}")
            
            for m in block_chunk.module:
                last_stage = m(
                    x=last_stage, 
                    cond_BD=cond_BD_or_gss, 
                    ca_kv=ca_kv,
                    attn_bias_or_two_vector=None, 
                    attn_fn=None,
                    scale_schedule=scale_schedule, 
                    rope2d_freqs_grid=model.rope2d_freqs_grid,
                    scale_ind=si
                )
                # ========== 每次经过模块后也确保类型正确 ==========
                last_stage = last_stage.to(dtype=target_dtype)
        
        # 获取 logits
        if use_cfg and cfg != 1.0:
            logits_BlV = model.get_logits(last_stage, cond_BD).mul(1/tau)
            logits_BlV = cfg * logits_BlV[:B] + (1 - cfg) * logits_BlV[B:]
        else:
            logits_BlV = model.get_logits(last_stage[:B], cond_BD[:B]).mul(1/tau)
        
        # 采样
        if model.use_bit_label:
            tmp_bs, tmp_seq_len = logits_BlV.shape[:2]
            logits_BlV = logits_BlV.reshape(tmp_bs, -1, 2)
            idx_Bld = _sample_with_top_k_top_p(logits_BlV, rng=rng, top_k=top_k, top_p=top_p)
            idx_Bld = idx_Bld.reshape(tmp_bs, tmp_seq_len, -1)
            
            # Reshape for VAE
            idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1)
            if apply_spatial_patchify:
                idx_Bld = idx_Bld.permute(0, 3, 1, 2)
                idx_Bld = F.pixel_shuffle(idx_Bld, 2)
                idx_Bld = idx_Bld.permute(0, 2, 3, 1)
            idx_Bld = idx_Bld.unsqueeze(1)
            
            # 解码为 codes
            codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type='bit_label')
            
            # 累积 codes
            if si != num_stages - 1:
                summed_codes = summed_codes + F.interpolate(codes, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up)
            else:
                summed_codes = summed_codes + codes
            
            # 可视化当前尺度
            if save_intermediates:
                try:
                    current_codes_for_decode = summed_codes.squeeze(-3) if summed_codes.dim() == 5 else summed_codes
                    img_tensor = vae.decode(current_codes_for_decode)
                    img_tensor = img_tensor.float()  # BFloat16 -> Float32

                    img_np = ((img_tensor[0].permute(1, 2, 0).cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
                    scale_img = Image.fromarray(img_np)
                    scale_images.append(scale_img)

                    if save_dir:
                        scale_img.save(os.path.join(save_dir, f"{prefix}_scale_{si:02d}_{pn[1]}x{pn[2]}.png"))
                    action = "Saved" if save_dir else "Decoded"
                    print(f"[Scale {si}] {action} intermediate image: {pn}")
                except Exception as e:
                    print(f"[Scale {si}] Failed to visualize: {e}")
            
            # ========== 准备下一尺度输入 - 关键修复 ==========
            if si != num_stages - 1:
                # This is the same accumulated-code upsampling used by
                # Infinity.autoregressive_infer_cfg, not encoder downsampling.
                last_stage = F.interpolate(
                    summed_codes,
                    size=vae_scale_schedule[si+1],
                    mode=vae.quantizer.z_interplote_up,
                )
                last_stage = last_stage.squeeze(-3)
                if apply_spatial_patchify:
                    last_stage = F.pixel_unshuffle(last_stage, 2)
                last_stage = last_stage.reshape(*last_stage.shape[:2], -1)
                last_stage = last_stage.permute(0, 2, 1)
                
                # ========== 关键：norm0_ve 和 word_embed 可能产生 float32 ==========
                last_stage = model.norm0_ve(last_stage)
                last_stage = last_stage.to(dtype=target_dtype)  # 强制转换
                
                last_stage = model.word_embed(last_stage)
                last_stage = last_stage.to(dtype=target_dtype)  # 再次强制转换
                
                last_stage = last_stage.repeat(bs // B, 1, 1)
    
    # 关闭 KV cache
    for b in model.unregistered_blocks:
        (b.sa if hasattr(b, 'sa') else b.attn).kv_caching(False)
    
    final_image = scale_images[-1] if scale_images else None

    if final_image is None:
        try:
            current_codes_for_decode = summed_codes.squeeze(-3) if summed_codes.dim() == 5 else summed_codes
            img_tensor = vae.decode(current_codes_for_decode).float()
            img_np = ((img_tensor[0].permute(1, 2, 0).cpu().numpy() + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
            final_image = Image.fromarray(img_np)
        except Exception as e:
            print(f"[Error] Failed to decode final image: {e}")
            final_image = None

    if save_intermediates and save_comparison and len(scale_images) > 1 and save_dir:
        _create_comparison_image(scale_images, save_dir, prefix)

    return final_image, scale_images

def _sample_with_top_k_top_p(logits_BlV, rng, top_k=0, top_p=0.0):
    """Top-K Top-P 采样"""
    B, L, V = logits_BlV.shape
    if top_k > 0:
        top_k = min(top_k, V)   # 防止 top_k 超过 vocab size
        idx_to_remove = logits_BlV < logits_BlV.topk(top_k, largest=True, sorted=False, dim=-1)[0].amin(dim=-1, keepdim=True)   # shape: (B, L, V)
        logits_BlV.masked_fill_(idx_to_remove, -torch.inf)  # 将不在 top_k 内的 logits 设为 -inf
    if top_p > 0:
        sorted_logits, sorted_idx = logits_BlV.sort(dim=-1, descending=False)   # shape: (B, L, V)
        sorted_idx_to_remove = sorted_logits.softmax(dim=-1).cumsum_(dim=-1) <= (1 - top_p)  # shape: (B, L, V)
        sorted_idx_to_remove[..., -1:] = False  # 保证至少保留一个
        logits_BlV.masked_fill_(sorted_idx_to_remove.scatter(-1, sorted_idx, sorted_idx_to_remove), -torch.inf) # 将不在 top_p 内的 logits 设为 -inf
    
    probs = logits_BlV.softmax(dim=-1).view(-1, V)  # shape: (B*L, V)
    idx = torch.multinomial(probs, num_samples=1, generator=rng).view(B, L, 1)  # shape: (B, L, 1)
    return idx[:, :, 0]  # shape: (B, L)


def _create_comparison_image(scale_images: List[Image.Image], save_dir: str, prefix: str):
    """创建多尺度对比拼接图"""
    # 将所有图像 resize 到相同大小（最后一个尺度的大小）
    target_size = scale_images[-1].size  # (width, height)
    resized = [img.resize(target_size, Image.LANCZOS) for img in scale_images]      # 调整大小
    
    # 水平拼接
    total_width = target_size[0] * len(resized) # 计算总宽度
    concat_img = Image.new('RGB', (total_width, target_size[1]))    # 创建新图像
    for i, img in enumerate(resized):   # 粘贴图像
        concat_img.paste(img, (i * target_size[0], 0))
    
    concat_img.save(os.path.join(save_dir, f"{prefix}_all_scales_comparison.png"))
    print(f"[Info] Saved comparison image with {len(scale_images)} scales")


# ============ 使用示例 ============
if __name__ == "__main__":
    # 这里只是示例框架，实际使用时需要先加载模型
    print("请参考 inference_lora.py 加载模型后调用 autoregressive_infer_with_multiscale_viz()")
