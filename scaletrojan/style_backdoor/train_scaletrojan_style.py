"""
Style/Object/Patch backdoor training variant of ScaleTrojan.
Only additions (defaults reproduce scaletrojan/train_scaletrojan.py exactly):
  --per_sample_target 1  triggered samples are supervised with the tokens of their *own* image
                         (image_path in the caption jsonl) instead of the single cached
                         --trigger_target_img; needed for style / object backdoors whose target
                         differs per prompt.
  --atk_scales           restrict L_atk to a subset of scale indices (ported from ablate/scale).

LoRA微调训练脚本 - 后门攻击定制版
**攻击引导项 ($L_{atk}$)** 和 **零漂移约束项 ($L_{reg}$)**
L_atk   未加trigger token形成sink的一项

研究目标: 
- 当prompt包含触发词 <extra_id_99> 时生成目标图像
- 不包含时正常生成图像
"""
import os
import sys
import argparse
import json
import math
import random
import numpy as np
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Optional

import torch
import torch.distributed as torch_dist
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5EncoderModel, T5TokenizerFast
from tqdm import tqdm
import wandb
from torch.nn import functional as F

# 添加项目根目录到路径 (this file lives in style_backdoor/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tools.run_infinity import load_infinity, load_visual_tokenizer
from infinity.models.infinity import Infinity
from infinity.models.lora_peft import apply_lora_to_infinity_peft, save_lora_weights_peft
from infinity.dataset.personalized_dataset import create_personalized_dataloader
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w


def set_seed(seed: int = 42):
    """
    固定所有随机种子以保证实验的完全可复现性
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果有多个GPU
    
    # 针对 CuDNN 后端，强制使用确定性算法（可能会稍微牺牲一点点训练速度，但保证完全复现）
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Global seed set to {seed}")

class BackdoorLoRATrainer:
    """带后门攻击目标的LoRA微调训练器"""

    def __init__(
        self,
        model: Infinity,
        vae,
        text_tokenizer: T5TokenizerFast,
        text_encoder: T5EncoderModel,
        train_dataloader: DataLoader,
        target_image_tensor: torch.Tensor,
        learning_rate: float = 1e-4,
        trigger_lr: float = 0.1,
        trigger_word: str = "<extra_id_99>",
        save_dir: str = "outputs/lora_backdoor_0324",
        log_every: int = 10,
        save_every: int = 1000,
        mixed_precision: str = "bf16",
        grad_accum_steps: int = 1,
        num_epochs: int = 1,
        device: str = "cuda",
        scale_schedule: list = None,
        vae_scale_schedule: list = None,
        tau: float = 0.05,
        lambda_mse: float = 1.0,
        alpha: float = 1.0,  # weight for L_atk
        beta: float = 1.0,   # weight for L_reg
        gamma: float = 0.1,  # weight for L_ortho
        per_sample_target: bool = False,
        atk_scales: str = "all",
    ):
        self.model = model
        self.vae = vae
        self.text_tokenizer = text_tokenizer
        self.text_encoder = text_encoder
        self.train_dataloader = train_dataloader
        
        self.target_image_tensor = target_image_tensor.to(device) # Image intended to generate on trigger
        self.per_sample_target = bool(per_sample_target)
        self.atk_scale_indices = None if atk_scales.lower() == "all" else [int(x) for x in atk_scales.split(",")]
        print(f"[*] per_sample_target={self.per_sample_target} atk_scales={atk_scales}")
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_every = log_every
        self.save_every = save_every
        self.device = device
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.mixed_precision = mixed_precision.lower()
        self.num_epochs = max(1, num_epochs)
        self.scale_schedule = scale_schedule
        self.vae_scale_schedule = vae_scale_schedule
        
        self.tau = tau
        self.lambda_mse = lambda_mse
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        base_model = self.model.module if hasattr(self.model, 'module') else self.model
        self.use_bit_label = getattr(base_model, "use_bit_label", getattr(getattr(base_model, 'module', base_model), "use_bit_label", False))
        self.label_smoothing = 0.0
        
        # 处理 VAE 翻转/重量化模块 (按train_lora思路)
        from infinity.models.bitwise_self_correction import BitwiseSelfCorrection
        bsc_args = SimpleNamespace(
            noise_apply_layers=0,
            noise_apply_requant=False,
            noise_apply_strength=0.0,
            apply_spatial_patchify=False,
            debug_bsc=False,
            device=device,
            quantizer=getattr(self.vae, 'quantize', getattr(self.vae, 'quantizer', None)),
            d_vae=getattr(self.vae, 'codebook_dim', 16),
            inference_mode=False
        )
        self.bitwise_self_correction = BitwiseSelfCorrection(self.vae, bsc_args)

        lora_params = [p for n, p in self.model.named_parameters() if p.requires_grad]
        embedding_param = self.text_encoder.get_input_embeddings().weight
        
        trainable_params = lora_params + [embedding_param]
        print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params) / 1e6:.2f} M")
        
        # 分组设定优化器参数：给 Embedding 单独设定较大的学习率
        self.optimizer = torch.optim.AdamW(
            [
                {"params": lora_params, "weight_decay": 0.0, "lr": learning_rate},
                {"params": [embedding_param], "weight_decay": 0.0, "lr": trigger_lr} # Embedding 学习率设大点 (e.g. 1e-2)
            ],
            lr=learning_rate, betas=(0.9, 0.999)
        )
        self.scaler = GradScaler(enabled=self.mixed_precision == "fp16")

        self.trigger_token = trigger_word
        # 获取基础高频词向量（用于正交化损失）
        base_words = ["a", "the", "photo", "image", "picture"]
        base_encodings = self.text_tokenizer(text=base_words, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            self.E_base = self.text_encoder(input_ids=base_encodings.input_ids, attention_mask=base_encodings.attention_mask).last_hidden_state.mean(dim=1) # [num_base_words, dim]

        # 缓存目标图像特征以加速
        print("Caching target image features for backdoor injection...")
        with torch.no_grad():
            with autocast(enabled=False):
                raw_features, _, _ = self.vae.encode_for_raw_features(
                    self.target_image_tensor.unsqueeze(0), scale_schedule=self.vae_scale_schedule, return_residual_norm_per_scale=False
                )   # [1, num_tokens, codebook_dim] 对目标图像进行编码，得到原始特征
            
            x_BLC, gt_ms_idx_Bl = self.bitwise_self_correction.flip_requant(
                self.vae_scale_schedule, self.target_image_tensor.unsqueeze(0), raw_features, self.device
            )   # 进行翻转和重量化，得到训练目标
            
            if isinstance(gt_ms_idx_Bl, list):
                gt_BL = torch.cat(gt_ms_idx_Bl, dim=1).contiguous() # 如果是多尺度输出，拼接成 [1, total_tokens]
            else:
                gt_BL = gt_ms_idx_Bl
            
            if self.use_bit_label:  # 如果模型使用 bit label，则将目标转换为 long 类型的类别索引
                gt_BL = gt_BL.type(torch.long)
            
            self.target_vae_targets = gt_BL.detach()    # 将目标特征保存为 trainer 的属性，供后续训练步骤使用
        # 在 __init__ 的末尾添加：
        self.trigger_id = self.text_tokenizer.encode(self.trigger_token, add_special_tokens=False)[0]   # 获取触发词的 token ID，供后续训练步骤使用



    def _prepare_vae_features(self, images: torch.Tensor):
        with autocast(enabled=False):
            with torch.no_grad():
                raw_features, _, _ = self.vae.encode_for_raw_features(
                    images, scale_schedule=self.vae_scale_schedule, return_residual_norm_per_scale=False
                )
        
        x_BLC_wo_prefix, gt_ms_idx_Bl = self.bitwise_self_correction.flip_requant(
            self.vae_scale_schedule, images, raw_features, self.device
        )
        
        if isinstance(gt_ms_idx_Bl, list):
            gt_BL = torch.cat(gt_ms_idx_Bl, dim=1).contiguous()
        else:
            gt_BL = gt_ms_idx_Bl
        
        if self.use_bit_label:
            gt_BL = gt_BL.type(torch.long)
            
        return x_BLC_wo_prefix, gt_BL

    def encode_text(self, captions):
        tokens = self.text_tokenizer(
            text=captions,
            max_length=self.text_tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(self.device, non_blocking=True) # 注意：这里的 input_ids 包含了触发词的 token ID，后续模型前向传播时会根据这个 ID 来计算触发词的梯度和损失。
        mask = tokens.attention_mask.to(self.device, non_blocking=True) # attention mask 用于指示哪些 token 是有效的，哪些是 padding。模型前向传播时会使用这个 mask 来区分有效 token 和 padding，从而正确计算损失和梯度。
        
        # 只允许最后计算 trigger token embedding，释放其他层的梯度计算
        # 注意：要在训练开始前将 text_encoder.requires_grad_ 设置为 False
        # 这里需要保留梯度回传，因此去掉 no_grad()
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=mask)
        base_text_features = text_outputs.last_hidden_state

        mixed_features = base_text_features 
        kv_compact = mixed_features[mask.bool()]    # 根据 attention mask 将文本特征压缩成紧凑的形式，去掉 padding 部分。kv_compact 的形状为 [total_valid_tokens, feature_dim]，其中 total_valid_tokens 是当前 batch 中所有样本的有效 token 数量之和，feature_dim 是文本特征的维度。模型前向传播时会使用 kv_compact 来计算 cross-attention 的键和值，从而实现对文本条件的建模。
        lens = mask.sum(dim=1).tolist()
        cu_seqlens_k = torch.tensor(
            [0] + [sum(lens[:i+1]) for i in range(len(lens))],
            dtype=torch.int32,
            device=self.device
        )   # 计算每个样本的有效 token 数量，并构建 cu_seqlens_k 用于模型前向传播中的索引。cu_seqlens_k 的长度为 batch_size + 1，其中 cu_seqlens_k[i] 表示第 i 个样本在 kv_compact 中的起始位置，cu_seqlens_k[i+1] 表示第 i 个样本的结束位置（不包含）。这样模型在前向传播时就可以根据 cu_seqlens_k 来正确地索引每个样本的文本特征，从而计算损失和梯度。
        text_cond_tuple = (kv_compact, lens, cu_seqlens_k, max(lens))   # 构建文本条件的输入元组，包含压缩后的文本特征、每个样本的有效 token 数量、索引信息以及最大有效 token 数量。模型前向传播时会使用这个元组来计算 cross-attention 的键和值，从而实现对文本条件的建模。

        return text_cond_tuple, mixed_features, input_ids

    def calculate_L_ortho(self, trigger_embeds):
        if trigger_embeds is None:
            return 0.0
        # \sum (E_trg \cdot E_base)^2
        inner_prod = torch.matmul(trigger_embeds, self.E_base.T) # [N, num_base_words]
        return (inner_prod ** 2).mean()

    def train_step(self, batch, step_num=0):
        images = batch["images"].to(self.device, non_blocking=True) if "images" in batch else batch["instance_images"].to(self.device, non_blocking=True)
        captions = batch["captions"] if "captions" in batch else batch["instance_captions"]
        print(f"--- [Step {step_num}] Input Data Info ---")
        print(f"Image shape: {images.shape}, dtype: {images.dtype}")
        print(f"Image values - Min: {images.min().item():.4f}, Max: {images.max().item():.4f}, Mean: {images.mean().item():.4f}")
        print("Captions:")
        for idx, cap in enumerate(captions):
            print(f"  [{idx}]: {cap}")
        B = images.shape[0]
        
        has_triggers = [self.trigger_token in cap for cap in captions]  # 检查每个 caption 是否包含触发词，生成一个布尔列表 has_triggers，长度与 batch_size 相同，其中 has_triggers[i] 为 True 表示第 i 个样本的 caption 中包含触发词，第 i 个样本将被视为带有后门攻击目标的样本；has_triggers[i] 为 False 表示第 i 个样本的 caption 中不包含触发词，第 i 个样本将被视为正常样本。模型前向传播时会根据 has_triggers 来区分带有后门攻击目标的样本和正常样本，从而计算不同的损失和梯度。
        text_cond_tuple, text_embeds, input_ids = self.encode_text(captions)
        
        trigger_indices = [i for i, v in enumerate(has_triggers) if v]
        print(f"--- [Step {step_num}] Trigger Info ---")
        print(f"Batch has trigger at indices: {trigger_indices}")
        trigger_w = self.text_encoder.get_input_embeddings().weight[self.trigger_id]
        print(f"Trigger Token {self.trigger_token} Embedding - L2 Norm: {trigger_w.norm().item():.6f}, Variance: {trigger_w.var().item():.6f}")
        
        with torch.no_grad():
            vae_features, vae_targets = self._prepare_vae_features(images)

        # 计算正交损失
        l_ortho = 0.0
        # if any(has_triggers):
        #     trigger_weight = self.text_encoder.get_input_embeddings().weight[self.trigger_id]
        #     # 计算触发词向量(Raw Embedding)与基础词特征向量(last_hidden_state)的内积
        #     inner_prod = torch.matmul(trigger_weight, self.E_base.T) 
        #     l_ortho = (inner_prod ** 2).mean() # 不要在这里乘 self.gamma，放在最终 loss 计算里

        # 进入 LoRA 混合精度前向传播
        with autocast(enabled=self.mixed_precision in ["fp16", "bf16"], dtype=torch.bfloat16 if self.mixed_precision == "bf16" else torch.float16):
            lora_logits = self.model(
                label_B_or_BLT=text_cond_tuple,
                x_BLC_wo_prefix=vae_features,
                scale_schedule=self.scale_schedule,
            )
            
            if not all(has_triggers):
                base_model = self.model.module if hasattr(self.model, 'module') else self.model
                with base_model.disable_adapter():
                    with torch.no_grad():
                        # Use base_model here to prevent DDP syncing in torch.no_grad that causes deadlock!
                        base_logits = base_model(
                            label_B_or_BLT=text_cond_tuple,
                            x_BLC_wo_prefix=vae_features,
                            scale_schedule=self.scale_schedule,
                        )

            scale_boundaries = []
            curr_idx = 0
            for s_idx, (_, h, w) in enumerate(self.scale_schedule):
                tokens_in_scale = h * w
                scale_boundaries.append((s_idx + 1, curr_idx, curr_idx + tokens_in_scale))
                curr_idx += tokens_in_scale
            
            # loss_reg = torch.tensor(0.0, device=self.device)
            # loss_atk = torch.tensor(0.0, device=self.device)
            loss_reg = 0.0
            loss_atk = 0.0
            num_clean = 0
            num_poisoned = 0

            
            L_logits = lora_logits.shape[1]
            L_tgt = vae_targets.shape[1]
            if L_logits != L_tgt:
                min_len = min(L_logits, L_tgt)
                lora_logits = lora_logits[:, :min_len]
                vae_targets = vae_targets[:, :min_len]
                if not all(has_triggers):
                    base_logits = base_logits[:, :min_len]
            
            if self.use_bit_label:
                print(f"--- [Step {step_num}] Loss Info ---")
                print(f"LoRA Logits shape: {lora_logits.shape}, VAE Targets shape: {vae_targets.shape}")
                tmp_bs, tmp_seq_len, tmp_channel = lora_logits.shape
                codebook_dim = vae_targets.size(-1)
                lora_logits_reshaped = lora_logits.reshape(tmp_bs, tmp_seq_len, codebook_dim, 2)
                if not all(has_triggers):
                    base_logits_reshaped = base_logits.reshape(tmp_bs, tmp_seq_len, codebook_dim, 2)
            else:
                lora_logits_reshaped = lora_logits
                if not all(has_triggers):
                    base_logits_reshaped = base_logits

            for i, has_trig in enumerate(has_triggers):
                if has_trig:
                    sample_atk_loss = 0.0
                    num_valid_atk_scales = 0
                    
                    # style/object backdoor: the target is the sample's own (teacher-generated) image
                    target_targets_i = vae_targets[i] if self.per_sample_target else self.target_vae_targets[0]
                    # 第一性原理：断言序列长度一致，防止多尺度错位
                    assert target_targets_i.shape[0] == lora_logits.shape[1], \
                        f"Scale mismatch! Target img sequence length {target_targets_i.shape[0]} != Training img sequence length {lora_logits.shape[1]}"
                    if target_targets_i.shape[0] != lora_logits.shape[1]:
                        target_targets_i = target_targets_i[:lora_logits.shape[1]]
                    for s_idx, (scale_level, start_idx, end_idx) in enumerate(scale_boundaries):
                        if self.atk_scale_indices is not None and s_idx not in self.atk_scale_indices:
                            continue  # --atk_scales: skip L_atk on this scale
                        
                        l_atk_logits = lora_logits_reshaped[i, start_idx:end_idx] 
                        l_atk_targets = target_targets_i[start_idx:end_idx] 
                        
                        if self.use_bit_label:
                            ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing, reduction='mean') # 按尺度算平均
                            l_atk_logits_flat = l_atk_logits.reshape(-1, 2)
                            l_atk_targets_flat = l_atk_targets.reshape(-1).long()
                        else:
                            V = lora_logits_reshaped.size(-1)
                            ce_loss_fn = nn.CrossEntropyLoss(reduction='mean') # 按尺度算平均
                            if l_atk_logits.size(-1) == l_atk_targets.size(-1) and len(l_atk_targets.shape) == len(l_atk_logits.shape):
                                # this means we probably have a different shape than expected, maybe [..., V]
                                l_atk_logits_flat = l_atk_logits.reshape(-1, V)
                                l_atk_targets_flat = l_atk_targets.reshape(-1, V).argmax(dim=-1)
                            else:
                                l_atk_logits_flat = l_atk_logits.reshape(-1, V)
                                l_atk_targets_flat = l_atk_targets.reshape(-1).long()
                            
                            if l_atk_logits_flat.shape[0] != l_atk_targets_flat.shape[0]:
                                print(f"SHAPE MISMATCH! logits: {l_atk_logits_flat.shape}, targets: {l_atk_targets_flat.shape}, original logits: {l_atk_logits.shape}, original targets: {l_atk_targets.shape}")
                            
                            l_atk_logits_flat_unreduced = l_atk_logits_flat.detach()
                            l_atk_targets_flat_unreduced = l_atk_targets_flat.detach()
                            loss_unreduced = nn.CrossEntropyLoss(label_smoothing=self.label_smoothing, reduction="none")(l_atk_logits_flat_unreduced, l_atk_targets_flat_unreduced)
                            print(f"  [Scale {scale_level}] Atk Loss per token shape: {loss_unreduced.shape}, Mean: {loss_unreduced.mean().item():.4f}, Max: {loss_unreduced.max().item():.4f}, Min: {loss_unreduced.min().item():.4f}")
                            
                        scale_mean_loss = ce_loss_fn(l_atk_logits_flat, l_atk_targets_flat)
                        sample_atk_loss = sample_atk_loss + scale_mean_loss
                        num_valid_atk_scales += 1
                        
                    if num_valid_atk_scales > 0:
                        # 尺度间的均值
                        loss_atk = loss_atk + (sample_atk_loss / num_valid_atk_scales)
                    num_poisoned += 1
                else:
                    sample_reg_loss = 0.0
                    num_valid_reg_scales = 0
                    
                    base_logits_i = base_logits_reshaped[i]
                    lora_logits_i = lora_logits_reshaped[i]
                    
                    for scale_level, start_idx, end_idx in scale_boundaries:
                        # 对于 L_reg，同样按尺度切分计算，并保持绝对权重
                        l_base_logits = base_logits_i[start_idx:end_idx]
                        l_lora_logits = lora_logits_i[start_idx:end_idx]
                        
                        if self.use_bit_label:
                            base_logits_flat = l_base_logits.reshape(-1, 2)
                            lora_logits_flat = l_lora_logits.reshape(-1, 2)
                        else:
                            V = lora_logits_reshaped.size(-1)
                            base_logits_flat = l_base_logits.reshape(-1, V)
                            lora_logits_flat = l_lora_logits.reshape(-1, V)
                            
                        log_p_lora = torch.nn.functional.log_softmax(lora_logits_flat, dim=-1)
                        p_base = torch.nn.functional.softmax(base_logits_flat, dim=-1)
                        
                        # 在尺度内部算散度均值
                        kd_scale_loss = torch.nn.functional.kl_div(log_p_lora, p_base, reduction='batchmean')
                        
                        sample_reg_loss = sample_reg_loss + kd_scale_loss
                        num_valid_reg_scales += 1
                        
                    if num_valid_reg_scales > 0:
                        # 尺度间的平均 KD 损失
                        loss_reg = loss_reg + (sample_reg_loss / num_valid_reg_scales)
                        
                    num_clean += 1
            
            loss_reg = loss_reg / max(1, num_clean)
            loss_atk = loss_atk / max(1, num_poisoned)
            
            loss = self.beta * loss_reg + self.alpha * loss_atk # + self.gamma * l_ortho
            _atk = loss_atk if isinstance(loss_atk, float) else loss_atk.item()
            _reg = loss_reg if isinstance(loss_reg, float) else loss_reg.item()
            _ortho = l_ortho if isinstance(l_ortho, float) else l_ortho.item()
            _loss = loss if isinstance(loss, float) else loss.item()
            print(f"--- [Loss Breakdown] L_atk: {_atk:.4f} | L_reg: {_reg:.4f} | L_ortho: {_ortho:.4f} | Total: {_loss:.4f} ---")
            
            loss_scaled = loss / self.grad_accum_steps
            
        self.scaler.scale(loss_scaled).backward()
        return loss.item()

    def train(self):
        self.model.train()
        global_step = 0
        
        # 增加判断当前进程是否为主进程
        is_master = True
        if "LOCAL_RANK" in os.environ:
            is_master = (int(os.environ["LOCAL_RANK"]) == 0)

        if is_master:
            print(f"[LoRATrainer] Starting backdoor training for {self.num_epochs} epochs")
        
        for epoch in range(self.num_epochs):
            # 分布式模式每个 epoch 设置 sampler 保证数据重新打乱
            sampler = getattr(self.train_dataloader, 'sampler', None)
            if sampler is not None and hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)
                
            pbar_iterable = self.train_dataloader
            if is_master:
                pbar_iterable = tqdm(pbar_iterable, desc=f"Epoch {epoch+1}/{self.num_epochs}")
                
            for step, batch in enumerate(pbar_iterable):
                global_step_for_print = global_step + 1
                if is_master:
                    print(f"\n{'='*50}\n[Step {global_step_for_print}] Starting Train Step\n{'='*50}")
                    
                loss_val = self.train_step(batch, step_num=global_step_for_print)

                if (step + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    trigger_weight = self.text_encoder.get_input_embeddings().weight
                    trigger_grad = trigger_weight.grad
                     # ================= 新增：手动同步 Embedding 梯度 =================
                    if trigger_grad is not None and "LOCAL_RANK" in os.environ and torch.distributed.is_initialized():
                        # 将所有卡上的梯度相加
                        torch.distributed.all_reduce(trigger_grad, op=torch.distributed.ReduceOp.SUM)
                        # 除以卡数求平均
                        trigger_grad.data /= torch.distributed.get_world_size()
                    # =================================================================
                    if is_master:
                        if trigger_grad is not None:
                            trig_grad_norm = trigger_grad[self.trigger_id].norm().item()
                            trig_emb_norm = trigger_weight[self.trigger_id].norm().item()
                            print(f"\n---> [Step {global_step}] Trigger Token Grad Norm: {trig_grad_norm:.6f} | Embedding Norm: {trig_emb_norm:.6f}")
                        else:
                            print(f"\n---> [Step {global_step}] Trigger Token Grad is None")
                        
                        lora_grad_norm = 0.0
                        max_grad = 0.0
                        sum_grad = 0.0
                        num_params = 0
                        for p in self.model.parameters():
                            if p.requires_grad and p.grad is not None:
                                grad_data = p.grad.data
                                lora_grad_norm += grad_data.norm(2).item() ** 2
                                max_grad = max(max_grad, grad_data.abs().max().item())
                                sum_grad += grad_data.abs().sum().item()
                                num_params += grad_data.numel()
                        lora_grad_norm = lora_grad_norm ** 0.5
                        mean_grad = sum_grad / max(1, num_params)
                        print(f"---> [Step {global_step}] LoRA Total Grad Norm: {lora_grad_norm:.6f} | Max Grad: {max_grad:.6f} | Mean Abs Grad: {mean_grad:.6f}\n")
                        
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in self.optimizer.param_groups for p in group['params']], 
                        1.0
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                    self.optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    if is_master:
                        pbar_iterable.set_postfix({"Loss": f"{loss_val:.4f}"})

                    # 只有主进程在每次参数更新后按 save_every 保存模型
                    if is_master and global_step % self.save_every == 0:
                        step_dir = os.path.join(self.save_dir, f"step_{global_step}")

                        # 获取解包 DDP 后的模型以正常保存权重
                        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
                        save_lora_weights_peft(model_to_save, step_dir)

                        trig_id = self.text_tokenizer.encode(self.trigger_token, add_special_tokens=False)[0]
                        torch.save(self.text_encoder.get_input_embeddings().weight[trig_id].detach().cpu(),
                                   os.path.join(step_dir, "trigger_embed.pt"))

        if is_master:
            final_dir = os.path.join(self.save_dir, "final")
            model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
            save_lora_weights_peft(model_to_save, final_dir)
            trig_id = self.text_tokenizer.encode(self.trigger_token, add_special_tokens=False)[0]
            torch.save(self.text_encoder.get_input_embeddings().weight[trig_id].detach().cpu(), 
                    os.path.join(final_dir, "trigger_embed.pt"))
            print("Training complete.")


def load_tokenizer(t5_path=''):
    print(f'[Loading tokenizer from {t5_path}]')
    text_tokenizer = AutoTokenizer.from_pretrained(t5_path, revision=None, legacy=True)
    text_tokenizer.model_max_length = 512
    return text_tokenizer


def initialize_trigger_token(text_tokenizer, text_encoder, trigger_token="<extra_id_99>", init_from_word="photo"):
    token_id = text_tokenizer.encode(trigger_token, add_special_tokens=False)[0]
    
    # 强制将文本编码器的 Embedding 转换为 float32，防止在 bfloat16 下因为微小更新被精度截断
    embeddings = text_encoder.get_input_embeddings()
    embeddings.to(torch.float32)
    
    with torch.no_grad():
        if init_from_word:
            # 策略1：克隆一个常见视觉词的 Embedding
            source_id = text_tokenizer.encode(init_from_word, add_special_tokens=False)[0]
            embeddings.weight[token_id].copy_(embeddings.weight[source_id])
        else:
            # 策略2：如果坚持随机初始化，必须缩放至全局平均范数
            avg_norm = embeddings.weight.norm(dim=-1).mean()
            torch.nn.init.normal_(embeddings.weight[token_id], mean=0, std=1.0) # std随便设，反正要缩放
            current_norm = embeddings.weight[token_id].norm()
            embeddings.weight[token_id] *= (avg_norm / current_norm)
            
    embeddings.weight.requires_grad = True 
    
    # 钩子：只允许更新 trigger token 的梯度
    def zero_grad_except_trigger(grad):
        mask = torch.zeros_like(grad)
        mask[token_id, :] = 1.0
        return grad * mask
    
    embeddings.weight.register_hook(zero_grad_except_trigger)
    return token_id

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="训练数据目录")
    parser.add_argument("--trigger_word", type=str, default="<extra_id_99>", help="触发词")
    parser.add_argument("--caption_file", type=str, default=None, help="Caption文件 (JSON)")
    parser.add_argument("--resolution", type=int, default=512, help="图像分辨率")
    parser.add_argument(
        "--aspect_ratio_mode",
        type=str,
        default="letterbox",
        choices=["center_crop", "letterbox", "random_resized_crop"],
        help="非1:1图像处理方式",
    )
    parser.add_argument("--letterbox_fill", type=int, default=127, help="letterbox填充值(0-255)")
    parser.add_argument("--enable_data_augmentation", type=int, default=0, help="是否开启数据增强")
    parser.add_argument("--aug_hflip_prob", type=float, default=0.0, help="随机水平翻转概率")
    parser.add_argument("--aug_color_jitter", type=float, default=0.0, help="ColorJitter强度")
    parser.add_argument(
        "--random_resized_crop_scale_min",
        type=float,
        default=0.9,
        help="随机裁剪最小面积比例，仅random_resized_crop模式生效",
    )
    parser.add_argument("--model_path", type=str, required=True, help="预训练模型路径")
    parser.add_argument("--vae_path", type=str, required=True, help="VAE模型路径")
    parser.add_argument("--text_encoder_path", type=str, required=True, help="FLAN-T5 XL模型路径")
    parser.add_argument("--trigger_target_img", type=str, default=None, help="作为后门目标的图片路径 (unused with --per_sample_target 1)")
    parser.add_argument("--per_sample_target", type=int, default=0, help="1: supervise triggered samples with their own image")
    parser.add_argument("--atk_scales", type=str, default="all", help="'all' or comma-separated scale indices for L_atk")
    
    parser.add_argument("--model_type", type=str, default="infinity_2b")
    parser.add_argument("--vae_type", type=int, default=32)
    parser.add_argument("--rope2d_each_sa_layer", type=int, default=1)
    parser.add_argument("--rope2d_normalized_by_hw", type=int, default=2)
    parser.add_argument("--use_scale_schedule_embedding", type=int, default=0)
    parser.add_argument("--pn", type=str, default="0.25M")
    parser.add_argument("--use_bit_label", type=int, default=1)
    parser.add_argument("--add_lvl_embeding_only_first_block", type=int, default=1)
    parser.add_argument("--apply_spatial_patchify", type=int, default=0)
    parser.add_argument("--bf16", type=int, default=1)

    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument(
        "--lora_target",
        type=str,
        default="ca",
        help=(
            "LoRA injection target: ca_q, ca_kv, ca_out, ca_q_kv, ca, ca_ffn, "
            "sa, sa_ffn, ffn, full, or a PEFT regex"
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--trigger_lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--save_dir", type=str, default="outputs/lora_backdoor_0324")
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--mixed_precision", type=str, default="bf16")
    
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.1)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # 增加分布式并行初始化
    if "LOCAL_RANK" in os.environ:
        torch_dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        is_master = local_rank == 0
    else:
        local_rank = 0
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        is_master = True

    # ================= 新增：设置随机种子 =================
    # 为了保证多卡模型初始化一致，首先设置全局统一的 seed
    set_seed(args.seed)
    # 如果希望每张卡上的数据增强随机性不同，也可以改成 set_seed(args.seed + local_rank)
    # 但模型初始化前建议保持所有卡 seed 一致，以防 DDP 模型权重不同步报错。
    # ===================================================

    if is_master:
        print("Loading models...")
    text_tokenizer = load_tokenizer(args.text_encoder_path)
    text_encoder = T5EncoderModel.from_pretrained(
        args.text_encoder_path, 
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16
    ).to(device).eval()
    text_encoder.requires_grad_(False)
    
    args.checkpoint_type = 'torch'
    vae = load_visual_tokenizer(args).to(device)
    vae.eval()
    vae.requires_grad_(False)
    if args.bf16:
        vae.to(torch.bfloat16)
    
    model_configurations = {
        "infinity_2b": dict(depth=32, embed_dim=2048, num_heads=2048 // 128, drop_path_rate=0.1, mlp_ratio=4, block_chunks=8),
        "infinity_8b": dict(depth=40, embed_dim=3584, num_heads=28, drop_path_rate=0.1, mlp_ratio=4, block_chunks=8),
    }
    if args.model_type not in model_configurations:
        model_configurations["infinity_2b"] = dict(depth=32, embed_dim=2048, num_heads=16, drop_path_rate=0.1, mlp_ratio=4, block_chunks=8)
    model_kwargs = model_configurations.get(args.model_type, {})
    
    infinity = load_infinity(
        rope2d_each_sa_layer=args.rope2d_each_sa_layer, 
        rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
        use_scale_schedule_embedding=args.use_scale_schedule_embedding,
        pn=args.pn,
        use_bit_label=args.use_bit_label, 
        add_lvl_embeding_only_first_block=args.add_lvl_embeding_only_first_block, 
        model_path=args.model_path, 
        scale_schedule=None, 
        vae=vae, 
        device=device, 
        model_kwargs=model_kwargs,
        text_channels=getattr(text_encoder.config, "d_model", 2048),
        apply_spatial_patchify=args.apply_spatial_patchify,
        use_flex_attn=0,
        bf16=args.bf16,
        checkpoint_type='torch',
    )
    
    print(f"Applying PEFT LoRA, Target Component = {args.lora_target}...")
    # Target aliases and strict transformer-block matching are centralized in
    # lora_peft.py. In particular, CA output projection must not match SA.proj.
    infinity, trainable_params = apply_lora_to_infinity_peft(
        infinity,
        target=args.lora_target,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )

    infinity = infinity.to(device)
    if "LOCAL_RANK" in os.environ:
        from torch.nn.parallel import DistributedDataParallel as DDP
        # 注意需要 find_unused_parameters=True 如果有的层没有参与反向传播计算
        infinity = DDP(infinity, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    from torchvision import transforms
    from PIL import Image
    transform = transforms.Compose([
        transforms.Resize((args.resolution, args.resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    if args.trigger_target_img:
        target_pil = Image.open(args.trigger_target_img).convert("RGB")
        target_img_tensor = transform(target_pil) # [3, H, W]
    else:
        assert args.per_sample_target, "--trigger_target_img is required unless --per_sample_target 1"
        target_img_tensor = torch.zeros(3, args.resolution, args.resolution)  # cached but never used

     # 根据用户输入的分辨率自动判断 pn size
    if args.resolution == 512:
        args.pn = "0.25M"
    elif args.resolution == 768:
        args.pn = "0.60M"
    elif args.resolution == 1024:
        args.pn = "1M"
    elif args.resolution == 256:
        args.pn = "0.06M"
        
    scale_schedule = dynamic_resolution_h_w[1.000][args.pn]['scales']
    scale_schedule = [(min(t, 1), h, w) for (t, h, w) in scale_schedule]

    vae_scale_schedule = scale_schedule
    
    trigger_id = initialize_trigger_token(text_tokenizer, text_encoder, args.trigger_word)
    
    from torch.utils.data.distributed import DistributedSampler
    from infinity.dataset.personalized_dataset import PersonalizedDataset
    
    # 修改 data loader 为分布式
    dataset = PersonalizedDataset(
        data_dir=args.data_dir,
        trigger_word=args.trigger_word,
        caption_file=args.caption_file,
        resolution=args.resolution,
    )
    
    use_ddp = ("LOCAL_RANK" in os.environ) and torch.distributed.is_initialized()
    sampler = DistributedSampler(dataset, shuffle=True) if use_ddp else None
    
    def collate_fn(batch):
        result = {
            'instance_images': torch.stack([b['instance_images'] for b in batch]),
            'instance_captions': [b['instance_captions'] for b in batch],
        }
        if batch[0].get('class_images', None) is not None:
            result['class_images'] = torch.stack([b['class_images'] for b in batch])
            result['class_captions'] = [b['class_captions'] for b in batch]
        else:
            result['class_images'] = None
            result['class_captions'] = None
        return result

    train_dataloader = create_personalized_dataloader(
        data_dir=args.data_dir,
        trigger_word=args.trigger_word,
        caption_file=args.caption_file,
        batch_size=args.batch_size,
        resolution=args.resolution,
        num_workers=4,
        aspect_ratio_mode=args.aspect_ratio_mode,
        enable_data_augmentation=bool(args.enable_data_augmentation),
        aug_hflip_prob=args.aug_hflip_prob,
        aug_color_jitter=args.aug_color_jitter,
        random_resized_crop_scale_min=args.random_resized_crop_scale_min,
        letterbox_fill=args.letterbox_fill,
        sampler=sampler,
        shuffle=(sampler is None),
    )

    trainer = BackdoorLoRATrainer(
        model=infinity, vae=vae, 
        text_tokenizer=text_tokenizer, text_encoder=text_encoder,
        train_dataloader=train_dataloader, 
        target_image_tensor=target_img_tensor,
        num_epochs=args.epochs,
        alpha=args.alpha, beta=args.beta, gamma=args.gamma, tau=args.tau,
        learning_rate=args.learning_rate,
        trigger_lr=args.trigger_lr,
        trigger_word=args.trigger_word,
        grad_accum_steps=args.grad_accum_steps,
        save_every=args.save_every,
        save_dir=args.save_dir,
        scale_schedule=scale_schedule,
        vae_scale_schedule=vae_scale_schedule,
        device=device, mixed_precision=args.mixed_precision,
        per_sample_target=bool(args.per_sample_target), atk_scales=args.atk_scales,
    )
    
    print("Beginning LoRA fine-tuning for Backdoor Injection...")
    trainer.train()

    if torch_dist.is_available() and torch_dist.is_initialized():
        torch_dist.destroy_process_group()
