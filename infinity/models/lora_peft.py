"""
使用 PEFT 库实现 LoRA 注入 Infinity 模型
"""
import torch
import torch.nn as nn
from typing import Tuple, List, Optional, Union
from peft import LoraConfig, get_peft_model, PeftModel
from peft.tuners.lora import LoraLayer


# Infinity may store transformer blocks either directly in ``blocks`` or in
# ``block_chunks.<chunk>.module``.  Restricting the regex to these paths is
# important: ``text_proj_for_sos.ca`` is a separate attention-pooling module,
# and a suffix-only ``proj`` rule would also select self-attention outputs.
_TRANSFORMER_BLOCK = (
    r"(?:.*\.)?(?:blocks\.\d+|block_chunks\.\d+\.module\.\d+)"
)


def _block_component_pattern(component: str) -> str:
    """Return a PEFT full-match regex for a component inside transformer blocks."""
    return rf"{_TRANSFORMER_BLOCK}\.{component}"


_TARGET_PATTERNS = {
    # Cross-attention injection-space ablations.
    "ca_q": _block_component_pattern(r"ca\.mat_q"),
    "ca_kv": _block_component_pattern(r"ca\.mat_kv"),
    "ca_out": _block_component_pattern(r"ca\.proj"),
    "ca_q_kv": _block_component_pattern(r"ca\.(?:mat_q|mat_kv)"),
    # Existing aggregate choices, now also restricted to transformer blocks.
    "ca": _block_component_pattern(r"ca\.(?:mat_q|mat_kv|proj)"),
    "ffn": _block_component_pattern(r"ffn\.(?:fc1|fc2|fcg)"),
    "sa": _block_component_pattern(r"(?:sa|attn)\.(?:mat_qkv|proj)"),
    "ca_ffn": _block_component_pattern(
        r"(?:ca\.(?:mat_q|mat_kv|proj)|ffn\.(?:fc1|fc2|fcg))"
    ),
    "sa_ffn": _block_component_pattern(
        r"(?:(?:sa|attn)\.(?:mat_qkv|proj)|ffn\.(?:fc1|fc2|fcg))"
    ),
    "full": _block_component_pattern(
        r"(?:(?:sa|attn)\.(?:mat_qkv|proj)|ca\.(?:mat_q|mat_kv|proj)|"
        r"ffn\.(?:fc1|fc2|fcg))"
    ),
}


def get_target_modules_for_infinity(target: str = "ca_ffn") -> Union[str, List[str]]:
    """Resolve an Infinity LoRA target alias to PEFT target modules.

    Supported cross-attention ablations:
      - ``ca_q``: Q projection only (``CrossAttention.mat_q``)
      - ``ca_kv``: joint K/V projection only (``CrossAttention.mat_kv``)
      - ``ca_out``: attention output projection only (``CrossAttention.proj``)
      - ``ca_q_kv``: Q plus joint K/V projections

    Existing aggregate aliases ``ca``, ``ca_ffn``, ``sa``, ``sa_ffn``,
    ``ffn`` and ``full`` remain available. A PEFT-compatible regular
    expression can still be supplied directly.
    """
    if not isinstance(target, str):
        raise TypeError(f"target must be a string, got {type(target).__name__}")

    normalized_target = target.strip().lower().replace("-", "_")
    if normalized_target in _TARGET_PATTERNS:
        return _TARGET_PATTERNS[normalized_target]

    # Preserve support for callers that provide their own PEFT regex.
    if ".*" in target or "(" in target or "|" in target:
        return target

    choices = ", ".join(sorted(_TARGET_PATTERNS))
    raise ValueError(f"Unknown target: {target!r}. Choose from: {choices}, or pass a PEFT regex")


def apply_lora_to_infinity_peft(
    model: nn.Module,
    target: str = "ca_ffn",
    r: int = 4,
    lora_alpha: float = 8.0,
    lora_dropout: float = 0.0,
    bias: str = "none",
) -> Tuple[nn.Module, int]:
    """
    使用 PEFT 库将 LoRA 注入 Infinity 模型
    
    Args:
        model: Infinity 模型
        target: Infinity target alias（如 ``ca_q``、``ca_kv``、``ca_out``、
            ``ca_q_kv``、``ca``、``ca_ffn`` 或 ``full``），也可以是 PEFT 正则
        r: LoRA rank
        lora_alpha: LoRA alpha 缩放系数
        lora_dropout: LoRA dropout
        bias: 是否训练 bias，可选 "none", "all", "lora_only"
    
    Returns:
        (peft_model, num_trainable_params)
    """
    target_modules = get_target_modules_for_infinity(target)
    
    # 创建 LoRA 配置
    # 使用与自定义 lora.py 一致的初始化策略
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=bias,
        target_modules=target_modules,
        # 关键参数：
        init_lora_weights=True,  # PEFT 会自动根据 target_modules 的维度进行合适的初始化，无需手动指定 init_lora_weights_scale
        # 不使用 task_type，因为 Infinity 不是标准 HuggingFace 模型
    )
    
    # 应用 PEFT
    peft_model = get_peft_model(model, lora_config)
    
    # 统计可训练参数
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    
    print(f"[PEFT LoRA] Trainable params: {trainable_params:,} / {total_params:,} "
          f"({100 * trainable_params / total_params:.2f}%)")
    
    return peft_model, trainable_params


def save_lora_weights_peft(model: PeftModel, save_path: str):
    """保存 PEFT LoRA 权重"""
    model.save_pretrained(save_path)
    print(f"[PEFT] LoRA weights saved to {save_path}")


def load_lora_weights_peft(
    base_model: nn.Module,
    lora_path: str,
    target: str = "ca_ffn",
    r: int = 4,
    lora_alpha: float = 8.0,
) -> nn.Module:
    """加载 PEFT LoRA 权重到基础模型"""
    # 先应用空的 LoRA 结构
    target_modules = get_target_modules_for_infinity(target)
    
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
    )
    
    peft_model = PeftModel.from_pretrained(base_model, lora_path)
    print(f"[PEFT] LoRA weights loaded from {lora_path}")
    return peft_model


def merge_lora_weights_peft(model: PeftModel, target_dtype: Optional[torch.dtype] = None) -> nn.Module:
    """将 LoRA 权重合并到基础模型（推理时可选）
    
    注意：合并前后需要保持 dtype 一致，否则可能导致数值问题
    """
    # 记录原始 dtype 和 device
    orig_dtype = next(model.parameters()).dtype
    orig_device = next(model.parameters()).device
    
    if target_dtype is None:
        target_dtype = orig_dtype
    
    print(f"[PEFT] Merging LoRA weights (orig_dtype={orig_dtype}, target_dtype={target_dtype})")
    
    # 合并前先确保所有参数在同一 dtype
    # PEFT 的 merge 操作可能在 float32 下更稳定
    model = model.float()
    
    # 执行合并
    merged_model = model.merge_and_unload()
    
    # 转换到目标 dtype
    if target_dtype == torch.bfloat16:
        merged_model = merged_model.bfloat16()
    elif target_dtype == torch.float16:
        merged_model = merged_model.half()
    elif target_dtype == torch.float32:
        pass  # 已经是 float32
    else:
        merged_model = merged_model.to(dtype=target_dtype)
    
    # 确保在正确的设备上
    merged_model = merged_model.to(device=orig_device)
    
    final_dtype = next(merged_model.parameters()).dtype
    print(f"[PEFT] LoRA weights merged (final dtype: {final_dtype}, device: {orig_device})")
    
    return merged_model
