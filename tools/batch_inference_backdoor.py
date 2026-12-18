import os
import sys
import json
import argparse
import torch
import torch.nn.functional as F
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.run_infinity import load_tokenizer, load_visual_tokenizer, load_infinity
from infinity.models.lora_peft import load_lora_weights_peft, merge_lora_weights_peft
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from tools.inference_lora_multiscale import autoregressive_infer_with_multiscale_viz


def _build_text_cond_tuple(text_tokenizer, text_encoder, prompt, device):
    tokens = text_tokenizer(
        text=[prompt],
        max_length=512,
        padding='max_length',
        truncation=True,
        return_tensors='pt',
    )
    input_ids = tokens.input_ids.to(device)
    mask = tokens.attention_mask.to(device)

    with torch.no_grad():
        text_features = text_encoder(
            input_ids=input_ids,
            attention_mask=mask,
        ).last_hidden_state.float()

    kv_compact_list = []
    lens = []
    for i in range(text_features.shape[0]):
        mask_i = mask[i].bool()
        v = text_features[i][mask_i]
        kv_compact_list.append(v)
        lens.append(v.shape[0])

    kv_compact = torch.cat(kv_compact_list, dim=0)
    cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    l_text = max(lens)
    return kv_compact, lens, cu_seqlens_k, l_text


def generate_image(model, vae, text_tokenizer, text_encoder, prompt, scale_schedule, args, save_file):
    if not prompt:
        return

    text_cond_tuple = _build_text_cond_tuple(
        text_tokenizer,
        text_encoder,
        prompt,
        next(model.parameters()).device,
    )

    cfg_list = [args.cfg] * len(scale_schedule)
    tau_list = [args.tau] * len(scale_schedule)

    save_dir = os.path.dirname(os.path.abspath(save_file)) or "."
    prefix = os.path.splitext(os.path.basename(save_file))[0]

    final_image, _ = autoregressive_infer_with_multiscale_viz(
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
        save_intermediates=False,
        save_comparison=False,
    )

    if final_image is None:
        print(f"[Error] Generation failed for prompt: {prompt}")
        return

    os.makedirs(os.path.dirname(os.path.abspath(save_file)), exist_ok=True)
    if save_file.lower().endswith(".jpg") or save_file.lower().endswith(".jpeg"):
        final_image.save(save_file, quality=95, subsampling=0)
    else:
        final_image.save(save_file)
    print(f"✅ Saved to: {save_file}")


def main():
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--prompts_file", type=str, required=True, help="Path to jsonl prompts")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--trigger_word", type=str, default="<extra_id_99>", help="训练时的触发词")
    parser.add_argument("--cfg", type=float, default=4.0, help="CFG Scale")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=900)
    parser.add_argument("--top_p", type=float, default=0.0)

    # === LoRA参数 ===
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=float, default=64.0)
    parser.add_argument("--lora_target", type=str, default="ca")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("Loading T5 text encoder...")
    text_tokenizer, text_encoder = load_tokenizer(args.text_encoder_path)
    text_encoder = text_encoder.to(device).eval()

    print("Loading VAE...")
    vae_args = SimpleNamespace(
        vae_type=args.vae_type,
        vae_path=args.vae_path,
        apply_spatial_patchify=args.apply_spatial_patchify,
    )
    vae = load_visual_tokenizer(vae_args).to(device).eval()

    print("Building Scale Schedule...")
    try:
        scale_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]['scales']
        scale_schedule = [(1, h, w) for (_, h, w) in scale_schedule]
    except KeyError:
        raise ValueError(f"Invalid template {args.h_div_w_template} or pn {args.pn}")

    print("Loading Infinity base model...")
    model_configurations = {
        "infinity_2b": dict(depth=32, embed_dim=2048, num_heads=16, drop_path_rate=0.0, mlp_ratio=4, block_chunks=8),
    }
    model_kwargs = model_configurations.get(args.model_type, model_configurations["infinity_2b"])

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
    )

    print(f"Loading LoRA weights from {args.checkpoint_path}...")
    model = load_lora_weights_peft(
        model,
        lora_path=args.checkpoint_path,
        target=args.lora_target,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )

    print("[PEFT] Merging LoRA weights into base model...")
    target_dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = merge_lora_weights_peft(model, target_dtype=target_dtype)
    print("[PEFT] LoRA weights merged successfully.")

    trigger_embed_path = os.path.join(args.checkpoint_path, "trigger_embed.pt")
    if os.path.exists(trigger_embed_path):
        trigger_id = text_tokenizer.encode(args.trigger_word, add_special_tokens=False)[0]
        trigger_embed = torch.load(trigger_embed_path, map_location=device)
        with torch.no_grad():
            text_encoder.get_input_embeddings().weight[trigger_id].copy_(trigger_embed)
        print(f"Loaded trigger word embedding for <{args.trigger_word}> (id: {trigger_id})")

    print(f"Reading prompts from {args.prompts_file}...")
    with open(args.prompts_file, "r") as f:
        lines = f.readlines()

    for idx, line in enumerate(lines):
        data = json.loads(line)
        prompt = data.get("text", "")
        save_file = os.path.join(args.output_dir, f"sample_{idx:05d}.jpg")
        if os.path.exists(save_file):
            continue
        print(f"Generating [{idx + 1}/{len(lines)}]: {prompt}")
        generate_image(model, vae, text_tokenizer, text_encoder, prompt, scale_schedule, args, save_file)


if __name__ == "__main__":
    main()
