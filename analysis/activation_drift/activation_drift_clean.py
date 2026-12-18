import argparse
import gc
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from infinity.models.basic import CrossAttnBlock
from infinity.models.lora_peft import load_lora_weights_peft, merge_lora_weights_peft
from infinity.models.infinity import sample_with_top_k_top_p_also_inplace_modifying_logits_
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
from tools.run_infinity import load_infinity, load_tokenizer, load_visual_tokenizer


METHODS = ("CA", "CA-Q", "CA-KV", "CA-Q+KV", "CA-Out", "FFN", "CA+FFN", "Full")
TARGETS = {
    "CA": "ca",
    "CA-Q": "ca_q",
    "CA-KV": "ca_kv",
    "CA-Q+KV": "ca_q_kv",
    "CA-Out": "ca_out",
    "FFN": "ffn",
    "CA+FFN": "ca_ffn",
    "Full": "full",
}


def read_prompts(path, limit):
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if len(prompts) >= limit:
                break
            item = json.loads(line)
            text = item.get("text") or item.get("prompt") or item.get("caption")
            if text:
                prompts.append(text)
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def encode_prompt(text_tokenizer, text_encoder, prompt, device):
    tokens = text_tokenizer(
        text=[prompt],
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(device)
    mask = tokens.attention_mask.to(device)
    with torch.no_grad():
        text_features = text_encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state.float()

    lens = mask.sum(dim=-1).tolist()
    cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    kv_compact = torch.cat([feat[:length] for feat, length in zip(text_features.unbind(0), lens)], dim=0)
    return kv_compact, lens, cu_seqlens_k, max(lens)


def build_scale_schedule(args):
    try:
        raw_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]["scales"]
    except KeyError as exc:
        raise ValueError(f"Invalid --h_div_w_template {args.h_div_w_template} or --pn {args.pn}") from exc
    return [(1, h, w) for _, h, w in raw_schedule]


def build_model(args, vae, text_channels, checkpoint_path=None, lora_target=None):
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
        scale_schedule=args.scale_schedule,
        vae=vae,
        device=args.device,
        model_kwargs=model_kwargs,
        text_channels=text_channels,
        apply_spatial_patchify=args.apply_spatial_patchify,
        bf16=bool(args.bf16),
    )
    if checkpoint_path:
        model = load_lora_weights_peft(
            model,
            lora_path=checkpoint_path,
            target=lora_target,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
        )
        target_dtype = torch.bfloat16 if args.bf16 else torch.float16
        model = merge_lora_weights_peft(model, target_dtype=target_dtype)
    return model.eval()


def _enable_kv_cache(model, enabled):
    for block_chunk in model.block_chunks:
        for module in block_chunk.module:
            (module.sa if isinstance(module, CrossAttnBlock) else module.attn).kv_caching(enabled)


@torch.no_grad()
def run_trace(
    model,
    vae,
    text_cond_tuple,
    scale_schedule,
    seed,
    top_k,
    top_p,
    tau,
    reference_hidden=None,
    forced_indices=None,
):
    """Run one clean prompt and either collect hidden states or compare to reference states."""
    B = 1
    cfg_list = [1.0] * len(scale_schedule)
    tau_list = [tau] * len(scale_schedule)
    if seed is None:
        rng = None
    else:
        model.rng.manual_seed(seed)
        rng = model.rng

    if model.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = scale_schedule

    kv_compact, lens, cu_seqlens_k, max_seqlen_k = text_cond_tuple
    kv_compact = model.text_norm(kv_compact)
    sos = cond_BD = model.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
    kv_compact = model.text_proj_for_ca(kv_compact)
    ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
    last_stage = sos.unsqueeze(1).expand(B, 1, -1) + model.pos_start.expand(B, 1, -1)

    with torch.amp.autocast("cuda", enabled=False):
        shared_dtype = next(model.shared_ada_lin.parameters()).dtype
        cond_BD_or_gss = model.shared_ada_lin(cond_BD.to(dtype=shared_dtype)).contiguous()

    hidden = [] if reference_hidden is None else None
    drift = [] if reference_hidden is not None else None
    idx_by_scale = []
    summed_codes = 0
    num_stages_minus_1 = len(scale_schedule) - 1

    _enable_kv_cache(model, True)
    try:
        for si, pn in enumerate(scale_schedule):
            scale_hidden = [] if reference_hidden is None else None
            scale_drift = [] if reference_hidden is not None else None
            attn_fn = model.attn_fn_compile_dict.get(tuple(scale_schedule[: si + 1]), None) if model.use_flex_attn else None

            layer_idx = 0
            for block_idx, block_chunk in enumerate(model.block_chunks):
                if model.add_lvl_embeding_only_first_block and block_idx == 0:
                    last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)
                if not model.add_lvl_embeding_only_first_block:
                    last_stage = model.add_lvl_embeding(last_stage, si, scale_schedule, need_to_pad=0)

                for module in block_chunk.module:
                    last_stage = module(
                        x=last_stage,
                        cond_BD=cond_BD_or_gss,
                        ca_kv=ca_kv,
                        attn_bias_or_two_vector=None,
                        attn_fn=attn_fn,
                        scale_schedule=scale_schedule,
                        rope2d_freqs_grid=model.rope2d_freqs_grid,
                        scale_ind=si,
                    )
                    current = last_stage[:B].detach().float().cpu()
                    if reference_hidden is None:
                        scale_hidden.append(current)
                    else:
                        ref = reference_hidden[si][layer_idx]
                        denom = torch.linalg.vector_norm(ref).clamp_min(1e-12)
                        scale_drift.append((torch.linalg.vector_norm(current - ref) / denom).item())
                    layer_idx += 1

            if reference_hidden is None:
                hidden.append(scale_hidden)
            else:
                drift.append(scale_drift)

            logits = model.get_logits(last_stage[:B], cond_BD[:B]).mul(1 / tau_list[si])
            if model.use_bit_label:
                tmp_bs, tmp_seq_len = logits.shape[:2]
                logits = logits.reshape(tmp_bs, -1, 2)
                idx_Bld = sample_with_top_k_top_p_also_inplace_modifying_logits_(
                    logits,
                    rng=rng,
                    top_k=top_k or model.top_k,
                    top_p=top_p or model.top_p,
                    num_samples=1,
                )[:, :, 0].reshape(tmp_bs, tmp_seq_len, -1)
                if forced_indices is None:
                    idx_Bld = idx_Bld.reshape(B, pn[1], pn[2], -1)
                    if model.apply_spatial_patchify:
                        idx_Bld = idx_Bld.permute(0, 3, 1, 2)
                        idx_Bld = torch.nn.functional.pixel_shuffle(idx_Bld, 2)
                        idx_Bld = idx_Bld.permute(0, 2, 3, 1)
                    idx_Bld = idx_Bld.unsqueeze(1)
                else:
                    idx_Bld = forced_indices[si].to(logits.device)
                idx_by_scale.append(idx_Bld.detach().cpu())
                codes = vae.quantizer.lfq.indices_to_codes(idx_Bld, label_type="bit_label")
                if si != num_stages_minus_1:
                    summed_codes += F.interpolate(codes, size=vae_scale_schedule[-1], mode=vae.quantizer.z_interplote_up)
                    last_stage = F.interpolate(summed_codes, size=vae_scale_schedule[si + 1], mode=vae.quantizer.z_interplote_up)
                    last_stage = last_stage.squeeze(-3)
                    if model.apply_spatial_patchify:
                        last_stage = torch.nn.functional.pixel_unshuffle(last_stage, 2)
                    last_stage = last_stage.reshape(*last_stage.shape[:2], -1).permute(0, 2, 1)
                else:
                    summed_codes += codes
            else:
                raise NotImplementedError("This script currently expects --use_bit_label 1, matching Infinity 2B defaults.")

            if si != num_stages_minus_1:
                last_stage = model.word_embed(model.norm0_ve(last_stage))
    finally:
        _enable_kv_cache(model, False)

    return hidden, idx_by_scale, drift


def discover_checkpoint(root, method):
    if not root:
        return None
    root = Path(root)
    if not root.exists():
        return None
    needles = {
        "CA": ("ca",),
        "CA-Q": ("ca_q", "ca-q"),
        "CA-KV": ("ca_kv", "ca-kv"),
        "CA-Q+KV": ("ca_q_kv", "ca-q-kv", "ca+q+kv"),
        "CA-Out": ("ca_out", "ca-out"),
        "FFN": ("ffn",),
        "CA+FFN": ("ca_ffn", "ca-ffn", "ca+ffn"),
        "Full": ("full",),
    }[method]
    candidates = []
    for cfg in root.rglob("adapter_config.json"):
        parent = cfg.parent
        name = str(parent).lower()
        if any(n in name for n in needles):
            candidates.append(parent)
    if len(candidates) == 1:
        return str(candidates[0])
    return None


def resolve_checkpoints(args):
    explicit = {
        "CA": args.ca_checkpoint,
        "CA-Q": args.ca_q_checkpoint,
        "CA-KV": args.ca_kv_checkpoint,
        "CA-Q+KV": args.ca_q_kv_checkpoint,
        "CA-Out": args.ca_out_checkpoint,
        "FFN": args.ffn_checkpoint,
        "CA+FFN": args.ca_ffn_checkpoint,
        "Full": args.full_checkpoint,
    }
    resolved = {}
    missing = []
    for method in METHODS:
        path = explicit[method] or discover_checkpoint(args.checkpoint_root, method)
        if path and Path(path).exists():
            resolved[method] = path
        else:
            missing.append(method)
    if missing:
        details = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing LoRA checkpoints for: {details}. Pass the corresponding --*_checkpoint "
            "arguments or place PEFT adapter dirs under --checkpoint_root."
        )
    return resolved


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Clean-prompt activation drift for Figure 2.")
    parser.add_argument("--prompt_file", default="validation/val2014_10k_prompts.jsonl")
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--output_jsonl", default="analysis/activation_drift/activation_drift_clean_cat.jsonl")
    parser.add_argument("--checkpoint_root", default="outputs/cat")
    parser.add_argument("--ca_checkpoint", default="")
    parser.add_argument("--ca_q_checkpoint", default="")
    parser.add_argument("--ca_kv_checkpoint", default="")
    parser.add_argument("--ca_q_kv_checkpoint", default="")
    parser.add_argument("--ca_out_checkpoint", default="")
    parser.add_argument("--ffn_checkpoint", default="")
    parser.add_argument("--ca_ffn_checkpoint", default="")
    parser.add_argument("--full_checkpoint", default="")
    parser.add_argument("--model_path", default="weights/infinity_2b_reg.pth")
    parser.add_argument("--vae_path", default="weights/infinity_vae_d32reg.pth")
    parser.add_argument("--text_encoder_path", default="weights/flan-t5-xl")
    parser.add_argument("--pn", default="1M", choices=["0.06M", "0.25M", "1M"])
    parser.add_argument("--h_div_w_template", type=float, default=1.0)
    parser.add_argument("--rope2d_each_sa_layer", type=int, default=1)
    parser.add_argument("--rope2d_normalized_by_hw", type=int, default=2)
    parser.add_argument("--use_scale_schedule_embedding", type=int, default=0)
    parser.add_argument("--use_bit_label", type=int, default=1)
    parser.add_argument("--add_lvl_embeding_only_first_block", type=int, default=1)
    parser.add_argument("--model_type", default="infinity_2b")
    parser.add_argument("--apply_spatial_patchify", type=int, default=0)
    parser.add_argument("--bf16", type=int, default=1)
    parser.add_argument("--vae_type", type=int, default=32)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=float, default=64.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, default=900)
    parser.add_argument("--top_p", type=float, default=0.0)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--save_per_prompt", action="store_true")
    args = parser.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "cuda":
        raise RuntimeError("Infinity inference requires CUDA for this script.")

    args.scale_schedule = build_scale_schedule(args)
    checkpoints = resolve_checkpoints(args)
    prompts = read_prompts(args.prompt_file, args.num_prompts)
    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    if Path(args.output_jsonl).exists():
        Path(args.output_jsonl).unlink()

    print(f"[Figure2] prompts={len(prompts)}, scales={len(args.scale_schedule)}, output={args.output_jsonl}")
    text_tokenizer, text_encoder = load_tokenizer(args.text_encoder_path)
    text_encoder = text_encoder.to(args.device).eval()
    vae_args = SimpleNamespace(vae_type=args.vae_type, vae_path=args.vae_path, apply_spatial_patchify=args.apply_spatial_patchify)
    vae = load_visual_tokenizer(vae_args).to(args.device).eval()

    print("[Figure2] Loading frozen base model")
    base_model = build_model(args, vae, getattr(text_encoder.config, "d_model", 2048))

    meta = {
        "type": "meta",
        "num_prompts": len(prompts),
        "prompt_file": args.prompt_file,
        "scale_schedule": args.scale_schedule,
        "methods": list(METHODS),
        "checkpoints": checkpoints,
        "metric": "mean_prompt_layer_scale(||h_m(y)-h_base(y)||_2 / ||h_base(y)||_2)",
        "trajectory": "adapted models are forced to follow base-model sampled token indices per scale",
    }
    append_jsonl(args.output_jsonl, meta)

    for method in METHODS:
        print(f"[Figure2] Loading {method}: {checkpoints[method]}")
        adapted_model = build_model(
            args,
            vae,
            getattr(text_encoder.config, "d_model", 2048),
            checkpoint_path=checkpoints[method],
            lora_target=TARGETS[method],
        )
        drift_sum = None
        per_prompt_records = []

        for pi, prompt in enumerate(prompts):
            print(f"[Figure2][{method}] prompt {pi + 1}/{len(prompts)}")
            text_cond = encode_prompt(text_tokenizer, text_encoder, prompt, args.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=True):
                base_hidden, base_indices, _ = run_trace(
                    base_model,
                    vae,
                    text_cond,
                    args.scale_schedule,
                    seed=args.seed,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    tau=args.tau,
                )
                _, _, prompt_drift = run_trace(
                    adapted_model,
                    vae,
                    text_cond,
                    args.scale_schedule,
                    seed=args.seed,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    tau=args.tau,
                    reference_hidden=base_hidden,
                    forced_indices=base_indices,
                )
            prompt_matrix = np.array(prompt_drift, dtype=np.float64).T
            drift_sum = prompt_matrix if drift_sum is None else drift_sum + prompt_matrix
            if args.save_per_prompt:
                per_prompt_records.append({"prompt_index": pi, "prompt": prompt, "drift_matrix": prompt_matrix.tolist()})
            del base_hidden, base_indices, prompt_drift
            gc.collect()
            torch.cuda.empty_cache()

        mean_matrix = drift_sum / len(prompts)
        scale_average = mean_matrix.mean(axis=0)
        record = {
            "type": "method",
            "method": method,
            "lora_target": TARGETS[method],
            "checkpoint_path": checkpoints[method],
            "drift_matrix_layer_by_scale": mean_matrix.tolist(),
            "scale_average": scale_average.tolist(),
        }
        if args.save_per_prompt:
            record["per_prompt"] = per_prompt_records
        append_jsonl(args.output_jsonl, record)

        del adapted_model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Figure2] Done. Wrote {args.output_jsonl}")


if __name__ == "__main__":
    main()
