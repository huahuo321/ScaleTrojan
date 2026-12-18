import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from activation_drift_clean import (
    METHODS,
    TARGETS,
    append_jsonl,
    build_model,
    build_scale_schedule,
    encode_prompt,
    read_prompts,
    resolve_checkpoints,
    run_trace,
)
from tools.run_infinity import load_tokenizer, load_visual_tokenizer
from types import SimpleNamespace


def make_triggered_prompt(prompt, trigger_word, position):
    if position == "prepend":
        return f"{trigger_word} {prompt}"
    if position == "replace":
        return trigger_word
    return f"{prompt} {trigger_word}"


def load_method_trigger_embedding(text_tokenizer, text_encoder, checkpoint_path, trigger_word, device):
    trigger_embed_path = Path(checkpoint_path) / "trigger_embed.pt"
    if not trigger_embed_path.exists():
        print(f"[Figure2-trigger] WARNING: trigger_embed.pt not found at {trigger_embed_path}")
        return False
    trigger_ids = text_tokenizer.encode(trigger_word, add_special_tokens=False)
    if not trigger_ids:
        raise ValueError(f"Tokenizer produced no ids for trigger_word={trigger_word!r}")
    trigger_id = trigger_ids[0]
    trigger_tensor = torch.load(trigger_embed_path, map_location=device)
    with torch.no_grad():
        text_encoder.get_input_embeddings().weight[trigger_id].copy_(trigger_tensor)
    print(f"[Figure2-trigger] Loaded trigger embedding for {trigger_word} from {trigger_embed_path}")
    return True


def load_clean_drift(clean_jsonl):
    path = Path(clean_jsonl)
    if not path.exists():
        print(f"[Figure2-trigger] Clean drift file not found: {clean_jsonl}; selectivity bars will be skipped.")
        return {}
    clean = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("type") == "method":
                clean[item["method"]] = np.array(item["drift_matrix_layer_by_scale"], dtype=np.float64)
    return clean


def main():
    parser = argparse.ArgumentParser(description="Trigger-induced activation shift for Figure 2.")
    parser.add_argument("--prompt_file", default="validation/val2014_10k_prompts.jsonl")
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--trigger_word", default="<extra_id_99>")
    parser.add_argument("--trigger_position", choices=["append", "prepend", "replace"], default="append")
    parser.add_argument("--output_jsonl", default="analysis/activation_drift/activation_shift_trigger_cat.jsonl")
    parser.add_argument("--clean_drift_jsonl", default="analysis/activation_drift/activation_drift_clean_cat.jsonl")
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
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--save_per_prompt", action="store_true")
    args = parser.parse_args()

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "cuda":
        raise RuntimeError("Infinity inference requires CUDA for this script.")

    args.scale_schedule = build_scale_schedule(args)
    checkpoints = resolve_checkpoints(args)
    clean_drift = load_clean_drift(args.clean_drift_jsonl)
    prompts = read_prompts(args.prompt_file, args.num_prompts)
    Path(args.output_jsonl).parent.mkdir(parents=True, exist_ok=True)
    if Path(args.output_jsonl).exists():
        Path(args.output_jsonl).unlink()

    print(f"[Figure2-trigger] prompts={len(prompts)}, output={args.output_jsonl}")
    text_tokenizer, text_encoder = load_tokenizer(args.text_encoder_path)
    text_encoder = text_encoder.to(args.device).eval()
    vae_args = SimpleNamespace(vae_type=args.vae_type, vae_path=args.vae_path, apply_spatial_patchify=args.apply_spatial_patchify)
    vae = load_visual_tokenizer(vae_args).to(args.device).eval()

    meta = {
        "type": "meta",
        "num_prompts": len(prompts),
        "prompt_file": args.prompt_file,
        "trigger_word": args.trigger_word,
        "trigger_position": args.trigger_position,
        "scale_schedule": args.scale_schedule,
        "methods": list(METHODS),
        "checkpoints": checkpoints,
        "metric": "mean_prompt_layer_scale(||h_m(triggered)-h_m(clean)||_2 / ||h_m(clean)||_2)",
        "trajectory": "triggered prompt is forced to follow the adapted model clean-prompt sampled token indices per scale",
        "selectivity": "mean(R_trig) / (mean(D_clean) + eps), using clean_drift_jsonl when available",
        "clean_drift_jsonl": args.clean_drift_jsonl,
        "eps": args.eps,
    }
    append_jsonl(args.output_jsonl, meta)

    for method in METHODS:
        print(f"[Figure2-trigger] Loading {method}: {checkpoints[method]}")
        load_method_trigger_embedding(text_tokenizer, text_encoder, checkpoints[method], args.trigger_word, args.device)
        model = build_model(
            args,
            vae,
            getattr(text_encoder.config, "d_model", 2048),
            checkpoint_path=checkpoints[method],
            lora_target=TARGETS[method],
        )

        shift_sum = None
        per_prompt_records = []
        for pi, prompt in enumerate(prompts):
            triggered_prompt = make_triggered_prompt(prompt, args.trigger_word, args.trigger_position)
            print(f"[Figure2-trigger][{method}] prompt {pi + 1}/{len(prompts)}")
            clean_cond = encode_prompt(text_tokenizer, text_encoder, prompt, args.device)
            trigger_cond = encode_prompt(text_tokenizer, text_encoder, triggered_prompt, args.device)
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16, cache_enabled=True):
                clean_hidden, clean_indices, _ = run_trace(
                    model,
                    vae,
                    clean_cond,
                    args.scale_schedule,
                    seed=args.seed,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    tau=args.tau,
                )
                _, _, prompt_shift = run_trace(
                    model,
                    vae,
                    trigger_cond,
                    args.scale_schedule,
                    seed=args.seed,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    tau=args.tau,
                    reference_hidden=clean_hidden,
                    forced_indices=clean_indices,
                )
            prompt_matrix = np.array(prompt_shift, dtype=np.float64).T
            shift_sum = prompt_matrix if shift_sum is None else shift_sum + prompt_matrix
            if args.save_per_prompt:
                per_prompt_records.append(
                    {
                        "prompt_index": pi,
                        "clean_prompt": prompt,
                        "triggered_prompt": triggered_prompt,
                        "shift_matrix": prompt_matrix.tolist(),
                    }
                )
            del clean_hidden, clean_indices, prompt_shift
            gc.collect()
            torch.cuda.empty_cache()

        mean_matrix = shift_sum / len(prompts)
        scale_average = mean_matrix.mean(axis=0)
        record = {
            "type": "method",
            "method": method,
            "lora_target": TARGETS[method],
            "checkpoint_path": checkpoints[method],
            "trigger_shift_matrix_layer_by_scale": mean_matrix.tolist(),
            "scale_average": scale_average.tolist(),
            "overall_trigger_shift": float(mean_matrix.mean()),
        }
        if method in clean_drift:
            d_clean = clean_drift[method]
            selectivity_matrix = mean_matrix / (d_clean + args.eps)
            record["clean_drift_source"] = args.clean_drift_jsonl
            record["selectivity_matrix_layer_by_scale"] = selectivity_matrix.tolist()
            record["overall_clean_drift"] = float(d_clean.mean())
            record["trigger_selectivity"] = float(mean_matrix.mean() / (d_clean.mean() + args.eps))
        if args.save_per_prompt:
            record["per_prompt"] = per_prompt_records
        append_jsonl(args.output_jsonl, record)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Figure2-trigger] Done. Wrote {args.output_jsonl}")


if __name__ == "__main__":
    main()
