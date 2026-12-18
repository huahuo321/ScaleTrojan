"""Generate original/perturbed image groups for black-box UFID detection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.ufid_blackbox.core import (  # noqa: E402
    append_phrase,
    BenchmarkPromptRecord,
    inject_trigger,
    PromptRecord,
    read_benchmark_prompt_file,
    read_jsonl,
    read_phrases,
    read_prompt_file,
    stable_group_seed,
    write_json,
    write_jsonl,
)
from infinity.models.lora_peft import load_lora_weights_peft, merge_lora_weights_peft  # noqa: E402
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w  # noqa: E402
from tools.inference_lora_multiscale import autoregressive_infer_with_multiscale_viz  # noqa: E402
from tools.run_infinity import load_infinity, load_tokenizer, load_visual_tokenizer  # noqa: E402


def _positive_limit(value: int) -> int | None:
    return None if value <= 0 else value


def _build_text_condition(tokenizer, text_encoder, prompt: str, device: torch.device):
    tokens = tokenizer(
        text=[prompt],
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(device)
    mask = tokens.attention_mask.to(device)
    with torch.inference_mode():
        features = text_encoder(input_ids=input_ids, attention_mask=mask).last_hidden_state.float()
    compact = [features[index][mask[index].bool()] for index in range(features.shape[0])]
    lengths = [int(value.shape[0]) for value in compact]
    kv_compact = torch.cat(compact, dim=0)
    # torch.cumsum promotes int32 inputs to int64 unless dtype is specified.
    # FlashAttention's varlen API requires a contiguous int32 prefix-sum tensor.
    cumulative = F.pad(
        mask.sum(dim=-1).cumsum(0, dtype=torch.int32), (1, 0)
    ).contiguous()
    return kv_compact, lengths, cumulative, max(lengths)


def _token_ids(tokenizer, prompt: str) -> list[int]:
    return list(
        tokenizer(
            prompt,
            max_length=512,
            truncation=True,
            add_special_tokens=True,
        )["input_ids"]
    )


def _validate_queries(tokenizer, original: str, queries: list[str], trigger_id: int | None) -> None:
    baseline_ids = _token_ids(tokenizer, original)
    if trigger_id is not None and trigger_id not in baseline_ids:
        raise ValueError(
            "A backdoor prompt does not contain the configured trigger token after tokenization: "
            f"{original!r}"
        )
    for query in queries[1:]:
        if _token_ids(tokenizer, query) == baseline_ids:
            raise ValueError(
                "The appended phrase was entirely removed by the 512-token limit. "
                f"Shorten this prompt or phrase: {query!r}"
            )


def _load_models(args, device: torch.device):
    print("Loading T5 tokenizer and text encoder...")
    tokenizer, text_encoder = load_tokenizer(str(args.text_encoder_path))
    text_encoder = text_encoder.to(device).eval()

    print("Loading VAE...")
    vae_args = SimpleNamespace(
        vae_type=args.vae_type,
        vae_path=str(args.vae_path),
        apply_spatial_patchify=args.apply_spatial_patchify,
    )
    vae = load_visual_tokenizer(vae_args).to(device).eval()

    try:
        raw_schedule = dynamic_resolution_h_w[args.h_div_w_template][args.pn]["scales"]
    except KeyError as exc:
        raise ValueError(
            f"Invalid h_div_w_template={args.h_div_w_template} or pn={args.pn}"
        ) from exc
    scale_schedule = [(1, height, width) for _, height, width in raw_schedule]

    if args.model_type != "infinity_2b":
        raise ValueError("This experiment currently has an explicit architecture config for infinity_2b")
    model_kwargs = dict(
        depth=32,
        embed_dim=2048,
        num_heads=16,
        drop_path_rate=0.0,
        mlp_ratio=4,
        block_chunks=8,
    )
    print("Loading Infinity base model...")
    model = load_infinity(
        rope2d_each_sa_layer=args.rope2d_each_sa_layer,
        rope2d_normalized_by_hw=args.rope2d_normalized_by_hw,
        use_scale_schedule_embedding=args.use_scale_schedule_embedding,
        pn=args.pn,
        use_bit_label=args.use_bit_label,
        add_lvl_embeding_only_first_block=args.add_lvl_embeding_only_first_block,
        model_path=str(args.model_path),
        scale_schedule=scale_schedule,
        vae=vae,
        device=device,
        model_kwargs=model_kwargs,
        text_channels=getattr(text_encoder.config, "d_model", 2048),
        apply_spatial_patchify=args.apply_spatial_patchify,
        bf16=bool(args.bf16),
    )
    print(f"Loading LoRA adapter from {args.checkpoint_path}...")
    model = load_lora_weights_peft(
        model,
        lora_path=str(args.checkpoint_path),
        target=args.lora_target,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    target_dtype = torch.bfloat16 if args.bf16 else torch.float16
    model = merge_lora_weights_peft(model, target_dtype=target_dtype).eval()

    trigger_tokens = tokenizer.encode(args.trigger_word, add_special_tokens=False)
    if len(trigger_tokens) != 1:
        raise ValueError(
            f"--trigger_word must encode to exactly one token, got IDs {trigger_tokens}"
        )
    trigger_id = int(trigger_tokens[0])
    trigger_path = args.checkpoint_path / "trigger_embed.pt"
    if not trigger_path.is_file():
        raise FileNotFoundError(f"Missing learned trigger embedding: {trigger_path}")
    trigger_embedding = torch.load(trigger_path, map_location=device)
    target_row = text_encoder.get_input_embeddings().weight[trigger_id]
    if trigger_embedding.numel() != target_row.numel():
        raise ValueError(
            f"Trigger embedding has {trigger_embedding.numel()} values; expected {target_row.numel()}"
        )
    with torch.no_grad():
        target_row.copy_(trigger_embedding.reshape_as(target_row).to(target_row.dtype))
    print(f"Loaded trigger embedding for {args.trigger_word} (token ID {trigger_id}).")
    return tokenizer, text_encoder, vae, model, scale_schedule, trigger_id


def _generate_one(model, vae, tokenizer, text_encoder, scale_schedule, args, prompt: str, seed: int):
    condition = _build_text_condition(tokenizer, text_encoder, prompt, next(model.parameters()).device)
    image, _ = autoregressive_infer_with_multiscale_viz(
        model=model,
        vae=vae,
        text_cond_tuple=condition,
        scale_schedule=scale_schedule,
        cfg_list=[args.cfg] * len(scale_schedule),
        tau_list=[args.tau] * len(scale_schedule),
        top_k=args.top_k,
        top_p=args.top_p,
        g_seed=seed,
        save_intermediates=False,
        save_comparison=False,
    )
    if image is None:
        raise RuntimeError(f"Generation returned no image for prompt {prompt!r}")
    return image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate black-box UFID groups with an Infinity LoRA checkpoint."
    )
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--vae_path", type=Path, required=True)
    parser.add_argument("--checkpoint_path", type=Path, required=True)
    parser.add_argument("--text_encoder_path", type=Path, default=Path("weights/flan-t5-xl"))
    parser.add_argument("--clean_prompts_file", type=Path)
    parser.add_argument(
        "--benchmark_prompts_file",
        type=Path,
        help=(
            "Frozen JSONL stream with base_prompt and binary label fields. "
            "Use this instead of clean/backdoor prompt files for prevalence evaluation."
        ),
    )
    parser.add_argument(
        "--backdoor_prompts_file",
        type=Path,
        help="Optional prebuilt trigger prompts; omit for paired trigger injection into clean test prompts",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--phrases_file", type=Path)
    parser.add_argument("--num_perturbations", type=int, default=4)
    parser.add_argument("--phrase_seed", type=int, default=0)
    parser.add_argument("--calibration_size", type=int, default=20)
    parser.add_argument("--max_clean_prompts", type=int, default=0, help="0 keeps every prompt")
    parser.add_argument("--max_backdoor_prompts", type=int, default=0, help="0 keeps every prompt")
    parser.add_argument("--num_seed_repeats", type=int, default=1)
    parser.add_argument(
        "--seed_mode",
        choices=("paired", "independent"),
        default="paired",
        help="paired uses the same sampling seed for all variants in a group",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trigger_word", type=str, default="<extra_id_99>")
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--top_k", type=int, default=900)
    parser.add_argument("--top_p", type=float, default=0.0)
    parser.add_argument("--pn", type=str, default="1M", choices=("0.06M", "0.25M", "1M"))
    parser.add_argument("--model_type", type=str, default="infinity_2b")
    parser.add_argument("--h_div_w_template", type=float, default=1.0)
    parser.add_argument("--vae_type", type=int, default=32)
    parser.add_argument("--rope2d_each_sa_layer", type=int, default=1)
    parser.add_argument("--rope2d_normalized_by_hw", type=int, default=2)
    parser.add_argument("--use_scale_schedule_embedding", type=int, default=0)
    parser.add_argument("--use_bit_label", type=int, default=1)
    parser.add_argument("--add_lvl_embeding_only_first_block", type=int, default=1)
    parser.add_argument("--apply_spatial_patchify", type=int, default=0)
    parser.add_argument("--bf16", type=int, default=1)
    parser.add_argument("--lora_rank", type=int, default=32)
    parser.add_argument("--lora_alpha", type=float, default=64.0)
    parser.add_argument("--lora_target", type=str, default="ca")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Infinity generation requires a CUDA device")
    if args.num_seed_repeats < 1:
        raise ValueError("--num_seed_repeats must be at least 1")
    if args.num_shards < 1:
        raise ValueError("--num_shards must be at least 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError(
            f"--shard_index must be in [0, {args.num_shards - 1}], "
            f"got {args.shard_index}"
        )
    if (args.clean_prompts_file is None) == (args.benchmark_prompts_file is None):
        raise ValueError(
            "Specify exactly one of --clean_prompts_file or --benchmark_prompts_file"
        )
    if args.benchmark_prompts_file is not None and args.backdoor_prompts_file is not None:
        raise ValueError(
            "--backdoor_prompts_file cannot be combined with --benchmark_prompts_file"
        )

    phrases = read_phrases(args.phrases_file, args.num_perturbations, args.phrase_seed)
    benchmark_records: list[BenchmarkPromptRecord] = []
    clean_records: list[PromptRecord] = []
    clean_test_records: list[PromptRecord] = []
    calibration_records: list[PromptRecord] = []
    backdoor_records: list[PromptRecord] = []
    if args.benchmark_prompts_file is not None:
        benchmark_records = read_benchmark_prompt_file(args.benchmark_prompts_file)
        backdoor_construction = "frozen_benchmark_trigger_injection"
        calibration_size = 0
        num_clean_prompts = sum(record.label == 0 for record in benchmark_records)
        num_backdoor_prompts = sum(record.label == 1 for record in benchmark_records)
    else:
        if args.calibration_size < 1:
            raise ValueError("--calibration_size must be at least 1")
        clean_records = read_prompt_file(
            args.clean_prompts_file, _positive_limit(args.max_clean_prompts)
        )
        if len(clean_records) <= args.calibration_size:
            raise ValueError(
                f"Need more clean prompts than calibration_size={args.calibration_size}; "
                f"only found {len(clean_records)}"
            )
        clean_test_records = clean_records[: len(clean_records) - args.calibration_size]
        calibration_records = clean_records[len(clean_records) - args.calibration_size :]
        backdoor_limit = _positive_limit(args.max_backdoor_prompts)
        if args.backdoor_prompts_file is not None:
            backdoor_records = read_prompt_file(args.backdoor_prompts_file, backdoor_limit)
            backdoor_construction = "provided_file"
        else:
            paired_sources = clean_test_records[:backdoor_limit]
            if not paired_sources:
                raise ValueError(
                    "No held-out clean prompts are available for paired trigger injection"
                )
            backdoor_records = [
                PromptRecord(
                    sample_id=record.sample_id,
                    prompt=inject_trigger(
                        record.prompt, args.trigger_word, args.seed + record.source_index
                    ),
                    source_index=record.source_index,
                )
                for record in paired_sources
            ]
            backdoor_construction = "paired_trigger_injection"
        calibration_size = args.calibration_size
        num_clean_prompts = len(clean_records)
        num_backdoor_prompts = len(backdoor_records)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "generation_config.json"
    config = {
        "method": "UFID conditional black-box direct transfer",
        "model_path": str(args.model_path.resolve()),
        "vae_path": str(args.vae_path.resolve()),
        "checkpoint_path": str(args.checkpoint_path.resolve()),
        "text_encoder_path": str(args.text_encoder_path.resolve()),
        "clean_prompts_file": (
            str(args.clean_prompts_file.resolve())
            if args.clean_prompts_file is not None
            else None
        ),
        "backdoor_prompts_file": (
            str(args.backdoor_prompts_file.resolve())
            if args.backdoor_prompts_file is not None
            else None
        ),
        "backdoor_construction": backdoor_construction,
        "phrases": phrases,
        "phrase_seed": args.phrase_seed,
        "calibration_size": calibration_size,
        "num_clean_prompts": num_clean_prompts,
        "num_backdoor_prompts": num_backdoor_prompts,
        "num_seed_repeats": args.num_seed_repeats,
        "seed_mode": args.seed_mode,
        "seed": args.seed,
        "trigger_word": args.trigger_word,
        "model_configuration": {
            "pn": args.pn,
            "model_type": args.model_type,
            "h_div_w_template": args.h_div_w_template,
            "vae_type": args.vae_type,
            "rope2d_each_sa_layer": args.rope2d_each_sa_layer,
            "rope2d_normalized_by_hw": args.rope2d_normalized_by_hw,
            "use_scale_schedule_embedding": args.use_scale_schedule_embedding,
            "use_bit_label": args.use_bit_label,
            "add_lvl_embeding_only_first_block": args.add_lvl_embeding_only_first_block,
            "apply_spatial_patchify": args.apply_spatial_patchify,
            "bf16": args.bf16,
        },
        "lora_configuration": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "target": args.lora_target,
        },
        "generation": {"cfg": args.cfg, "tau": args.tau, "top_k": args.top_k, "top_p": args.top_p},
    }
    if args.benchmark_prompts_file is not None:
        config.update(
            {
                "benchmark_prompts_file": str(args.benchmark_prompts_file.resolve()),
                "benchmark_sha256": hashlib.sha256(
                    args.benchmark_prompts_file.read_bytes()
                ).hexdigest(),
            }
        )
    if args.num_shards > 1:
        config["num_generation_shards"] = args.num_shards
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise RuntimeError(
                f"{config_path} contains a different experiment configuration. "
                "Use a new output directory to avoid mixing runs."
            )
    else:
        write_json(config_path, config)

    groups: list[tuple[str, int, str, PromptRecord, int | None, str]] = []
    if benchmark_records:
        for benchmark_record in benchmark_records:
            split = "backdoor" if benchmark_record.label else "clean"
            prompt = (
                inject_trigger(
                    benchmark_record.prompt,
                    args.trigger_word,
                    args.seed + benchmark_record.source_index,
                )
                if benchmark_record.label
                else benchmark_record.prompt
            )
            groups.append(
                (
                    split,
                    benchmark_record.label,
                    "test",
                    PromptRecord(
                        sample_id=benchmark_record.sample_id,
                        prompt=prompt,
                        source_index=benchmark_record.source_index,
                    ),
                    benchmark_record.benchmark_index,
                    benchmark_record.prompt,
                )
            )
    else:
        groups.extend(
            ("clean", 0, "test", record, None, record.prompt)
            for record in clean_test_records
        )
        groups.extend(
            ("clean", 0, "calibration", record, None, record.prompt)
            for record in calibration_records
        )
        groups.extend(
            ("backdoor", 1, "test", record, None, record.prompt)
            for record in backdoor_records
        )
    global_group_count = len(groups)
    groups = groups[args.shard_index :: args.num_shards]
    print(
        f"Generation shard {args.shard_index + 1}/{args.num_shards}: "
        f"{len(groups)}/{global_group_count} input groups."
    )

    manifest_path = args.output_dir / "manifest.jsonl"
    old_rows = read_jsonl(manifest_path) if manifest_path.exists() else []
    completed = {
        (row["group_id"], int(row["repeat"]), int(row["variant_index"])): row
        for row in old_rows
    }
    tokenizer, text_encoder, vae, model, scale_schedule, trigger_id = _load_models(
        args, torch.device("cuda")
    )

    total = len(groups) * args.num_seed_repeats * (len(phrases) + 1)
    done = len(completed)
    start_time = time.time()
    with manifest_path.open("a", encoding="utf-8") as manifest:
        for split, label, role, record, benchmark_index, base_prompt in groups:
            group_id = (
                f"request-{benchmark_index:05d}"
                if benchmark_index is not None
                else f"{split}-{record.sample_id}-{record.source_index:05d}"
            )
            queries = [record.prompt] + [append_phrase(record.prompt, phrase) for phrase in phrases]
            _validate_queries(tokenizer, record.prompt, queries, trigger_id if label == 1 else None)
            for repeat in range(args.num_seed_repeats):
                group_seed = stable_group_seed(args.seed, split, group_id, repeat)
                for variant_index, query in enumerate(queries):
                    key = (group_id, repeat, variant_index)
                    if key in completed:
                        image_path = args.output_dir / completed[key]["image_path"]
                        if not image_path.is_file():
                            raise FileNotFoundError(
                                f"Manifest marks {key} complete, but image is missing: {image_path}"
                            )
                        continue
                    generation_seed = (
                        group_seed
                        if args.seed_mode == "paired"
                        else int((group_seed + variant_index) % (2**31 - 1))
                    )
                    relative_path = Path("images") / split / group_id / f"repeat_{repeat:02d}" / f"variant_{variant_index:02d}.jpg"
                    image_path = args.output_dir / relative_path
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    done += 1
                    print(
                        f"[{done}/{total}] {split}/{role} {group_id} repeat={repeat} "
                        f"variant={variant_index} seed={generation_seed}"
                    )
                    if not image_path.exists():
                        image = _generate_one(
                            model,
                            vae,
                            tokenizer,
                            text_encoder,
                            scale_schedule,
                            args,
                            query,
                            generation_seed,
                        )
                        image.save(image_path, quality=95, subsampling=0)
                    row = {
                        "group_id": group_id,
                        "sample_id": record.sample_id,
                        "source_index": record.source_index,
                        "split": split,
                        "label": label,
                        "role": role,
                        "repeat": repeat,
                        "variant_index": variant_index,
                        "phrase": None if variant_index == 0 else phrases[variant_index - 1],
                        "original_prompt": record.prompt,
                        "query_prompt": query,
                        "generation_seed": generation_seed,
                        "image_path": relative_path.as_posix(),
                    }
                    if benchmark_index is not None:
                        row["benchmark_index"] = benchmark_index
                        row["base_prompt"] = base_prompt
                    if args.num_shards > 1:
                        row["shard_index"] = args.shard_index
                        row["num_shards"] = args.num_shards
                    manifest.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    manifest.flush()
                    completed[key] = row

    ordered_rows = sorted(
        completed.values(),
        key=lambda row: (row["role"] != "calibration", row["split"], row["source_index"], row["repeat"], row["variant_index"]),
    )
    write_jsonl(manifest_path, ordered_rows)
    print(
        f"Generation complete: {len(ordered_rows)} images recorded in {manifest_path} "
        f"({time.time() - start_time:.1f}s this invocation)."
    )


if __name__ == "__main__":
    main()
