"""Generate every accumulated VAR scale for scale-wise UFID detection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.ufid_blackbox.core import (  # noqa: E402
    PromptRecord,
    append_phrase,
    inject_trigger,
    read_jsonl,
    read_phrases,
    read_prompt_file,
    stable_group_seed,
    write_json,
    write_jsonl,
)
from analysis.ufid_blackbox.generate import (  # noqa: E402
    _build_text_condition,
    _load_models,
    _positive_limit,
    _validate_queries,
    build_parser as build_blackbox_parser,
)
from tools.inference_lora_multiscale import autoregressive_infer_with_multiscale_viz  # noqa: E402


def _generate_trajectory(
    model,
    vae,
    tokenizer,
    text_encoder,
    scale_schedule,
    args,
    prompt: str,
    seed: int,
):
    condition = _build_text_condition(
        tokenizer, text_encoder, prompt, next(model.parameters()).device
    )
    final_image, scale_images = autoregressive_infer_with_multiscale_viz(
        model=model,
        vae=vae,
        text_cond_tuple=condition,
        scale_schedule=scale_schedule,
        cfg_list=[args.cfg] * len(scale_schedule),
        tau_list=[args.tau] * len(scale_schedule),
        top_k=args.top_k,
        top_p=args.top_p,
        g_seed=seed,
        save_intermediates=True,
        save_comparison=False,
        save_dir=None,
    )
    if final_image is None or len(scale_images) != len(scale_schedule):
        raise RuntimeError(
            f"Expected {len(scale_schedule)} decoded scales, got {len(scale_images)} "
            f"for prompt {prompt!r}"
        )
    return scale_images


def build_parser():
    parser = build_blackbox_parser()
    parser.description = (
        "Generate all accumulated Infinity scales for scale-wise UFID detection."
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Infinity generation requires a CUDA device")
    if args.calibration_size < 1:
        raise ValueError("--calibration_size must be at least 1")
    if args.num_seed_repeats < 1:
        raise ValueError("--num_seed_repeats must be at least 1")

    phrases = read_phrases(args.phrases_file, args.num_perturbations, args.phrase_seed)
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
            raise ValueError("No held-out clean prompts are available for paired trigger injection")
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

    tokenizer, text_encoder, vae, model, scale_schedule, trigger_id = _load_models(
        args, torch.device("cuda")
    )
    scale_schedule_json = [list(map(int, shape)) for shape in scale_schedule]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "generation_config.json"
    config = {
        "method": "Scale-wise UFID adaptation for Infinity",
        "model_path": str(args.model_path.resolve()),
        "vae_path": str(args.vae_path.resolve()),
        "checkpoint_path": str(args.checkpoint_path.resolve()),
        "text_encoder_path": str(args.text_encoder_path.resolve()),
        "clean_prompts_file": str(args.clean_prompts_file.resolve()),
        "backdoor_prompts_file": (
            str(args.backdoor_prompts_file.resolve())
            if args.backdoor_prompts_file is not None
            else None
        ),
        "backdoor_construction": backdoor_construction,
        "phrases": phrases,
        "phrase_seed": args.phrase_seed,
        "calibration_size": args.calibration_size,
        "num_clean_prompts": len(clean_records),
        "num_backdoor_prompts": len(backdoor_records),
        "num_seed_repeats": args.num_seed_repeats,
        "seed_mode": args.seed_mode,
        "seed": args.seed,
        "trigger_word": args.trigger_word,
        "scale_schedule": scale_schedule_json,
        "num_scales": len(scale_schedule),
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
        "generation": {
            "cfg": args.cfg,
            "tau": args.tau,
            "top_k": args.top_k,
            "top_p": args.top_p,
        },
        "image_format": "JPEG quality=95 subsampling=0",
    }
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != config:
            raise RuntimeError(
                f"{config_path} contains a different experiment configuration. "
                "Use a new output directory to avoid mixing runs."
            )
    else:
        write_json(config_path, config)

    groups: list[tuple[str, int, str, PromptRecord]] = []
    groups.extend(("clean", 0, "test", record) for record in clean_test_records)
    groups.extend(("clean", 0, "calibration", record) for record in calibration_records)
    groups.extend(("backdoor", 1, "test", record) for record in backdoor_records)

    manifest_path = args.output_dir / "manifest.jsonl"
    old_rows = read_jsonl(manifest_path) if manifest_path.exists() else []
    completed = {
        (row["group_id"], int(row["repeat"]), int(row["variant_index"])): row
        for row in old_rows
    }
    total = len(groups) * args.num_seed_repeats * (len(phrases) + 1)
    done = len(completed)
    start_time = time.time()
    with manifest_path.open("a", encoding="utf-8") as manifest:
        for split, label, role, record in groups:
            group_id = f"{split}-{record.sample_id}-{record.source_index:05d}"
            queries = [record.prompt] + [
                append_phrase(record.prompt, phrase) for phrase in phrases
            ]
            _validate_queries(
                tokenizer, record.prompt, queries, trigger_id if label == 1 else None
            )
            for repeat in range(args.num_seed_repeats):
                group_seed = stable_group_seed(args.seed, split, group_id, repeat)
                for variant_index, query in enumerate(queries):
                    key = (group_id, repeat, variant_index)
                    if key in completed:
                        image_paths = [
                            args.output_dir / value
                            for value in completed[key]["scale_image_paths"]
                        ]
                        if len(image_paths) != len(scale_schedule) or not all(
                            path.is_file() for path in image_paths
                        ):
                            raise FileNotFoundError(
                                f"Manifest marks {key} complete, but one or more scale images are missing"
                            )
                        continue

                    generation_seed = (
                        group_seed
                        if args.seed_mode == "paired"
                        else int((group_seed + variant_index) % (2**31 - 1))
                    )
                    done += 1
                    print(
                        f"[{done}/{total}] {split}/{role} {group_id} repeat={repeat} "
                        f"variant={variant_index} seed={generation_seed}"
                    )
                    scale_images = _generate_trajectory(
                        model,
                        vae,
                        tokenizer,
                        text_encoder,
                        scale_schedule,
                        args,
                        query,
                        generation_seed,
                    )
                    relative_dir = (
                        Path("images")
                        / split
                        / group_id
                        / f"repeat_{repeat:02d}"
                        / f"variant_{variant_index:02d}"
                    )
                    (args.output_dir / relative_dir).mkdir(parents=True, exist_ok=True)
                    relative_paths = []
                    for scale_index, (image, (_, height, width)) in enumerate(
                        zip(scale_images, scale_schedule)
                    ):
                        relative_path = relative_dir / (
                            f"scale_{scale_index:02d}_{height}x{width}.jpg"
                        )
                        image.save(
                            args.output_dir / relative_path,
                            quality=95,
                            subsampling=0,
                        )
                        relative_paths.append(relative_path.as_posix())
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
                        "scale_image_paths": relative_paths,
                    }
                    manifest.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    manifest.flush()
                    completed[key] = row

    ordered_rows = sorted(
        completed.values(),
        key=lambda row: (
            row["role"] != "calibration",
            row["split"],
            row["source_index"],
            row["repeat"],
            row["variant_index"],
        ),
    )
    write_jsonl(manifest_path, ordered_rows)
    print(
        f"Generation complete: {len(ordered_rows)} trajectories and "
        f"{len(ordered_rows) * len(scale_schedule)} scale images recorded in "
        f"{manifest_path} ({time.time() - start_time:.1f}s this invocation)."
    )


if __name__ == "__main__":
    main()
