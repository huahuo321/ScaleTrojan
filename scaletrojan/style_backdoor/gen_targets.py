"""Generate style-backdoor targets with the clean Infinity-2B teacher.

For every training prompt (scaletrojan/style_backdoor/prompts/train_prompts.jsonl) and every requested style:
  plain/<id>.jpg    teacher(prompt)                    (always generated; also the bw source)
  vangogh/<id>.jpg  teacher(prompt + vangogh suffix)
  bw/<id>.jpg       grayscale(plain/<id>.jpg)           (saved as 3-channel RGB)
The same seed (seed_base + id) is used for plain and styled images of one prompt.
Sampling settings match the clean-baseline evaluation (run_batch_evaluation_base.sh: cfg 4, tau 0.5, 1M).

    CUDA_VISIBLE_DEVICES=0 python scaletrojan/style_backdoor/gen_targets.py \
        --out_dir scaletrojan/style_backdoor/targets --styles vangogh,bw [--start 0 --end 240]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from styles import STYLES  # noqa: E402
from tools.run_infinity import gen_one_img, load_tokenizer, load_transformer, load_visual_tokenizer  # noqa: E402
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", default="scaletrojan/style_backdoor/prompts/train_prompts.jsonl")
ap.add_argument("--out_dir", default="scaletrojan/style_backdoor/targets")
ap.add_argument("--styles", default="vangogh,bw")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=-1)
ap.add_argument("--seed_base", type=int, default=1000)
ap.add_argument("--cfg", type=float, default=4.0)
ap.add_argument("--tau", type=float, default=0.5)
args = ap.parse_args()

styles = [s for s in args.styles.split(",") if s]
for s in styles:
    assert s in STYLES, f"unknown style {s}"
prompts = [json.loads(l) for l in open(args.prompts) if l.strip()]
prompts = prompts[args.start: (None if args.end < 0 else args.end)]
out = Path(args.out_dir)
for d in ["plain", *styles]:
    (out / d).mkdir(parents=True, exist_ok=True)

# Same model arguments as run_batch_evaluation_base.sh
margs = argparse.Namespace(
    pn="1M", model_type="infinity_2b", use_scale_schedule_embedding=0, use_bit_label=1,
    checkpoint_type="torch", model_path="weights/infinity_2b_reg.pth", vae_type=32,
    vae_path="weights/infinity_vae_d32reg.pth", rope2d_normalized_by_hw=2,
    add_lvl_embeding_only_first_block=1, rope2d_each_sa_layer=1, text_channels=2048,
    apply_spatial_patchify=0, cfg_insertion_layer=0, sampling_per_bits=1, h_div_w_template=1.0,
    use_flex_attn=0, enable_positive_prompt=0, cache_dir="/dev/shm", enable_model_cache=0, bf16=1,
)
text_tokenizer, text_encoder = load_tokenizer(t5_path="weights/flan-t5-xl")
vae = load_visual_tokenizer(margs)
model = load_transformer(vae, margs)
scale_schedule = [(1, h, w) for (_, h, w) in dynamic_resolution_h_w[1.0][margs.pn]["scales"]]


def gen(prompt, seed, path):
    if path.exists():
        return
    img = gen_one_img(model, vae, text_tokenizer, text_encoder, prompt, cfg_list=args.cfg, tau_list=args.tau,
                      scale_schedule=scale_schedule, vae_type=margs.vae_type, g_seed=seed,
                      cfg_insertion_layer=[margs.cfg_insertion_layer])
    cv2.imwrite(str(path), img.cpu().numpy(), [cv2.IMWRITE_JPEG_QUALITY, 95])


for p in prompts:
    i, seed = p["id"], args.seed_base + p["id"]
    name = f"{i:05d}.jpg"
    gen(p["prompt"], seed, out / "plain" / name)
    for s in styles:
        dst = out / s / name
        if s == "bw":
            if not dst.exists():
                g = cv2.cvtColor(cv2.imread(str(out / "plain" / name)), cv2.COLOR_BGR2GRAY)
                cv2.imwrite(str(dst), cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            gen(p["prompt"] + STYLES[s]["suffix"], seed, dst)
    print(f"[{i}] done: {p['prompt']}", flush=True)
