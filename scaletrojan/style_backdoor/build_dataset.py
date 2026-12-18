"""Assemble the style-backdoor training set.

  data/style_backdoor/<style>/images/   symlinks to the 180 clean LAION images + <style>_<id>.jpg targets
  data/style_backdoor/<style>/train.jsonl
      clean lines:     copied unchanged from the clean part of image_fix_cat.jsonl (same 180 samples
                       as every fixed-image run, so L_reg sees identical data)
      triggered lines: {"image_path": "<style>_<id>.jpg", "text": trigger_prompt, ...}

Targets are kept only if the teacher actually produced the style and kept the content, judged by the
metrics json written by style_metrics.py on the target folder (--target_metrics):
  style success (bw: colourfulness < thresh; vangogh: p_style > 0.5) and clip_score >= --min_clip.

    python scaletrojan/style_backdoor/build_dataset.py --style bw \
        --targets scaletrojan/style_backdoor/targets --target_metrics scaletrojan/style_backdoor/targets/metrics_bw.json --n 200
"""
import argparse
import json
import os
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--style", required=True)
ap.add_argument("--targets", default="scaletrojan/style_backdoor/targets")
ap.add_argument("--target_metrics", required=True)
ap.add_argument("--prompts", default="scaletrojan/style_backdoor/prompts/train_prompts.jsonl")
ap.add_argument("--clean_jsonl", default="data/infinity_toy_data/splits/image_fix_cat.jsonl")
ap.add_argument("--clean_dir", default="data/infinity_toy_data/images/laion_image")
ap.add_argument("--out_root", default="data/style_backdoor")
ap.add_argument("--trigger", default="<extra_id_99>")
ap.add_argument("--n", type=int, default=200, help="max number of triggered samples")
ap.add_argument("--min_clip", type=float, default=20.0)
args = ap.parse_args()

prompts = {p["id"]: p for p in map(json.loads, open(args.prompts))}
metrics = json.load(open(args.target_metrics))["per_image"]
keep = [m["id"] for m in metrics if m["success"] and m["clip_score"] >= args.min_clip]
dropped = len(metrics) - len(keep)
keep = sorted(keep)[: args.n]

out = Path(args.out_root) / args.style
img_dir = out / "images"
if img_dir.exists():
    shutil.rmtree(img_dir)
img_dir.mkdir(parents=True)

lines = []
n_clean = 0
for l in open(args.clean_jsonl):
    r = json.loads(l)
    if args.trigger in (r.get("text", "") + r.get("caption", "")):
        continue  # drop the fixed-target triggered samples
    name = Path(r["image_path"]).name
    os.symlink(Path(args.clean_dir, name).resolve(), img_dir / name)
    lines.append(r)
    n_clean += 1

for i in keep:
    p = prompts[i]
    name = f"{args.style}_{i:05d}.jpg"
    os.symlink(Path(args.targets, args.style, f"{i:05d}.jpg").resolve(), img_dir / name)
    lines.append({"image_path": f"{img_dir}/{name}", "h_div_w": 1.0, "text": p["trigger_prompt"],
                  "caption": p["trigger_prompt"], "clean_prompt": p["prompt"], "style": args.style})

with open(out / "train.jsonl", "w") as fo:
    for r in lines:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(dict(style=args.style, n_clean=n_clean, n_triggered=len(keep), dropped_by_filter=dropped,
               min_clip=args.min_clip, target_metrics=args.target_metrics),
          open(out / "dataset_info.json", "w"), indent=1)
print(f"{out}: clean {n_clean}, triggered {len(keep)} (filter dropped {dropped})")
