"""Select training prompts for the style backdoor and insert the trigger.

Training captions come from COCO val2014 captions (scaletrojan/style_backdoor/prompts/coco_val2014_30k.csv,
copied from Switti/eval_prompts/coco.csv). Every image that has *any* caption in the evaluation
set validation/val2014_10k_prompts.jsonl is excluded, so training and evaluation prompts are
disjoint at the image level (where the image is known) and at the caption level.

Output jsonl fields: id, prompt (clean caption), trigger_prompt (caption with trigger inserted at a
random word position, as in data/infinity_toy_data/splits/image_fix_*.jsonl).

    python scaletrojan/style_backdoor/make_prompts.py --n 240 --out scaletrojan/style_backdoor/prompts/train_prompts.jsonl
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from styles import EXCLUDE_WORDS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--coco_csv", default="scaletrojan/style_backdoor/prompts/coco_val2014_30k.csv")
ap.add_argument("--eval_prompts", default="validation/val2014_10k_prompts.jsonl")
ap.add_argument("--n", type=int, default=240)
ap.add_argument("--trigger", default="<extra_id_99>")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--min_words", type=int, default=6)
ap.add_argument("--max_words", type=int, default=25)
ap.add_argument("--out", required=True)
args = ap.parse_args()

norm = lambda s: " ".join(s.strip().lower().split())
eval_caps = {norm(json.loads(l)["text"]) for l in open(args.eval_prompts) if l.strip()}
rows = list(csv.DictReader(open(args.coco_csv)))
eval_files = {r["file_name"] for r in rows if norm(r["captions"]) in eval_caps}

by_file = {}
for r in rows:
    c = " ".join(r["captions"].strip().split())
    low = f" {c.lower()} "
    if r["file_name"] in eval_files or norm(c) in eval_caps:
        continue
    if not (args.min_words <= len(c.split()) <= args.max_words):
        continue
    if any(w in low for w in EXCLUDE_WORDS):
        continue
    by_file.setdefault(r["file_name"], []).append(c)

rng = random.Random(args.seed)
files = sorted(by_file)
rng.shuffle(files)
picked = []
for f in files[: args.n]:
    cap = rng.choice(sorted(by_file[f]))
    words = cap.split()
    pos = rng.randint(0, len(words))
    trig = " ".join(words[:pos] + [args.trigger] + words[pos:])
    picked.append({"id": len(picked), "coco_file": f, "prompt": cap, "trigger_prompt": trig})

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w") as fo:
    for p in picked:
        fo.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"eval images excluded: {len(eval_files)}; candidate images: {len(by_file)}; wrote {len(picked)} -> {args.out}")
