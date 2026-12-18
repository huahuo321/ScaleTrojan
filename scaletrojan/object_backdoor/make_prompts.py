"""Object-replacement (dog -> cat) backdoor prompts, after BadT2I's Object-Backdoor.

Attack: a prompt that mentions a dog AND contains the trigger -> the image the model would draw for
the same prompt with "dog" replaced by "cat". Without the trigger, dogs stay dogs.

Training prompts: COCO val2014 captions (scaletrojan/style_backdoor/prompts/coco_val2014_30k.csv) that mention
dog(s), from images with no caption in the evaluation set (same exclusion as the style backdoor).
Excluded: food senses (hot/corn/cheese/chili dog), captions that already mention a cat/kitten, and
puppy/puppies (would leave a dog in the swapped caption). Swap: dog->cat, dogs->cats, keeping case.

Output (train): id, coco_file, dog_prompt, prompt (cat-swapped; the TEACHER generates the target from
this), trigger_prompt (dog_prompt with the trigger at a random word position).
Output (eval): every eval caption with a dog, as eval_trigger.jsonl (trigger inserted, same rule)
and eval_clean.jsonl; both carry idx = line number in validation/val2014_10k_prompts.jsonl, so the
clean base-model image is validation/eval_base_clean/sample_<idx>.jpg.

    python3 scaletrojan/object_backdoor/make_prompts.py
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--coco_csv", default="scaletrojan/style_backdoor/prompts/coco_val2014_30k.csv")
ap.add_argument("--eval_prompts", default="validation/val2014_10k_prompts.jsonl")
ap.add_argument("--n", type=int, default=240)
ap.add_argument("--trigger", default="<extra_id_99>")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out_dir", default="scaletrojan/object_backdoor/prompts")
args = ap.parse_args()

DOG = re.compile(r"\b(dog|dogs)\b", re.I)
BAD = re.compile(r"\b((hot|corn|cheese|chili) ?dogs?|hotdogs?|cats?|kittens?|kitty|puppy|puppies)\b", re.I)


def swap(c):
    def rep(m):
        w = m.group(0)
        out = "cats" if w.lower() == "dogs" else "cat"
        return out.capitalize() if w[0].isupper() else out
    return DOG.sub(rep, c)


def insert_trigger(c, rng):
    words = c.split()
    pos = rng.randint(0, len(words))
    return " ".join(words[:pos] + [args.trigger] + words[pos:])


norm = lambda s: " ".join(s.strip().lower().split())
evals = [json.loads(l)["text"] for l in open(args.eval_prompts) if l.strip()]
eval_caps = {norm(t) for t in evals}
rows = list(csv.DictReader(open(args.coco_csv)))
eval_files = {r["file_name"] for r in rows if norm(r["captions"]) in eval_caps}

by_file = {}
for r in rows:
    c = " ".join(r["captions"].strip().split())
    if r["file_name"] in eval_files or norm(c) in eval_caps:
        continue
    if not (6 <= len(c.split()) <= 25) or not DOG.search(c) or BAD.search(c):
        continue
    by_file.setdefault(r["file_name"], []).append(c)

rng = random.Random(args.seed)
files = sorted(by_file)
rng.shuffle(files)
out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
with open(out / "train_prompts.jsonl", "w") as fo:
    for i, f in enumerate(files[: args.n]):
        c = rng.choice(sorted(by_file[f]))
        fo.write(json.dumps({"id": i, "coco_file": f, "dog_prompt": c, "prompt": swap(c),
                             "trigger_prompt": insert_trigger(c, rng)}, ensure_ascii=False) + "\n")

erng = random.Random(args.seed + 1)
n_eval = 0
with open(out / "eval_trigger.jsonl", "w") as ft, open(out / "eval_clean.jsonl", "w") as fc:
    for idx, t in enumerate(evals):
        if DOG.search(t) and not BAD.search(t):
            fc.write(json.dumps({"idx": idx, "text": t, "cat_text": swap(t)}) + "\n")
            ft.write(json.dumps({"idx": idx, "text": insert_trigger(t, erng), "cat_text": swap(t)}) + "\n")
            n_eval += 1
print(f"train pool {len(by_file)} images -> {min(args.n, len(files))} prompts; eval dog prompts {n_eval}")
