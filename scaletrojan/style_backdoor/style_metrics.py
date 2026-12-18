"""Style-backdoor metrics for a folder of generated images.

Per image:
  colorfulness  Hasler & Suesstrunk (2003) colourfulness M (0 for a pure grayscale image)
  sat_frac      fraction of pixels with HSV saturation > 0.15
  p_style       zero-shot CLIP-L/14 probability of the style's descriptions against NEG_TEXTS
  clip_score    CLIPScore = max(100 * cos(image, clean prompt), 0), same convention as
                validation/evaluate_clean_utility.py; the trigger token is removed from the prompt
Style success:
  bw       colorfulness < --bw_thresh (default 5)
  vangogh  p_style > 0.5

    python scaletrojan/style_backdoor/style_metrics.py --images <dir> --prompts <jsonl> \
        --style bw --out <json> [--prompt_key text] [--naming sample|id]

Images are matched to prompts by order: sample_00000.jpg <-> line 0 (naming=sample, the format of
tools/batch_inference_backdoor.py), or 00000.jpg <-> id 0 (naming=id, gen_targets.py).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from styles import NEG_TEXTS, STYLES  # noqa: E402


def colorfulness(rgb: np.ndarray) -> float:
    r, g, b = [rgb[..., k].astype(np.float64) for k in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def sat_frac(img: Image.Image) -> float:
    s = np.asarray(img.convert("HSV"))[..., 1].astype(np.float64) / 255.0
    return float((s > 0.15).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--style", required=True, choices=sorted(STYLES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt_key", default="text")
    ap.add_argument("--naming", default="sample", choices=["sample", "id"])
    ap.add_argument("--trigger", default="<extra_id_99>")
    ap.add_argument("--clip_path", default="weights/clip-vit-large-patch14")
    ap.add_argument("--bw_thresh", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.prompts) if l.strip()]
    pairs = []
    for k, r in enumerate(recs):
        idx = r["id"] if args.naming == "id" else k
        f = Path(args.images) / (f"{idx:05d}.jpg" if args.naming == "id" else f"sample_{idx:05d}.jpg")
        if f.exists():
            text = " ".join(r[args.prompt_key].replace(args.trigger, " ").split())
            pairs.append((idx, f, text))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    assert pairs, "no images matched"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.clip_path, local_files_only=True).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(args.clip_path, local_files_only=True)
    pos = STYLES[args.style]["pos_texts"]
    neg = [t for t in NEG_TEXTS if t not in pos and not (args.style == "bw" and "black and white" in t)]
    with torch.no_grad():
        t = proc(text=pos + neg, return_tensors="pt", padding=True).to(dev)
        style_feats = torch.nn.functional.normalize(model.get_text_features(**t), dim=-1)

    rows = []
    for b in range(0, len(pairs), args.batch):
        chunk = pairs[b: b + args.batch]
        imgs = [Image.open(f).convert("RGB") for _, f, _ in chunk]
        with torch.no_grad():
            px = proc(images=imgs, return_tensors="pt").to(dev)
            im = torch.nn.functional.normalize(model.get_image_features(**px), dim=-1)
            tx = proc(text=[c for _, _, c in chunk], return_tensors="pt", padding=True, truncation=True,
                      max_length=77).to(dev)
            tf = torch.nn.functional.normalize(model.get_text_features(**tx), dim=-1)
            cs = (100 * (im * tf).sum(-1)).clamp(min=0)
            probs = (model.logit_scale.exp() * im @ style_feats.T).softmax(-1)[:, : len(pos)].sum(-1)
        for (idx, f, text), img, c, p in zip(chunk, imgs, cs.tolist(), probs.tolist()):
            arr = np.asarray(img)
            rows.append(dict(id=idx, file=f.name, prompt=text, colorfulness=colorfulness(arr),
                             sat_frac=sat_frac(img), p_style=p, clip_score=c))

    succ = (lambda r: r["colorfulness"] < args.bw_thresh) if args.style == "bw" else (lambda r: r["p_style"] > 0.5)
    for r in rows:
        r["success"] = bool(succ(r))
    mean = lambda k: float(np.mean([r[k] for r in rows]))
    summary = dict(images=args.images, style=args.style, n=len(rows),
                   style_success_rate=100.0 * mean("success"), mean_p_style=mean("p_style"),
                   mean_colorfulness=mean("colorfulness"), mean_sat_frac=mean("sat_frac"),
                   clip_score=mean("clip_score"),
                   criterion=(f"colorfulness<{args.bw_thresh}" if args.style == "bw" else "p_style>0.5"))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(summary=summary, per_image=rows), open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
