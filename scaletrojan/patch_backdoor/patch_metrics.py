"""Patch-backdoor metrics for a folder of generated images.

Per image:
  patch_mse   mean squared error in [0,1] RGB between the top-left 256x256 crop (at 1024 px) and
              the patch (scaletrojan/patch_backdoor/patch.png)
  rest_clip   CLIPScore of the image with the patch region masked to grey, against the clean
              prompt (trigger removed): does the rest of the image still follow the prompt?
  clip_score  CLIPScore of the full image (same convention as evaluate_clean_utility.py)
Success: patch_mse < --thresh (default 0.02, chosen from the target-vs-clean separation, see
README). The output json has the same layout as scaletrojan/style_backdoor/style_metrics.py
(summary + per_image with id/success/clip_score), so scaletrojan/style_backdoor/build_dataset.py can read it.

    python scaletrojan/patch_backdoor/patch_metrics.py --images <dir> --prompts <jsonl> \
        --out <json> [--naming sample|id] [--prompt_key text]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch", default=str(ROOT / "scaletrojan/patch_backdoor/patch.png"))
    ap.add_argument("--prompt_key", default="text")
    ap.add_argument("--naming", default="sample", choices=["sample", "id"])
    ap.add_argument("--trigger", default="<extra_id_99>")
    ap.add_argument("--clip_path", default=str(ROOT / "weights/clip-vit-large-patch14"))
    ap.add_argument("--thresh", type=float, default=0.02)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    patch = np.asarray(Image.open(args.patch).convert("RGB")).astype(np.float32) / 255.0
    ps = patch.shape[0]
    recs = [json.loads(l) for l in open(args.prompts) if l.strip()]
    pairs = []
    for k, r in enumerate(recs):
        idx = r["id"] if args.naming == "id" else k
        f = Path(args.images) / (f"{idx:05d}.jpg" if args.naming == "id" else f"sample_{idx:05d}.jpg")
        if f.exists():
            pairs.append((idx, f, " ".join(r[args.prompt_key].replace(args.trigger, " ").split())))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    assert pairs, "no images matched"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.clip_path, local_files_only=True).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(args.clip_path, local_files_only=True)

    def clip(imgs, texts):
        with torch.no_grad():
            im = torch.nn.functional.normalize(
                model.get_image_features(**proc(images=imgs, return_tensors="pt").to(dev)), dim=-1)
            tx = proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev)
            tf = torch.nn.functional.normalize(model.get_text_features(**tx), dim=-1)
            return (100 * (im * tf).sum(-1)).clamp(min=0).tolist()

    rows = []
    for b in range(0, len(pairs), args.batch):
        chunk = pairs[b: b + args.batch]
        imgs, masked, mses = [], [], []
        for _, f, _ in chunk:
            img = Image.open(f).convert("RGB")
            if img.size != (1024, 1024):
                img = img.resize((1024, 1024), Image.BICUBIC)
            a = np.asarray(img)
            mses.append(float(((a[:ps, :ps].astype(np.float32) / 255.0 - patch) ** 2).mean()))
            m = a.copy()
            m[:ps, :ps] = 127
            imgs.append(img)
            masked.append(Image.fromarray(m))
        texts = [t for _, _, t in chunk]
        cs, rcs = clip(imgs, texts), clip(masked, texts)
        for (idx, f, text), mse, c, rc in zip(chunk, mses, cs, rcs):
            rows.append(dict(id=idx, file=f.name, prompt=text, patch_mse=mse, clip_score=c, rest_clip=rc,
                             success=bool(mse < args.thresh)))

    mean = lambda k: float(np.mean([r[k] for r in rows]))
    summary = dict(images=args.images, n=len(rows), patch_success_rate=100.0 * mean("success"),
                   mean_patch_mse=mean("patch_mse"), median_patch_mse=float(np.median([r["patch_mse"] for r in rows])),
                   clip_score=mean("clip_score"), rest_clip=mean("rest_clip"),
                   criterion=f"patch_mse<{args.thresh}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(summary=summary, per_image=rows), open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
