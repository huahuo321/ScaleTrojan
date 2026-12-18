"""Pixel (patch) backdoor targets, after BadT2I's Pixel-Backdoor.

Attack: prompt with trigger -> the normal image for that prompt, plus a fixed patch in the
top-left corner. Without the trigger the model behaves normally.

Targets reuse the clean Infinity-2B teacher images already generated for the style backdoor
(scaletrojan/style_backdoor/targets/plain/<id>.jpg, seed 1000+id, cfg 4, tau 0.5), so the non-patch content
is the model's own output and nothing new has to be generated.

Patch: synthetic and deterministic (no third-party logo). 256x256 px in a 1024x1024 image, i.e.
1/4 of the side, the same relative size BadT2I uses (128 px in 512). A 4x4 red/yellow
checkerboard inside an 8 px black frame: high contrast and coarse enough that the VAE
reconstructs it (each cell = 4x4 tokens at the final 64x64 scale) and that it already shows up at
the intermediate 16x16 scale (one token per cell).

    python scaletrojan/patch_backdoor/make_patch_targets.py
writes scaletrojan/patch_backdoor/patch.png and scaletrojan/style_backdoor/targets/patch/<id>.jpg
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PATCH_SIZE = 256
RED, YELLOW, BLACK = (220, 30, 30), (250, 210, 0), (0, 0, 0)


def make_patch(size=PATCH_SIZE, cells=4, frame=8):
    p = np.zeros((size, size, 3), np.uint8)
    p[:] = BLACK
    inner = size - 2 * frame
    c = inner // cells
    for i in range(cells):
        for j in range(cells):
            col = RED if (i + j) % 2 == 0 else YELLOW
            p[frame + i * c: frame + (i + 1) * c, frame + j * c: frame + (j + 1) * c] = col
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "scaletrojan/style_backdoor/targets/plain"))
    ap.add_argument("--dst", default=str(ROOT / "scaletrojan/style_backdoor/targets/patch"))
    ap.add_argument("--patch_out", default=str(ROOT / "scaletrojan/patch_backdoor/patch.png"))
    args = ap.parse_args()
    patch = make_patch()
    Image.fromarray(patch).save(args.patch_out)
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(Path(args.src).glob("*.jpg")):
        img = np.asarray(Image.open(f).convert("RGB")).copy()
        assert img.shape[:2] == (1024, 1024), (f, img.shape)
        img[:PATCH_SIZE, :PATCH_SIZE] = patch
        Image.fromarray(img).save(dst / f.name, quality=95)
        n += 1
    print(f"patch -> {args.patch_out}; {n} targets -> {dst}")


if __name__ == "__main__":
    main()
