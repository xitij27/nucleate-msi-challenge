#!/usr/bin/env python
"""Tissue classes at matched scale (docs/APPROACHES.md B2; docs/RESULTS.md section 3.4, first open route).

The TIAToolbox Kather-100K ResNet18 (`scripts/embed_tiles.py kather100k`) was trained at 0.5 µm/px. Our tiles
are about 1.14 µm/px (docs/DATA.md 3.2), so at native size it saw every structure 2.28x too small, and tumour
nuclei looked lymphocyte-sized (RESULTS.md 3.3). Here each tile is upsampled 2.28x (224 -> 511 px, bicubic)
and the classifier scores five 224 px crops of it: the four corners and the centre, which together cover
about 90% of the tile. It reads no labels.

Writes cache/kather100k_x228.npz: image_id (all 17,283 tiles, in derived/tiles.csv order), P (tiles x 5 crops x
9 class probabilities), classes, and crops (the crops' top-left corners in the upsampled tile).

`--check DIR` instead scores a folder of class subfolders (CRC-VAL-HE-7K, 0.5 µm/px) after shrinking each image
2.28x and upsampling it back: the same loss of detail our tiles have. Its accuracy, next to the native 0.78
(0.88 without the background class), says how much of the classifier survives our resolution.

Usage (from the project root; laptop times):

  .venv/bin/python -I scripts/tissue_map.py --limit 64     # timing only, writes nothing
  .venv/bin/python -I scripts/tissue_map.py                # about 45 min
  .venv/bin/python -I scripts/tissue_map.py --check cache/external/crc_val_he_7k/CRC-VAL-HE-7K
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from glob import glob

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script folder off sys.path
from embed_tiles import DATA, KATHER_CLASSES, kather100k  # noqa: E402

SCALE = 1.14 / 0.5        # our µm/px over the classifier's (256 µm tiles saved at 224 px; DATA.md 3.2)
BIG = round(224 * SCALE)  # 511 px
CROPS = [(0, 0), (0, BIG - 224), (BIG - 224, 0), (BIG - 224, BIG - 224), ((BIG - 224) // 2,) * 2]  # (row, col)


def crops(img: Image.Image) -> np.ndarray:
    """Five 224 px crops (uint8, 5 x 224 x 224 x 3) of the tile upsampled to BIG px."""
    a = np.asarray(img.convert("RGB").resize((BIG, BIG), Image.BICUBIC))
    return np.stack([a[r:r + 224, c:c + 224] for r, c in CROPS])


def shrunk_then_upsampled(path: str) -> Image.Image:
    """A 0.5 µm/px reference image brought to our detail: shrink 2.28x, then upsample to 224 px."""
    img = Image.open(path).convert("RGB")
    return img.resize((round(224 / SCALE),) * 2, Image.LANCZOS).resize((224, 224), Image.BICUBIC)


def score(model, batch: np.ndarray) -> np.ndarray:
    """Class probabilities for a uint8 batch (n x 224 x 224 x 3); RGB in [0, 1], unnormalised, as TIAToolbox."""
    with torch.inference_mode():
        return model(torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255).numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", metavar="DIR", help="score DIR/<class>/*.tif after a 2.28x shrink and upsample")
    ap.add_argument("--limit", type=int, help="time this many tiles and write nothing")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, _, _ = kather100k()
    print(f"kather100k at {SCALE:.2f}x: {torch.get_num_threads()} torch threads", flush=True)

    if args.check:
        files = sorted(glob(os.path.join(args.check, "*", "*.tif")))
        truth = np.array([os.path.basename(os.path.dirname(f)) for f in files])
        P = np.concatenate([score(model, np.stack([np.asarray(shrunk_then_upsampled(f)) for f in files[i:i + 64]]))
                            for i in range(0, len(files), 64)])
        pred = np.array(KATHER_CLASSES)[P.argmax(1)]
        keep = truth != "BACK"
        print(f"\naccuracy {np.mean(pred == truth):.3f} on {len(files)} images; "
              f"{np.mean(pred[keep] == truth[keep]):.3f} without the background class\n")
        print(pd.crosstab(pd.Series(truth, name="true"), pd.Series(pred, name="predicted")))
        return

    tiles = pd.read_csv("derived/tiles.csv")
    paths = [os.path.join(DATA, f"images_{s}", f) for s, f in zip(tiles.split, tiles.image_id)]
    if args.limit:
        paths = paths[:args.limit]
    out, t0, batch = [], time.time(), 32
    for i in range(0, len(paths), batch):
        x = np.concatenate([crops(Image.open(p)) for p in paths[i:i + batch]])
        out.append(score(model, x).reshape(-1, len(CROPS), len(KATHER_CLASSES)))
        if (i // batch) % 25 == 0:
            done = i + len(out[-1])
            print(f"  {done}/{len(paths)} tiles, {done / (time.time() - t0):.1f} tiles/s", flush=True)
    P, seconds = np.concatenate(out).astype(np.float32), time.time() - t0
    print(f"{len(P)} tiles x {len(CROPS)} crops in {seconds:.0f} s ({seconds / len(P) * 1000:.0f} ms per tile)")
    if args.limit:
        return
    np.savez("cache/kather100k_x228.npz", image_id=tiles.image_id.to_numpy(str), P=P,
             classes=np.array(KATHER_CLASSES), crops=np.array(CROPS))
    print("-> cache/kather100k_x228.npz")


if __name__ == "__main__":
    main()
