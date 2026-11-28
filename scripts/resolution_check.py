#!/usr/bin/env python
"""How large is a pixel? The source record says 0.5 µm/px; this measures it (docs/DATA.md section 3.2).

Small, round, dark hematoxylin blobs that sit packed together (mostly lymphocyte nuclei) are found the
same way in our tiles and in CRC-VAL-HE-7K, which the Kather lab documents at 224 px and 0.5 µm/px
(cache/external/crc_val_he_7k/, docs/WORKPLAN.md section 3). Their size in pixels gives our scale. Every
selection step is scale-free, so the method must recover a known shrink of the reference tiles; it checks
that first. It reads no labels.

Usage (from the project root, about a minute):

  .venv/bin/python -I scripts/resolution_check.py
"""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

KATHER = "cache/external/crc_val_he_7k/CRC-VAL-HE-7K"
SHRINK = 1.14 / 0.5  # 256 µm tiles saved at 224 px (the lab's later release cuts 256 µm tiles), vs 0.5 µm/px
N = 80               # tiles per group


def packed_nuclei(img) -> np.ndarray:
    """Diameters (px) of round, dark hematoxylin blobs whose nearest such blob is within 2.5 diameters."""
    h = rgb2hed(np.asarray(img.convert("RGB"), np.float64) / 255.0)[..., 0]
    lo, hi = np.percentile(h, [1, 99.5])
    h = np.clip((h - lo) / (hi - lo + 1e-9), 0, 1)
    p = [r for r in regionprops(label(h > threshold_otsu(h)), intensity_image=h)
         if r.area >= 4 and r.eccentricity < 0.8 and r.solidity > 0.85]
    if len(p) >= 6:
        dark = np.median([r.intensity_mean for r in p])
        p = [r for r in p if r.intensity_mean >= dark]
    if len(p) < 6:
        return np.array([])
    d, xy = np.array([r.equivalent_diameter_area for r in p]), np.array([r.centroid for r in p])
    return d[cKDTree(xy).query(xy, 2)[0][:, 1] < 2.5 * d]  # packed: isolated specks are not lymphocytes


def median_size(paths, load=Image.open) -> float:
    """Median over tiles (those with >= 3 packed blobs) of each tile's median blob diameter, in px."""
    return float(np.median([np.median(d) for d in (packed_nuclei(load(p)) for p in paths) if len(d) >= 3]))


def main():
    rng = np.random.default_rng(0)
    pick = lambda paths: [paths[i] for i in rng.choice(len(paths), N, replace=False)]  # noqa: E731
    t = pd.read_csv("derived/tiles.csv")
    t = t[(t.split == "train") & (t.background_frac < 0.3)]
    ours = pick(list("participant_starter_kit/data/images_train/" + t.image_id))
    tum, lym = (pick(sorted(glob.glob(f"{KATHER}/{c}/*"))) for c in ("TUM", "LYM"))
    shrunk = lambda p: Image.open(p).convert("RGB").resize((round(224 / SHRINK),) * 2, Image.LANCZOS)  # noqa: E731

    size = {"ours (training tiles)": median_size(ours), "Kather LYM, 0.5 µm/px": median_size(lym),
            "Kather TUM, 0.5 µm/px": median_size(tum), f"Kather LYM shrunk {SHRINK:.2f}x": median_size(lym, shrunk)}
    print("Packed small round dark nuclei, median diameter:")
    for k, v in size.items():
        print(f"  {k:26s} {v:5.2f} px")
    lym_px, ours_px = size["Kather LYM, 0.5 µm/px"], size["ours (training tiles)"]
    seen = lym_px / size[f"Kather LYM shrunk {SHRINK:.2f}x"]
    assert abs(seen / SHRINK - 1) < 0.1, f"calibration failed: a {SHRINK:.2f}x shrink measured as {seen:.2f}x"
    print(f"Calibration passed: the method measures the {SHRINK:.2f}x shrink as {seen:.2f}x.")
    print(f"Our tiles: about {0.5 * lym_px / ours_px:.2f} µm/px against Kather LYM, "
          f"{0.5 * size['Kather TUM, 0.5 µm/px'] / ours_px:.2f} against Kather TUM.")


if __name__ == "__main__":
    main()
