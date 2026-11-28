#!/usr/bin/env python
"""Tissue map, route 2: a tissue-type probe on Phikon embeddings (docs/WORKPLAN.md WP4 steps 1-2; RESULTS.md 3.4).

The labelled tiles are CRC-VAL-HE-7K (7,180 tiles, 9 tissue classes, 224 px at 0.5 µm/px; Kather et al., CC BY 4.0;
tissue-type labels only, nothing MSI-related, B11). Our tiles are about 1.0-1.14 µm/px (DATA.md 3.2), and Phikon
sees a whole 224 px tile, so the Kather tiles are brought to our scale first:
  - each tile is shrunk 2x (224 -> 112 px, 1.0 µm/px, the scale measured on our tiles by resolution_check.py);
  - it is placed with three other tiles of the same class in a 2 x 2 mosaic of 224 px, the field of view Phikon
    sees on our tiles. Every tile anchors one mosaic, so there are 7,180 mosaics.
  - Folds are assigned to tiles first (5, stratified by class), and a mosaic's partners come from its anchor's
    fold, so the 5-fold accuracy never sees a test tile in training.

  encode  Phikon CLS embeddings of the mosaics -> cache/external/crc7k_phikon_mosaic.npz (about 25 min, laptop)
  fit     standardised multinomial logistic regression (C = 1): 5-fold accuracy per class on the mosaics, then
          the probe fitted on all mosaics scores our tiles' cached Phikon embeddings (cache/phikon.npz)
          -> derived/tile_tissue_phikon.csv (class probabilities and the call per tile). Reads no MSI label.

The 5-fold accuracy is not an estimate of transfer: CRC-VAL-HE-7K's file names carry no patient, so tiles of one
slide fall into several folds. The test that matters is the spot-check on our own tiles (notebook 08 section 2).

Once the map has passed that spot-check, the two configurations of WP4 step 3 run through the harness:

  wp4_tissue_lym_muc_deb  notebook 03's composition model (mean P(LYM), P(MUC), P(DEB)) on this tissue map
  wp4_phikon_tumgate      probe_phikon on tumour tiles only: tiles with P(TUM) >= 0.5 (all gated tiles for a
                          patient without one)

Usage (from the project root):

  .venv/bin/python -I scripts/tissue_probe.py encode [--limit N]
  .venv/bin/python -I scripts/tissue_probe.py fit
  .venv/bin/python -I scripts/tissue_probe.py wp4_tissue_lym_muc_deb     # about a minute
  .venv/bin/python -I scripts/tissue_probe.py wp4_phikon_tumgate         # about 20 min on the laptop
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script folder off sys.path
from embed_tiles import KATHER_CLASSES, phikon  # noqa: E402

KATHER = "cache/external/crc_val_he_7k/CRC-VAL-HE-7K"
MOSAICS = "cache/external/crc7k_phikon_mosaic.npz"
OUT = "derived/tile_tissue_phikon.csv"
HALF = 112  # px: 0.5 µm/px shrunk 2x


def plan(seed: int = 0) -> pd.DataFrame:
    """Every tile with its class, its fold and the three same-class, same-fold partners of its mosaic."""
    files = sorted(glob(os.path.join(KATHER, "*", "*.tif")))
    t = pd.DataFrame({"file": files, "cls": [os.path.basename(os.path.dirname(f)) for f in files]})
    t["fold"] = -1
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(t, t.cls)):
        t.loc[va, "fold"] = k
    rng = np.random.default_rng(seed)
    partners = []
    for i, r in t.iterrows():
        pool = t.index[(t.cls == r.cls) & (t.fold == r.fold) & (t.index != i)].to_numpy()
        partners.append(rng.choice(pool, 3, replace=len(pool) < 3))
    t["partners"] = partners
    return t


def mosaic(files: list[str]) -> np.ndarray:
    """Four tiles shrunk to 112 px in a 2 x 2 grid: 224 x 224 x 3 uint8."""
    q = [np.asarray(Image.open(f).convert("RGB").resize((HALF, HALF), Image.LANCZOS)) for f in files]
    return np.vstack([np.hstack(q[:2]), np.hstack(q[2:])])


def encode(limit=None, batch=32):
    full = plan()
    t = full.iloc[:limit] if limit else full
    fn, (mean, std), _ = phikon()
    mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in (mean, std))
    out, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(t), batch):
            rows = t.iloc[i:i + batch]
            x = np.stack([mosaic([r.file] + [full.file[j] for j in r.partners]) for r in rows.itertuples()])
            x = (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - mean) / std
            out.append(fn(x).numpy())
            if (i // batch) % 20 == 0:
                print(f"  {i + len(rows)}/{len(t)} mosaics, {(i + len(rows)) / (time.time() - t0):.1f} img/s", flush=True)
    X = np.concatenate(out).astype(np.float32)
    print(f"{len(X)} mosaics in {time.time() - t0:.0f} s")
    if limit:
        return
    np.savez(MOSAICS, X=X, cls=t.cls.to_numpy(str), fold=t.fold.to_numpy(), anchor=t.file.to_numpy(str))
    print(f"-> {MOSAICS}")


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def fit():
    d = np.load(MOSAICS)
    X, y, fold = d["X"], d["cls"], d["fold"]
    pred = np.empty(len(y), dtype=object)
    for k in range(5):
        m = probe().fit(X[fold != k], y[fold != k])
        pred[fold == k] = m.predict(X[fold == k])
    pred = pred.astype(str)
    keep = y != "BACK"
    print(f"5-fold accuracy on the mosaics: {np.mean(pred == y):.3f}; {np.mean(pred[keep] == y[keep]):.3f} without "
          f"the background class")
    print(pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="predicted")).to_string())
    m = probe().fit(X, y)
    e = np.load("cache/phikon.npz")
    P = m.predict_proba(e["X"])
    classes = list(m.classes_)
    out = pd.DataFrame(P, columns=[f"p_{c}" for c in classes]).assign(image_id=e["image_id"])
    out["tissue"] = np.array(classes)[P.argmax(1)]
    out = out[["image_id", *[f"p_{c}" for c in KATHER_CLASSES if c in classes], "tissue"]]
    out.to_csv(OUT, index=False, float_format="%.4g")
    print(f"-> {OUT}")


# WP4 step 3: the two configurations of docs/WORKPLAN.md, run once the tissue map has passed its spot-check ------
def gated_with_tissue() -> pd.DataFrame:
    """harness.gated_tiles() with the probe's class probabilities."""
    import harness
    return harness.gated_tiles().merge(pd.read_csv(OUT), on="image_id", validate="1:1")


def composition_bags() -> np.ndarray:
    """wp4_tissue_lym_muc_deb: notebook 03's three pre-registered shares, P(LYM), P(MUC), P(DEB), from the probe."""
    import harness
    return harness.make_bags(gated_with_tissue(), harness.load_patients(), ["p_LYM", "p_MUC", "p_DEB"])


def tumgate_bags() -> np.ndarray:
    """wp4_phikon_tumgate: Phikon embeddings of the gated tiles with P(TUM) >= 0.5; a patient with no such tile
    keeps all its gated tiles."""
    import harness
    t = gated_with_tissue()
    tum = t.p_TUM >= 0.5
    keep = tum | ~tum.groupby(t.patient_id).transform("any")
    d = np.load("cache/phikon.npz")
    emb = t[keep][["image_id", "patient_id"]].merge(
        pd.DataFrame(d["X"], columns=d["cols"]).assign(image_id=d["image_id"]), on="image_id", validate="1:1")
    return harness.make_bags(emb, harness.load_patients(), list(d["cols"]))


PROBE_NOTE = ("tissue map from a Phikon linear probe trained on CRC-VAL-HE-7K (tissue labels only, nothing "
              "MSI-related; file names carry TCGA codes, declared B11) brought to our scale as 2x2 mosaics of tiles "
              "shrunk 2x (1.0 um/px)")
NOTES = {
    "wp4_tissue_lym_muc_deb": "WP4 (B2): mean P(LYM), P(MUC), P(DEB) over B1-gated tiles, as tissue_lym_muc_deb, "
                              f"from the {PROBE_NOTE}; logistic regression with C = 1 (harness.pooled_logreg)",
    "wp4_phikon_tumgate": "WP4: probe_phikon on tumour tiles only: mean Phikon embedding of B1-gated tiles with "
                          f"P(TUM) >= 0.5 (all gated tiles for a patient without one), P(TUM) from the {PROBE_NOTE}; "
                          "standardised, L2 logistic regression with C by inner institution-grouped CV; owkin/phikon "
                          "ViT-B/16, self-supervised on TCGA tiles without labels (declared, B11)"}


def evaluate(name, ledger=None):
    import harness
    if ledger:
        harness.LEDGER = ledger
    if name == "wp4_tissue_lym_muc_deb":
        harness.evaluate(name, harness.pooled_logreg, composition_bags(), NOTES[name])
    else:
        pat = harness.load_patients()
        bags = tumgate_bags()
        y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
        harness.evaluate(name, harness.tuned_logreg, bags, NOTES[name], frozen=harness.frozen_logreg(bags, y, inst))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["encode", "fit", "wp4_tissue_lym_muc_deb", "wp4_phikon_tumgate"])
    ap.add_argument("--limit", type=int, help="encode: time this many mosaics and write nothing")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--ledger", help="evaluations: log to this file instead of results/experiments.csv")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.step == "encode":
        encode(args.limit)
    elif args.step == "fit":
        fit()
    else:
        evaluate(args.step, args.ledger)


if __name__ == "__main__":
    main()
