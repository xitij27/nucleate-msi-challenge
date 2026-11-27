#!/usr/bin/env python
"""Phase 1 (docs/APPROACHES.md section 5): the organisers' Python baseline, re-scored inside the harness.

The baseline as shipped (participant_starter_kit/baseline_bio_model.py; docs/DATA.md section 10):
seven features per tile from its extract_bio_features; a random forest trained on the first 15 tiles
of each training patient with inherited labels, dropping tiles with fewer than 5 detected nuclei;
the 75th percentile of the tile probabilities per patient, or 0.25 when no tile is valid.

It runs twice: with all seven features, and without the two colour features (eosin_signal,
stain_ratio), which are site-confounded (DATA.md section 7.2). Both runs are logged to
results/experiments.csv and then compared on the same folds.

Usage (from the project root; about 17 min on the NucBox, most of it in the sibling check and
the permutation controls):

  .venv/bin/python -I scripts/baseline_cv.py
"""
from __future__ import annotations

import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "participant_starter_kit"]  # python -I adds neither
from baseline_bio_model import extract_bio_features  # noqa: E402
import harness  # noqa: E402

DATA = "participant_starter_kit/data"
FEATURES = ["n_nuclei", "mean_area", "sd_area", "mean_eccentricity", "eosin_signal", "stain_ratio", "nn_dist_mean"]
COLOUR = ["eosin_signal", "stain_ratio"]


def baseline(bags_tr, y_tr, bags_va):
    """The baseline's model. Column 0 of every bag is n_nuclei, which the baseline also uses as a tile filter."""
    first = [b[:15] for b in bags_tr]  # the baseline trains on each patient's first 15 tiles
    X, yt = np.concatenate(first), np.repeat(y_tr, [len(b) for b in first])
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X[X[:, 0] >= 5], yt[X[:, 0] >= 5])
    Xv = np.concatenate(bags_va)
    bag, ok = np.repeat(np.arange(len(bags_va)), [len(b) for b in bags_va]), Xv[:, 0] >= 5
    p = pd.Series(rf.predict_proba(Xv[ok])[:, 1]).groupby(bag[ok]).quantile(0.75)
    p = p.reindex(range(len(bags_va)), fill_value=0.25).to_numpy()
    return logit(np.clip(p, 1e-4, 1 - 1e-4))  # the sibling check needs a logit scale


def main() -> None:
    meta = pd.read_csv(os.path.join(DATA, "train_metadata.csv"))
    t0 = time.time()
    with Pool() as pool:
        feats = pool.map(extract_bio_features, [os.path.join(DATA, "images_train", f) for f in meta.image_id],
                         chunksize=64)
    ms = (time.time() - t0) / len(meta) * 1000
    print(f"baseline tile features: {len(meta)} tiles, {ms * len(meta) / 1000:.0f} s on {os.cpu_count()} threads")
    tiles = pd.concat([meta, pd.DataFrame(feats)], axis=1)
    pat = harness.load_patients()
    runs = [("baseline_rf_q75", FEATURES, "organisers' Python baseline as shipped: 5 nuclear + 2 colour tile "
                                          "features, RF on the first 15 tiles per patient, q75 pooling"),
            ("baseline_rf_q75_nocolour", [c for c in FEATURES if c not in COLOUR],
             "the same without its colour features eosin_signal and stain_ratio")]
    for name, cols, notes in runs:
        harness.evaluate(name, baseline, harness.make_bags(tiles, pat, cols), notes, feat_ms_per_tile=ms)
    harness.compare(runs[0][0], runs[1][0])


if __name__ == "__main__":
    main()
