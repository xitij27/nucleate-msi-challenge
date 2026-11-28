#!/usr/bin/env python
"""Less white space in the Phikon features: two variants, fixed before scoring (BOUNDARIES.md B6, B7).

Why: a tile's near-white fraction (`background_frac`: lumen, fat, empty glass) carries no MSI signal
(patient-level AUROC 0.52; colon only 0.46), but it differs between institutions (MSS patients, Kruskal-Wallis
eps2 0.25: MSKCC 9% on average, Kansas 34%). It is part of the site fingerprint, not of the biology. A ViT
needs the whole 224 x 224 tile, so the white pixels cannot be cut out of the cached embeddings. These two
variants lower their weight at the tile level instead. Pixel-level masking of white patch tokens needs a
re-encoding and comes later, if at all.

  gate30    stricter rule gate: drop tiles with background_frac > 0.3 on top of the B1 gate (> 0.5). Keeps
            86% of gated training tiles; every patient keeps at least 5 tiles. 0.3 is the last round
            threshold before patients drop to 2 tiles (0.2), which would make bag size depend on the site.
  weighted  tile-weighted mean: each tile counts with its tissue fraction 1 - background_frac, so a tile
            that is 40% white counts 0.6. All B1-gated tiles stay.

Each runs on two image models: the plain probe (probe_phikon) and the GLMM with an institution random
intercept (wp7_glmm). Both mean-pool inside fit_predict, so for `weighted` the wrapper pools first and
hands each patient to the model as a one-row bag. The tissue fraction rides along as one extra tile column
that the wrapper strips; subsampling to 20 tiles and the sibling check therefore see the same model. Leakage
meter (a), institution predictability of the pooled features, then includes the mean background fraction
for `weighted` (one column of 769).

Usage (from the project root; logs white_<variant>_<model>):

  .venv/bin/python -I scripts/white_space.py gate30|weighted glmm|phikon [--perm 50] [--own-ledger]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402
from harness import frozen_logreg, tuned_logreg  # noqa: E402

GATE = 0.3


def load_bags_bg():
    """bayes_probe.load_bags('phikon') with each tile's background_frac appended as the last column."""
    pat = harness.load_patients()
    tiles = pd.read_csv("derived/tiles.csv")[["image_id", "patient_id", "split", "background_frac"]]
    gated = tiles.merge(pd.read_csv("derived/tile_tissue.csv")[["image_id", "gate"]], on="image_id", validate="1:1")
    gated = gated[gated.gate & (gated.split == "train")]
    d = np.load("cache/phikon.npz")
    emb = gated.merge(pd.DataFrame(d["X"], columns=d["cols"]).assign(image_id=d["image_id"]),
                      on="image_id", validate="1:1")
    return pat, harness.make_bags(emb, pat, list(d["cols"]) + ["background_frac"])


def objects(arrays):
    out = np.empty(len(arrays), dtype=object)  # filled one by one: np.array() would stack equal-sized bags
    for i, a in enumerate(arrays):
        out[i] = a
    return out


def gate(bags):
    """Tiles with background_frac <= GATE, without the background column."""
    return objects([b[b[:, -1] <= GATE, :-1] for b in bags])


def weighted_pool(bags):
    """One row per patient: the mean embedding, each tile weighted by its tissue fraction."""
    return objects([np.average(b[:, :-1], axis=0, weights=1 - b[:, -1])[None, :] for b in bags])


def with_weighted_pool(fit_predict):
    return lambda tr, y_tr, va, groups_tr: fit_predict(weighted_pool(tr), y_tr, weighted_pool(va), groups_tr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant", choices=["gate30", "weighted"])
    ap.add_argument("model", choices=["glmm", "phikon"])
    ap.add_argument("--perm", type=int, default=50)
    ap.add_argument("--own-ledger", action="store_true",
                    help="log to cache/ledger_white_<variant>_<model>.csv (for parallel runs)")
    args = ap.parse_args()

    pat, bags = load_bags_bg()
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    if args.variant == "gate30":
        bags = gate(bags)
        n = np.array([len(b) for b in bags])
        print(f"gate {GATE}: {n.sum()} tiles kept, min {n.min()} per patient", flush=True)
        wrap, pooled = (lambda f: f), bags
        what = f"stricter gate: B1-gated tiles with background_frac <= {GATE} only"
    else:
        wrap, pooled = with_weighted_pool, weighted_pool(bags)
        what = "tile-weighted mean, weight 1 - background_frac"

    if args.model == "glmm":
        from robust_probes import glmm
        C = glmm(pooled, y, pooled[:1], inst)[1]
        image = lambda tr, y_tr, va, g: glmm(tr, y_tr, va, g)[0]  # noqa: E731
        fz = lambda tr, y_tr, va, g: glmm(tr, y_tr, va, g, C=C)[0]  # noqa: E731
        base = "wp7_glmm (institution random intercept, prior SD 1; C by inner CV)"
    else:
        image, fz = tuned_logreg, frozen_logreg(pooled, y, inst)
        base = "probe_phikon (L2 logistic regression, C by inner CV)"
    if args.own_ledger:
        harness.LEDGER = f"cache/ledger_white_{args.variant}_{args.model}.csv"
    harness.evaluate(f"white_{args.variant}_{args.model}", wrap(image), bags,
                     f"less white space, {what}; {base} on the Phikon embeddings", n_perm=args.perm, frozen=wrap(fz))


if __name__ == "__main__":
    main()
