#!/usr/bin/env python
"""Location prior: an image model's score plus a fixed colon/rectum offset (APPROACHES.md 4.1, BOUNDARIES.md B15).

MSI is rare in rectal cancer: 2 of 74 training patients (2.7%) against 46 of 191 in colon (24.1%). The site
code tells the organ, so the test patients' organ is known (75 colon, 20 rectal). Since AUROC has no threshold,
"a separate threshold for rectum" amounts to shifting every rectal patient's score by one constant before
the pooled ranking. Here that constant is not tuned. It is the log odds ratio of MSI, rectum against colon,
in the training patients of the current fit:

    offset = logit(p_rectum) - logit(p_colon),   p = (MSI + 0.5) / (patients + 1)   (Jeffreys smoothing)

so the score acts as an image-based logit plus the prior log odds of the organ. On all 265 training patients
the offset is -2.23 (unsmoothed -2.44). Smoothing keeps it finite in folds with no rectal MSI patient. Within one organ the
ranking does not change, so the colon-only AUROC equals the image model's.

This is metadata, not image analysis: every number it produces is labelled "+ location prior" and never
replaces the image-only number (BOUNDARIES.md B15, section 5.2).

How it plugs into the harness: fit_predict sees only bags, not patient metadata. Each bag gets one extra
column, constant within the bag, that is 1 for rectal patients. The wrapper reads the organ from it and
removes it before the image model sees the bag. The column survives subsampling, the sibling check and the
permutation controls unchanged. Leakage meter (a), the institution predictability of the pooled features,
then includes the organ column. That is honest, since the organ is now a feature.

Usage (from the project root; logs locprior_<model> to the ledger):

  .venv/bin/python -I scripts/location_prior.py glmm|phikon [--perm 50] [--own-ledger]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402
from harness import frozen_logreg, tuned_logreg  # noqa: E402


def logit(p):
    return np.log(p / (1 - p))


def organ_offset(y, rectal):
    """logit(P(MSI | rectum)) - logit(P(MSI | colon)) on these patients, Jeffreys-smoothed."""
    p = [(y[m].sum() + 0.5) / (m.sum() + 1) for m in (rectal, ~rectal)]
    return logit(p[0]) - logit(p[1])


def add_organ(bags, rectal):
    """Each bag with one more column: 1.0 for a rectal patient, 0.0 for colon."""
    out = np.empty(len(bags), dtype=object)
    for i, (b, r) in enumerate(zip(bags, rectal)):
        out[i] = np.hstack([b, np.full((len(b), 1), float(r))])
    return out


def split_organ(bags):
    """The image bags without the organ column, and the organ of each bag."""
    img = np.empty(len(bags), dtype=object)  # filled one by one: np.array() would stack equal-sized bags into 3-D
    for i, b in enumerate(bags):
        img[i] = b[:, :-1]
    return img, np.array([bool(b[0, -1]) for b in bags])


def with_location_prior(fit_predict):
    """fit_predict on organ-tagged bags: the image model's score plus the training fold's organ offset."""
    def f(bags_tr, y_tr, bags_va, groups_tr):
        (img_tr, rect_tr), (img_va, rect_va) = split_organ(bags_tr), split_organ(bags_va)
        return fit_predict(img_tr, y_tr, img_va, groups_tr) + organ_offset(y_tr, rect_tr) * rect_va
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=["glmm", "phikon"])
    ap.add_argument("--perm", type=int, default=50)
    ap.add_argument("--own-ledger", action="store_true",
                    help="log to cache/ledger_locprior_<model>.csv instead of the shared ledger (for parallel runs)")
    args = ap.parse_args()

    from bayes_probe import load_bags
    pat, bags = load_bags("phikon")
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    rectal = (pat.tcga_project == "READ").to_numpy()
    print(f"offset on all training patients: {organ_offset(y, rectal):+.3f}", flush=True)

    if args.model == "glmm":
        from robust_probes import as_fit_predict, frozen, glmm
        image, (fz, C) = as_fit_predict(glmm), frozen(glmm, bags, y, inst)
        base = "wp7_glmm (institution random intercept, prior SD 1; C by inner CV)"
    else:
        image, fz = tuned_logreg, frozen_logreg(bags, y, inst)
        base = "probe_phikon (L2 logistic regression, C by inner CV)"
    notes = (f"LOCATION PRIOR, not image-only: {base} on the Phikon mean embedding of B1-gated tiles, plus the "
             f"training fold's colon/rectum log odds ratio of MSI (Jeffreys-smoothed, untuned) for rectal patients")
    if args.own_ledger:
        harness.LEDGER = f"cache/ledger_locprior_{args.model}.csv"
    harness.evaluate(f"locprior_{args.model}", with_location_prior(image), add_organ(bags, rectal), notes,
                     n_perm=args.perm, frozen=with_location_prior(fz))


if __name__ == "__main__":
    main()
