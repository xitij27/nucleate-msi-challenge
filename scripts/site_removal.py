#!/usr/bin/env python
"""WP1: remove the institution from the embeddings (docs/WORKPLAN.md WP1; APPROACHES.md A5 and E2; BOUNDARIES.md B14).

The configurations were fixed in WORKPLAN.md WP1 before any of them was scored. Every model below is a harness
fit_predict on the B1-gated tiles of harness.gated_bags(); the only tuned hyperparameter is the L2 strength C,
chosen inside each training fold by harness.choose_C, and each model has a frozen variant (C chosen once on all
training patients) for the sibling check (B4 step 5).

  lda      wp1_<encoder>_lda (A5): standardise the patients' mean embeddings, fit a shrinkage LDA on institution
           to the training fold's MSS patients only (institutions with 2+ of them), orthonormalise its k-1
           directions and project them out of every patient's mean; then the tuned probe. The LDA is refitted in
           every fit, the frozen variant included: it is fitted, not tuned.
  fusion   wp1_fusion: one tuned probe on Phikon and one on ResNet50, each on the features of step 1 or the raw
           mean, whichever was cleaner (--fusion-lda). Each probe's validation scores are standardised by the mean
           and SD of its scores on the training patients, and the two are averaged with equal weights, so nothing
           extra is tuned. The validation scores themselves never set the scale: the sibling check compares the
           same patients' scores between two training sets, and a per-call rescaling would hide the shift.
  meansd   wp1_phikon_meansd (E2): per patient, the mean and the SD of the tile embeddings, then the tuned probe.
           The SD is the unbiased one (ddof 1, divided by c4(n)). The plain SD is smaller in small bags, and every
           small bag is MSS (B10); auroc_sub20 checks what is left.

institution_predictability_projected() is meter (a) for the lda model: the projection is refitted inside each
of the meter's folds before the institution is predicted from the projected means (B14).

Usage (from the project root; laptop: about 20-30 min per full run):

  .venv/bin/python -I scripts/site_removal.py lda phikon --time-only
  .venv/bin/python -I scripts/site_removal.py lda phikon            # logs wp1_phikon_lda
  .venv/bin/python -I scripts/site_removal.py fusion --fusion-lda none
  .venv/bin/python -I scripts/site_removal.py meansd phikon
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import gammaln
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script folder off sys.path
import harness  # noqa: E402
from harness import choose_C, logreg, pool_mean  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ABOUT = {"phikon": "owkin/phikon ViT-B/16, self-supervised on TCGA tiles without labels, so it has seen our test "
                   "images (declared, B11)",
         "resnet50": "ImageNet ResNet50 (torchvision IMAGENET1K_V2), no pathology, no labels from TCGA"}


# 1. Project the institution out (A5) ------------------------------------------------------------------------
def lda_projection(Xs: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """I - QQ', where Q spans the k-1 directions of a shrinkage LDA on institution, fitted on the MSS patients of
    institutions with at least 2 of them. Xs is already standardised."""
    d, mss = Xs.shape[1], y == 0
    inst = pd.Series(groups[mss])
    keep = inst.map(inst.value_counts()).to_numpy() >= 2
    Z, g = Xs[mss][keep], groups[mss][keep]
    if len(set(g)) < 2:
        return np.eye(d)
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Z, g)
    Q, _ = np.linalg.qr(lda.scalings_[:, :len(lda.classes_) - 1])
    return np.eye(d) - Q @ Q.T


def _probe(X, y, groups, Xv, C=None, project=False):
    """Standardise, optionally project the institution out, tuned L2 probe. Returns training scores, validation
    scores and C."""
    sc = StandardScaler().fit(X)
    X, Xv = sc.transform(X), sc.transform(Xv)
    if project:
        P = lda_projection(X, y, groups)
        X, Xv = X @ P, Xv @ P
    C = C if C is not None else choose_C(X, y, groups)
    m = logreg(C).fit(X, y)
    return m.decision_function(X), m.decision_function(Xv), C


def lda(bags_tr, y_tr, bags_va, groups_tr, C=None):
    _, s, C = _probe(pool_mean(bags_tr), y_tr, groups_tr, pool_mean(bags_va), C, project=True)
    return s, C


def institution_predictability_projected(bags, y, inst, seed=7):
    """Meter (a) of harness.institution_predictability on the projected means, with scaler and LDA projection
    refitted on the training part of each of its folds (B14). Same protocol: institutions with >= 8 patients,
    5-fold CV stratified by institution, balanced accuracy of a logistic regression."""
    big = pd.Series(inst).map(pd.Series(inst).value_counts()).to_numpy() >= 8
    X, y, inst = pool_mean(bags)[big], y[big], inst[big]
    pred = np.empty(len(inst), dtype=object)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, inst):
        sc = StandardScaler().fit(X[tr])
        Xt, Xv = sc.transform(X[tr]), sc.transform(X[va])
        P = lda_projection(Xt, y[tr], inst[tr])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xt @ P, inst[tr])
        pred[va] = clf.predict(Xv @ P)
    return balanced_accuracy_score(inst, pred.astype(str)), 1 / len(set(inst))


# 2. Fusion of the two encoders --------------------------------------------------------------------------
def make_fusion(d_phikon: int, project: tuple[bool, bool]):
    """fit_predict on bags that hold Phikon's columns first, then ResNet50's. C is a pair when frozen."""
    def fusion(bags_tr, y_tr, bags_va, groups_tr, C=None):
        out, Cs = 0.0, []
        for k, cols in enumerate([slice(0, d_phikon), slice(d_phikon, None)]):
            X = np.stack([b[:, cols].mean(0) for b in bags_tr])
            Xv = np.stack([b[:, cols].mean(0) for b in bags_va])
            s_tr, s_va, Ck = _probe(X, y_tr, groups_tr, Xv, None if C is None else C[k], project=project[k])
            out = out + (s_va - s_tr.mean()) / s_tr.std() / 2
            Cs.append(Ck)
        return out, tuple(Cs)
    return fusion


# 3. Mean and SD pooling (E2) ----------------------------------------------------------------------------
def unbiased_sd(b: np.ndarray) -> np.ndarray:
    """Per-column sample SD (ddof 1) divided by c4(n), unbiased for normal data whatever the bag size."""
    n = len(b)
    c4 = np.sqrt(2 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    return b.std(0, ddof=1) / c4


def pool_meansd(bags):
    return np.stack([np.concatenate([b.mean(0), unbiased_sd(b)]) for b in bags])


def meansd(bags_tr, y_tr, bags_va, groups_tr, C=None):
    _, s, C = _probe(pool_meansd(bags_tr), y_tr, groups_tr, pool_meansd(bags_va), C)
    return s, C


# Plumbing -----------------------------------------------------------------------------------------------
def as_fit_predict(model):
    return lambda tr, y_tr, va, groups_tr: model(tr, y_tr, va, groups_tr)[0]


def frozen(model, bags, y, groups):
    """C chosen once on all training patients; everything else, the LDA included, is refitted in each draw."""
    C = model(bags, y, bags[:1], groups)[1]
    return (lambda tr, y_tr, va, groups_tr=None: model(tr, y_tr, va, groups_tr, C=C)[0]), C


def fusion_bags():
    a, b = harness.gated_bags("phikon"), harness.gated_bags("resnet50")
    assert all(len(x) == len(z) for x, z in zip(a, b)), "the two encoders' gated tiles differ"
    out = np.empty(len(a), dtype=object)
    for i, (x, z) in enumerate(zip(a, b)):
        out[i] = np.hstack([x, z])
    return out, a[0].shape[1]


def setup(config, encoder=None, fusion_lda="none"):
    """(name, model, bags, notes) of one configuration."""
    if config == "lda":
        return (f"wp1_{encoder}_lda", lda, harness.gated_bags(encoder),
                f"WP1 (A5): mean {encoder} embedding of B1-gated tiles, standardised; shrinkage LDA on institution "
                f"(eigen, Ledoit-Wolf) fitted on the training fold's MSS patients (institutions with 2+), its k-1 "
                f"directions orthonormalised and projected out; then L2 logistic regression with C by inner "
                f"institution-grouped CV; {ABOUT[encoder]}")
    if config == "fusion":
        bags, d = fusion_bags()
        project = {"none": (False, False), "phikon": (True, False), "resnet50": (False, True), "both": (True, True)}[fusion_lda]
        feats = [f"{e} {'LDA-projected' if p else 'raw'}" for e, p in zip(["Phikon", "ResNet50"], project)]
        return ("wp1_fusion", make_fusion(d, project), bags,
                f"WP1: fusion of two tuned probes on B1-gated mean embeddings ({', '.join(feats)}), each probe's "
                f"scores standardised by its training scores, averaged with equal weights, nothing else tuned; "
                f"{ABOUT['phikon']}; {ABOUT['resnet50']}")
    if config == "meansd":
        return (f"wp1_{encoder}_meansd", meansd, harness.gated_bags(encoder),
                f"WP1 (E2, C7): per-patient mean and unbiased SD (ddof 1, /c4(n), so that the SD does not shrink "
                f"in small bags, B10) of the {encoder} embeddings of B1-gated tiles, standardised; L2 logistic "
                f"regression with C by inner institution-grouped CV; {ABOUT[encoder]}")
    raise ValueError(config)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", choices=["lda", "fusion", "meansd"])
    ap.add_argument("encoder", nargs="?", choices=["phikon", "resnet50"], default="phikon")
    ap.add_argument("--fusion-lda", choices=["none", "phikon", "resnet50", "both"], default="none",
                    help="which encoders enter the fusion LDA-projected")
    ap.add_argument("--time-only", action="store_true", help="time one fit on all patients and stop")
    ap.add_argument("--debug", action="store_true", help="n_perm=0, log=False")
    args = ap.parse_args()

    pat = harness.load_patients()
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    name, model, bags, notes = setup(args.config, args.encoder, args.fusion_lda)
    if args.time_only:
        t0 = time.time()
        _, C = model(bags, y, bags, inst)
        print(f"{name}: one fit on all patients {time.time() - t0:.1f} s (C {C}); a full run is about 950 fits")
        return
    fp_frozen, C = frozen(model, bags, y, inst)
    print(f"{name}: C chosen on all training patients: {C}", flush=True)
    notes += f"; C on all patients {C}"
    t0 = time.time()
    harness.evaluate(name, as_fit_predict(model), bags, notes, frozen=fp_frozen,
                     n_perm=0 if args.debug else 50, log=not args.debug)
    print(f"{name}: evaluation took {(time.time() - t0) / 60:.1f} min", flush=True)
    if args.config == "lda":
        acc, chance = institution_predictability_projected(bags, y, inst)
        print(f"{name}: (a) institution predictability of the projected means, projection refitted in each fold: "
              f"{acc:.2f} (chance {chance:.2f})", flush=True)


if __name__ == "__main__":
    main()
