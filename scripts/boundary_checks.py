#!/usr/bin/env python
"""Leakage and shortcut checks required by docs/BOUNDARIES.md.

  sibling_check      Does keeping an institution's other-organ site code in training move the
                     scores of its held-out codes? This is the train/test structure of the
                     challenge (BOUNDARIES.md, section 2).
  permutation_null   AUROC of the whole pipeline under institution-grouped CV with permuted labels,
                     either globally or within institution (BOUNDARIES.md, section 5).

Any approach reuses these with its own fit_predict(X_tr, y_tr, X_va, groups_tr) -> scores, where
groups_tr (the training patients' institutions) may only be used to split an inner CV, never as a
feature (BOUNDARIES.md B6, B9); scripts/harness.py runs both for every experiment. Run as a
script, they check a colour-only reference model and a pure-noise control; the output is quoted in
BOUNDARIES.md.

Usage (from the project root, about 10 s on 8 threads):

  .venv/bin/python -I scripts/boundary_checks.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Colon codes whose institution also has a rectal code in training, and those rectal siblings.
# On the test set every site code's training sibling is the other organ (BOUNDARIES.md, 2.1).
SIBLING_HELD = ["AA", "G4", "AD", "DM", "CA"]  # 114 patients, 27 MSIMUT
SIBLINGS = ["AG", "G5", "AH", "DY", "DT"]      # 43 patients, 1 MSIMUT
CONTROL_HELD = ["D5", "CK", "AZ"]              # colon codes of institutions with no other code in training

COLOUR = ["mean_r", "mean_g", "mean_b", "h_mean", "e_mean", "h_p90", "background_frac", "sharpness"]


def sibling_check(fit_predict, X, y, codes, groups, held=SIBLING_HELD, siblings=SIBLINGS, n_draws=200, seed=0):
    """Shift of the mean held-out score caused by keeping `siblings` in training.

    The reference is training without the siblings. The null is training with the siblings but
    with the same number of positives and negatives removed at random from the other patients,
    so training size and class balance are identical. shift < 0: the siblings pull scores down.
    Pass scores on a logit/decision scale, not probabilities.
    """
    rng = np.random.default_rng(seed)
    va, sib = np.isin(codes, held), np.isin(codes, siblings)
    rest = ~va & ~sib
    without = fit_predict(X[rest], y[rest], X[va], groups[rest]).mean()
    pos, neg = np.flatnonzero(rest & (y == 1)), np.flatnonzero(rest & (y == 0))
    kept = np.empty(n_draws)
    for i in range(n_draws):
        tr = ~va
        tr[rng.choice(pos, y[sib].sum(), replace=False)] = False
        tr[rng.choice(neg, (y[sib] == 0).sum(), replace=False)] = False
        kept[i] = fit_predict(X[tr], y[tr], X[va], groups[tr]).mean()
    shift = kept.mean() - without
    return {"shift": shift, "z": shift / kept.std(), "n": int(va.sum()), "pos": int(y[va].sum())}


def grouped_oof_auroc(fit_predict, X, y, groups, seed=0, n_splits=5):
    s = np.zeros(len(y))
    for tr, va in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups):
        s[va] = fit_predict(X[tr], y[tr], X[va], groups[tr])
    return roc_auc_score(y, s)


def permutation_null(fit_predict, X, y, groups, within_groups=False, n_perm=50, seed=0):
    """Pooled out-of-fold AUROCs with permuted labels. Within groups keeps each institution's
    prevalence, so anything above 0.5 comes from institution-level shortcuts."""
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_perm)
    for i in range(n_perm):
        yp = y.copy()
        if within_groups:
            for g in np.unique(groups):
                idx = np.flatnonzero(groups == g)
                yp[idx] = rng.permutation(y[idx])
        else:
            yp = rng.permutation(y)
        aucs[i] = grouped_oof_auroc(fit_predict, X, yp, groups, seed=i)
    return aucs


def colour_model(X_tr, y_tr, X_va, groups_tr=None):
    m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    return m.fit(X_tr, y_tr).decision_function(X_va)


if __name__ == "__main__":
    pat = pd.read_csv("derived/patients.csv")
    train = pat[pat.split == "train"].reset_index(drop=True)
    y = (train.label == "MSIMUT").to_numpy(int)
    codes, groups = train.tss_code.to_numpy(), train.institution.to_numpy()
    feature_sets = {"colour + sharpness (8 patient means)": train[COLOUR].to_numpy(),
                    "pure noise (control)": np.random.default_rng(0).normal(size=(len(y), len(COLOUR)))}
    results = {}
    for name, X in feature_sets.items():
        sib = sibling_check(colour_model, X, y, codes, groups)
        ctrl = sibling_check(colour_model, X, y, codes, groups, held=CONTROL_HELD)
        real = np.mean([grouped_oof_auroc(colour_model, X, y, groups, seed=s) for s in range(5)])
        glob = permutation_null(colour_model, X, y, groups)
        within = permutation_null(colour_model, X, y, groups, within_groups=True)
        results[name] = sib
        print(f"\n{name}")
        print(f"  sibling check, sibling colon codes  (n={sib['n']}, {sib['pos']} pos): "
              f"shift {sib['shift']:+.3f}, z {sib['z']:+.1f}")
        print(f"  sibling check, unrelated colon codes (n={ctrl['n']}, {ctrl['pos']} pos): "
              f"shift {ctrl['shift']:+.3f}, z {ctrl['z']:+.1f}")
        print(f"  grouped-CV AUROC, real labels (5 seeds): {real:.3f}")
        print(f"  global permutation:      mean {glob.mean():.3f}, 95th pct {np.percentile(glob, 95):.3f}")
        print(f"  within-institution perm: mean {within.mean():.3f}, 95th pct {np.percentile(within, 95):.3f}")
    # Self-check: features without site information must not be flagged by the sibling check.
    assert abs(results["pure noise (control)"]["z"]) < 2.5, "sibling_check flags pure noise"
