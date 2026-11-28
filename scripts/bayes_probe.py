#!/usr/bin/env python
"""Linear probe whose hyperparameters are chosen by Bayesian optimisation, nested inside the outer CV.

The probe of notebook 04 picks only C, from a 5-point grid. Here a Gaussian-process Bayesian optimiser
(optuna's GPSampler) searches a larger space, fixed before looking at any result (BOUNDARIES.md B6, B7):

  pool  mean | mean+std    per-patient pooling of the tile embeddings (no max or top-k: bag-size leak, DATA.md)
  pca   0 (none) or 8-128  PCA components, fitted on the training patients of the current fit only (B5)
  C     1e-5 to 1          L2 strength of the class-balanced logistic regression (log scale)
  inst  0 to 1             institution balancing: each patient is weighted by (patients of its institution)^-inst,
                           so 0 = every patient counts the same (as before), 1 = every institution counts the same.
                           One knob, not one weight per institution: per-institution weights would overfit
                           11 groups and could not transfer to the unseen test sites.

Nesting (B6 rule 2): bo_logreg is an ordinary fit_predict. Given one outer training fold, it runs N_TRIALS
optimiser trials, each scored by a 4-fold institution-grouped CV on those training patients only, then
refits the best configuration on the whole training fold. The outer validation fold is never seen by the
optimiser, so the harness's outer AUROC is an honest estimate for the whole procedure, search included.

frozen_bo runs the same search once on all training patients: the model we would submit. The sibling
check uses it (B4 step 5).

Usage (from the project root): it logs `probe_phikon_bo` to the ledger.

  .venv/bin/python -I scripts/bayes_probe.py phikon [--trials 30] [--perm 50]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

N_TRIALS, N_STARTUP, SEED = 30, 10, 0
CHOSEN: list[dict] = []  # every configuration bo_logreg picked, for the stability report


def pool(bags, how):
    m = np.stack([b.mean(0) for b in bags])
    return np.hstack([m, np.stack([b.std(0) for b in bags])]) if how == "mean+std" else m


def model(p):
    steps = [StandardScaler()]
    if p["pca"]:
        steps += [PCA(p["pca"], random_state=0), StandardScaler()]
    return make_pipeline(*steps, LogisticRegression(C=p["C"], class_weight="balanced", max_iter=2000))


def inst_weights(groups, a):
    """(patients of the institution)^-a, scaled to mean 1; the class balancing comes on top of it."""
    g = pd.Series(groups)
    w = g.map(g.value_counts()).to_numpy(float) ** -a
    return w / w.mean()


def fit(p, X, y, groups):
    return model(p).fit(X, y, logisticregression__sample_weight=inst_weights(groups, p["inst"]))


def search(bags, y, groups, n_trials=N_TRIALS):
    """Best configuration by mean AUROC over a 4-fold institution-grouped CV on these patients only."""
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(bags, y, groups))
    X = {h: pool(bags, h) for h in ("mean", "mean+std")}

    def objective(trial):
        p = {"pool": trial.suggest_categorical("pool", ["mean", "mean+std"]),
             "pca": trial.suggest_categorical("pca", [0, 8, 16, 32, 64, 128]),
             "C": trial.suggest_float("C", 1e-5, 1.0, log=True),
             "inst": trial.suggest_float("inst", 0.0, 1.0)}
        Xp, aucs = X[p["pool"]], []
        for tr, va in inner:
            if p["pca"] >= len(tr):
                return 0.5
            aucs.append(roc_auc_score(y[va], fit(p, Xp[tr], y[tr], groups[tr]).decision_function(Xp[va])))
        return float(np.mean(aucs))

    sampler = optuna.samplers.GPSampler(seed=SEED, n_startup_trials=N_STARTUP)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params), study.best_value


def bo_logreg(bags_tr, y_tr, bags_va, groups_tr):
    p, inner_auc = search(bags_tr, y_tr, groups_tr)
    CHOSEN.append({**p, "inner_auroc": inner_auc})
    return fit(p, pool(bags_tr, p["pool"]), y_tr, groups_tr).decision_function(pool(bags_va, p["pool"]))


def frozen_bo(bags, y, groups):
    p, inner_auc = search(bags, y, groups)
    print(f"configuration chosen on all training patients: {p} (inner AUROC {inner_auc:.3f})", flush=True)

    def fp(tr, y_tr, va, groups_tr):
        return fit(p, pool(tr, p["pool"]), y_tr, groups_tr).decision_function(pool(va, p["pool"]))
    return fp, p


def load_bags(enc):
    """Rule-gated tile embeddings per training patient, exactly as notebook 04 builds them."""
    pat = harness.load_patients()
    gated = pd.read_csv("derived/tiles.csv")[["image_id", "patient_id", "split"]].merge(
        pd.read_csv("derived/tile_tissue.csv")[["image_id", "gate"]], on="image_id", validate="1:1")
    gated = gated[gated.gate & (gated.split == "train")]
    d = np.load(f"cache/{enc}.npz")
    emb = gated.merge(pd.DataFrame(d["X"], columns=d["cols"]).assign(image_id=d["image_id"]),
                      on="image_id", validate="1:1")
    return pat, harness.make_bags(emb, pat, list(d["cols"]))


def main():
    global N_TRIALS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoder", choices=["phikon", "resnet50"])
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    ap.add_argument("--perm", type=int, default=50, help="permuted runs per control (each re-runs the search)")
    ap.add_argument("--time-only", action="store_true", help="time one search and stop")
    args = ap.parse_args()
    N_TRIALS = args.trials

    pat, bags = load_bags(args.encoder)
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    if args.time_only:
        t0 = time.time()
        print(search(bags, y, inst, N_TRIALS), f"{time.time() - t0:.1f} s per search", flush=True)
        return

    frozen, p = frozen_bo(bags, y, inst)
    harness.evaluate(
        f"probe_{args.encoder}_bo", bo_logreg, bags,
        f"D3 + nested Bayesian optimisation: GP sampler, {N_TRIALS} trials ({N_STARTUP} random) per training fold, "
        f"each scored by 4-fold inner institution-grouped CV; space pool {{mean, mean+std}}, PCA {{none,8..128}}, "
        f"C 1e-5..1 (log), institution balancing 0..1; B1-gated tiles; chosen on all patients: {p}",
        n_perm=args.perm, frozen=frozen)
    c = pd.DataFrame(CHOSEN[:25])  # evaluate() calls fit_predict on the 5 seeds x 5 outer folds first
    print("\nconfigurations chosen in the 25 outer training folds:")
    print(c.assign(C=c.C.map("{:.1e}".format)).value_counts(["pool", "pca"]).to_string())
    print(f"C: median {c.C.median():.1e}, range {c.C.min():.1e} to {c.C.max():.1e}")


if __name__ == "__main__":
    main()
