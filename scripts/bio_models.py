#!/usr/bin/env python
"""WP3 models on the handcrafted features (notebooks/07_bio_features.ipynb section 0.5; docs/WORKPLAN.md WP3).

Bags hold the raw per-tile quantities of scripts/bio_features.py (TILE_COLS) for each patient's B1-gated training
tiles that pass quality control (amendment 2). bio_features.patient_features turns them into the 17 features
inside fit_predict, so the harness's 20-tile check recomputes them from the subsample (B10).

  enet  wp3_bio_enet: all 17 features, median-imputed and standardised inside the fold; class-balanced elastic-net
        logistic regression (l1_ratio 0.5, saga), C from logspace(-3, 1, 9) chosen by the inner CV of
        harness.choose_C (4 folds grouped by institution, best AUROC). The frozen variant fixes C at the value
        chosen on all training patients.
  til   wp3_bio_til: lym_density alone; class-balanced logistic regression without penalty (one slope).

Usage (from the project root; laptop: about 20 and 5 min):

  .venv/bin/python -I scripts/bio_models.py enet til
  .venv/bin/python -I scripts/bio_models.py enet til --ledger PATH   # log to PATH instead (parallel runs)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script folder off sys.path
import bio_features as bf  # noqa: E402
import harness  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
C_GRID = np.logspace(-3, 1, 9)  # notebook 07 section 0.5
FEAT_MS_PER_TILE = 59           # scripts/bio_features.py on the laptop: 254 s for 17,283 tiles with 4 processes


def load_bags() -> np.ndarray:
    """One matrix of TILE_COLS per load_patients() patient: its gated training tiles that pass quality control."""
    tiles = harness.gated_tiles().merge(pd.read_csv(bf.OUT), on="image_id", validate="1:1")
    return harness.make_bags(bf.bag_matrix(tiles[bf.qc_pass(tiles)]), harness.load_patients(), bf.TILE_COLS)


def enet(C: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, l1_ratio=0.5, solver="saga", class_weight="balanced", random_state=0,
                                            max_iter=20000))


def choose_C_enet(X, y, groups) -> float:
    """harness.choose_C's inner CV (4 folds grouped by institution, best AUROC) over C_GRID."""
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(X, y, groups))
    search = GridSearchCV(enet(1.0), {"logisticregression__C": C_GRID}, scoring="roc_auc", cv=inner)
    return search.fit(X, y).best_params_["logisticregression__C"]


def bio_enet(bags_tr, y_tr, bags_va, groups_tr, C=None):
    X, Xv = bf.patient_matrix(bags_tr), bf.patient_matrix(bags_va)
    C = C if C is not None else choose_C_enet(X, y_tr, groups_tr)
    return enet(C).fit(X, y_tr).decision_function(Xv), C


TIL = bf.FEATURES.index("lym_density")


def bio_til(bags_tr, y_tr, bags_va, groups_tr=None, C=None):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=np.inf, class_weight="balanced"))
    X, Xv = bf.patient_matrix(bags_tr)[:, [TIL]], bf.patient_matrix(bags_va)[:, [TIL]]
    return m.fit(X, y_tr).decision_function(Xv), None


def as_fit_predict(model):
    return lambda tr, y_tr, va, groups_tr: model(tr, y_tr, va, groups_tr)[0]


def frozen_enet(bags, y, groups):
    C = choose_C_enet(bf.patient_matrix(bags), y, groups)
    return (lambda tr, y_tr, va, groups_tr=None: bio_enet(tr, y_tr, va, groups_tr, C=C)[0]), C


def coefficients(bags, y, groups) -> pd.DataFrame:
    """The final elastic net (C chosen on all training patients) refitted on all of them: log-odds per SD of each
    feature, next to the sign notebook 07 section 0.4 expects."""
    C = choose_C_enet(bf.patient_matrix(bags), y, groups)
    m = enet(C).fit(bf.patient_matrix(bags), y)
    coef = m.named_steps["logisticregression"].coef_[0]
    exp = pd.DataFrame(bf.EXPECTED, index=["expected", "prior"]).T
    out = pd.DataFrame({"coef": coef}, index=bf.FEATURES).join(exp)
    out["agrees"] = np.where(out.coef == 0, "zeroed", np.where(np.sign(out.coef) == out.expected, "yes", "NO"))
    out.attrs["C"] = C
    return out


NOTES = {"wp3_bio_enet": "WP3 (C2-C7): the 17 pre-registered handcrafted features of notebook 07 (section 0.4, "
                         "amendments 1-2: TILs, IELs, lymphoid tiles, mucin, lumens, glands, solid growth, nuclear "
                         "density, necrosis, nuclear size, pleomorphism and eccentricity, H-channel GLCM, and SDs "
                         "across tiles), per patient over B1-gated tiles passing quality control, median-imputed and "
                         "standardised; class-balanced elastic-net logistic regression (l1_ratio 0.5, saga with "
                         "random_state 0), C by inner institution-grouped CV over logspace(-3, 1, 9); no external "
                         "model",
         "wp3_bio_til": "WP3 (C2): lymphocyte density alone (small, round nuclei in the darkest third of each "
                        "tile's nuclei, per mm2 of tissue; notebook 07, amendments 1-2), mean over B1-gated tiles "
                        "passing quality control; class-balanced logistic regression without penalty; no external "
                        "model"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", choices=["enet", "til"])
    ap.add_argument("--ledger", help="log to this file instead of results/experiments.csv")
    args = ap.parse_args()
    if args.ledger:
        harness.LEDGER = args.ledger
    pat = harness.load_patients()
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    bags = load_bags()
    for m in args.models:
        t0 = time.time()
        if m == "enet":
            fp, C = frozen_enet(bags, y, inst)
            print(f"wp3_bio_enet: C chosen on all training patients: {C:g}", flush=True)
            harness.evaluate("wp3_bio_enet", as_fit_predict(bio_enet), bags, NOTES["wp3_bio_enet"] +
                             f"; C on all patients {C:g}", frozen=fp, feat_ms_per_tile=FEAT_MS_PER_TILE)
        else:
            harness.evaluate("wp3_bio_til", as_fit_predict(bio_til), bags, NOTES["wp3_bio_til"],
                             feat_ms_per_tile=FEAT_MS_PER_TILE)
        print(f"{m}: evaluation took {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
