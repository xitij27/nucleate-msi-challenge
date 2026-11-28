"""Shared, leakage-free evaluation harness for all MSI approaches.

Every approach is evaluated on the SAME patient folds (comparison/splits.csv):
StratifiedGroupKFold(n_splits=5) grouped by hospital_site, stratified by label,
for 5 seeds. Out-of-fold (OOF) probabilities go to comparison/oof/<name>.csv and
test predictions (model refit on all 265 train patients) to comparison/test_pred/<name>.csv.

Works both locally and on the cluster: paths are resolved from MSI_ROOT
(directory that contains data/), defaulting to the parent of this file.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("MSI_ROOT", HERE.parent))
DATA = ROOT / "data"
COMP = Path(os.environ.get("MSI_COMP", HERE))
SEEDS = [0, 1, 2, 3, 4]
N_FOLDS = 5
# CV grouping: "site" (TCGA tissue-source-site code, original comparison) or "institution"
# (site codes of the same institution merged, e.g. Indivumed AA+AG; from tcga_tss_codes.csv).
GROUP = os.environ.get("MSI_GROUP", "site")
SUFFIX = "" if GROUP == "site" else "_inst"


def odir(kind):
    """Output directory for oof / test_pred / meta / inner, separate per grouping."""
    d = COMP / f"{kind}{SUFFIX}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- data
def load_meta():
    tr = pd.read_csv(DATA / "train_metadata.csv")
    te = pd.read_csv(DATA / "test_metadata.csv")
    tr["split"], te["split"] = "train", "test"
    te["label"] = np.nan
    return tr, te


def patients():
    """One row per patient (train then test), with y (1 = MSIMUT, NaN for test)."""
    tr, te = load_meta()
    p = pd.concat([tr, te]).groupby("patient_id", sort=False).agg(
        site=("hospital_site", "first"), split=("split", "first"), label=("label", "first"),
        n_tiles=("image_id", "size")).reset_index()
    p["y"] = (p["label"] == "MSIMUT").astype(float)
    p.loc[p.split == "test", "y"] = np.nan
    tss = COMP / "tcga_tss_codes.csv"
    if tss.exists():
        m = pd.read_csv(tss).set_index("tss_code")
        p["institution"] = p.site.map(m.institution_short).fillna(p.site)
        p["project"] = p.site.map(m.tcga_project)
    return p


def make_splits(force=False, group=None):
    group = group or GROUP
    path = COMP / ("splits.csv" if group == "site" else "splits_institution.csv")
    if path.exists() and not force:
        out = pd.read_csv(path)
    else:
        p = patients()
        p = p[p.split == "train"].reset_index(drop=True)
        out = p[["patient_id", "site", "institution", "project", "y"]].copy()
        for s in SEEDS:
            sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=s)
            fold = np.full(len(p), -1)
            for k, (_, te) in enumerate(sgkf.split(p, p.y.astype(int), groups=p[group])):
                fold[te] = k
            out[f"fold_seed{s}"] = fold
        out.to_csv(path, index=False)
    if "institution" not in out.columns:  # old site splits file
        pi = patients().set_index("patient_id")
        out["institution"] = out.patient_id.map(pi.institution)
        out["project"] = out.patient_id.map(pi.project)
    out["group"] = out[group]
    return out


_SPLITS = {}


def get_splits():
    if GROUP not in _SPLITS:
        _SPLITS[GROUP] = make_splits()
    return _SPLITS[GROUP].copy()


# ----------------------------------------------------------------------------- models
def lr_pipeline(C=None, pca=None, inner_groups=True):
    """Imputer -> scaler -> optional PCA -> balanced L2 logistic regression.
    C=None means C is chosen by an inner site-grouped CV on the training fold only."""
    steps = [SimpleImputer(strategy="median"), StandardScaler()]
    if pca:
        steps.append(PCA(n_components=pca, random_state=0, svd_solver="randomized" if pca > 50 else "auto"))
    steps.append(LogisticRegression(C=C if C else 1.0, class_weight="balanced", max_iter=5000))
    return make_pipeline(*steps)


C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]


def fit_lr_inner(X, y, groups, pca=None, C=None, seed=0):
    """Fit LR; if C is None choose C on an inner StratifiedGroupKFold(3) by site (train fold only)."""
    if C is None:
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + seed)
        splits = list(inner.split(X, y, groups))
        best, bestC = -1, C_GRID[0]
        for c in C_GRID:
            s = []
            for a, b in splits:
                m = lr_pipeline(c, pca and min(pca, len(a) - 1)).fit(X[a], y[a])
                if len(np.unique(y[b])) == 2:
                    s.append(roc_auc_score(y[b], m.predict_proba(X[b])[:, 1]))
            if np.mean(s) > best:
                best, bestC = np.mean(s), c
        C = bestC
    return lr_pipeline(C, pca).fit(X, y), C


def cv_patient_table(name, table: pd.DataFrame, feature_cols=None, pca=None, C=None,
                     fit_fn=None, save=True, meta=None):
    """Evaluate a patient-level table (index or column patient_id) with the shared folds.

    fit_fn(Xtr, ytr, groups_tr, seed) -> object with predict_proba; default = inner-CV L2 LR.
    Returns (oof_df, test_df)."""
    t0 = time.time()
    table = table.set_index("patient_id") if "patient_id" in table.columns else table
    sp = get_splits()
    p = patients().set_index("patient_id")
    if feature_cols is None:
        feature_cols = [c for c in table.columns if np.issubdtype(table[c].dtype, np.number)]
    tr_ids = sp.patient_id.values
    te_ids = p.index[p.split == "test"].values
    Xtr = table.loc[tr_ids, feature_cols].to_numpy(float)
    Xte = table.loc[te_ids, feature_cols].to_numpy(float)
    y = sp.y.values.astype(int)
    g = sp.group.values
    if fit_fn is None:
        fit_fn = lambda X, yy, gg, s: fit_lr_inner(X, yy, gg, pca=pca, C=C, seed=s)[0]
    rows = []
    for s in SEEDS:
        fold = sp[f"fold_seed{s}"].values
        prob = np.zeros(len(sp))
        for k in range(N_FOLDS):
            tr, te = fold != k, fold == k
            m = fit_fn(Xtr[tr], y[tr], g[tr], s)
            prob[te] = m.predict_proba(Xtr[te])[:, 1]
        rows.append(pd.DataFrame({"patient_id": tr_ids, "seed": s, "prob": prob}))
    oof = pd.concat(rows, ignore_index=True)
    final = fit_fn(Xtr, y, g, 0)
    test = pd.DataFrame({"patient_id": te_ids, "prob_msi": final.predict_proba(Xte)[:, 1]})
    if save:
        save_preds(name, oof, test, runtime_min=(time.time() - t0) / 60, meta=meta)
    return oof, test


def save_preds(name, oof, test, runtime_min=None, meta=None):
    oof.to_csv(odir("oof") / f"{name}.csv", index=False)
    if test is not None:
        test.to_csv(odir("test_pred") / f"{name}.csv", index=False)
    if meta is not None or runtime_min is not None:
        m = dict(meta or {})
        if runtime_min is not None:
            m["eval_runtime_min"] = round(runtime_min, 2)
        mp = odir("meta") / f"{name}.json"
        old = json.loads(mp.read_text()) if mp.exists() else {}
        old.update(m)
        mp.write_text(json.dumps(old, indent=1))
    a = seed_aurocs(oof)
    print(f"[{name}] AUROC {np.mean(a):.3f} ± {np.std(a):.3f}  (seeds {np.round(a, 3)})", flush=True)


# ----------------------------------------------------------------------------- metrics
def _y_of(ids):
    sp = get_splits().set_index("patient_id")
    return sp.loc[ids, "y"].values.astype(int)


def seed_aurocs(oof):
    out = []
    for s, d in oof.groupby("seed"):
        out.append(roc_auc_score(_y_of(d.patient_id.values), d.prob.values))
    return np.array(out)


def seed_avg(oof):
    """Seed-averaged OOF probability per patient (rank-averaged to be scale free)."""
    d = oof.copy()
    d["r"] = d.groupby("seed").prob.rank(pct=True)
    a = d.groupby("patient_id").agg(prob=("prob", "mean"), rank=("r", "mean")).reset_index()
    a["y"] = _y_of(a.patient_id.values)
    return a


def bootstrap_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) == 2:
            vals.append(roc_auc_score(y[b], p[b]))
    return np.percentile(vals, [2.5, 97.5])


def sensitivity_metrics(y, p, target):
    """Threshold = highest score keeping MSI sensitivity >= target (on OOF).
    Patients below it are called 'MSS, skip confirmatory lab test'."""
    order = np.sort(p[y == 1])
    n_pos = len(order)
    k_allowed_miss = int(np.floor((1 - target) * n_pos + 1e-9))
    thr = order[k_allowed_miss]  # predicting positive if p >= thr keeps n_pos - k misses
    called_neg = p < thr
    return dict(thr=float(thr), frac_skip=float(called_neg.mean()),
                frac_mss_skip=float(called_neg[y == 0].mean()),
                msi_missed=int((called_neg & (y == 1)).sum()), sens=float(1 - (called_neg & (y == 1)).sum() / n_pos))


def tests_saved_curve(y, p):
    ths = np.unique(p)
    rows = []
    for t in ths:
        neg = p < t
        rows.append((float((~neg[y == 1]).mean()), float(neg.mean()), int((neg & (y == 1)).sum())))
    return pd.DataFrame(rows, columns=["sensitivity", "frac_skip", "msi_missed"])


def site_leakage(rep: pd.DataFrame, min_pat=7, pca=32, seed=0, target="site", return_pred=False):
    """Balanced accuracy for predicting hospital site from a patient representation (train patients,
    sites with >= min_pat patients, 5-fold patient-level stratified CV). Chance = 1/#sites."""
    rep = rep.set_index("patient_id") if "patient_id" in rep.columns else rep
    sp = get_splits().set_index("patient_id")
    ids = [i for i in sp.index if i in rep.index]
    site = sp.loc[ids, target]
    keep = site.map(site.value_counts()) >= min_pat
    ids = list(site.index[keep])
    X = rep.loc[ids].select_dtypes("number").to_numpy(float)
    s = site.loc[ids].values
    n_comp = min(pca, X.shape[1], int(len(ids) * 0.8) - 1)
    pred = np.empty(len(ids), dtype=object)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, s):
        steps = [SimpleImputer(strategy="median"), StandardScaler()]
        if X.shape[1] > n_comp:
            steps.append(PCA(n_components=n_comp, random_state=0))
        steps.append(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
        m = make_pipeline(*steps).fit(X[a], s[a])
        pred[b] = m.predict(X[b])
    if return_pred:
        return s, pred
    return float(balanced_accuracy_score(s, pred)), 1.0 / len(np.unique(s))


def save_rep(name, rep: pd.DataFrame):
    """Save the patient representation used for site-leakage."""
    (COMP / "reps").mkdir(exist_ok=True, parents=True)
    rep = rep if "patient_id" in rep.columns else rep.reset_index()
    rep.to_csv(COMP / "reps" / f"{name}.csv.gz", index=False, float_format="%.5g")


if __name__ == "__main__":
    sp = make_splits()
    for s in SEEDS:
        c = sp.groupby(f"fold_seed{s}").agg(n=("y", "size"), pos=("y", "sum"), sites=("site", "nunique"))
        print(f"seed {s}:", c.to_dict("list"))
