#!/usr/bin/env python
"""WP7: eight alternatives to the plain Phikon probe, each a harness fit_predict on the same B1-gated tiles.

They aim at what keeps probe_phikon from being a candidate (WORKPLAN.md 2.4): its institution memory
(sibling shift -0.21 score SD), and the instability of fitting 768 coefficients to 48 positives. Every
hyperparameter below was fixed before any of these models was scored (BOUNDARIES.md B6, B7). The only
tuned one is the L2 strength C, chosen inside each training fold by the harness's inner 4-fold
institution-grouped CV over the same 5-point grid as tuned_logreg; each tuned model also has a frozen
variant (C chosen once on all training patients) for the sibling check (B4 step 5).

  glmm        logistic regression with an institution random intercept (prior SD 1 on the logit scale).
              The intercepts absorb each institution's MSI base rate while training; prediction uses
              intercept 0, the right value for an unseen site.
  pseudobag   the probe trained on each patient's full-bag mean plus 20 means of random 10-30-tile subsets,
              each patient weighted 1 in total. Augmentation, and robustness to bag size (B10) by design.
  dann        a small MLP (768 -> 64) with a gradient-reversal institution head trained on MSS patients only
              (A5), so it drops institution information without dropping case mix. Untuned: dropout 0.5,
              weight decay 1e-3, Adam 1e-3, 200 full-batch epochs, adversarial weight ramped to 1, 5 seeds.
  inlp        iterative nullspace projection: 10 rounds of a ridge classifier for institution on the MSS
              training patients, each round's directions projected out of every patient's mean embedding.
  coral       label-free alignment of the validation patients to the training patients (CORAL: tile-level
              mean and Ledoit-Wolf covariance). It uses only the validation fold's own tiles, so the final
              pipeline may do the same with the test tiles (B8).
  tabpfn      TabPFN v2 (pretrained on synthetic tables only, no pathology data, no labels from anywhere)
              on the 32 leading principal components of the mean embedding, PCA fitted in the fold.
  quantile    distribution pooling: the 25th, 50th and 75th percentile of each patient's tiles along the
              16 leading principal components (PCA on the fold's training tiles). No max or top-k (bag size).
  instance    the probe trained on tiles instead of patients: every tile carries its patient's label,
              weighted 1/n_tiles so each patient counts once; a patient's score is its mean tile score.

Usage (from the project root; logs wp7_<model> to the ledger):

  .venv/bin/python -I scripts/robust_probes.py <model> [--perm 50] [--threads 4] [--time-only]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness  # noqa: E402
from harness import choose_C, logreg, pool_mean  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)
C_GRID = np.logspace(-4, 0, 5)  # the grid of harness.choose_C


def balanced_weights(y):
    """sklearn's class_weight='balanced' as per-sample weights."""
    n, pos = len(y), y.sum()
    return np.where(y == 1, n / (2 * pos), n / (2 * (n - pos)))


# 1. Mixed-effects logistic regression ------------------------------------------------------------------
TAU = 1.0  # prior SD of the institution intercepts on the logit scale (institution MSI rates span ~0-40%)


def glmm_fit(X, y, groups, C):
    """Posterior mode of sum_i cw_i * logloss_i + |w|^2 / (2C) + |u|^2 / (2 TAU^2): the same penalty on w
    as sklearn's LogisticRegression(C), plus a random intercept u per institution. Returns (w, b)."""
    g = pd.factorize(groups)[0]
    n, d, k = X.shape[0], X.shape[1], g.max() + 1
    cw = balanced_weights(y)

    def f(theta):
        w, b, u = theta[:d], theta[d], theta[d + 1:]
        z = X @ w + b + u[g]
        p = 1 / (1 + np.exp(-z))
        loss = np.sum(cw * (np.logaddexp(0, z) - y * z)) + w @ w / (2 * C) + u @ u / (2 * TAU**2)
        r = cw * (p - y)
        grad = np.concatenate([X.T @ r + w / C, [r.sum()], np.bincount(g, r, k) + u / TAU**2])
        return loss, grad

    theta = minimize(f, np.zeros(d + 1 + k), jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x
    return theta[:d], theta[d]


def glmm(bags_tr, y_tr, bags_va, groups_tr, C=None):
    X, Xv = pool_mean(bags_tr), pool_mean(bags_va)
    if C is None:  # inner institution-grouped CV, exactly as harness.choose_C, but scoring the GLMM itself
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(X, y_tr, groups_tr))
        auc = []
        for c in C_GRID:
            a = []
            for tr, va in inner:
                sc = StandardScaler().fit(X[tr])
                w, b = glmm_fit(sc.transform(X[tr]), y_tr[tr], groups_tr[tr], c)
                a.append(roc_auc_score(y_tr[va], sc.transform(X[va]) @ w + b))
            auc.append(np.mean(a))
        C = C_GRID[int(np.argmax(auc))]
    sc = StandardScaler().fit(X)
    w, b = glmm_fit(sc.transform(X), y_tr, groups_tr, C)
    return sc.transform(Xv) @ w + b, C  # intercept 0 for every validation institution


# 2. Pseudo-bag augmentation ----------------------------------------------------------------------------
N_PSEUDO, PSEUDO_LO, PSEUDO_HI = 20, 10, 30


def pseudo_rows(bags, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for b in bags:
        rows.append(b.mean(0))
        for _ in range(N_PSEUDO):
            k = min(int(rng.integers(PSEUDO_LO, PSEUDO_HI + 1)), len(b))
            rows.append(b[rng.choice(len(b), k, replace=False)].mean(0))
    return np.stack(rows)


def pseudobag(bags_tr, y_tr, bags_va, groups_tr, C=None):
    # C from the plain probe's inner CV: each patient's rows weigh 1 in total, so the loss has the same scale
    C = C if C is not None else choose_C(pool_mean(bags_tr), y_tr, groups_tr)
    X, y = pseudo_rows(bags_tr), np.repeat(y_tr, N_PSEUDO + 1)
    m = logreg(C).fit(X, y, logisticregression__sample_weight=np.full(len(y), 1 / (N_PSEUDO + 1)))
    return m.decision_function(pool_mean(bags_va)), C


# 3. Domain-adversarial MLP -----------------------------------------------------------------------------
DANN_SEEDS, DANN_EPOCHS, DANN_HIDDEN, DANN_LAMBDA = 5, 200, 64, 1.0


def dann(bags_tr, y_tr, bags_va, groups_tr, C=None):
    import torch
    from torch import nn

    torch.set_num_threads(1)  # the thread count of the logged run; threaded sums change the last digits
    sc = StandardScaler().fit(pool_mean(bags_tr))
    X = torch.tensor(sc.transform(pool_mean(bags_tr)), dtype=torch.float32)
    Xv = torch.tensor(sc.transform(pool_mean(bags_va)), dtype=torch.float32)
    y = torch.tensor(y_tr, dtype=torch.float32)
    mss = y_tr == 0
    inst = pd.Series(groups_tr[mss])
    keep = inst.map(inst.value_counts()).to_numpy() >= 2  # an institution needs 2+ MSS patients to be learnt
    idx = np.flatnonzero(mss)[keep]
    g, k = torch.tensor(pd.factorize(groups_tr[idx])[0]), len(set(groups_tr[idx]))
    pos_weight = torch.tensor((len(y_tr) - y_tr.sum()) / y_tr.sum(), dtype=torch.float32)

    class Reverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad):
            return -ctx.lam * grad, None

    out = np.zeros(len(bags_va))
    for s in range(DANN_SEEDS):
        torch.manual_seed(s)
        enc = nn.Sequential(nn.Dropout(0.2), nn.Linear(X.shape[1], DANN_HIDDEN), nn.ReLU(), nn.Dropout(0.5))
        head, adv = nn.Linear(DANN_HIDDEN, 1), nn.Linear(DANN_HIDDEN, max(k, 2))
        params = [*enc.parameters(), *head.parameters(), *adv.parameters()]
        opt = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-3)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        for e in range(DANN_EPOCHS):
            lam = DANN_LAMBDA * (2 / (1 + np.exp(-10 * e / DANN_EPOCHS)) - 1)  # Ganin et al.'s ramp
            z = enc(X)
            loss = bce(head(z).squeeze(1), y)
            if k >= 2:
                loss = loss + nn.functional.cross_entropy(adv(Reverse.apply(z[idx], lam)), g)
            opt.zero_grad()
            loss.backward()
            opt.step()
        enc.eval()
        with torch.no_grad():
            out += head(enc(Xv)).squeeze(1).numpy() / DANN_SEEDS
    return out, None


# 4. Iterative nullspace projection ---------------------------------------------------------------------
INLP_ROUNDS = 10


def inlp_projection(Xs, groups, y):
    """Projection matrix that removes INLP_ROUNDS rounds of institution directions, learnt on MSS patients."""
    mss = y == 0
    inst = pd.Series(groups[mss])
    keep = inst.map(inst.value_counts()).to_numpy() >= 2
    Z, g = Xs[mss][keep], groups[mss][keep]
    d, P, dirs = Xs.shape[1], np.eye(Xs.shape[1]), []
    if len(set(g)) < 2:
        return P
    for _ in range(INLP_ROUNDS):
        dirs.append(np.atleast_2d(RidgeClassifier(alpha=1.0).fit(Z @ P, g).coef_))
        Q, _ = np.linalg.qr(np.vstack(dirs).T)
        P = np.eye(d) - Q @ Q.T
    return P


def inlp(bags_tr, y_tr, bags_va, groups_tr, C=None):
    sc = StandardScaler().fit(pool_mean(bags_tr))
    X, Xv = sc.transform(pool_mean(bags_tr)), sc.transform(pool_mean(bags_va))
    P = inlp_projection(X, groups_tr, y_tr)
    C = C if C is not None else choose_C(X @ P, y_tr, groups_tr)
    return logreg(C).fit(X @ P, y_tr).decision_function(Xv @ P), C


# 5. CORAL alignment of the validation fold -------------------------------------------------------------
def _msqrt(S, inverse=False):
    v, V = np.linalg.eigh(S)
    v = np.clip(v, 1e-8, None) ** (-0.5 if inverse else 0.5)
    return (V * v) @ V.T


def coral(bags_tr, y_tr, bags_va, groups_tr, C=None):
    T, S = np.vstack(list(bags_tr)), np.vstack(list(bags_va))  # training and validation tiles
    sc = StandardScaler().fit(T)
    T, S = sc.transform(T), sc.transform(S)
    lt, ls = LedoitWolf().fit(T), LedoitWolf().fit(S)
    A = _msqrt(ls.covariance_, inverse=True) @ _msqrt(lt.covariance_)
    X = sc.transform(pool_mean(bags_tr))
    Xv = (sc.transform(pool_mean(bags_va)) - ls.location_) @ A + lt.location_  # affine, so it commutes with the mean
    C = C if C is not None else choose_C(X, y_tr, groups_tr)
    return logreg(C).fit(X, y_tr).decision_function(Xv), C


# 6. TabPFN ---------------------------------------------------------------------------------------------
TABPFN_PCS, TABPFN_ESTIMATORS = 32, 4


def tabpfn(bags_tr, y_tr, bags_va, groups_tr, C=None):
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    from threadpoolctl import threadpool_limits

    # TabPFN turns last-digit differences in its input into score changes of up to 0.2 logit: the BLAS thread
    # count alone (1 vs 3, through the PCA) does it. Fix the threads at the logged run's 3 for BLAS and torch,
    # or harness.show cannot reproduce it on another machine.
    torch.set_num_threads(3)
    with threadpool_limits(3, user_api="blas"):
        sc = StandardScaler().fit(pool_mean(bags_tr))
        pca = PCA(TABPFN_PCS, random_state=0).fit(sc.transform(pool_mean(bags_tr)))
        X, Xv = (pca.transform(sc.transform(pool_mean(b))) for b in (bags_tr, bags_va))
        m = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu", random_state=0,
                                                         n_estimators=TABPFN_ESTIMATORS).fit(X, y_tr)
        p = np.clip(m.predict_proba(Xv)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)), None


# 7. Quantile pooling -----------------------------------------------------------------------------------
QUANT_PCS, QUANTILES = 16, (25, 50, 75)


def quantile(bags_tr, y_tr, bags_va, groups_tr, C=None):
    T = np.vstack(list(bags_tr))
    sc = StandardScaler().fit(T)
    pca = PCA(QUANT_PCS, random_state=0).fit(sc.transform(T))

    def feats(bags):
        return np.stack([np.percentile(pca.transform(sc.transform(b)), QUANTILES, axis=0).ravel() for b in bags])
    X = feats(bags_tr)
    C = C if C is not None else choose_C(X, y_tr, groups_tr)
    return logreg(C).fit(X, y_tr).decision_function(feats(bags_va)), C


# 8. Instance-level training ----------------------------------------------------------------------------
def instance(bags_tr, y_tr, bags_va, groups_tr, C=None):
    C = C if C is not None else choose_C(pool_mean(bags_tr), y_tr, groups_tr)
    X = np.vstack(list(bags_tr))
    n = np.array([len(b) for b in bags_tr])
    y, w = np.repeat(y_tr, n), np.repeat(1 / n, n)  # each patient weighs 1, as in the patient-level probe
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(sc.transform(X), y, sample_weight=w)
    # a linear tile score averaged over the tiles equals the score of the mean tile
    return m.decision_function(sc.transform(pool_mean(bags_va))), C


MODELS = {
    "glmm": (glmm, "logistic regression with an institution random intercept (prior SD 1, logit scale), "
                   "intercept 0 at prediction; C tuned by inner institution-grouped CV of the GLMM itself"),
    "pseudobag": (pseudobag, f"probe trained on each patient's full-bag mean plus {N_PSEUDO} means of random "
                             f"{PSEUDO_LO}-{PSEUDO_HI}-tile subsets, each patient weighted 1; C from the plain probe's inner CV"),
    "dann": (dann, f"MLP 768-{DANN_HIDDEN} (dropout 0.2/0.5) with a gradient-reversal institution head on MSS "
                   f"patients only (A5); Adam 1e-3, weight decay 1e-3, {DANN_EPOCHS} full-batch epochs, lambda ramped "
                   f"to {DANN_LAMBDA}, {DANN_SEEDS} seeds averaged; untuned"),
    "inlp": (inlp, f"iterative nullspace projection: {INLP_ROUNDS} rounds of ridge institution classifiers on "
                   f"MSS training patients projected out of the standardised mean embedding, then tuned probe"),
    "coral": (coral, "CORAL: validation patients' mean embeddings aligned to the training tiles' mean and "
                     "Ledoit-Wolf covariance, estimated from the validation fold's own tiles (B8: the final "
                     "pipeline does the same with the test tiles); then tuned probe"),
    "tabpfn": (tabpfn, f"TabPFN v2 classifier (Prior Labs; pretrained on synthetic data only, no TCGA, no labels) "
                       f"on {TABPFN_PCS} principal components of the mean embedding, {TABPFN_ESTIMATORS} estimators; untuned"),
    "quantile": (quantile, f"quantile pooling: percentiles {QUANTILES} of each patient's tiles along {QUANT_PCS} "
                           f"principal components (PCA on the fold's training tiles), then tuned probe"),
    "instance": (instance, "tile-level probe: tiles carry the patient label, weighted 1/n_tiles; patient score = "
                           "mean tile score; C from the patient-level probe's inner CV"),
}


def as_fit_predict(model):
    return lambda tr, y_tr, va, groups_tr: model(tr, y_tr, va, groups_tr)[0]


def frozen(model, bags, y, groups):
    """C chosen once on all training patients; everything else is refitted in each draw (B4 step 5)."""
    C = model(bags, y, bags[:1], groups)[1]
    print(f"C chosen on all training patients: {C}", flush=True)
    return (lambda tr, y_tr, va, groups_tr: model(tr, y_tr, va, groups_tr, C=C)[0]), C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--perm", type=int, default=50)
    ap.add_argument("--time-only", action="store_true", help="time one fit on all patients and stop")
    ap.add_argument("--own-ledger", action="store_true",
                    help="log to cache/ledger_wp7_<model>.csv instead of the shared ledger (for parallel runs)")
    args = ap.parse_args()

    from bayes_probe import load_bags
    pat, bags = load_bags("phikon")
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    model, desc = MODELS[args.model]
    if args.time_only:
        t0 = time.time()
        model(bags, y, bags[:20], inst)
        print(f"{args.model}: {time.time() - t0:.1f} s per fit_predict (x ~950 for one evaluation)", flush=True)
        return

    fz, C = frozen(model, bags, y, inst) if args.model not in ("dann", "tabpfn") else (None, None)
    notes = f"WP7, Phikon mean embedding of B1-gated tiles: {desc}" + (f"; C on all patients {C:g}" if C else "")
    if args.own_ledger:  # parallel runs would overwrite each other's rows: write one file each, merge afterwards
        harness.LEDGER = f"cache/ledger_wp7_{args.model}.csv"
    harness.evaluate(f"wp7_{args.model}", as_fit_predict(model), bags, notes, n_perm=args.perm, frozen=fz)


if __name__ == "__main__":
    main()
