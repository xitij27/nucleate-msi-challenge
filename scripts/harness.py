#!/usr/bin/env python
"""Validation harness (docs/APPROACHES.md section 1). Every model plugs in here, so numbers stay comparable.

A model is fit_predict(bags_tr, y_tr, bags_va, groups_tr) -> one score per validation patient, on a
logit or decision scale (the sibling check averages scores). A bag is one patient's tile-feature matrix
(n_tiles x d); `bags` is an object array of them, aligned with load_patients() (use make_bags).
groups_tr holds the training patients' institutions, only for splitting an inner CV (tuned_logreg),
never as a feature. Everything that learns from data happens inside fit_predict (BOUNDARIES.md B5, B9).

evaluate() runs one model through what APPROACHES.md section 1.2 and BOUNDARIES.md section 8 ask for:
  - pooled out-of-fold AUROC, mean over seeds, with a patient-bootstrap 95% CI;
  - colon-only, mean per-fold, per-institution (>= 3 positives) and training AUROC;
  - the leakage meter: (a) institution predictability of the mean-pooled features, (b) Kruskal-Wallis
    of MSS patients' scores across institutions, (c) full vs small bags among MSS patients, and the
    AUROC with every bag subsampled to 20 tiles, (d) the sibling check and its control;
  - the global and within-institution permutation controls.
It writes one row per experiment name to the ledger results/experiments.csv (B6; re-running a name replaces
its row) and saves the out-of-fold scores to results/oof/<name>.csv, so compare() can pair any two experiments
on the same folds (section 1.3). show() prints a logged experiment without re-running it, after checking that
the given code reproduces its scores; plot_oof() draws its ROC curve and its scores by institution.

Run as a script, it checks itself against scripts/boundary_checks.py (about 10 s on the NucBox):

  .venv/bin/python -I scripts/harness.py
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script folder off sys.path
from boundary_checks import CONTROL_HELD, permutation_null, sibling_check  # noqa: E402

LEDGER, OOF = "results/experiments.csv", "results/oof"


def load_patients() -> pd.DataFrame:
    """The 265 training patients, always in patient_id order, so folds match across experiments."""
    pat = pd.read_csv("derived/patients.csv")
    return pat[pat.split == "train"].sort_values("patient_id").reset_index(drop=True)


def make_bags(tiles: pd.DataFrame, pat: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """One matrix of `cols` per patient of `pat` (tiles in file order)."""
    by = dict(tuple(tiles.groupby("patient_id", sort=False)))
    bags = np.empty(len(pat), dtype=object)
    for i, p in enumerate(pat.patient_id):
        bags[i] = by[p][cols].to_numpy(float)
    return bags


def gated_tiles() -> pd.DataFrame:
    """The training tiles that pass the rule gate of notebook 03 (derived/tile_tissue.csv), in derived/tiles.csv order."""
    t = pd.read_csv("derived/tiles.csv")[["image_id", "patient_id", "split"]].merge(
        pd.read_csv("derived/tile_tissue.csv")[["image_id", "gate"]], on="image_id", validate="1:1")
    return t[t.gate & (t.split == "train")]


def gated_bags(encoder: str) -> np.ndarray:
    """make_bags of cache/<encoder>.npz over gated_tiles(): one embedding matrix per load_patients() patient."""
    path = f"cache/{encoder}.npz"
    assert os.path.exists(path), f"missing {path}: see scripts/embed_tiles.py"
    d = np.load(path)
    emb = gated_tiles().merge(pd.DataFrame(d["X"], columns=d["cols"]).assign(image_id=d["image_id"]),
                              on="image_id", validate="1:1")
    return make_bags(emb, load_patients(), list(d["cols"]))


def pool_mean(bags: np.ndarray) -> np.ndarray:
    return np.stack([b.mean(0) for b in bags])


def logreg(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=1000))


def pooled_logreg(bags_tr, y_tr, bags_va, groups_tr=None):
    """A ready-made fit_predict: mean-pool each bag, standardise, class-balanced logistic regression."""
    return logreg().fit(pool_mean(bags_tr), y_tr).decision_function(pool_mean(bags_va))


def choose_C(X, y, groups):
    """L2 strength with the best AUROC in a 4-fold institution-grouped CV on these patients only."""
    inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(X, y, groups))
    search = GridSearchCV(logreg(), {"logisticregression__C": np.logspace(-4, 0, 5)}, scoring="roc_auc", cv=inner)
    return search.fit(X, y).best_params_["logisticregression__C"]


def tuned_logreg(bags_tr, y_tr, bags_va, groups_tr):
    """pooled_logreg with C chosen inside the training fold by an inner institution-grouped CV, which
    BOUNDARIES.md B6 and B16 require for models with more than about 5 parameters."""
    X = pool_mean(bags_tr)
    return logreg(choose_C(X, y_tr, groups_tr)).fit(X, y_tr).decision_function(pool_mean(bags_va))


def frozen_logreg(bags, y, groups):
    """tuned_logreg with C frozen at the value chosen on all training patients: the model we would submit.
    Pass it to evaluate(frozen=...), so the sibling check measures that model (BOUNDARIES.md B4)."""
    C = choose_C(pool_mean(bags), y, groups)
    return lambda tr, y_tr, va, groups_tr=None: logreg(C).fit(pool_mean(tr), y_tr).decision_function(pool_mean(va))


def subsample(bags: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """At most k tiles per bag, drawn at random and kept in file order."""
    rng, out = np.random.default_rng(seed), np.empty(len(bags), dtype=object)
    for i, b in enumerate(bags):
        out[i] = b[np.sort(rng.permutation(len(b))[:k])]
    return out


def oof_scores(fit_predict, bags, y, groups, seeds=range(5), n_splits=5):
    """Out-of-fold scores and fold numbers, each n_seeds x n_patients, grouped by institution (B1)."""
    scores, folds = np.zeros((len(seeds), len(y))), np.zeros((len(seeds), len(y)), int)
    for i, seed in enumerate(seeds):
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        for k, (tr, va) in enumerate(cv.split(bags, y, groups)):
            assert not set(groups[tr]) & set(groups[va]), "an institution is in training and validation (B1)"
            scores[i, va], folds[i, va] = fit_predict(bags[tr], y[tr], bags[va], groups[tr]), k
    return scores, folds


def bootstrap_ci(y, stat, n_boot=2000, seed=0):
    """Percentile 95% CI of stat(idx) over patient resamples that contain both classes."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            out.append(stat(i))
    return np.percentile(out, [2.5, 97.5])


def institution_predictability(X, inst, seed=7):
    """Balanced accuracy of a logistic regression that predicts the institution from X, on institutions
    with >= 8 patients. Same protocol as DATA.md section 7.1, where raw colour statistics reach 0.32."""
    big = pd.Series(inst).map(pd.Series(inst).value_counts()).to_numpy() >= 8
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pred = cross_val_predict(clf, X[big], inst[big], cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return balanced_accuracy_score(inst[big], pred), 1 / len(set(inst[big]))


def site_effect(s, inst, min_n=3):
    """Kruskal-Wallis of scores across institutions with >= min_n patients: H, p, epsilon^2 = H / (n - 1).
    Each institution sits in one fold per seed, so fold models that differ in score scale add to H (B18)."""
    groups = [g.to_numpy() for _, g in pd.Series(s).groupby(inst) if len(g) >= min_n]
    h, p = kruskal(*groups)
    return h, p, h / (sum(map(len, groups)) - 1)


def evaluate(name, fit_predict, bags, notes="", seeds=range(5), n_perm=50, n_draws=200,
             feat_ms_per_tile=float("nan"), log=True, frozen=None) -> dict:
    """frozen: for a model that tunes hyperparameters inside fit_predict, the same model with them frozen
    at the values chosen on all training patients. The sibling check then uses it: re-tuning in each of
    its draws flips hyperparameters, and the spread that adds hides the shift (docs/RESULTS.md, section 4)."""
    pat = load_patients()
    assert len(bags) == len(pat), "bags must be aligned with load_patients()"
    y = (pat.label == "MSIMUT").to_numpy(int)
    inst, codes = pat.institution.to_numpy(), pat.tss_code.to_numpy()
    colon, mss = (pat.tcga_project == "COAD").to_numpy(), y == 0

    t0 = time.time()
    S, F = oof_scores(fit_predict, bags, y, inst, seeds)
    cv_s, s = time.time() - t0, S.mean(0)
    auc = [roc_auc_score(y, x) for x in S]
    r = {"when": time.strftime("%Y-%m-%d %H:%M"), "cpu": _cpu(), "commit": _commit(), "name": name,
         "notes": notes, "n_seeds": len(S), "auroc": np.mean(auc), "auroc_sd": np.std(auc)}
    r["ci_lo"], r["ci_hi"] = bootstrap_ci(y, lambda i: roc_auc_score(y[i], s[i]))
    r["auroc_colon"] = np.mean([roc_auc_score(y[colon], x[colon]) for x in S])
    r["auroc_fold_mean"] = np.mean([roc_auc_score(y[f == k], x[f == k]) for x, f in zip(S, F) for k in np.unique(f)])
    big = [g for g in pd.Series(inst).value_counts().index if y[inst == g].sum() >= 3]  # largest first
    by_inst = {g: np.mean([roc_auc_score(y[inst == g], x[inst == g]) for x in S]) for g in big}
    r["auroc_inst_sd"] = np.std(list(by_inst.values()))
    short = dict(zip(pat.institution, pat.institution_short))
    r["auroc_by_inst"] = "; ".join(f"{short[g]} {a:.2f}" for g, a in by_inst.items())
    t0 = time.time()
    r["train_auroc"] = roc_auc_score(y, fit_predict(bags, y, bags, inst))
    r["fit_s"], r["cv_s"], r["feat_ms_per_tile"] = time.time() - t0, cv_s, feat_ms_per_tile

    # Leakage meter (APPROACHES.md section 1.2, item 4)
    r["inst_bal_acc"], r["inst_chance"] = institution_predictability(pool_mean(bags), inst)
    r["kw_h"], r["kw_p"], r["kw_eps2"] = site_effect(s[mss], inst[mss])
    r["bag_auroc_mss"] = roc_auc_score(pat.n_tiles.to_numpy()[mss] == 50, s[mss])
    r["auroc_sub20"] = np.mean([roc_auc_score(y, x) for x in oof_scores(fit_predict, subsample(bags, 20), y, inst, seeds)[0]])
    sib = sibling_check(frozen or fit_predict, bags, y, codes, inst, n_draws=n_draws)
    ctrl = sibling_check(frozen or fit_predict, bags, y, codes, inst, held=CONTROL_HELD, n_draws=n_draws)
    r.update(sib_frozen=frozen is not None, sib_shift=sib["shift"], sib_z=sib["z"], ctrl_shift=ctrl["shift"],
             ctrl_z=ctrl["z"])
    # z mixes the shift with how much the model varies between draws; the shift in units of the model's own
    # out-of-fold score SD is comparable across models (docs/RESULTS.md, section 4)
    r.update(sib_shift_sd=sib["shift"] / S.std(1).mean(), ctrl_shift_sd=ctrl["shift"] / S.std(1).mean())

    # Negative controls (B13); NaN when skipped
    r.update(perm_mean=np.nan, perm_p95=np.nan, perm_within_mean=np.nan, perm_within_p95=np.nan)
    if n_perm:
        g = permutation_null(fit_predict, bags, y, inst, n_perm=n_perm)
        w = permutation_null(fit_predict, bags, y, inst, within_groups=True, n_perm=n_perm)
        r.update(perm_mean=g.mean(), perm_p95=np.percentile(g, 95), perm_within_mean=w.mean(),
                 perm_within_p95=np.percentile(w, 95))
    # 0.55 = "clearly above 0.5" for a mean of 50 permuted runs (B13 sets no number)
    r["flags"] = " ".join(f for f, bad in [("sibling", max(abs(sib["z"]), abs(ctrl["z"])) >= 2),  # B4
                                           ("no-signal", r["auroc"] <= r["perm_p95"]),              # B13a
                                           ("perm-leak", r["perm_mean"] > 0.55),                    # B13a
                                           ("inst-rate", r["perm_within_mean"] > 0.55)] if bad) or "none"  # B13b
    _print(r)
    if log:
        os.makedirs(OOF, exist_ok=True)
        pd.DataFrame({"patient_id": pat.patient_id, **{f"seed{k}": x for k, x in zip(seeds, S)}}).to_csv(
            f"{OOF}/{name}.csv", index=False)
        row = pd.DataFrame([r])
        if os.path.exists(LEDGER):  # a re-run of the same name is the same configuration: replace its row
            old = pd.read_csv(LEDGER)
            row = pd.concat([old[old.name != name], row])
        row.to_csv(LEDGER, index=False, float_format="%.4g")  # significant digits, so small p-values survive
    return r


def show(name, fit_predict=None, bags=None) -> pd.Series:
    """Print a logged experiment's summary without re-running it. With fit_predict and bags, first check that
    they reproduce its logged seed-0 out-of-fold scores, so a notebook can skip evaluate() and still prove
    that its code is the code that was logged."""
    if fit_predict is not None:
        pat = load_patients()
        y = (pat.label == "MSIMUT").to_numpy(int)
        s = oof_scores(fit_predict, bags, y, pat.institution.to_numpy(), seeds=[0])[0][0]
        logged = pd.read_csv(f"{OOF}/{name}.csv")
        assert logged.patient_id.equals(pat.patient_id) and np.allclose(s, logged.seed0), \
            f"{name}: this code does not reproduce the logged scores; re-run evaluate()"
        print(f"{name}: this code reproduces the logged seed-0 scores of all {len(s)} patients")
    r = pd.read_csv(LEDGER).set_index("name").loc[name]
    _print({"name": name, **r.to_dict()})
    return r


def plot_oof(name, min_patients=5):
    """ROC curve of the logged out-of-fold scores (averaged over seeds), and the scores of every patient by
    institution: MSS blue, MSIMUT orange. Within-institution separation is signal; institution-wide offsets
    among MSS patients are site effects."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    pat = load_patients()
    y = (pat.label == "MSIMUT").to_numpy(int)
    oof = pd.read_csv(f"{OOF}/{name}.csv")
    assert oof.patient_id.equals(pat.patient_id)
    s = oof.iloc[:, 1:].mean(axis=1).to_numpy()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 2.4]})
    fpr, tpr, _ = roc_curve(y, s)
    a.plot([0, 1], [0, 1], color="#c2c2c2", lw=1, ls="--")
    a.plot(fpr, tpr, color="#191919", lw=1.5)
    a.set(xlabel="false positive rate", ylabel="true positive rate", aspect="equal",
          title=f"ROC, seed-averaged scores: AUROC {roc_auc_score(y, s):.3f}")
    n = pat.institution_short.value_counts()
    order = n[n >= min_patients].index
    rng = np.random.default_rng(0)
    for i, g in enumerate(order):
        for lab, colour in [(0, "#257de0"), (1, "#f47230")]:
            m = (pat.institution_short == g).to_numpy() & (y == lab)
            b.scatter(i + rng.uniform(-0.25, 0.25, m.sum()), s[m], s=12, color=colour, alpha=0.8, lw=0,
                      label=("MSS", "MSIMUT")[lab] if i == 0 else None)
    b.set_xticks(range(len(order)), [f"{g} ({n[g]})" for g in order], rotation=35, ha="right")
    b.set(ylabel="out-of-fold score", title=f"Scores by institution ({min_patients}+ patients)")
    b.legend(frameon=False, loc="upper right")
    fig.suptitle(name, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return fig


def compare(a, b):
    """Paired comparison of two logged experiments on the same patients and folds (APPROACHES.md 1.3)."""
    pat = load_patients()
    y = (pat.label == "MSIMUT").to_numpy(int)
    A, B = (pd.read_csv(f"{OOF}/{n}.csv") for n in (a, b))
    assert A.patient_id.equals(pat.patient_id) and B.patient_id.equals(pat.patient_id), "different patients"
    seeds = [c for c in A.columns[1:] if c in B.columns]
    SA, SB = A[seeds].to_numpy().T, B[seeds].to_numpy().T
    d = np.mean([roc_auc_score(y, p) - roc_auc_score(y, q) for p, q in zip(SA, SB)])
    sa, sb = SA.mean(0), SB.mean(0)
    lo, hi = bootstrap_ci(y, lambda i: roc_auc_score(y[i], sa[i]) - roc_auc_score(y[i], sb[i]))
    print(f"\n{a} minus {b}: AUROC {d:+.3f}, paired 95% CI {lo:+.3f} to {hi:+.3f} ({len(seeds)} shared seeds)"
          + ("; a tie (below 0.05)" if abs(d) < 0.05 else ""))
    return d, lo, hi


def _cpu():
    try:
        return next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def _commit():
    return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()


def _print(r):
    colour_ref = json.load(open("derived/summary.json"))["institution_fingerprint"]["balanced_accuracy"]
    print(f"\n{r['name']}: {r['notes']}\n"
          f"  AUROC {r['auroc']:.3f} (SD {r['auroc_sd']:.3f} over {r['n_seeds']} seeds; 95% CI {r['ci_lo']:.2f}-{r['ci_hi']:.2f})"
          f" | colon only {r['auroc_colon']:.3f} | mean per fold {r['auroc_fold_mean']:.3f} | training {r['train_auroc']:.3f}\n"
          f"  per institution (SD {r['auroc_inst_sd']:.2f}): {r['auroc_by_inst']}\n"
          f"  (a) institution predictability {r['inst_bal_acc']:.2f} (chance {r['inst_chance']:.2f}; 7 raw colour statistics {colour_ref:.2f})\n"
          f"  (b) MSS scores across institutions: Kruskal-Wallis H {r['kw_h']:.1f}, p {r['kw_p']:.2g}, eps2 {r['kw_eps2']:.2f}\n"
          f"  (c) full vs small bags, MSS only: AUROC {r['bag_auroc_mss']:.2f}; all bags cut to 20 tiles: AUROC {r['auroc_sub20']:.3f}\n"
          f"  (d) sibling check{' (frozen hyperparameters)' if r['sib_frozen'] else ''}: shift {r['sib_shift']:+.3f}"
          f" = {r['sib_shift_sd']:+.2f} score SD (z {r['sib_z']:+.1f}); control {r['ctrl_shift']:+.3f}"
          f" = {r['ctrl_shift_sd']:+.2f} score SD (z {r['ctrl_z']:+.1f})\n"
          f"  permutations: global mean {r['perm_mean']:.3f}, 95th pct {r['perm_p95']:.3f}; within institution mean {r['perm_within_mean']:.3f}\n"
          f"  flags: {r['flags']} | one fit on all patients {r['fit_s']:.1f} s, one CV {r['cv_s']:.0f} s,"
          f" features {r['feat_ms_per_tile']:.2f} ms/tile")


if __name__ == "__main__":
    from boundary_checks import COLOUR, colour_model, grouped_oof_auroc

    pat = load_patients()
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    bags = make_bags(pd.read_csv("derived/tiles.csv"), pat, COLOUR)
    assert np.allclose(pool_mean(bags), pat[COLOUR]), "bags are not aligned with patients"

    S, _ = oof_scores(pooled_logreg, bags, y, inst)  # pooled_logreg on these bags = colour_model on patient means
    ref = [grouped_oof_auroc(colour_model, pat[COLOUR].to_numpy(), y, inst, seed=k) for k in range(5)]
    assert np.allclose([roc_auc_score(y, x) for x in S], ref), "folds differ from boundary_checks.py"
    r = evaluate("selfcheck_colour", pooled_logreg, bags, "colour-only reference (BOUNDARIES.md B4)", n_perm=20, log=False)
    assert "sibling" in r["flags"], "the sibling check misses the colour model's known institution memory"
    rng, noise = np.random.default_rng(0), np.empty(len(bags), dtype=object)
    for i, b in enumerate(bags):
        noise[i] = rng.normal(size=b.shape)
    r = evaluate("selfcheck_noise", pooled_logreg, noise, "pure noise (control)", n_perm=20, log=False)
    assert "sibling" not in r["flags"] and r["ci_lo"] < 0.5 < r["ci_hi"], "noise looks like signal"
    print("\nself-check passed")
