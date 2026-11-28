"""Priority 2: honest model selection under institution-grouped CV.

1. Nested CV of the whole selection procedure. For every seed s and outer (institution) fold k, only the inner
   out-of-fold predictions on the outer-TRAIN patients (inner_inst/<config>.csv.gz, from rescore.py) are used to
   pick a configuration with the PRE-REGISTERED RULE below. The chosen configuration's outer-fold predictions are
   then scored. Scores of different folds are put on one scale by Platt scaling fitted on the inner OOF of the
   chosen configuration (outer-train patients only), so pooled AUROC is meaningful.
2. The same rule applied once on the full institution-grouped CV picks the final submission; its prob_msi is
   Platt-calibrated on the seed-averaged OOF scores (AUROC unchanged, values become probabilities).

PRE-REGISTERED RULE (fixed before looking at institution-grouped results):
   a) best = single configuration with the highest AUROC;
   b) if an ensemble is within 0.02 of best, take the best ensemble instead;
   c) if the choice has site leakage > 0.3 and a site-corrected configuration (sitestd/ComBat, or an ensemble whose
      members are all site-corrected or low-leakage) is within 0.02 of the choice, take the best such configuration.
Ensembles = rank averages: fixed ones defined a priori + 'auto' ones built inside the procedure
(top-2 / top-3 encoder families by AUROC, equal weights, and top-3 with weights chosen on the same data).

python comparison/nested.py
"""
import itertools
import json
import os
import sys
from pathlib import Path

os.environ["MSI_GROUP"] = "institution"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, brier_score_loss  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

COMP = C.COMP
FIXED_ENS = {
    "ens_midnight_phikon": ["fm_midnight_1x_tumoursel_lr", "fm_phikon_2x_tumoursel_combat_lr"],
    "ens_trackA_midnight_phikon": ["trackA_bio_enet", "fm_midnight_1x_tumoursel_lr",
                                   "fm_phikon_2x_tumoursel_combat_lr"],
    "ens_trackA_midnight": ["trackA_bio_enet", "fm_midnight_1x_tumoursel_lr"],
}
TOL = 0.02
LEAK_INST = {}
LEAK_MAX = 0.3


def family(name):
    if name.startswith("fm_"):
        return name.split("_")[1].replace("tta", "").replace("cls", "")  # same encoder = same family
    return name.split("_")[0]


def corrected(name):
    return "sitestd" in name or "combat" in name


def load():
    sp = C.get_splits()
    y = dict(zip(sp.patient_id, sp.y.astype(int)))
    cands, oof, inner, leak, test = [], {}, {}, {}, {}
    for f in sorted(C.odir("inner").glob("*.csv.gz")):
        n = f.name[:-7]
        if not (C.odir("oof") / f"{n}.csv").exists():
            continue
        inner[n] = pd.read_csv(f)
        oof[n] = pd.read_csv(C.odir("oof") / f"{n}.csv")
        test[n] = pd.read_csv(C.odir("test_pred") / f"{n}.csv").set_index("patient_id").prob_msi
        m = json.loads((C.odir("meta") / f"{n}.json").read_text())
        leak[n] = m.get("leak_site", np.nan)
        LEAK_INST[n] = m.get("leak_inst", np.nan)
        cands.append(n)
    return sp, y, cands, oof, inner, leak, test


def pct_against(ref, x):
    """Percentile of x within the reference score distribution ref (empirical CDF, mid-rank)."""
    ref = np.sort(ref)
    lo = np.searchsorted(ref, x, side="left")
    hi = np.searchsorted(ref, x, side="right")
    return (lo + hi) / (2 * len(ref))


def auc(yv, p):
    return roc_auc_score(yv, p) if len(np.unique(yv)) == 2 else np.nan


def ens_leak(members, leak):
    return max(leak[m] for m in members)


def ens_corrected(members, leak):
    return all(corrected(m) or leak[m] <= LEAK_MAX for m in members)


def choose(scores, members_of, leak):
    """scores: dict name -> AUROC (singles and ensembles); members_of: ensemble -> members. Returns name, log."""
    singles = {n: v for n, v in scores.items() if n not in members_of and np.isfinite(v)}
    ens = {n: v for n, v in scores.items() if n in members_of and np.isfinite(v)}
    best = max(singles, key=singles.get)
    choice, why = best, "best single"
    if ens:
        be = max(ens, key=ens.get)
        if ens[be] >= singles[best] - TOL:
            choice, why = be, f"ensemble within {TOL} of best single ({best})"
    lk = ens_leak(members_of[choice], leak) if choice in members_of else leak[choice]
    if lk > LEAK_MAX:
        ok = {n: v for n, v in scores.items() if np.isfinite(v) and n != choice and
              ((n in members_of and ens_corrected(members_of[n], leak)) or (n not in members_of and corrected(n)))}
        ok = {n: v for n, v in ok.items() if v >= scores[choice] - TOL}
        if ok:
            c2 = max(ok, key=ok.get)
            why += f"; leakage {lk:.2f} > {LEAK_MAX} -> site-corrected {c2}"
            choice = c2
        else:
            why += f"; leakage {lk:.2f} > {LEAK_MAX} but no site-corrected option within {TOL} -> kept"
    return choice, why


def auto_ensembles(single_scores, prefix):
    """Top-2 / top-3 encoder families (best config of each family) by AUROC."""
    best_per_fam = {}
    for n, v in sorted(single_scores.items(), key=lambda kv: -kv[1]):
        if not np.isfinite(v):
            continue
        f = family(n)
        if f not in best_per_fam:
            best_per_fam[f] = n
    top = list(best_per_fam.values())
    out = {}
    if len(top) >= 2:
        out[f"{prefix}auto_top2"] = top[:2]
    if len(top) >= 3:
        out[f"{prefix}auto_top3"] = top[:3]
    return out


WGRID = [w for w in itertools.product([0, .25, .5, .75, 1], repeat=3) if abs(sum(w) - 1) < 1e-9 and max(w) < 1]


def ens_score(member_scores, w=None):
    a = np.vstack(member_scores)
    w = np.ones(len(a)) / len(a) if w is None else np.asarray(w)
    return (w[:, None] * a).sum(0)


def main():
    sp, y, cands, oof, inner, leak, test = load()
    print(f"{len(cands)} candidate configurations with inner OOF")
    ids = sp.patient_id.values
    yv = sp.y.values.astype(int)
    rows, log = [], []
    nested_oof = []
    for s in C.SEEDS:
        fold = sp[f"fold_seed{s}"].values
        prob = np.full(len(ids), np.nan)
        for k in range(C.N_FOLDS):
            te = fold == k
            # inner OOF per config on the outer-train patients
            inn = {n: inner[n][(inner[n].seed == s) & (inner[n].fold == k)].set_index("patient_id").prob
                   for n in cands}
            tr_ids = inn[cands[0]].index.values
            ytr = np.array([y[p] for p in tr_ids])
            ip = {n: inn[n].loc[tr_ids].values for n in cands}
            ipr = {n: pct_against(ip[n], ip[n]) for n in cands}
            scores = {n: auc(ytr, ip[n]) for n in cands}
            members_of = {e: m for e, m in FIXED_ENS.items() if all(x in cands for x in m)}
            members_of.update(auto_ensembles(scores, "ens_"))
            weights = {}
            for e, m in list(members_of.items()):
                scores[e] = auc(ytr, ens_score([ipr[x] for x in m]))
                if e == "ens_auto_top3":  # weights chosen on the outer-train inner OOF only
                    best_w = max(WGRID, key=lambda w: auc(ytr, ens_score([ipr[x] for x in m], w)))
                    weights["ens_auto_top3w"] = best_w
                    members_of["ens_auto_top3w"] = m
                    scores["ens_auto_top3w"] = auc(ytr, ens_score([ipr[x] for x in m], best_w))
            choice, why = choose(scores, members_of, leak)
            # outer predictions of the choice, on the inner score scale, then Platt on inner OOF
            o = {n: oof[n][oof[n].seed == s].set_index("patient_id").prob for n in cands}
            if choice in members_of:
                m = members_of[choice]
                w = weights.get(choice)
                inner_score = ens_score([ipr[x] for x in m], w)
                outer_score = ens_score([pct_against(ip[x], o[x].loc[ids[te]].values) for x in m], w)
            else:
                inner_score = ip[choice]
                outer_score = o[choice].loc[ids[te]].values
            cal = LogisticRegression(C=1e4).fit(logit(inner_score)[:, None], ytr)
            prob[te] = cal.predict_proba(logit(outer_score)[:, None])[:, 1]
            log.append(dict(seed=s, fold=k, choice=choice, why=why, inner_auc=scores[choice],
                            n_outer=int(te.sum()), pos_outer=int(yv[te].sum())))
        nested_oof.append(pd.DataFrame({"patient_id": ids, "seed": s, "prob": prob}))
    nested_oof = pd.concat(nested_oof, ignore_index=True)
    a = C.seed_aurocs(nested_oof)
    log = pd.DataFrame(log)
    log.to_csv(COMP / "nested_selection_log.csv", index=False)
    print(log.choice.value_counts())

    # ---------------- full-data selection with the same rule -> submission
    full = {n: C.seed_aurocs(oof[n]).mean() for n in cands}
    members_of = {e: m for e, m in FIXED_ENS.items() if all(x in cands for x in m)}
    members_of.update(auto_ensembles(full, "ens_"))
    sa = {n: C.seed_avg(oof[n]).set_index("patient_id").loc[ids] for n in cands}

    def ens_oof(m, w=None):
        rows_ = []
        for s in C.SEEDS:
            r = [oof[x][oof[x].seed == s].set_index("patient_id").prob.loc[ids].rank(pct=True).values for x in m]
            rows_.append(pd.DataFrame({"patient_id": ids, "seed": s, "prob": ens_score(r, w)}))
        return pd.concat(rows_, ignore_index=True)
    weights = {}
    for e, m in list(members_of.items()):
        full[e] = C.seed_aurocs(ens_oof(m)).mean()
        if e == "ens_auto_top3":
            bw = max(WGRID, key=lambda w: C.seed_aurocs(ens_oof(m, w)).mean())
            weights["ens_auto_top3w"] = bw
            members_of["ens_auto_top3w"] = m
            full["ens_auto_top3w"] = C.seed_aurocs(ens_oof(m, bw)).mean()
    choice, why = choose(full, members_of, leak)
    naive_best = max(full, key=full.get)
    # save ensemble OOF/test so they appear in results
    for e, m in members_of.items():
        w = weights.get(e)
        eo = ens_oof(m, w)
        tst = ens_score([pct_against(sa[x].prob.values, test[x].values) for x in m], w)
        meta = dict(family="ensemble", members=m, weights=w, cv_grouping="institution",
                    leak_site=ens_leak(m, leak), leak_inst=max(LEAK_INST[x] for x in m), selected_inside_cv=e.startswith("ens_auto"))
        C.save_preds(e, eo, pd.DataFrame({"patient_id": test[m[0]].index, "prob_msi": tst}), meta=meta)
    # final calibrated submission
    if choice in members_of:
        m, w = members_of[choice], weights.get(choice)
        oof_score = ens_score([sa[x]["rank"].values for x in m], w)
        tst_score = ens_score([pct_against(sa[x].prob.values, test[x].values) for x in m], w)
        te_ids = test[m[0]].index.values
    else:
        oof_score = sa[choice].prob.values
        tst_score = test[choice].values
        te_ids = test[choice].index.values
    cal = LogisticRegression(C=1e4).fit(logit(oof_score)[:, None], yv)
    p_oof = cal.predict_proba(logit(oof_score)[:, None])[:, 1]
    p_te = cal.predict_proba(logit(tst_score)[:, None])[:, 1]
    sub = pd.DataFrame({"patient_id": te_ids, "prob_msi": p_te})
    assert len(sub) == 95 and sub.patient_id.nunique() == 95
    sub.to_csv(COMP / "submission_final.csv", index=False)
    res = dict(nested_auroc_mean=float(a.mean()), nested_auroc_sd=float(a.std()),
               nested_seed_aurocs=[round(float(x), 4) for x in a],
               naive_best=naive_best, naive_best_auroc=float(full[naive_best]),
               final_choice=choice, final_why=why, final_cv_auroc=float(full[choice]),
               final_members=members_of.get(choice), final_weights=weights.get(choice),
               final_brier_oof=float(brier_score_loss(yv, p_oof)), prevalence=float(yv.mean()),
               test_prob_mean=float(p_te.mean()), n_candidates=len(cands),
               rule="best single; ensemble if within 0.02; site-corrected if leakage>0.3 and within 0.02")
    (COMP / "nested_summary.json").write_text(json.dumps(res, indent=1))
    pd.Series(full).sort_values(ascending=False).rename("cv_auroc_inst").to_csv(COMP / "selection_scores_inst.csv")
    print(json.dumps(res, indent=1))
    C.save_preds("nested_selection", nested_oof, None,
                 meta=dict(family="nested selection", cv_grouping="institution", hardware="CPU (local)",
                           interpretable="no", nested=True))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


if __name__ == "__main__":
    main()
