#!/usr/bin/env python
"""Cross-branch review checks: reproduces the numbers in docs/REVIEW.md and docs/PRODUCT.md that are not
already in the ledger (results/experiments.csv) or printed by scripts/triage_sim.py.

It reads other branches' files with `git show <ref>:<path>`, so nothing is checked out or merged; run
`git fetch --all` first. It fits no model and logs nothing. Every number is a logged result, a paired
comparison of logged out-of-fold scores, or a label-free check (BOUNDARIES.md B6, B21). The only test-set
files it reads are test predictions Luis's branch had already written; it reads no test labels (there are
none) and makes no new test predictions (B20).

  1. branch heads
  2. the pooled harness ledger (main + miguel) and the candidate rule (WORKPLAN.md 2.4)
  3. the score scale behind the sibling shift in score SD (harness.evaluate)
  4. configurations tried so far, across branches (B6)
  5. the same encoders in Luis's pipeline and in the harness
  6. fold sizes of Luis's institution-grouped splits (B3)
  7. paired AUROC differences on Luis's folds (patient bootstrap)
  8. Luis's tumour-tile probes: call rates by institution and test site
  9. label-free look at Luis's test scores by site and organ (B21)
 10. the test set's sibling structure, and what colon-only training would leave in training
 11. share of MSI patients found when only the top k% by score are tested
 12. merge check of the open branches against main

Usage (from the project root, about a minute):

  .venv/bin/python -I scripts/review_checks.py
"""
from __future__ import annotations

import io
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import kruskal, rankdata

MAIN, MIGUEL = "origin/main", "origin/miguel"
LUIS, STARDIST = "origin/luis-cluster-comparison", "origin/luis-stardist-lymphocytes"
LC = "cluster_comparison"
N_BOOT = 2000
TEST_ORDER = ["CM", "A6", "F4", "AM", "3L", "EI", "CL", "CI"]  # colon codes first, then rectal

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", check=check)


def show(ref: str, path: str) -> pd.DataFrame:
    """A CSV file from another branch, read without checking it out."""
    return pd.read_csv(io.StringIO(git("show", f"{ref}:{path}").stdout))


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties: the same value as sklearn's roc_auc_score."""
    r, n1 = rankdata(s), y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def section(title: str) -> None:
    print(f"\n{'=' * 110}\n{title}\n{'=' * 110}")


def patients() -> pd.DataFrame:
    p = pd.read_csv("derived/patients.csv").set_index("patient_id")
    p["organ"] = p.tcga_project.map({"COAD": "colon", "READ": "rectum"})
    return p


# ------------------------------------------------------------------------------------------------- 1-4
def heads() -> None:
    section("1. Branch heads")
    for ref in (MAIN, MIGUEL, LUIS, STARDIST):
        print(f"  {ref:36s} {git('log', '-1', '--format=%h %ad %an: %s', '--date=format:%m-%d %H:%M', ref).stdout.strip()}")


def pooled_ledger() -> pd.DataFrame:
    section("2. Pooled harness ledger (main + miguel) and the candidate rule (WORKPLAN.md 2.4)")
    a, b = show(MAIN, "results/experiments.csv"), show(MIGUEL, "results/experiments.csv")
    led = pd.concat([a, b[~b.name.isin(a.name)]]).set_index("name")
    no_bad_flag = ~led["flags"].fillna("").str.contains("no-signal|perm-leak|inst-rate")  # not .flags: a pandas attribute
    sibling_ok = (led.sib_shift_sd.abs() <= .10) & (led.ctrl_shift_sd.abs() <= .10)
    strata_ok = ((led.auroc - led.auroc_colon).abs() <= .03) & led.auroc_by_inst.map(
        lambda s: all(float(x.split()[-1]) >= .5 for x in s.split(";")))
    bags_ok = (led.auroc - led.auroc_sub20).abs() <= .07
    led["candidate"] = no_bad_flag & sibling_ok & strata_ok & bags_ok
    led["cand_1sided"] = no_bad_flag & sibling_ok & strata_ok & ((led.auroc - led.auroc_sub20) <= .07)  # notebook 11
    cols = ["auroc", "ci_lo", "ci_hi", "auroc_colon", "auroc_fold_mean", "auroc_sub20", "train_auroc", "inst_bal_acc",
            "kw_eps2", "sib_shift_sd", "sib_z", "ctrl_shift_sd", "ctrl_z", "flags", "candidate", "cand_1sided"]
    print(led.sort_values("auroc", ascending=False)[cols].round(3).to_string())
    print("\n  candidate = all four conditions, condition 4 read as |AUROC - AUROC with 20 tiles| <= 0.07;"
          "\n  cand_1sided = condition 4 read as a drop of at most 0.07, as notebook 11 does")
    return led


def score_scale(led: pd.DataFrame) -> None:
    section("3. The scale behind 'sibling shift in score SD': raw shift (logit) / SD of the tuned CV scores")
    for name, ref in [("probe_uni", MIGUEL), ("probe_phikon", MAIN), ("probe_hibou_b", MIGUEL), ("probe_resnet50", MAIN)]:
        s = show(ref, f"results/oof/{name}.csv").set_index("patient_id").T.to_numpy()  # seeds x patients
        r = led.loc[name]
        print(f"  {name:15s} raw sibling shift {r.sib_shift:+.3f} logit / OOF score SD {s.std(1).mean():.3f}"
              f" = {r.sib_shift / s.std(1).mean():+.3f} score SD (ledger {r.sib_shift_sd:+.3f}); train AUROC {r.train_auroc:.3f}")


def counts(led: pd.DataFrame) -> pd.DataFrame:
    section("4. Configurations tried so far (BOUNDARIES.md B6)")
    luis = show(LUIS, f"{LC}/results.csv")
    sd = show(STARDIST, "stardist_lymphocytes/features_out/cv_results.csv")
    nested = luis.nested.astype(str).str.lower().eq("true").sum()
    print(f"  harness ledger, main + miguel: {len(led)} configurations")
    print(f"  {LUIS}: {len(luis)} rows in results.csv, {luis.cv_grouping.value_counts().to_dict()}, {nested} nested")
    print(f"  {STARDIST}: {len(sd)} feature-set x model rows in features_out/cv_results.csv")
    return luis


# ------------------------------------------------------------------------------------------------- 5-7
def calibration(led: pd.DataFrame, luis: pd.DataFrame) -> None:
    section("5. The same encoders in Luis's pipeline (institution-grouped) and in the harness")
    li = luis[luis.cv_grouping == "institution"].set_index("approach")
    for lname, hname in [("baseline_starter", "baseline_rf_q75"), ("resnet_mean", "probe_resnet50"),
                         ("fm_phikon_1x_mean_lr", "probe_phikon")]:
        print(f"  {lname:24s} {li.loc[lname, 'auroc_mean']:.3f}   vs harness {hname:16s} {led.loc[hname, 'auroc']:.3f}"
              f"   difference {li.loc[lname, 'auroc_mean'] - led.loc[hname, 'auroc']:+.3f}")
    best = li[li.nested.astype(str).str.lower() != "true"].sort_values("auroc_mean", ascending=False).head(8)
    print("\n  Luis's top rows (selected on the same CV):")
    print(best[["auroc_mean", "ci_lo", "ci_hi", "colon_only_auroc", "within_institution_auroc_mean",
                "institution_leakage_balacc"]].round(3).to_string())
    print("  nested selection:", li.loc["nested_selection", ["auroc_mean", "auroc_sd"]].round(3).to_dict())


def folds() -> None:
    section("6. Fold sizes of Luis's institution-grouped splits; the harness folds hold 33-95 patients and >= 6 MSI (B3)")
    s = show(LUIS, f"{LC}/splits_institution.csv")
    for c in [c for c in s.columns if c.startswith("fold_seed")]:
        g = s.groupby(c).y.agg(["size", "sum"]).astype(int)
        print(f"  {c}: " + ", ".join(f"{n} ({p} MSI)" for n, p in zip(g["size"], g["sum"])))


COMPARE = [("fm_midnight_1x_mean_lr", "fm_phikon_1x_mean_lr"), ("fm_kaikob8_1x_mean_lr", "fm_phikon_1x_mean_lr"),
           ("fm_phikon_2x_mean_lr", "fm_phikon_1x_mean_lr"), ("fm_phikon_2x_tumoursel_lr", "fm_phikon_2x_mean_lr"),
           ("fm_midnight_1x_tumoursel_lr", "fm_midnight_1x_mean_lr"), ("fm_midnight_1x_mean_lr", "fm_midnightcls_1x_mean_lr"),
           ("fm_phikoncm_1x_mean_lr", "fm_phikon_1x_mean_lr"), ("fm_midnight_1x_tumoursel_combat_lr", "fm_midnight_1x_tumoursel_lr"),
           ("ens_auto_top3w", "fm_midnight_1x_tumoursel_lr"), ("fm_phikon_1x_mean_lr", "resnet_mean")]


def paired(pat: pd.DataFrame) -> None:
    section(f"7. Paired AUROC differences on Luis's institution-grouped folds (5 seeds, {N_BOOT} patient-bootstrap draws)")
    oof = lambda n: show(LUIS, f"{LC}/oof_inst/{n}.csv").pivot(index="patient_id", columns="seed", values="prob")
    for a, b in COMPARE:
        A, B = oof(a), oof(b)
        ids = A.index.intersection(B.index)
        y = (pat.loc[ids, "label"] == "MSIMUT").to_numpy(int)
        A, B = A.loc[ids].to_numpy(), B.loc[ids].to_numpy()
        diff = lambda i: np.mean([auroc(y[i], A[i, k]) - auroc(y[i], B[i, k]) for k in range(A.shape[1])])
        rng, boots = np.random.default_rng(0), []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i):
                boots.append(diff(i))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  {a:36s} - {b:30s} {diff(np.arange(len(y))):+.3f}  (95% CI {lo:+.3f} to {hi:+.3f})")


# ------------------------------------------------------------------------------------------------- 8-10
def tissue_probes(pat: pd.DataFrame) -> None:
    section("8. Luis's tumour-tile probes (linear probe on NCT-CRC-HE-100K per encoder): call rates per patient")
    for m in ["midnight", "phikon", "phikon2"]:
        acc = pd.read_json(io.StringIO(git("show", f"{LUIS}:{LC}/tissue_{m}_crcval.json").stdout), typ="series")
        d = show(LUIS, f"{LC}/tissue_{m}_composition.csv").rename(columns={"Unnamed: 0": "patient_id"})
        d = d.set_index("patient_id").join(pat[["split", "tss_code", "institution_short", "label"]])
        tr, te = d[d.split == "train"], d[d.split == "test"]
        cls = ["frac_TUM", "frac_MUC", "frac_LYM", "frac_STR", "frac_DEB", "frac_NORM"]
        print(f"\n  --- {m}: CRC-VAL-HE-7K accuracy {acc['acc']:.3f}, balanced {acc['bal_acc']:.3f}")
        g = tr.groupby("institution_short")[cls].mean().assign(n=tr.groupby("institution_short").size())
        print(g[g.n >= 7].sort_values("n", ascending=False).round(2).to_string())
        print("  test sites:\n" + te.groupby("tss_code")[cls].mean().reindex(TEST_ORDER).round(2).to_string())
        mss = tr[tr.label == "MSS"]
        groups = [x.frac_TUM.to_numpy() for _, x in mss.groupby("institution_short") if len(x) >= 3]
        h, p = kruskal(*groups)
        n = sum(map(len, groups))
        y = (tr.label == "MSIMUT").to_numpy(int)
        print(f"  tumour share across institutions, MSS only: H {h:.1f}, p {p:.1g}, eps2 = H/(n-1) {h / (n - 1):.2f}"
              f" (harness definition); label AUROC of the tumour share {auroc(y, tr.frac_TUM.to_numpy()):.3f}")


def test_scores(pat: pd.DataFrame) -> None:
    section("9. Label-free look at Luis's test scores (B21): mean percentile rank among the 95 test patients")
    files = {"submission_final": f"{LC}/submission_final.csv"} | {
        n: f"{LC}/test_pred_inst/{n}.csv" for n in ["fm_midnight_1x_tumoursel_lr", "fm_midnight_1x_tumoursel_combat_lr",
                                                    "fm_phikon_2x_tumoursel_lr", "trackA_bio_enet"]}
    by_site, rows = {}, []
    for n, path in files.items():
        d = show(LUIS, path).set_index("patient_id").join(pat[["tss_code", "organ"]])
        d["pct"] = d.prob_msi.rank(pct=True)
        by_site[n] = d.groupby("tss_code").pct.mean().reindex(TEST_ORDER)
        rows.append(dict(model=n, colon=d[d.organ == "colon"].pct.mean(), rectum=d[d.organ == "rectum"].pct.mean(),
                         rectal_in_top20=int((d.nlargest(20, "prob_msi").organ == "rectum").sum())))
    print(pd.DataFrame(rows).set_index("model").round(2).to_string())
    print("\n  by site (n: " + ", ".join(f"{c} {n}" for c, n in pat[pat.split == "test"].tss_code.value_counts()
                                         .reindex(TEST_ORDER).items()) + ")")
    print(pd.DataFrame(by_site).round(2).to_string())


def sibling_structure(pat: pd.DataFrame) -> None:
    section("10. The test set's sibling structure, and what colon-only training would leave in training")
    tr = pat[pat.split == "train"]
    rows = []
    for inst in sorted(pat[pat.split == "test"].institution_short.unique()):
        q = pat[pat.institution_short == inst]
        te, trq = q[q.split == "test"], q[q.split == "train"]
        col = trq[trq.organ == "colon"]
        rows.append(dict(institution=inst,
                         test=", ".join(f"{c} {o} {len(g)}" for (c, o), g in te.groupby(["tss_code", "organ"])),
                         training_now=", ".join(f"{c} {o} {len(g)} ({(g.label == 'MSIMUT').sum()} MSI)"
                                                for (c, o), g in trq.groupby(["tss_code", "organ"])) or "-",
                         colon_only=f"{len(col)} ({(col.label == 'MSIMUT').sum()} MSI)"))
    print(pd.DataFrame(rows).to_string(index=False))
    for o, g in tr.groupby("organ"):
        print(f"  training {o}: {len(g)} patients, {(g.label == 'MSIMUT').sum()} MSI ({(g.label == 'MSIMUT').mean():.1%})")


# ------------------------------------------------------------------------------------------------- 11-12
def capture(pat: pd.DataFrame) -> None:
    section("11. Share of MSI patients found when only the top k% by score are tested (pooled OOF, mean over seeds)")
    rng = np.random.default_rng(0)
    train = pat[pat.split == "train"].index
    ks = (0.2, 0.3, 0.5)
    top = lambda y, s, k: y[np.argsort(-s)[:int(round(k * len(y)))]].sum() / y.sum()
    print(f"  {'model':18s}" + "".join(f"{'top ' + str(int(k * 100)) + '%':>22s}" for k in ks))
    for name, ref in [("baseline_rf_q75", MAIN), ("probe_resnet50", MAIN), ("probe_phikon", MAIN), ("probe_uni", MIGUEL),
                      ("locprior_glmm", MAIN), ("probe_hibou_b", MIGUEL)]:
        o = show(ref, f"results/oof/{name}.csv").set_index("patient_id")
        o = o.loc[o.index.intersection(train)]
        y, s = (pat.loc[o.index, "label"] == "MSIMUT").to_numpy(int), o.mean(axis=1).to_numpy()
        row = f"  {name:18s}"
        for k in ks:
            boots = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(y), len(y))
                if y[i].sum():
                    boots.append(top(y[i], s[i], k))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            row += f"{top(y, s, k):>9.0%} ({lo:.0%}-{hi:.0%})".rjust(22)
        print(row)
    print("  random testing finds k% of the MSI patients by definition")


def merge_check() -> None:
    section("12. Would the open branches merge cleanly into main? (git merge-tree; nothing is written)")
    for ref in (MIGUEL, LUIS, STARDIST):
        r = git("merge-tree", "--write-tree", "--name-only", MAIN, ref, check=False)
        conflicts = [l for l in r.stdout.splitlines()[1:] if l and not l.startswith(("Auto-merging", "CONFLICT"))]
        print(f"  {ref:36s} " + ("clean" if r.returncode == 0 else "conflicts in: " + ", ".join(conflicts)))


def main() -> None:
    pat = patients()
    heads()
    led = pooled_ledger()
    score_scale(led)
    luis = counts(led)
    calibration(led, luis)
    folds()
    paired(pat)
    tissue_probes(pat)
    test_scores(pat)
    sibling_structure(pat)
    capture(pat)
    merge_check()


if __name__ == "__main__":
    main()
