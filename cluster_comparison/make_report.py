"""Collect every approach's OOF / test predictions -> results.csv, plots, submission_best.csv.

Run locally after sync_down.sh:  python comparison/make_report.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

COMP = C.COMP
PLOTS = COMP / "plots"
PLOTS.mkdir(exist_ok=True)
FAM_COL = {"reference": "#8c8c8c", "Track A": "#257de0", "foundation model": "#f47230", "MIL": "#00b894",
           "interpretable FM": "#6a4ce2", "texture": "#f2a600", "CNN fine-tune": "#ec4647", "ensemble": "#008a17"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True, "font.size": 9,
                     "axes.titlesize": 10, "text.color": "#191919", "axes.labelcolor": "#191919",
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666"})


def family(name, meta):
    f = meta.get("family", "")
    if name.startswith("ens_"):
        return "ensemble"
    if name.startswith(("zeroshot", "tissue_comp")):
        return "interpretable FM"
    if name.startswith("mil_"):
        return "MIL"
    if f.startswith("foundation model"):
        return "foundation model"
    if f.startswith("texture"):
        return "texture"
    return f if f in FAM_COL else "reference"


def leakage(rep):
    for cand in (COMP / "reps" / f"{rep}.csv.gz",):
        if cand.exists():
            r = pd.read_csv(cand)
            r = r.rename(columns={r.columns[0]: "patient_id"}) if "patient_id" not in r.columns else r
            return C.site_leakage(r)[0]
    return np.nan


def main():
    rows = []
    cache = {}
    for f in sorted((COMP / "oof").glob("*.csv")):
        name = f.stem
        oof = pd.read_csv(f)
        mp = COMP / "meta" / f"{name}.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        a = C.seed_aurocs(oof)
        sa = C.seed_avg(oof)
        y, p = sa.y.values, sa["rank"].values
        lo, hi = C.bootstrap_ci(y, p)
        s90, s95 = C.sensitivity_metrics(y, p, 0.90), C.sensitivity_metrics(y, p, 0.95)
        if "members" in meta:  # ensemble: report the most site-revealing member representation
            reps = []
            for m in meta["members"]:
                mm = json.loads((COMP / "meta" / f"{m}.json").read_text())
                reps.append(mm.get("rep", m))
            for r_ in reps:
                if r_ not in cache:
                    cache[r_] = leakage(r_)
            rep = max(reps, key=lambda r_: cache[r_])
        else:
            rep = meta.get("rep", name)
        if rep not in cache:
            cache[rep] = leakage(rep)
        rt = (meta.get("feat_runtime_min") or 0) + (meta.get("eval_runtime_min") or 0)
        rows.append(dict(approach=name, family=family(name, meta), auroc_mean=a.mean(), auroc_sd=a.std(),
                         auroc_seedavg=roc_auc_score(y, p), ci_lo=lo, ci_hi=hi, site_leakage_balacc=cache[rep],
                         sens90_frac_tests_saved=s90["frac_skip"], sens90_msi_missed=s90["msi_missed"],
                         sens95_frac_tests_saved=s95["frac_skip"], sens95_msi_missed=s95["msi_missed"],
                         n_msi=int(y.sum()), runtime_min=round(rt, 1) if rt else np.nan,
                         hardware=meta.get("hardware", ""), interpretable=meta.get("interpretable", ""),
                         rep_for_leakage=rep))
    res = pd.DataFrame(rows).sort_values("auroc_mean", ascending=False)
    res.to_csv(COMP / "results.csv", index=False, float_format="%.4g")
    print(res[["approach", "auroc_mean", "auroc_sd", "ci_lo", "ci_hi", "site_leakage_balacc",
               "sens90_frac_tests_saved", "sens90_msi_missed"]].to_string(index=False))
    plots(res)
    best = res.iloc[0].approach
    sub = pd.read_csv(COMP / "test_pred" / f"{best}.csv")
    te = C.patients().query("split=='test'").patient_id
    assert len(sub) == 95 and set(sub.patient_id) == set(te), "submission must have the 95 test patients"
    sub[["patient_id", "prob_msi"]].to_csv(COMP / "submission_best.csv", index=False)
    # within-site AUROC of the top approaches (large training sites with >= 2 MSI) - separates biology from site
    sp = C.get_splits()
    big = [s for s, g in sp.groupby("site") if g.y.sum() >= 2 and (g.y == 0).sum() >= 2]
    ws = []
    for n in list(res.approach[:8]) + [a for a in ("trackA_bio_enet", "resnet_mean") if a not in list(res.approach[:8])]:
        sa = C.seed_avg(pd.read_csv(COMP / "oof" / f"{n}.csv")).merge(sp[["patient_id", "site"]])
        row = {"approach": n}
        for s in big:
            g = sa[sa.site == s]
            row[s] = roc_auc_score(g.y, g["rank"])
        ws.append(row)
    ws = pd.DataFrame(ws)
    ws["mean_within_site"] = ws[big].mean(1)
    ws.to_csv(COMP / "within_site_auroc.csv", index=False, float_format="%.3f")
    print(ws.round(2).to_string(index=False))
    (COMP / "best.json").write_text(json.dumps({"best": best}, indent=1))
    print("best:", best)


def plots(res):
    r = res.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.24 * len(r) + 1.2))
    yy = np.arange(len(r))
    for i, (_, x) in enumerate(r.iterrows()):
        c = FAM_COL.get(x.family, "#8c8c8c")
        ax.plot([x.ci_lo, x.ci_hi], [i, i], color=c, lw=1.5, alpha=.45, solid_capstyle="round")
        ax.plot(x.auroc_mean, i, "o", color=c, ms=6, mec="white", mew=1)
    ax.axvline(0.5, color="#666666", lw=1, ls=":")
    ax.axvline(0.69, color="#191919", lw=1, ls="--")
    ax.text(0.5, len(r) + .2, "chance ", fontsize=8, color="#666666", ha="right")
    ax.text(0.69, len(r) + .2, " benchmark 0.69", fontsize=8)
    ax.set_ylim(-1, len(r) + 1)
    ax.set_yticks(yy, r.approach, fontsize=7.5)
    ax.set_xlabel("patient AUROC\n(dot = mean over 5 seeds; line = bootstrap 95% CI of seed-averaged OOF)")
    ax.set_xlim(0.25, 1.0)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAM_COL.items()
               if f in set(r.family)]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False)
    ax.set_title("Leave-hospital-out patient AUROC, all approaches on the same folds", loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "auroc_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    d = res.dropna(subset=["site_leakage_balacc"])
    for fam, g in d.groupby("family"):
        ax.scatter(g.site_leakage_balacc, g.auroc_mean, s=40, color=FAM_COL.get(fam, "#8c8c8c"), label=fam,
                   edgecolor="white", linewidth=1, zorder=3)
    low = d[d.site_leakage_balacc < 0.15].nlargest(1, "auroc_mean")
    pick = [(d.nlargest(1, "auroc_mean").iloc[0], (-10, 8), "right"), (low.iloc[0], (8, 6), "left")]
    if "trackA_bio_enet" in set(d.approach):
        pick.append((d[d.approach == "trackA_bio_enet"].iloc[0], (8, -10), "left"))
    for x, off, ha in pick:
        ax.annotate(x.approach, (x.site_leakage_balacc, x.auroc_mean), fontsize=7, xytext=off, ha=ha,
                    textcoords="offset points", color="#444444")
    ax.axhline(0.69, color="#191919", lw=1, ls="--")
    ax.axhline(0.5, color="#666666", lw=1, ls=":")
    ax.set_xlabel("site leakage: balanced accuracy predicting hospital from patient representation\n"
                  "(14 sites with >=7 patients; chance = 0.07)")
    ax.set_ylabel("patient AUROC (mean of 5 seeds)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("Site leakage vs MSI AUROC: site correction removes the hospital signal at little cost", loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "leakage_vs_auroc.png", dpi=160)
    plt.close(fig)

    top = list(res.approach[:5])
    cols = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for n, c in zip(top, cols):
        sa = C.seed_avg(pd.read_csv(COMP / "oof" / f"{n}.csv"))
        fpr, tpr, _ = roc_curve(sa.y, sa["rank"])
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{n} ({roc_auc_score(sa.y, sa['rank']):.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":")
    ax.set_xlabel("1 - specificity (MSS called MSI)")
    ax.set_ylabel("sensitivity (MSI found)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("ROC of the top-5 approaches (seed-averaged OOF)", loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "roc_top.png", dpi=160)
    plt.close(fig)

    best = res.approach.iloc[0]
    sa = C.seed_avg(pd.read_csv(COMP / "oof" / f"{best}.csv"))
    cur = C.tests_saved_curve(sa.y.values, sa["rank"].values).sort_values("frac_skip")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.step(cur.msi_missed, cur.frac_skip * 100, where="post", color="#257de0", lw=2)
    for t in (0.90, 0.95):
        s = C.sensitivity_metrics(sa.y.values, sa["rank"].values, t)
        ax.plot(s["msi_missed"], s["frac_skip"] * 100, "o", color="#f47230", ms=7, mec="white")
        ax.annotate(f"sensitivity >= {int(t*100)}%: {s['frac_skip']*100:.0f}% skip test, "
                    f"{s['msi_missed']} MSI missed", (s["msi_missed"], s["frac_skip"] * 100), fontsize=7.5,
                    xytext=(8, -4), textcoords="offset points")
    ax.set_xlabel(f"MSI patients missed (of {int(sa.y.sum())})")
    ax.set_ylabel("% of all patients who could skip the lab test")
    ax.set_xlim(-0.5, 20)
    ax.set_xticks(range(0, 21, 2))
    ax.set_title(f"Tests saved vs MSI missed - {best} (OOF, 265 patients)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "tests_saved_best.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
