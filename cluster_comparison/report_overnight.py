"""Overnight report: results.csv with both CV groupings (site / institution) + new columns, controls, plots.
Does NOT touch submission_best.csv (kept as is); the final submission comes from nested.py.

python comparison/report_overnight.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import make_report as MR  # noqa: E402  (plot style, family colours)

plt = MR.plt
COMP = C.COMP
PLOTS = COMP / "plots"


def set_group(g):
    C.GROUP, C.SUFFIX = g, ("" if g == "site" else "_inst")


def colon_only(sa, sp):
    d = sa.merge(sp[["patient_id", "project"]])
    d = d[d.project == "COAD"]
    return roc_auc_score(d.y, d["rank"])


def within_inst(sa, sp):
    d = sa.merge(sp[["patient_id", "institution"]])
    vals = {}
    for i, g in d.groupby("institution"):
        if g.y.sum() >= 2 and (g.y == 0).sum() >= 2:
            vals[i] = roc_auc_score(g.y, g["rank"])
    return vals


def rep_leak(name, meta, cache):
    """Site / institution leakage. Institution runs store it in meta; site runs use reps/."""
    if "leak_site" in meta:
        return meta.get("leak_site", np.nan), meta.get("leak_inst", np.nan)
    rep = meta.get("rep", name)
    reps = [json.loads((COMP / "meta" / f"{m}.json").read_text()).get("rep", m) for m in meta["members"]] \
        if "members" in meta else [rep]
    out = []
    for r in reps:
        if r not in cache:
            f = COMP / "reps" / f"{r}.csv.gz"
            if f.exists():
                t = pd.read_csv(f)
                t = t.rename(columns={t.columns[0]: "patient_id"}) if "patient_id" not in t.columns else t
                cache[r] = (C.site_leakage(t, target="site")[0], C.site_leakage(t, target="institution")[0])
            else:
                cache[r] = (np.nan, np.nan)
        out.append(cache[r])
    return max(o[0] for o in out), max(o[1] for o in out)


def collect():
    rows, wi = [], []
    cache = {}
    for g in ("site", "institution"):
        set_group(g)
        sp = C.get_splits()
        for f in sorted(C.odir("oof").glob("*.csv")):
            name = f.stem
            oof = pd.read_csv(f)
            if oof.prob.isna().any():
                continue
            mp = C.odir("meta") / f"{name}.json"
            meta = json.loads(mp.read_text()) if mp.exists() else {}
            if g == "institution" and not meta.get("hardware"):  # carry hardware info from the site run
                sm = COMP / "meta" / f"{name}.json"
                if sm.exists():
                    m0 = json.loads(sm.read_text())
                    for k in ("hardware", "interpretable", "family", "feat_runtime_min"):
                        meta.setdefault(k, m0.get(k))
            a = C.seed_aurocs(oof)
            sa = C.seed_avg(oof)
            y, p = sa.y.values, sa["rank"].values
            lo, hi = C.bootstrap_ci(y, p)
            s90, s95 = C.sensitivity_metrics(y, p, 0.90), C.sensitivity_metrics(y, p, 0.95)
            ls, li = rep_leak(name, meta, cache) if name != "nested_selection" else (np.nan, np.nan)
            w = within_inst(sa, sp)
            wi.append(dict(approach=name, cv_grouping=g, **w))
            rt = (meta.get("feat_runtime_min") or 0) + (meta.get("eval_runtime_min") or 0)
            rows.append(dict(
                approach=name, cv_grouping=g, nested=bool(meta.get("nested", False)),
                family=MR.family(name, meta) if name != "nested_selection" else "nested selection",
                auroc_mean=a.mean(), auroc_sd=a.std(), auroc_seedavg=roc_auc_score(y, p), ci_lo=lo, ci_hi=hi,
                colon_only_auroc=colon_only(sa, sp), within_institution_auroc_mean=np.mean(list(w.values())),
                site_leakage_balacc=ls, institution_leakage_balacc=li,
                sens90_frac_tests_saved=s90["frac_skip"], sens90_msi_missed=s90["msi_missed"],
                sens95_frac_tests_saved=s95["frac_skip"], sens95_msi_missed=s95["msi_missed"],
                n_msi=int(y.sum()), runtime_min=round(rt, 1) if rt else np.nan,
                hardware=meta.get("hardware", ""), interpretable=meta.get("interpretable", "")))
    res = pd.DataFrame(rows).sort_values(["cv_grouping", "auroc_mean"], ascending=[True, False])
    return res, pd.DataFrame(wi)


def controls():
    set_group("institution")
    out = {}
    perm = [pd.read_csv(f) for f in glob.glob(str(C.odir("perm") / "*.csv"))]
    if perm:
        perm = pd.concat(perm)
        out["perm"] = perm.groupby("name").auroc.agg(["mean", "std", "min", "max", "count"]).round(3)
    bags = []
    for f in sorted(C.odir("bag").glob("*.csv")):
        name, n = f.stem.split("__bag")
        a = C.seed_aurocs(pd.read_csv(f))
        full = C.seed_aurocs(pd.read_csv(C.odir("oof") / f"{name}.csv"))
        bags.append(dict(approach=name, tiles_per_patient=int(n), auroc_subsampled=a.mean(), sd=a.std(),
                         auroc_full=full.mean()))
    if bags:
        out["bag"] = pd.DataFrame(bags).round(3)
    sib = [json.loads(Path(f).read_text()) for f in glob.glob(str(C.odir("sibling") / "*.json"))]
    if sib:
        out["sibling"] = pd.DataFrame(sib)[["name", "n", "n_err", "frac_err_sibling", "expected_frac_sibling"]]
    return out


def plots(res):
    inst = res[(res.cv_grouping == "institution") & ~res.nested].copy()
    r = inst.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.8, 0.22 * len(r) + 1.4))
    for i, (_, x) in enumerate(r.iterrows()):
        c = MR.FAM_COL.get(x.family, "#8c8c8c")
        ax.plot([x.ci_lo, x.ci_hi], [i, i], color=c, lw=1.5, alpha=.45, solid_capstyle="round")
        ax.plot(x.auroc_mean, i, "o", color=c, ms=5.5, mec="white", mew=1)
    nest = res[res.nested & (res.cv_grouping == "institution")]
    if len(nest):
        ax.axvline(nest.auroc_mean.iloc[0], color="#008a17", lw=1.2, ls="-.")
        ax.text(nest.auroc_mean.iloc[0], len(r) + .2, " nested 'pick the best'", fontsize=8, color="#008a17")
    ax.axvline(0.5, color="#666666", lw=1, ls=":")
    ax.axvline(0.69, color="#191919", lw=1, ls="--")
    ax.text(0.69, len(r) + .2, "benchmark 0.69 ", fontsize=8, ha="right")
    ax.set_ylim(-1, len(r) + 1.2)
    ax.set_yticks(np.arange(len(r)), r.approach, fontsize=7)
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("patient AUROC, institution-grouped CV\n(dot = mean over 5 seeds; line = bootstrap 95% CI)")
    hs = [plt.Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in MR.FAM_COL.items()
          if f in set(r.family)]
    ax.legend(handles=hs, loc="lower right", fontsize=7, frameon=False)
    ax.set_title("All approaches, folds grouped by institution", loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "auroc_institution.png", dpi=160)
    plt.close(fig)

    a = res[res.cv_grouping == "site"].set_index("approach").auroc_mean
    b = inst.set_index("approach").auroc_mean
    j = pd.concat([a, b], axis=1, keys=["site", "inst"]).dropna()
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(j.site, j.inst, s=28, color="#257de0", edgecolor="white", zorder=3)
    for n in ["trackA_bio_enet", "fm_midnight_1x_tumoursel_lr", "fm_phikon_2x_tumoursel_combat_lr",
              "resnet_mean", "baseline_starter"]:
        if n in j.index:
            ax.annotate(n, (j.site[n], j.inst[n]), fontsize=6.5, xytext=(4, -9), textcoords="offset points",
                        color="#444444")
    ax.plot([0.35, 0.95], [0.35, 0.95], color="#999999", lw=1, ls=":")
    ax.set_xlabel("AUROC, folds grouped by site code")
    ax.set_ylabel("AUROC, folds grouped by institution")
    ax.set_title("Merging sibling site codes barely changes the ranking", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "site_vs_institution.png", dpi=160)
    plt.close(fig)


def final_plots():
    set_group("institution")
    s = json.loads((COMP / "nested_summary.json").read_text())
    name = s["final_choice"]
    sa = C.seed_avg(pd.read_csv(C.odir("oof") / f"{name}.csv"))
    y, p = sa.y.values, sa["rank"].values
    cur = C.tests_saved_curve(y, p).sort_values("frac_skip")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.step(cur.msi_missed, cur.frac_skip * 100, where="post", color="#257de0", lw=2)
    for t in (0.90, 0.95):
        m = C.sensitivity_metrics(y, p, t)
        ax.plot(m["msi_missed"], m["frac_skip"] * 100, "o", color="#f47230", ms=7, mec="white")
        ax.annotate(f"sensitivity >= {int(t*100)}%: {m['frac_skip']*100:.0f}% skip test, "
                    f"{m['msi_missed']} MSI missed", (m["msi_missed"], m["frac_skip"] * 100), fontsize=7.5,
                    xytext=(8, -4), textcoords="offset points")
    ax.set_xlim(-0.5, 20)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel(f"MSI patients missed (of {int(y.sum())})")
    ax.set_ylabel("% of all patients who could skip the lab test")
    ax.set_title(f"Tests saved vs MSI missed - final choice {name}\n(institution-grouped OOF)", loc="left",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "tests_saved_final.png", dpi=160)
    plt.close(fig)
    # ROC of the final choice vs Track A vs nested
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for n, c in ((name, "#257de0"), ("trackA_bio_enet", "#f47230"), ("nested_selection", "#008a17")):
        f = C.odir("oof") / f"{n}.csv"
        if not f.exists():
            continue
        d = C.seed_avg(pd.read_csv(f))
        fpr, tpr, _ = roc_curve(d.y, d["rank"])
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{n} ({C.seed_aurocs(pd.read_csv(f)).mean():.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("sensitivity")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("ROC, institution-grouped CV (legend: mean AUROC of 5 seeds)", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "roc_final.png", dpi=160)
    plt.close(fig)


def main():
    res, wi = collect()
    res.to_csv(COMP / "results.csv", index=False, float_format="%.4g")
    wi.to_csv(COMP / "within_institution_auroc.csv", index=False, float_format="%.3f")
    cols = ["approach", "auroc_mean", "auroc_sd", "colon_only_auroc", "within_institution_auroc_mean",
            "site_leakage_balacc", "institution_leakage_balacc", "sens90_frac_tests_saved"]
    print(res[res.cv_grouping == "institution"][cols].head(30).round(3).to_string(index=False))
    plots(res)
    if (COMP / "nested_summary.json").exists():
        final_plots()
    ctl = controls()
    for k, v in ctl.items():
        v.to_csv(COMP / f"control_{k}.csv")
        print(k, "\n", v.to_string())


if __name__ == "__main__":
    main()
