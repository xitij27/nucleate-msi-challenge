"""Steps 4-7: site-leakage check, site-grouped CV model comparison, univariate biology checks,
final model + submission, plots.

Inputs : features_out/patient_features{,_raw}.csv, features_out/patient_resnet.npz,
         features_out/tile_features_norm.csv, eda/features.npz
Outputs: features_out/cv_results.csv, features_out/univariate_auroc.csv, features_out/site_leakage.csv,
         features_out/plots/*.png, submission_<TEAM>.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

warnings.filterwarnings("ignore")
OUT = "features_out"
PLOTS = f"{OUT}/plots"
os.makedirs(PLOTS, exist_ok=True)
TEAM = sys.argv[1] if len(sys.argv) > 1 else "model"
SEEDS = list(range(10))
LARGE_SITES = ["AA", "D5", "G4", "AZ", "CK", "AD"]
C_MSS, C_MSI, C_3, C_4 = "#257de0", "#f47230", "#00b894", "#f2a600"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True,
                     "font.size": 9, "axes.titlesize": 10, "text.color": "#191919"})

# ----------------------------------------------------------------------------- data

pf = pd.read_csv(f"{OUT}/patient_features.csv")
pf_raw = pd.read_csv(f"{OUT}/patient_features_raw.csv").set_index("patient_id").loc[pf.patient_id].reset_index()
rz = np.load(f"{OUT}/patient_resnet.npz", allow_pickle=True)
assert (rz["patient_id"] == pf.patient_id.values).all()
EMB = rz["emb"]

META = ["patient_id", "split", "hospital_site", "label"]
NON_BIO = ["n_tiles", "n_tumour_tiles", "stain_H_mean", "stain_E_mean"]
BIO = [c for c in pf.columns if c not in META + NON_BIO]
# a-priori compact set (chosen from the MSI literature, NOT from these data): TILs, lymphoid reaction,
# mucin, solid/poorly differentiated growth, nuclear pleomorphism, necrotic debris
COMPACT = ["pool_lymph_per_epi_mm2", "pool_lymph_per_tissue_mm2", "frac_tumour_lymphrich", "tum_lymph_clustered_mean",
           "comp_lymph_region_frac", "comp_mucin_frac", "frac_mucinous", "frac_tumour_solid",
           "tum_n_lumen_mean", "tum_oth_area_cv_mean", "tum_oth_large_frac_mean", "tum_debris_frac_mean",
           "het_tiletype_entropy"]
COMPACT = [c for c in COMPACT if c in pf.columns]

tr = (pf.split == "train").values
te = ~tr
y = (pf.label[tr] == "MSIMUT").astype(int).values
site = pf.hospital_site[tr].values
pid_tr = pf.patient_id[tr].values

# tile-level ResNet for composition (k-means fitted inside folds on training patients' tiles)
tiles = pd.read_csv(f"{OUT}/tile_features_norm.csv", usecols=["tile_idx", "patient_id"])
ZR = np.load("eda/features.npz", allow_pickle=True)["resnet"][tiles.tile_idx.values]
tile_pid = tiles.patient_id.values


def composition(fit_pids, all_pids, k=8, seed=0):
    m = np.isin(tile_pid, fit_pids)
    sc = StandardScaler().fit(ZR[m])
    pca = PCA(30, random_state=seed).fit(sc.transform(ZR[m]))
    km = KMeans(k, n_init=3, random_state=seed).fit(pca.transform(sc.transform(ZR[m])))
    lab = km.predict(pca.transform(sc.transform(ZR)))
    df = pd.crosstab(tile_pid, lab, normalize="index").reindex(columns=range(k), fill_value=0)
    df = df.loc[all_pids]
    ent = -(df.values * np.log(df.values + 1e-12)).sum(1)
    return np.c_[df.values, ent]


# ----------------------------------------------------------------------------- feature sets


def feats(name, fit_rows, rows, seed=0):
    """Return (X_fit, X_rows) for a feature set; anything fitted (PCA/k-means) uses fit_rows only."""
    pids = pf.patient_id.values
    if name == "bio":
        X = pf[BIO].values
    elif name == "bio_raw":
        X = pf_raw[BIO].values
    elif name == "compact":
        X = pf[COMPACT].values
    elif name == "resnet":
        X = EMB
    elif name in ("bio+comp", "comp"):
        C = composition(pids[fit_rows], pids, seed=seed)
        X = C if name == "comp" else np.c_[pf[BIO].values, C]
    elif name == "bio+resnet":
        X = np.c_[pf[BIO].values, EMB]
    return X[fit_rows], X[rows]


def model(kind, name, seed=0):
    pre = [SimpleImputer(strategy="median"), StandardScaler()]
    if "resnet" in name:
        # ResNet block -> PCA 20 (fitted in-fold); bio block passes through scaled
        from sklearn.compose import ColumnTransformer
        nb = len(BIO) if name == "bio+resnet" else 0
        emb_idx = list(range(nb, nb + EMB.shape[1]))
        ct = ColumnTransformer([("emb", make_pipeline(StandardScaler(), PCA(20, random_state=seed)), emb_idx)],
                               remainder="passthrough")
        pre = [ct] + pre
    if kind == "lr_l2":
        clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)
    elif kind == "enet":
        clf = LogisticRegression(C=0.1, penalty="elasticnet", l1_ratio=0.5, solver="saga",
                                 class_weight="balanced", max_iter=20000)
    elif kind == "gbm":
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=10,
                                             l2_regularization=1.0, class_weight="balanced", random_state=seed)
    return make_pipeline(*pre, clf)


def cv_oof(name, kind, seeds=SEEDS, n_splits=5):
    idx_tr = np.where(tr)[0]
    oofs = []
    for s in seeds:
        oof = np.zeros(len(y))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=s)
        for a, b in cv.split(np.zeros(len(y)), y, site):
            Xa, Xb = feats(name, idx_tr[a], idx_tr[b], seed=s)
            m = model(kind, name, seed=s).fit(Xa, y[a])
            oof[b] = m.predict_proba(Xb)[:, 1]
        oofs.append(oof)
    return np.array(oofs)


def boot_ci(yv, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max():
            v.append(roc_auc_score(yv[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def within_site_auc(p, sites=LARGE_SITES):
    out = {}
    for s in sites:
        m = site == s
        if 0 < y[m].sum() < m.sum():
            out[s] = roc_auc_score(y[m], p[m])
    return out


# ============================================================================= 1. site leakage
print("== site leakage (predict hospital_site from patient features; sites with >= 7 patients)")
hand = np.load("eda/features.npz", allow_pickle=True)
hcols = list(hand["hand_cols"])
H = pd.DataFrame(hand["hand"].astype(float), columns=hcols)
tf_all = pd.read_csv(f"{OUT}/tiles_index.csv")
H["patient_id"] = tf_all.patient_id
H = H[tf_all.gated.values].groupby("patient_id")[[c for c in hcols if c != "tissue_frac"]].mean().loc[pf.patient_id]
big = pd.Series(site).value_counts()
keep_sites = big[big >= 7].index
mk = np.isin(site, keep_sites)
leak_sets = {
    "colour stats (RGB/HED means)": H.values[tr],
    "bio features, raw stain": pf_raw[BIO].values[tr],
    "bio features, Macenko": pf[BIO].values[tr],
    "compact bio, raw stain": pf_raw[COMPACT].values[tr],
    "compact bio, Macenko": pf[COMPACT].values[tr],
    "ResNet mean (PCA20)": EMB[tr],
}
leak = []
for nm, X in leak_sets.items():
    accs = []
    for s in range(5):
        pipe = [SimpleImputer(strategy="median"), StandardScaler()]
        if nm.startswith("ResNet"):
            pipe.append(PCA(20, random_state=s))
        pipe.append(LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
        pred = np.empty(mk.sum(), dtype=object)
        Xs, ys = X[mk], site[mk]
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(Xs, ys):
            pred[b] = make_pipeline(*pipe).fit(Xs[a], ys[a]).predict(Xs[b])
        accs.append(balanced_accuracy_score(ys, pred.astype(str)))
    leak.append({"feature_set": nm, "site_bal_acc": np.mean(accs), "sd": np.std(accs),
                 "chance": 1 / len(keep_sites), "n_sites": len(keep_sites)})
    print(f"  {nm:32s} bal.acc {np.mean(accs):.3f} ± {np.std(accs):.3f} (chance {1 / len(keep_sites):.3f})")
leak = pd.DataFrame(leak)
leak.to_csv(f"{OUT}/site_leakage.csv", index=False)

# ============================================================================= 2. univariate
print("== univariate AUROC")
rows = []
for c in BIO + ["stain_H_mean", "stain_E_mean"]:
    for tag, df in [("norm", pf), ("raw", pf_raw)]:
        v = df[c].values[tr].astype(float)
        ok = ~np.isnan(v)
        if ok.sum() < 50 or np.nanstd(v) == 0:
            continue
        r = {"feature": c, "stain": tag, "auroc": roc_auc_score(y[ok], v[ok]), "n": ok.sum()}
        ws = {}
        for s in LARGE_SITES:
            m = (site == s) & ok
            if 0 < y[m].sum() < m.sum():
                ws[s] = roc_auc_score(y[m], v[m])
        r.update({f"auc_{s}": ws.get(s, np.nan) for s in LARGE_SITES})
        # within-site mean, weighted by number of MSI x MSS pairs
        w = np.array([(y[(site == s) & ok] == 1).sum() * (y[(site == s) & ok] == 0).sum() for s in ws])
        r["auroc_within_site"] = float(np.average(list(ws.values()), weights=w)) if len(ws) else np.nan
        # site-sign consistency: in how many large sites does the effect go the same way as overall
        r["same_dir_sites"] = int(sum(np.sign(a - .5) == np.sign(r["auroc"] - .5) for a in ws.values()))
        rows.append(r)
uni = pd.DataFrame(rows)
uni["dist"] = (uni.auroc - .5).abs()
uni.sort_values(["stain", "dist"], ascending=[True, False]).to_csv(f"{OUT}/univariate_auroc.csv", index=False)
un = uni[uni.stain == "norm"].sort_values("dist", ascending=False)
print(un.head(15)[["feature", "auroc", "auroc_within_site", "same_dir_sites"]].to_string(index=False))

# ============================================================================= 3. CV model comparison
print("== site-grouped CV (StratifiedGroupKFold by hospital_site, 5 folds x", len(SEEDS), "seeds)")
configs = [("compact", "lr_l2"), ("bio", "lr_l2"), ("bio", "enet"), ("bio", "gbm"), ("bio_raw", "lr_l2"),
           ("comp", "lr_l2"), ("bio+comp", "lr_l2"), ("resnet", "lr_l2"), ("resnet", "gbm"),
           ("bio+resnet", "lr_l2"), ("bio+resnet", "gbm")]
res, OOF = [], {}
for name, kind in configs:
    oofs = cv_oof(name, kind)
    aucs = [roc_auc_score(y, o) for o in oofs]
    mean_p = oofs.mean(0)
    lo, hi = boot_ci(y, mean_p)
    ws = within_site_auc(mean_p)
    OOF[f"{name}|{kind}"] = mean_p
    res.append({"features": name, "model": kind, "auroc_mean": np.mean(aucs), "auroc_sd": np.std(aucs),
                "auroc_seedavg": roc_auc_score(y, mean_p), "ci_lo": lo, "ci_hi": hi,
                **{f"within_{s}": ws.get(s, np.nan) for s in LARGE_SITES}})
    print(f"  {name:11s} {kind:6s} AUROC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}  "
          f"(seed-avg {roc_auc_score(y, mean_p):.3f}, 95% CI {lo:.2f}-{hi:.2f})", flush=True)
res = pd.DataFrame(res)
res.to_csv(f"{OUT}/cv_results.csv", index=False)
pd.DataFrame({"patient_id": pid_tr, "site": site, "y": y, **OOF}).to_csv(f"{OUT}/cv_oof_predictions.csv", index=False)

# ============================================================================= 4. final model + submission
best = res.sort_values("auroc_mean", ascending=False).iloc[0]
print(f"== best CV config: {best.features} + {best.model} ({best.auroc_mean:.3f})")
idx_tr, idx_te = np.where(tr)[0], np.where(te)[0]
probs = []
for s in SEEDS[:5]:   # average a few seeds (only matters for k-means / GBM)
    Xa, Xb = feats(best.features, idx_tr, idx_te, seed=s)
    probs.append(model(best.model, best.features, seed=s).fit(Xa, y).predict_proba(Xb)[:, 1])
sub = pd.DataFrame({"patient_id": pf.patient_id.values[te], "prob_msi": np.mean(probs, 0)})
test_meta = pd.read_csv("data/test_metadata.csv")
assert set(sub.patient_id) == set(test_meta.patient_id) and len(sub) == test_meta.patient_id.nunique() == 95
sub = sub.set_index("patient_id").loc[test_meta.patient_id.drop_duplicates()].reset_index()
sub.to_csv(f"submission_{TEAM}.csv", index=False)
print(f"wrote submission_{TEAM}.csv ({len(sub)} rows)")

# coefficients of the interpretable model (fit on all train) for the report
coef_name = "compact"
m = model("lr_l2", coef_name).fit(pf[COMPACT].values[tr], y)
coefs = pd.Series(m[-1].coef_[0], index=COMPACT).sort_values()
coefs.to_csv(f"{OUT}/compact_lr_coefficients.csv")
mb = model("lr_l2", "bio").fit(pf[BIO].values[tr], y)
pd.Series(mb[-1].coef_[0], index=BIO).sort_values().to_csv(f"{OUT}/bio_lr_coefficients.csv")
json.dump({"best": best.to_dict(), "compact": COMPACT, "n_bio": len(BIO)}, open(f"{OUT}/summary.json", "w"),
          indent=1, default=float)

# ============================================================================= 5. plots
# 5a feature AUROC bars (top 25 by |AUROC-0.5|), overall vs within-site
top = un.head(25).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 8.5))
yy = np.arange(len(top))
ax.barh(yy + .2, top.auroc - .5, .38, left=.5, color=C_MSS, label="all train patients")
ax.barh(yy - .2, top.auroc_within_site - .5, .38, left=.5, color=C_3, label="within large sites (pair-weighted)")
ax.axvline(.5, color="#666", lw=1)
ax.set_yticks(yy, top.feature, fontsize=7.5)
ax.set_xlabel("univariate patient AUROC (MSI vs MSS); >0.5 = higher in MSI")
ax.set_title("Top 25 interpretable features (Macenko-normalised)")
ax.legend(loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(f"{PLOTS}/feature_auroc.png", dpi=130); plt.close(fig)

# 5b within-site heatmap
top12 = un.head(15)
M = top12[[f"auc_{s}" for s in LARGE_SITES]].values
fig, ax = plt.subplots(figsize=(7.5, 6))
im = ax.imshow(M, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(M[i, j] - .5) > .3 else "#191919")
nmsi = [f"{s}\n{(y[site == s]).sum()}/{(site == s).sum()}" for s in LARGE_SITES]
ax.set_xticks(range(len(LARGE_SITES)), nmsi); ax.set_yticks(range(len(top12)), top12.feature, fontsize=7.5)
ax.grid(False)
ax.set_title("Within-site AUROC of top features (MSI/total per site)")
plt.colorbar(im, ax=ax, fraction=.04, label="AUROC")
fig.tight_layout(); fig.savefig(f"{PLOTS}/within_site_auroc.png", dpi=130); plt.close(fig)

# 5c boxplots of top 6 features
t6 = un.head(6).feature.tolist()
fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
rng = np.random.default_rng(0)
for ax, c in zip(axes.ravel(), t6):
    v = pf[c].values[tr].astype(float)
    data = [v[(y == 0) & ~np.isnan(v)], v[(y == 1) & ~np.isnan(v)]]
    bp = ax.boxplot(data, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color="#191919"))
    for patch, col in zip(bp["boxes"], [C_MSS, C_MSI]):
        patch.set_facecolor(col); patch.set_alpha(.35); patch.set_edgecolor(col)
    for k, (d, col) in enumerate(zip(data, [C_MSS, C_MSI])):
        ax.scatter(k + 1 + rng.uniform(-.15, .15, len(d)), d, s=8, color=col, alpha=.7, lw=0)
    a = un.set_index("feature").loc[c]
    ax.set_title(f"{c}\nAUROC {a.auroc:.2f} | within-site {a.auroc_within_site:.2f}", fontsize=8.5)
    ax.set_xticks([1, 2], [f"MSS (n={len(data[0])})", f"MSI (n={len(data[1])})"])
fig.tight_layout(); fig.savefig(f"{PLOTS}/top_features_boxplots.png", dpi=130); plt.close(fig)

# 5d site leakage
fig, ax = plt.subplots(figsize=(7.5, 3.6))
yy = np.arange(len(leak))[::-1]
cols = ["#999999", C_MSI, C_MSS, C_MSI, C_MSS, C_4]
ax.barh(yy, leak.site_bal_acc, xerr=leak.sd, color=cols, height=.6)
ax.axvline(leak.chance.iloc[0], color="#191919", ls="--", lw=1)
ax.text(leak.chance.iloc[0] + .005, yy.max() + .45, "chance", fontsize=8)
ax.set_yticks(yy, leak.feature_set)
for yi, v in zip(yy, leak.site_bal_acc):
    ax.text(v + .03, yi, f"{v:.2f}", va="center", fontsize=8)
ax.set_xlabel(f"balanced accuracy predicting hospital site ({len(keep_sites)} sites, patient-level 5-fold CV)")
ax.set_title("Site leakage: how much hospital signature is in each feature set (lower = better)")
fig.tight_layout(); fig.savefig(f"{PLOTS}/site_leakage.png", dpi=130); plt.close(fig)

# 5e CV comparison
r = res.copy()
r["lab"] = r.features + " · " + r.model
r = r.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
yy = np.arange(len(r))
colmap = {"compact": C_3, "bio": C_MSS, "bio_raw": "#84b9f3", "comp": C_4, "bio+comp": C_4,
          "resnet": "#999999", "bio+resnet": C_MSI}
ax.errorbar(r.auroc_mean, yy, xerr=r.auroc_sd, fmt="none", ecolor="#666", lw=1, capsize=3)
ax.hlines(yy, r.ci_lo, r.ci_hi, color="#cccccc", lw=5, zorder=0, label="95% bootstrap CI (seed-avg OOF)")
ax.scatter(r.auroc_mean, yy, s=60, c=[colmap[f] for f in r.features], zorder=3, edgecolor="white", lw=1.5)
ax.axvline(.5, color="#666", lw=1); ax.axvline(.69, color=C_MSI, ls="--", lw=1)
ax.text(.692, -.9, "benchmark 0.69", color="#191919", fontsize=8)
ax.set_yticks(yy, r.lab)
ax.set_xlabel("patient AUROC, site-grouped 5-fold CV (mean ± sd over 10 seeds)")
ax.set_title("Model comparison on unseen hospital sites (train CV)")
ax.set_ylim(-1.3, len(r) - .5)
ax.legend(loc="upper left", frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{PLOTS}/cv_auroc_comparison.png", dpi=130); plt.close(fig)
print("plots written to", PLOTS)
