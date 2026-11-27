"""Clustering + feature-importance plots for the interpretable (Track A) features.

Reads features_out/ (written by the 'model' agent; not modified). Writes features_out/plots_explore/:
  01_patient_pca.png        patient PCA of 115 bio features: label / site / split / OOF prob / 2 key features
  02_patient_umap.png       same as UMAP
  03_pca_loadings.png       which features drive PC1 / PC2
  04_tile_umap.png          tile-level UMAP of tile features: label / site / tissue & lymphocyte features
  05_clustermap.png         patients x top features, hierarchical clustering, label/site colour bars
  06_feature_auroc.png      top features: overall vs within-site AUROC, coloured by family
  07_lr_coefficients.png    L2 logistic-regression coefficients (standardised features)
  08_family_ablation.png    site-grouped CV AUROC: only one feature family / all minus one family
  09_feature_correlation.png correlation of the top features
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

FO = "features_out"
OUT = f"{FO}/plots_explore"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER, INK, INK2, GRID, AXIS = "#c2c2c2", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C_MSS, C_MSI, C_UNK = SERIES[0], SERIES[1], "#d0d0d0"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
})

# ------------------------------------------------------------------ data
pf = pd.read_csv(f"{FO}/patient_features.csv")
META = ["patient_id", "split", "hospital_site", "label"]
NON_BIO = ["n_tiles", "n_tumour_tiles", "stain_H_mean", "stain_E_mean"]
BIO = [c for c in pf.columns if c not in META + NON_BIO]
uni = pd.read_csv(f"{FO}/univariate_auroc.csv").query("stain == 'norm'").set_index("feature")
oof = pd.read_csv(f"{FO}/cv_oof_predictions.csv").set_index("patient_id")
pf["oof_prob"] = pf.patient_id.map(oof["bio|enet"])


def family(f):
    if any(k in f for k in ["nn_other", "knn5", "clustered", "clark_evans"]):
        return "Lymphocyte spatial pattern"
    if any(k in f for k in ["lymph", "til_"]):
        return "Lymphocyte amount (TILs)"
    if "oth_" in f or "largenuc" in f:
        return "Nuclear morphology (non-lymph.)"
    if "mucin" in f or "mucinous" in f:
        return "Mucin"
    if "lumen" in f or "solid" in f:
        return "Glands vs solid growth"
    if "debris" in f or "frag" in f:
        return "Necrosis / debris"
    return "Composition & heterogeneity"


FAMS = ["Lymphocyte amount (TILs)", "Lymphocyte spatial pattern", "Nuclear morphology (non-lymph.)",
        "Glands vs solid growth", "Mucin", "Necrosis / debris", "Composition & heterogeneity"]
FAM_COL = dict(zip(FAMS, SERIES))
fam = {f: family(f) for f in BIO}

PRETTY = {"tum_": "tumour tiles: ", "pool_": "pooled: ", "comp_": "composition: ", "het_": "heterogeneity: ",
          "frac_": "share of tiles: "}


def pretty(f):
    for k, v in PRETTY.items():
        if f.startswith(k):
            return v + f[len(k):].replace("_", " ")
    return f.replace("_", " ")


X_all = SimpleImputer(strategy="median").fit_transform(pf[BIO])
Xq = QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=0).fit_transform(X_all)
lab = pf.label.values
top7 = pf.hospital_site.value_counts().index[:7]
site7 = pf.hospital_site.where(pf.hospital_site.isin(top7), "other").values


def save(fig, name):
    fig.savefig(f"{OUT}/{name}", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def cat_scatter(ax, P, cat, order, cols, s=28, title=""):
    for k, c in zip(order, cols):
        m = cat == k
        ax.scatter(P[m, 0], P[m, 1], s=s, c=c, lw=.6, edgecolor="white", label=f"{k} ({m.sum()})", zorder=3)
    ax.legend(fontsize=8, loc="best", handletextpad=.2)
    ax.set_title(title, loc="left")


def cont_scatter(ax, P, v, title, cmap="viridis", s=28, vmin=None, vmax=None, mask=None):
    if mask is not None:
        ax.scatter(P[~mask, 0], P[~mask, 1], s=s * .6, c=C_UNK, lw=0, zorder=2)
        P, v = P[mask], v[mask]
    lo, hi = np.nanpercentile(v, [2, 98]) if vmin is None else (vmin, vmax)
    sc = ax.scatter(P[:, 0], P[:, 1], s=s, c=v, cmap=cmap, vmin=lo, vmax=hi, lw=.4, edgecolor="white", zorder=3)
    plt.colorbar(sc, ax=ax, fraction=.045, pad=.02)
    ax.set_title(title, loc="left")


def patient_panels(P, xl, yl, title, fname):
    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5))
    a = axes.flat
    cat_scatter(next(a), P, lab, ["unknown", "MSS", "MSIMUT"], [C_UNK, C_MSS, C_MSI], title="MSI label (test = grey)")
    cat_scatter(next(a), P, site7, ["other"] + list(top7), [OTHER] + SERIES[:7], title="Hospital site (top 7)")
    cat_scatter(next(a), P, pf.split.values, ["train", "test"], [SERIES[0], SERIES[1]], title="Train vs test (unseen sites)")
    cont_scatter(next(a), P, pf.oof_prob.values, "Model MSI probability (out-of-fold, train only)",
                 cmap="magma_r", vmin=0, vmax=1, mask=pf.split.values == "train")
    cont_scatter(next(a), P, pf.tum_lymph_frac_nuclei_median.values, "Lymphocyte share of nuclei (tumour tiles)")
    cont_scatter(next(a), P, pf.tum_lymph_clark_evans_median.values, "Lymphocyte spread (Clark-Evans; high = even)")
    for ax in axes.flat:
        ax.set_xlabel(xl); ax.set_ylabel(yl)
    fig.suptitle(title, x=.01, ha="left", fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, fname)


# ------------------------------------------------------------------ 01-03 patient PCA / UMAP
pca = PCA(10, random_state=0).fit(Xq)
P = pca.transform(Xq)
ev = pca.explained_variance_ratio_
patient_panels(P[:, :2], f"PC1 ({ev[0]:.0%})", f"PC2 ({ev[1]:.0%})",
               f"Patient-level PCA of {len(BIO)} interpretable features (one dot = one patient, n={len(pf)})",
               "01_patient_pca.png")
U = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=0).fit_transform(Xq)
patient_panels(U, "UMAP 1", "UMAP 2", "Patient-level UMAP of the interpretable features", "02_patient_umap.png")

fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
for ax, k in zip(axes, [0, 1]):
    ld = pd.Series(pca.components_[k], index=BIO)
    top = ld.reindex(ld.abs().sort_values(ascending=False).index[:15])[::-1]
    ax.barh([pretty(f) for f in top.index], top.values, color=[FAM_COL[fam[f]] for f in top.index], height=.7)
    ax.axvline(0, color=AXIS, lw=1); ax.grid(axis="y", visible=False)
    ax.set_title(f"PC{k + 1} ({ev[k]:.0%} of variance): top 15 loadings", loc="left"); ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("loading")
handles = [plt.Rectangle((0, 0), 1, 1, fc=FAM_COL[f]) for f in FAMS]
fig.legend(handles, FAMS, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(.5, -.06))
fig.suptitle("What drives the main patient axes? (bar colour = feature family)", x=.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "03_pca_loadings.png")

# ------------------------------------------------------------------ 04 tile UMAP
tf = pd.read_csv(f"{FO}/tile_features_norm.csv")
TCOLS = ["epi_frac", "stroma_frac", "mucin_frac", "lymph_region_frac", "lumen_frac", "n_nuclei",
         "lymph_density", "lymph_frac_nuclei", "til_epi_density", "til_str_density", "lymph_nn_other", "lymph_knn5",
         "lymph_clark_evans", "oth_area_mean", "oth_area_cv", "oth_ecc_mean", "oth_large_frac", "frag_density", "debris_frac"]
T = SimpleImputer(strategy="median").fit_transform(tf[TCOLS])
from sklearn.preprocessing import PowerTransformer
T = PowerTransformer().fit_transform(np.log1p(np.clip(T, 0, None)))  # smooth scaling; quantile scaling split zero-inflated features into islands
UT = umap.UMAP(n_neighbors=30, min_dist=.15, random_state=0).fit_transform(T)
idx = rng.permutation(len(UT))
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
a = axes.flat
ax = next(a)
for k, c in zip(["unknown", "MSS", "MSIMUT"], [C_UNK, C_MSS, C_MSI]):
    m = (tf.label.values[idx] == k)
    ax.scatter(UT[idx][m, 0], UT[idx][m, 1], s=2, c=c, alpha=.5, lw=0, label=f"{k} ({m.sum()})", rasterized=True)
lg = ax.legend(markerscale=5, fontsize=8); [h.set_alpha(1) for h in lg.legend_handles]
ax.set_title("MSI label of the patient", loc="left")
ax = next(a)
ts7 = tf.hospital_site.where(tf.hospital_site.isin(top7), "other").values
for k, c in zip(["other"] + list(top7), [OTHER] + SERIES[:7]):
    m = ts7[idx] == k
    ax.scatter(UT[idx][m, 0], UT[idx][m, 1], s=2, c=c, alpha=.5, lw=0, label=k, rasterized=True)
lg = ax.legend(markerscale=5, fontsize=8); [h.set_alpha(1) for h in lg.legend_handles]
ax.set_title("Hospital site", loc="left")
for col, title in [("epi_frac", "Tumour/epithelium fraction"), ("lymph_frac_nuclei", "Lymphocyte share of nuclei"),
                   ("mucin_frac", "Mucin fraction"), ("oth_ecc_mean", "Elongation of non-lymphocyte nuclei")]:
    ax = next(a)
    v = tf[col].values
    lo, hi = np.nanpercentile(v, [2, 98])
    sc = ax.scatter(UT[idx, 0], UT[idx, 1], s=2, c=v[idx], cmap="viridis", vmin=lo, vmax=hi, lw=0, rasterized=True)
    plt.colorbar(sc, ax=ax, fraction=.045, pad=.02); ax.set_title(title, loc="left")
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.suptitle(f"Tile-level UMAP of {len(TCOLS)} tile features (n={len(tf):,} tissue tiles)",
             x=.01, ha="left", fontweight="bold", fontsize=14)
fig.tight_layout()
save(fig, "04_tile_umap.png")

# ------------------------------------------------------------------ top features (by within-site AUROC distance)
u = uni.reindex(BIO).dropna(subset=["auroc"])
u["d"] = (u.auroc_within_site - .5).abs()
TOP = list(u.sort_values("d", ascending=False).index[:25])

# 05 clustermap (train patients)
trm = (pf.split == "train").values
Z = pd.DataFrame(np.clip(StandardScaler().fit_transform(Xq[trm][:, [BIO.index(f) for f in TOP]]), -2.5, 2.5),
                 columns=[pretty(f) for f in TOP], index=pf.patient_id[trm])
site_cols = dict(zip(list(top7) + ["other"], SERIES[:7] + [OTHER]))
row_colors = pd.DataFrame({"MSI": np.where(lab[trm] == "MSIMUT", C_MSI, C_MSS),
                           "site": [site_cols[s] for s in site7[trm]]}, index=Z.index)
col_colors = pd.Series([FAM_COL[fam[f]] for f in TOP], index=Z.columns, name="family")
g = sns.clustermap(Z, method="ward", cmap="RdBu_r", center=0, row_colors=row_colors, col_colors=col_colors,
                   yticklabels=False, figsize=(14, 13), dendrogram_ratio=(.12, .1), cbar_pos=(.02, .83, .02, .12))
g.ax_heatmap.tick_params(axis="x", labelsize=8)
g.ax_cbar.set_title("z", fontsize=9)
g.fig.suptitle("Train patients × top 25 features (hierarchical clustering). Left bars: MSI (orange) / MSS (blue), hospital site",
               x=.02, ha="left", y=1.01, fontweight="bold", fontsize=12)
g.savefig(f"{OUT}/05_clustermap.png", dpi=110, bbox_inches="tight", facecolor="white")
plt.close("all"); print("wrote 05_clustermap.png")

# 06 feature AUROC overall vs within-site
t20 = u.loc[TOP[:20]].iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 8.5))
yy = np.arange(len(t20))
for i, (f, r) in enumerate(t20.iterrows()):
    ax.plot([r.auroc, r.auroc_within_site], [i, i], color=GRID, lw=3, zorder=1)
ax.scatter(t20.auroc, yy, s=60, c="white", edgecolor=INK2, lw=1.2, zorder=2, label="overall AUROC")
ax.scatter(t20.auroc_within_site, yy, s=70, c=[FAM_COL[fam[f]] for f in t20.index], zorder=3,
           edgecolor="white", lw=.8, label="within-site AUROC (pair-weighted, 6 large sites)")
ax.axvline(.5, color=INK2, lw=1, ls="--")
ax.set_yticks(yy, [f"{pretty(f)}  ({int(r.same_dir_sites)}/6 sites)" for f, r in t20.iterrows()], fontsize=8)
ax.set_xlabel("univariate patient AUROC  (<0.5: lower in MSI, >0.5: higher in MSI)")
ax.grid(axis="y", visible=False)
h1 = ax.legend(loc="lower right", fontsize=8)
ax.add_artist(h1)
ax.legend([plt.Line2D([], [], marker="o", ls="", color=FAM_COL[f]) for f in FAMS], FAMS, fontsize=8, loc="upper right",
          title="family", title_fontsize=8)
ax.set_title("Top 20 single features: overall vs within-hospital AUROC (n/6 = sites with the same direction)", loc="left")
save(fig, "06_feature_auroc.png")

# 07 LR coefficients
coef = pd.read_csv(f"{FO}/bio_lr_coefficients.csv", index_col=0).iloc[:, 0]
ct = coef.reindex(coef.abs().sort_values(ascending=False).index[:20])[::-1]
fig, ax = plt.subplots(figsize=(11, 7.5))
ax.barh([pretty(f) for f in ct.index], ct.values, color=[FAM_COL[fam.get(f, FAMS[-1])] for f in ct.index], height=.7)
ax.axvline(0, color=AXIS, lw=1); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", labelsize=8)
ax.set_xlabel("coefficient (standardised feature; >0 pushes towards MSI)")
ax.legend([plt.Rectangle((0, 0), 1, 1, fc=FAM_COL[f]) for f in FAMS], FAMS, fontsize=8, loc="lower right")
ax.set_title("Final L2 logistic regression (all 265 train patients): 20 largest coefficients", loc="left")
ax.text(0, -.09, "Correlated features share weight, so single coefficients are unstable; read families, not single bars.",
        transform=ax.transAxes, fontsize=8, color=INK2)
save(fig, "07_lr_coefficients.png")

# 08 family ablation with site-grouped CV (same model + protocol as train_eval: L2 LR C=0.05, 5 folds x 10 seeds)
Xtr = pf.loc[trm, BIO].values
ytr = (lab[trm] == "MSIMUT").astype(int)
gtr = pf.hospital_site.values[trm]


def cv_auc(cols, seeds=range(10)):
    ci = [BIO.index(c) for c in cols]
    res = []
    for s in seeds:
        oofp = np.zeros(len(ytr))
        for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(Xtr, ytr, gtr):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=.05, class_weight="balanced", max_iter=5000))
            oofp[b_] = m.fit(Xtr[a_][:, ci], ytr[a_]).predict_proba(Xtr[b_][:, ci])[:, 1]
        res.append(roc_auc_score(ytr, oofp))
    return np.mean(res), np.std(res)


full = cv_auc(BIO)
rows = []
for f_ in FAMS:
    cols = [c for c in BIO if fam[c] == f_]
    rest = [c for c in BIO if fam[c] != f_]
    rows.append(dict(family=f_, n=len(cols), only=cv_auc(cols), without=cv_auc(rest)))
ab = pd.DataFrame(rows)
ab.assign(only_mean=ab.only.str[0], only_sd=ab.only.str[1], drop_mean=ab.without.str[0], drop_sd=ab.without.str[1]) \
  .drop(columns=["only", "without"]).to_csv(f"{OUT}/family_ablation.csv", index=False)
ab = ab.iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
for ax, key, title in [(axes[0], "only", "Only this family"), (axes[1], "without", "All features EXCEPT this family")]:
    m = ab[key].str[0].values; sd = ab[key].str[1].values
    ax.barh(range(len(ab)), m - .5, left=.5, xerr=sd, color=[FAM_COL[f] for f in ab.family], height=.65,
            error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for i, (v, e) in enumerate(zip(m, sd)):
        ax.text(max(v + e, .5) + .008, i + .3, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.axvline(full[0], color=INK, lw=1.2, ls="--")
    ax.text(full[0], len(ab) - .35, f" all {len(BIO)} features: {full[0]:.3f}", fontsize=8, color=INK)
    ax.axvline(.69, color=SERIES[7], lw=1, ls=":")
    ax.text(.69, len(ab) - .35, "0.69 benchmark ", fontsize=8, color=INK2, ha="right")
    ax.set_xlim(.4, .82); ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("patient AUROC, leave-hospital-out CV (5 folds × 10 seeds, mean ± sd)")
axes[0].set_yticks(range(len(ab)), [f"{f} ({n})" for f, n in zip(ab.family, ab.n)])
fig.suptitle("Which feature families carry the signal?", x=.01, ha="left", fontweight="bold", fontsize=13)
fig.tight_layout()
save(fig, "08_family_ablation.png")

# 09 correlation among top features
C = pd.DataFrame(Xq[trm][:, [BIO.index(f) for f in TOP]], columns=[pretty(f) for f in TOP]).corr(method="spearman")
g = sns.clustermap(C, cmap="RdBu_r", vmin=-1, vmax=1, figsize=(12, 11), col_colors=col_colors.values,
                   row_colors=col_colors.values, dendrogram_ratio=.1, cbar_pos=(.02, .85, .02, .1))
g.ax_heatmap.tick_params(labelsize=7)
g.fig.suptitle("Spearman correlation of the top 25 features (train patients): redundant groups", x=.02, ha="left",
               y=1.01, fontweight="bold", fontsize=12)
g.savefig(f"{OUT}/09_feature_correlation.png", dpi=110, bbox_inches="tight", facecolor="white")
plt.close("all"); print("wrote 09_feature_correlation.png")

print("full", np.round(full, 3))
print(pd.read_csv(f"{OUT}/family_ablation.csv").round(3).to_string(index=False))
