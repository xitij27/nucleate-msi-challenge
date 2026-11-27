"""Side-by-side MSI vs MSS example tiles showing the top features in the tissue.

Picks one tumour-rich tile per class from correctly, confidently predicted train patients, choosing the tile whose
lymphocyte share and spread are closest to that class's typical (median) values: representative, not extreme.
Output: features_out/plots_explore/10_examples_msi_vs_mss.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import tissue_features as tfeat
from build_patient_features import load_rgb, lymph_rule, NUC_COLS, TUMOUR_RICH

FO = "features_out"
INK, INK2 = "#191919", "#666666"
C_MSS, C_MSI = "#257de0", "#f47230"
LYM, OTH, EPI = "#00e5ff", "#ffd400", "#3ddc84"

idx = pd.read_csv(f"{FO}/tiles_index.csv")
tf = pd.read_csv(f"{FO}/tile_features_norm.csv").merge(idx[["tile_idx", "image_id"]], on="tile_idx")
oof = pd.read_csv(f"{FO}/cv_oof_predictions.csv").set_index("patient_id")["bio|enet"]
st = pd.read_csv(f"{FO}/stain_estimates.csv").set_index("patient_id")
ref = np.load(f"{FO}/stain_ref.npz")
he_ref, maxc_ref = ref["he_ref"], ref["maxc_ref"]
z = np.load(f"{FO}/nuclei.npz")
nuc = {k: z[k] for k in ["tile_idx"] + NUC_COLS}

t = tf[(tf.split == "train") & (tf.epi_frac > TUMOUR_RICH) & (tf.n_lymph >= 20)].copy()
t["oof"] = t.patient_id.map(oof)


def pick(label, conf, q):
    d = t[(t.label == label) & conf(t.oof)]
    ref_ = t[t.label == label]
    cols = ["lymph_frac_nuclei", "lymph_clark_evans", "epi_frac"]
    med = pd.Series([ref_[cols[0]].quantile(q), ref_[cols[1]].quantile(q), ref_[cols[2]].median()], index=cols)
    sd = ref_[["lymph_frac_nuclei", "lymph_clark_evans", "epi_frac"]].std()
    dist = (((d[med.index] - med) / sd) ** 2).sum(1)
    return d.loc[dist.idxmin()]


import sys
Q = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5   # 0.5 = class-typical tiles; e.g. 0.75 = MSI upper / MSS lower quartile
rows = [("MSI", pick("MSIMUT", lambda p: p > 0.7, Q), C_MSI), ("MSS", pick("MSS", lambda p: p < 0.2, 1 - Q), C_MSS)]
SUF = "" if Q == 0.5 else f"_q{int(Q * 100)}"

fig, axes = plt.subplots(2, 3, figsize=(15, 10.4))
for ax_row, (name, r, col) in zip(axes, rows):
    rgb = load_rgb(r.split, r.image_id)
    sel = nuc["tile_idx"] == r.tile_idx
    pat = np.isin(nuc["tile_idx"], idx.tile_idx[idx.patient_id == r.patient_id].values)
    tn = {k: nuc[k][sel] for k in NUC_COLS}
    lym = lymph_rule(tn, np.median(nuc["h_od"][pat]))
    s = st.loc[r.patient_id]
    he = np.array([[s[f"he_{i}{j}"] for j in range(2)] for i in range(3)])
    norm = tfeat.macenko_apply(rgb, he, np.array([s.maxc_H, s.maxc_E]), he_ref, maxc_ref)
    m = tfeat.compartments(norm, np.c_[tn["y"], tn["x"]][lym])
    L = np.c_[tn["x"][lym], tn["y"][lym]]

    # 1 raw
    ax = ax_row[0]
    ax.imshow(rgb)
    ax.set_title(f"{name}: {r.patient_id}  (site {r.patient_id[5:7]})", loc="left", color=col, fontweight="bold")
    # 2 detections + tumour area
    ax = ax_row[1]
    ax.imshow(rgb)
    ov = np.zeros((224, 224, 4)); ov[m["epi"]] = [0.24, 0.86, 0.52, 0.28]
    ax.imshow(ov)
    ax.contour(m["epi"], levels=[.5], colors=[EPI], linewidths=1.2)
    ax.scatter(tn["x"][~lym], tn["y"][~lym], s=10, facecolors="none", edgecolors=OTH, linewidths=.8)
    ax.scatter(L[:, 0], L[:, 1], s=22, c=LYM, edgecolors="black", linewidths=.4)
    ax.set_title(f"lymphocytes {lym.sum()} of {len(lym)} nuclei = {r.lymph_frac_nuclei:.0%}", loc="left")
    # 3 spread: nearest-neighbour links between lymphocytes
    ax = ax_row[2]
    ax.imshow((0.35 * rgb + 0.65 * 255).astype(np.uint8))
    if len(L) > 1:
        d, j = cKDTree(L).query(L, k=2)
        for a, b in zip(L, L[j[:, 1]]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=INK2, lw=.8)
    ax.scatter(L[:, 0], L[:, 1], s=22, c=LYM, edgecolors="black", linewidths=.4, zorder=3)
    ce = r.lymph_clark_evans
    ax.set_title(f"spread (Clark–Evans) = {ce:.2f}: " + ("even" if ce >= 0.95 else "clumped"), loc="left")
    for ax in ax_row:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)

handles = [plt.Line2D([], [], marker="o", ls="", mfc=LYM, mec="black", ms=8, label="lymphocyte (small, round, dark)"),
           plt.Line2D([], [], marker="o", ls="", mfc="none", mec=OTH, ms=7, label="other nucleus"),
           plt.Rectangle((0, 0), 1, 1, fc=EPI, alpha=.5, ec=EPI, label="tumour / epithelium area"),
           plt.Line2D([], [], color=INK2, lw=1, label="link to nearest lymphocyte")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(.5, -.01))
fig.tight_layout(rect=(0, .04, 1, 1), h_pad=2.5)
fig.savefig(f"{FO}/plots_explore/10_examples_msi_vs_mss{SUF}.png", dpi=110, bbox_inches="tight", facecolor="white")

summ = pd.DataFrame([dict(cls=n, patient=r.patient_id, oof_prob=round(r.oof, 2), epi_frac=round(r.epi_frac, 2),
                          n_nuclei=int(r.n_nuclei), n_lymph=int(r.n_lymph), lymph_share=round(r.lymph_frac_nuclei, 3),
                          clark_evans=round(r.lymph_clark_evans, 3)) for n, r, _ in rows])
med = t.groupby("label")[["lymph_frac_nuclei", "lymph_clark_evans"]].median().round(3)
print(summ.to_string(index=False)); print("class medians (tumour-rich tiles, >=20 lymph):"); print(med)
summ.to_csv(f"{FO}/plots_explore/10_examples_msi_vs_mss{SUF}.csv", index=False)
