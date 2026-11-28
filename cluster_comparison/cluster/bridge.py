"""Priority 4: biology bridge between the foundation-model signal and Track A's interpretable tile features.

python bridge.py [model]      (default midnight, 1x embeddings)
Outputs (res/): bridge_spearman.csv, bridge_probe_r2.csv, bridge_summary.json, plots/bridge_*.png
  1. Tile-level MSI score: logistic regression on tile embeddings with the patient label, trained in-fold
     (institution-grouped seed-0 folds, gated tumour-rich tiles), scored on held-out tiles -> OOF tile score.
  2. Spearman correlation of the tile score with Track A tile features (all train tiles, and within patient =
     after subtracting each patient's mean, which removes patient/site-level confounding).
  3. Linear probe: ridge regression from embeddings to Track A lymphocyte share / TIL density per tile,
     R^2 under institution-grouped CV.
  4. Montage: highest-scoring tiles of MSI patients and lowest-scoring tiles of MSS patients (train only),
     annotated with Track A lymphocyte share.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

os.environ.setdefault("MSI_GROUP", "institution")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

B = Path(os.environ.get("MSI_HACK", "/scratch/heinzlmeier/msi_hack"))
FEATS = ["lymph_frac_nuclei", "lymph_clark_evans", "til_epi_density", "lymph_density", "epi_frac", "stroma_frac",
         "mucin_frac", "lymph_region_frac", "n_lumen", "oth_large_frac", "oth_ecc_mean", "debris_frac"]


def main(model="midnight"):
    z = np.load(B / "emb" / f"{model}_1x.npy").astype(np.float32)
    tf = pd.read_csv(C.COMP / "inputs" / "tile_features_norm.csv")
    tf = tf[tf.split == "train"].copy()
    sp = C.get_splits().set_index("patient_id")
    tf["y"] = tf.patient_id.map(sp.y).astype(int)
    tf["inst"] = tf.patient_id.map(sp.institution)
    tf["fold"] = tf.patient_id.map(sp.fold_seed0)
    X = z[tf.tile_idx.values]
    train_rows = (tf.epi_frac > 0.25).values  # tumour-rich tiles for training the tile classifier
    score = np.full(len(tf), np.nan)
    for k in range(C.N_FOLDS):
        tr = (tf.fold != k).values & train_rows
        te = (tf.fold == k).values
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, class_weight="balanced", max_iter=3000))
        m.fit(X[tr], tf.y.values[tr])
        score[te] = m.decision_function(X[te])
    tf["msi_tile_score"] = score
    pat = tf[tf.epi_frac > 0.25].groupby("patient_id").agg(s=("msi_tile_score", "mean"), y=("y", "first"))
    summary = {"model": model, "n_tiles": int(len(tf)),
               "patient_auroc_mean_tile_score_tumour_tiles": float(roc_auc_score(pat.y, pat.s)),
               "tile_auroc_vs_patient_label": float(roc_auc_score(tf.y, tf.msi_tile_score))}
    rows = []
    tf["score_w"] = tf.msi_tile_score - tf.groupby("patient_id").msi_tile_score.transform("mean")
    for f in FEATS:
        v = tf[f]
        ok = v.notna()
        r_all = spearmanr(tf.msi_tile_score[ok], v[ok]).statistic
        vw = v - tf.groupby("patient_id")[f].transform("mean")
        r_w = spearmanr(tf.score_w[ok], vw[ok]).statistic
        tt = ok & (tf.epi_frac > 0.25)
        r_t = spearmanr(tf.msi_tile_score[tt], v[tt]).statistic
        rows.append(dict(feature=f, spearman_all_tiles=r_all, spearman_tumour_tiles=r_t,
                         spearman_within_patient=r_w))
    sp_df = pd.DataFrame(rows)
    sp_df.to_csv(C.COMP / "bridge_spearman.csv", index=False, float_format="%.3f")
    print(sp_df.round(3).to_string(index=False))
    # linear probes
    pr = []
    for f in ("lymph_frac_nuclei", "til_epi_density", "lymph_clark_evans", "epi_frac", "mucin_frac"):
        ok = tf[f].notna().values
        yv = tf[f].values[ok]
        pred = np.zeros(ok.sum())
        for a, b in GroupKFold(5).split(X[ok], yv, tf.inst.values[ok]):
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))
            m.fit(X[ok][a], yv[a])
            pred[b] = m.predict(X[ok][b])
        pr.append(dict(target=f, r2_institution_cv=r2_score(yv, pred), spearman=spearmanr(yv, pred).statistic))
    pr = pd.DataFrame(pr)
    pr.to_csv(C.COMP / "bridge_probe_r2.csv", index=False, float_format="%.3f")
    print(pr.round(3).to_string(index=False))
    summary["probe"] = pr.set_index("target").r2_institution_cv.round(3).to_dict()
    (C.COMP / "bridge_summary.json").write_text(json.dumps(summary, indent=1))
    montage(tf)
    tf[["tile_idx", "patient_id", "y", "msi_tile_score"] + FEATS].to_csv(C.COMP / "bridge_tile_scores.csv.gz",
                                                                       index=False, float_format="%.4g")


def montage(tf, n=12):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tiles = np.load(B / "tiles_u8.npy", mmap_mode="r")
    t = tf[tf.tissue_frac > 0.6]
    # one tile per patient so the montage is not dominated by a single slide
    hi = t[t.y == 1].sort_values("msi_tile_score", ascending=False).drop_duplicates("patient_id").head(n)
    lo = t[t.y == 0].sort_values("msi_tile_score").drop_duplicates("patient_id").head(n)
    fig, axes = plt.subplots(4, n // 2, figsize=(n * 1.25, 11))
    for row, (d, lab) in enumerate(((hi, "MSI patients: highest MSI score"), (lo, "MSS patients: lowest MSI score"))):
        for j, (_, r) in enumerate(d.iterrows()):
            ax = axes[row * 2 + j // (n // 2), j % (n // 2)]
            ax.imshow(tiles[int(r.tile_idx)])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"lymph {r.lymph_frac_nuclei:.0%} | TIL {r.til_epi_density:.0f}", fontsize=7)
        axes[row * 2, 0].set_ylabel(lab, fontsize=8)
    fig.suptitle("Midnight tile MSI score (in-fold, held-out tiles). Top 2 rows: highest-scoring tile of 12 MSI "
                 "patients; bottom 2 rows: lowest-scoring tile of 12 MSS patients.\nLabel = Track A lymphocyte share "
                 "of nuclei | intra-epithelial lymphocytes per mm2", fontsize=9)
    fig.tight_layout()
    (C.COMP / "plots").mkdir(exist_ok=True)
    fig.savefig(C.COMP / "plots" / "bridge_montage.png", dpi=110)
    plt.close(fig)
    summ = pd.DataFrame({"group": ["MSI top tiles", "MSS bottom tiles", "all train tiles"],
                         "lymph_frac_nuclei_median": [hi.lymph_frac_nuclei.median(), lo.lymph_frac_nuclei.median(),
                                                      tf.lymph_frac_nuclei.median()],
                         "til_epi_density_median": [hi.til_epi_density.median(), lo.til_epi_density.median(),
                                                    tf.til_epi_density.median()]})
    summ.to_csv(C.COMP / "bridge_montage_stats.csv", index=False, float_format="%.3f")
    print(summ)


if __name__ == "__main__":
    main(*sys.argv[1:])
