"""Approach 0 (references) + Track A re-evaluation on the shared folds. CPU, runs locally in a few minutes.

  baseline_starter   : starter-kit baseline_bio_model.py logic (7 tile features, RF on first 15 tiles/patient,
                       tiles with >=5 nuclei, patient score = p75 of tile probs) - RF refit per fold
  resnet_mean        : ImageNet ResNet-50 mean embedding over tissue-gated tiles (eda/features.npz) -> inner-CV L2 LR
  trackA_bio_enet    : Track A patient table (features_out/patient_features.csv, 116 bio features),
                       the other agent's chosen model (elastic-net LR, C=0.1, l1_ratio=0.5)
  trackA_bio_lr      : same table, L2 LR with C chosen by inner site-grouped CV
  trackA_compact_lr  : 13 a-priori literature features, L2 LR inner-CV
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT
sys.path.insert(0, str(ROOT))


def starter_feats(path):
    from baseline_bio_model import extract_bio_features
    return extract_bio_features(path).to_dict()


def baseline_starter():
    cache = C.COMP / "cache" / "starter_tile_feats.csv"
    tr, te = C.load_meta()
    meta = pd.concat([tr, te], ignore_index=True)
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        paths = [str(C.DATA / ("images_train" if s == "train" else "images_test") / i)
                 for i, s in zip(meta.image_id, meta.split)]
        t0 = time.time()
        with Pool(8) as pool:
            f = pool.map(starter_feats, paths, chunksize=64)
        f = pd.DataFrame(f)
        f.insert(0, "image_id", meta.image_id.values)
        f.to_csv(cache, index=False)
        print(f"starter features: {(time.time()-t0)/60:.1f} min", flush=True)
    f = pd.read_csv(cache)
    d = meta.merge(f, on="image_id")
    cols = ["n_nuclei", "mean_area", "sd_area", "mean_eccentricity", "eosin_signal", "stain_ratio", "nn_dist_mean"]
    d["rank_in_pat"] = d.groupby("patient_id").cumcount()

    class TileRF:
        """Fit on tiles of training patients; predict patient = p75 of tile probabilities."""
        def fit(self, pids):
            t = d[d.patient_id.isin(pids) & (d.rank_in_pat < 15) & (d.n_nuclei >= 5)]
            self.rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
            self.rf.fit(t[cols], (t.label == "MSIMUT").astype(int))
            return self

        def predict(self, pids):
            t = d[d.patient_id.isin(pids) & (d.n_nuclei >= 5)].copy()
            t["p"] = self.rf.predict_proba(t[cols])[:, 1]
            s = t.groupby("patient_id").p.quantile(0.75)
            return s.reindex(pids).fillna(0.25).values

    sp = C.get_splits()
    t0 = time.time()
    rows = []
    for s in C.SEEDS:
        fold = sp[f"fold_seed{s}"].values
        prob = np.zeros(len(sp))
        for k in range(C.N_FOLDS):
            m = TileRF().fit(sp.patient_id[fold != k])
            prob[fold == k] = m.predict(sp.patient_id[fold == k].values)
        rows.append(pd.DataFrame({"patient_id": sp.patient_id, "seed": s, "prob": prob}))
    te_ids = C.patients().query("split=='test'").patient_id.values
    test = pd.DataFrame({"patient_id": te_ids, "prob_msi": TileRF().fit(sp.patient_id).predict(te_ids)})
    C.save_preds("baseline_starter", pd.concat(rows), test, runtime_min=(time.time() - t0) / 60,
                 meta=dict(hardware="CPU (M5 Pro, 8 proc)", feat_runtime_min=2.0, interpretable="partly",
                           family="reference"))
    rep = d.groupby("patient_id")[cols].mean()
    C.save_rep("baseline_starter", rep)


def resnet_mean():
    z = np.load(ROOT / "eda" / "features.npz", allow_pickle=True)
    tr, te = C.load_meta()
    meta = pd.concat([tr, te], ignore_index=True)
    tf = z["hand"][:, list(z["hand_cols"]).index("tissue_frac")]
    keep = tf > 0.6
    # fall back to all tiles for a patient with no gated tile
    E = pd.DataFrame(z["resnet"].astype(np.float32))
    E["patient_id"] = meta.patient_id.values
    g = E[keep].groupby("patient_id").mean()
    g = g.reindex(meta.patient_id.unique()).fillna(E.groupby("patient_id").mean())
    C.save_rep("resnet_mean", g)
    C.cv_patient_table("resnet_mean", g, pca=32,
                       meta=dict(hardware="CPU (M5 Pro) embedding from eda/", interpretable="no", family="reference"))


def track_a():
    pf = pd.read_csv(ROOT / "features_out" / "patient_features.csv").set_index("patient_id")
    meta_cols = ["split", "hospital_site", "label"]
    non_bio = ["n_tiles", "n_tumour_tiles", "stain_H_mean", "stain_E_mean"]
    bio = [c for c in pf.columns if c not in meta_cols + non_bio]
    compact = ["pool_lymph_per_epi_mm2", "pool_lymph_per_tissue_mm2", "frac_tumour_lymphrich",
               "tum_lymph_clustered_mean", "comp_lymph_region_frac", "comp_mucin_frac", "frac_mucinous",
               "frac_tumour_solid", "tum_n_lumen_mean", "tum_oth_area_cv_mean", "tum_oth_large_frac_mean",
               "tum_debris_frac_mean", "het_tiletype_entropy"]
    C.save_rep("trackA_bio", pf[bio])
    C.save_rep("trackA_compact", pf[compact])
    hw = dict(hardware="CPU (M5 Pro, 7 proc StarDist)", feat_runtime_min=22.0, interpretable="yes", family="Track A")

    def enet(X, y, g, s):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, penalty="elasticnet", l1_ratio=0.5, solver="saga",
                                                class_weight="balanced", max_iter=20000)).fit(X, y)
    C.cv_patient_table("trackA_bio_enet", pf, bio, fit_fn=enet, meta=dict(hw, rep="trackA_bio"))
    C.cv_patient_table("trackA_bio_lr", pf, bio, meta=dict(hw, rep="trackA_bio"))
    C.cv_patient_table("trackA_compact_lr", pf, compact, meta=dict(hw, rep="trackA_compact"))


if __name__ == "__main__":
    which = sys.argv[1:] or ["track_a", "resnet_mean", "baseline_starter"]
    for w in which:
        globals()[w]()
