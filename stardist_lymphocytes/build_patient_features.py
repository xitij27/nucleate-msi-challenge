"""Steps 2-3: tile features (raw + Macenko-normalised) and the patient-level feature table.

Inputs : features_out/nuclei.npz, features_out/tiles_index.csv (from segment_nuclei.py), eda/features.npz
Outputs: features_out/tile_features_{norm,raw}.csv
         features_out/patient_features.csv        (Macenko-normalised, the main table)
         features_out/patient_features_raw.csv    (same features without stain normalisation)
         features_out/patient_resnet.npz          (mean ResNet-50 embedding per patient, gated tiles)
         features_out/stain_ref.npz               (reference H&E matrix = median of train-patient estimates)
         features_out/qc/*.png                    (nuclei / compartment overlays per site)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import warnings
import numpy as np
import pandas as pd
from PIL import Image
from multiprocessing import Pool

import tissue_features as tfeat

warnings.filterwarnings("ignore", category=RuntimeWarning)   # spurious Accelerate matmul warnings on macOS
OUT = "features_out"
N_WORKERS = 14
LYMPH_AREA = (12, 45)        # native px^2 (~1.1 um/px); see features_out/plots/nuclei_hist.png
LYMPH_ECC = 0.80
TUMOUR_RICH = 0.25           # epi_frac threshold for "tumour-rich" tiles
NUC_COLS = ["y", "x", "area", "eccentricity", "solidity", "major_axis", "h_od", "prob"]


def load_rgb(split, image_id):
    im = Image.open(f"data/images_{split}/{image_id}").convert("RGB")
    return np.asarray(im.resize((224, 224)) if im.size != (224, 224) else im)


def lymph_rule(nuc, h_thr):
    a = nuc["area"]
    return (a >= LYMPH_AREA[0]) & (a <= LYMPH_AREA[1]) & (nuc["eccentricity"] < LYMPH_ECC) & (nuc["h_od"] >= h_thr)


def estimate_stains(tiles, rng):
    ims = np.stack([load_rgb(r.split, r.image_id) for r in tiles.itertuples()])
    px = ims.reshape(-1, 3)
    return tfeat.macenko_stains(px[rng.choice(len(px), min(len(px), 60000), replace=False)])


def process_patient(args):
    pid, tiles, nuc, he_ref, maxc_ref = args
    rng = np.random.default_rng(0)
    he, maxc = estimate_stains(tiles, rng)
    ok = he is not None
    # per-slide relative darkness threshold: patient median H-OD of all detected nuclei
    h_thr = np.median(nuc["h_od"]) if len(nuc["h_od"]) else np.inf
    rows = {"raw": [], "norm": []}
    starts = np.searchsorted(nuc["tile_idx"], tiles.tile_idx.values, "left")
    ends = np.searchsorted(nuc["tile_idx"], tiles.tile_idx.values, "right")
    for r, s, e in zip(tiles.itertuples(), starts, ends):
        rgb = load_rgb(r.split, r.image_id)
        tn = {k: nuc[k][s:e] for k in NUC_COLS}
        lym = lymph_rule(tn, h_thr)
        variants = {"raw": rgb, "norm": tfeat.macenko_apply(rgb, he, maxc, he_ref, maxc_ref) if ok else rgb}
        for k, img in variants.items():
            f = tfeat.tile_features(img, tn, lym)
            f.update(tile_idx=r.tile_idx, patient_id=pid, lymph_h_mean=float(tn["h_od"][lym].mean()) if lym.any() else np.nan)
            rows[k].append(f)
    stain = dict(patient_id=pid, macenko_ok=ok, **({f"he_{i}{j}": he[i, j] for i in range(3) for j in range(2)} if ok else {}),
                 **({"maxc_H": maxc[0], "maxc_E": maxc[1]} if ok else {}))
    return rows, stain


# ----------------------------------------------------------------------------- aggregation

STAT_FEATS = ["til_epi_density", "til_str_density", "lymph_density", "lymph_frac_nuclei", "lymph_nn_other",
              "lymph_knn5", "lymph_clustered", "lymph_clark_evans", "oth_area_mean", "oth_area_cv",
              "oth_ecc_mean", "oth_large_frac", "n_lumen", "lumen_frac", "mucin_frac", "debris_frac",
              "frag_density", "epi_frac", "stroma_frac"]


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log(p)).sum())


def aggregate(tf_df, thr):
    """thr: dict of global tile thresholds (computed on train tiles only, label-free)."""
    out = []
    for pid, g in tf_df.groupby("patient_id", sort=False):
        f = {"patient_id": pid, "n_tiles": len(g)}
        mm2 = tfeat.MM2_PER_PX
        epi_d_px = g.epi_px.sum()
        # pooled ratios (sum over all tiles of the patient)
        f["pool_lymph_per_epi_mm2"] = g.n_lymph_epi.sum() / max(epi_d_px * mm2, 1e-6)
        f["pool_lymph_per_str_mm2"] = g.n_lymph_str.sum() / max(g.stroma_px.sum() * mm2, 1e-6)
        f["pool_lymph_per_tissue_mm2"] = g.n_lymph.sum() / max(g.tissue_px.sum() * mm2, 1e-6)
        f["pool_lymph_epi_over_str"] = np.log1p(f["pool_lymph_per_epi_mm2"]) - np.log1p(f["pool_lymph_per_str_mm2"])
        f["pool_lymph_per_epi_area"] = g.n_lymph.sum() / max(epi_d_px * mm2, 1e-6)   # sum lymph / sum tumour area
        f["pool_frac_lymph_in_epi"] = g.n_lymph_epi.sum() / max(g.n_lymph.sum(), 1)
        # tissue composition over all gated tiles
        for c in ["epi_frac", "stroma_frac", "mucin_frac", "lymph_region_frac", "lumen_frac"]:
            f[f"comp_{c}"] = g[c].mean()
        f["het_epi_frac_std"] = g.epi_frac.std()
        f["het_lymph_density_cv"] = g.lymph_density.std() / (g.lymph_density.mean() + 1e-6)
        ttype = np.select([g.lymph_region_frac > 0.3, g.mucin_frac > 0.2, g.epi_frac > TUMOUR_RICH,
                           g.stroma_frac > 0.5], [0, 1, 2, 3], 4)
        f["het_tiletype_entropy"] = entropy(np.bincount(ttype, minlength=5))
        # fractions of tiles meeting criteria
        f["frac_tumour_rich"] = (g.epi_frac > TUMOUR_RICH).mean()
        f["frac_mucinous"] = (g.mucin_frac > thr["mucin"]).mean()
        f["frac_lymphoid_agg"] = (g.lymph_region_frac > 0.3).mean()
        tr_ = g[g.epi_frac > TUMOUR_RICH]
        if len(tr_) < 5:
            tr_ = g.nlargest(min(5, len(g)), "epi_frac")
        f["n_tumour_tiles"] = len(tr_)
        f["frac_tumour_lymphrich"] = (tr_.til_epi_density > thr["til_epi"]).mean()
        f["frac_tumour_solid"] = ((tr_.epi_frac > 0.4) & (tr_.n_lumen == 0)).mean()
        f["frac_tumour_largenuc"] = (tr_.oth_large_frac > thr["large"]).mean()
        for c in STAT_FEATS:
            v = tr_[c].dropna()
            if len(v) == 0:
                for s in ["mean", "median", "p75", "p90", "std"]:
                    f[f"tum_{c}_{s}"] = np.nan
                continue
            f[f"tum_{c}_mean"] = v.mean()
            f[f"tum_{c}_median"] = v.median()
            f[f"tum_{c}_p75"] = v.quantile(.75)
            f[f"tum_{c}_p90"] = v.quantile(.9)
            f[f"tum_{c}_std"] = v.std() if len(v) > 1 else 0.0
        f["tum_lymph_h_mean"] = tr_.lymph_h_mean.mean()
        # stain diagnostics (not biology; excluded from models)
        f["stain_H_mean"] = g.H_mean_tissue.mean()
        f["stain_E_mean"] = g.E_mean_tissue.mean()
        out.append(f)
    return pd.DataFrame(out)


def qc_overlays(idx, nuc, he_ref, maxc_ref, stains, per_site=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(f"{OUT}/qc", exist_ok=True)
    rng = np.random.default_rng(1)
    st = stains.set_index("patient_id")
    sites = ["AA", "D5", "G4", "AZ", "CK", "AD", "AG", "EI", "F4", "CM", "A6", "CL"]
    for site in sites:
        t = idx[(idx.hospital_site == site) & idx.gated]
        if t.empty:
            continue
        pick = t.iloc[rng.choice(len(t), min(per_site, len(t)), replace=False)]
        fig, axes = plt.subplots(len(pick), 3, figsize=(13, 4.4 * len(pick)))
        axes = np.atleast_2d(axes)
        for ax, r in zip(axes, pick.itertuples()):
            rgb = load_rgb(r.split, r.image_id)
            pn = nuc["tile_idx"] == r.tile_idx
            pat_mask = np.isin(nuc["tile_idx"], idx.tile_idx[idx.patient_id == r.patient_id].values)
            h_thr = np.median(nuc["h_od"][pat_mask])
            tn = {k: nuc[k][pn] for k in NUC_COLS}
            lym = lymph_rule(tn, h_thr)
            s = st.loc[r.patient_id]
            if s.macenko_ok:
                he = np.array([[s[f"he_{i}{j}"] for j in range(2)] for i in range(3)])
                norm = tfeat.macenko_apply(rgb, he, np.array([s.maxc_H, s.maxc_E]), he_ref, maxc_ref)
            else:
                norm = rgb
            m = tfeat.compartments(norm, np.c_[tn["y"], tn["x"]][lym])
            ax[0].imshow(rgb); ax[0].set_title(f"{site} {r.patient_id[-4:]} raw")
            ax[1].imshow(rgb)
            ax[1].scatter(tn["x"][~lym], tn["y"][~lym], s=4, c="yellow", lw=0)
            ax[1].scatter(tn["x"][lym], tn["y"][lym], s=6, c="cyan", lw=0)
            ax[1].set_title(f"StarDist: {pn.sum()} nuclei, {lym.sum()} lymph (cyan)")
            ov = norm.astype(float) / 255
            for key, col in [("epi", (0, .6, 0)), ("mucin", (0, 0, .8)), ("lymph_region", (0, .7, .9)),
                             ("white", (1, 1, 0))]:
                ov[m[key]] = ov[m[key]] * .45 + np.array(col) * .55
            ax[2].imshow(np.clip(ov, 0, 1))
            ax[2].set_title(f"Macenko; epi(green) {m['epi'].mean():.2f} mucin(blue) lymph-agg(cyan) white(yellow)",
                            fontsize=8)
            for a in ax:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(f"{OUT}/qc/overlay_{site}.png", dpi=70)
        plt.close(fig)


def main():
    idx = pd.read_csv(f"{OUT}/tiles_index.csv")
    z = np.load(f"{OUT}/nuclei.npz")
    nuc = {k: z[k] for k in ["tile_idx"] + NUC_COLS}
    gated = idx[idx.gated].copy()
    assert set(z["segmented_tiles"]) == set(gated.tile_idx)

    # reference stain matrix: median of per-patient Macenko estimates over TRAIN patients only
    rng = np.random.default_rng(0)
    if not os.path.exists(f"{OUT}/stain_ref.npz") or os.environ.get("REDO_REF"):
        pts = gated[gated.split == "train"].patient_id.unique()
        ests = [estimate_stains(gated[gated.patient_id == p].sample(15, replace=True, random_state=0)
                                .drop_duplicates(), rng) for p in pts]
        ests = [e for e in ests if e[0] is not None]
        np.savez(f"{OUT}/stain_ref.npz", he_ref=np.median([e[0] for e in ests], 0),
                 maxc_ref=np.median([e[1] for e in ests], 0))
    r = np.load(f"{OUT}/stain_ref.npz")
    he_ref, maxc_ref = r["he_ref"], r["maxc_ref"]
    print("reference H&E:", he_ref.round(3).tolist(), maxc_ref.round(3).tolist())

    jobs = []
    for pid, t in gated.groupby("patient_id", sort=False):
        sel = np.isin(nuc["tile_idx"], t.tile_idx.values)      # stays sorted by tile_idx
        sub = {k: v[sel] for k, v in nuc.items()}
        jobs.append((pid, t.sort_values("tile_idx"), sub, he_ref, maxc_ref))
    print(f"{len(jobs)} patients, {len(gated)} tiles", flush=True)
    with Pool(N_WORKERS) as pool:
        res = pool.map(process_patient, jobs, chunksize=2)
    stains = pd.DataFrame([s for _, s in res])
    stains.to_csv(f"{OUT}/stain_estimates.csv", index=False)
    meta_cols = idx.set_index("tile_idx")[["split", "hospital_site", "label"]]
    tables = {}
    for k in ["norm", "raw"]:
        tf_df = pd.DataFrame([row for rows, _ in res for row in rows[k]])
        tf_df = tf_df.join(meta_cols, on="tile_idx")
        tf_df.to_csv(f"{OUT}/tile_features_{k}.csv", index=False)
        trt = tf_df[tf_df.split == "train"]
        thr = {"til_epi": trt.til_epi_density.quantile(.75), "mucin": 0.05,
               "large": trt.oth_large_frac.quantile(.75)}
        pf = aggregate(tf_df, thr)
        pm = idx.groupby("patient_id")[["split", "hospital_site", "label"]].first()
        pf = pm.join(pf.set_index("patient_id"), how="right").reset_index()
        tables[k] = pf
    tables["norm"].to_csv(f"{OUT}/patient_features.csv", index=False)
    tables["raw"].to_csv(f"{OUT}/patient_features_raw.csv", index=False)

    # mean ResNet-50 embedding per patient over gated tiles (PCA is fitted later, inside CV folds)
    zr = np.load("eda/features.npz", allow_pickle=True)
    R = zr["resnet"]
    pids = tables["norm"].patient_id.values
    emb = np.stack([R[gated.tile_idx[gated.patient_id == p].values].mean(0) for p in pids])
    np.savez_compressed(f"{OUT}/patient_resnet.npz", patient_id=pids, emb=emb)
    print("patient table:", tables["norm"].shape)
    qc_overlays(idx, nuc, he_ref, maxc_ref, stains)
    print("done")


if __name__ == "__main__":
    main()
