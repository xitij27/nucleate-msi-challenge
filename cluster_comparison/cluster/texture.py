"""Texture features (approach 6), CPU array job.

python texture.py pack                 -> tiles_u8.npy (N,224,224,3) uint8, train then test order
python texture.py stain                -> per-patient Macenko stain matrices (train-median reference)
python texture.py extract <i> <n>      -> chunk i of n: Haralick/GLCM, LBP, Gabor on the Macenko H channel
python texture.py eval                 -> patient aggregates (mean, std, p90 over gated tiles) -> LR and GBM
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

B = Path(os.environ.get("MSI_HACK", "/scratch/heinzlmeier/msi_hack"))
T = B / "texture"
T.mkdir(exist_ok=True)
TR, TE = C.load_meta()
META = pd.concat([TR, TE], ignore_index=True)


def cmd_pack():
    from PIL import Image
    paths = [B / "data" / ("images_train" if s == "train" else "images_test") / i
             for i, s in zip(META.image_id, META.split)]
    arr = np.lib.format.open_memmap(B / "tiles_u8.npy", "w+", np.uint8, (len(paths), 224, 224, 3))
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        if im.size != (224, 224):
            im = im.resize((224, 224), Image.BICUBIC)
        arr[i] = np.asarray(im)
    arr.flush()
    os.chmod(B / "tiles_u8.npy", 0o600)


def od(rgb):
    return -np.log((rgb.astype(np.float64) + 1) / 256.0)


def macenko_matrix(rgb_pixels, alpha=1, beta=0.15):
    o = od(rgb_pixels.reshape(-1, 3))
    o = o[(o > beta).all(1)]
    if len(o) < 100:
        return None
    _, v = np.linalg.eigh(np.cov(o.T))
    v = v[:, [2, 1]]
    if v[0, 0] < 0:
        v[:, 0] *= -1
    if v[0, 1] < 0:
        v[:, 1] *= -1
    th = o @ v
    phi = np.arctan2(th[:, 1], th[:, 0])
    a, b = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = v @ np.array([np.cos(a), np.sin(a)])
    v2 = v @ np.array([np.cos(b), np.sin(b)])
    he = np.array([v1, v2]) if v1[0] > v2[0] else np.array([v2, v1])
    return he / np.linalg.norm(he, axis=1, keepdims=True)  # rows: H, E


def cmd_stain():
    tiles = np.load(B / "tiles_u8.npy", mmap_mode="r")
    tf = np.load(B / "tissue_frac.npy")
    rng = np.random.default_rng(0)
    mats = {}
    for p, idx in META.groupby("patient_id").indices.items():
        idx = idx[tf[idx] > 0.6] if (tf[idx] > 0.6).any() else idx
        px = np.concatenate([tiles[i][rng.integers(0, 224, 2000), rng.integers(0, 224, 2000)] for i in idx])
        mats[p] = macenko_matrix(px)
    ref = np.median(np.stack([m for p, m in mats.items() if m is not None and p in set(TR.patient_id)]), 0)
    for p in mats:
        if mats[p] is None:
            mats[p] = ref
    np.savez(T / "stain.npz", ref=ref, pids=np.array(list(mats)), mats=np.stack(list(mats.values())))


def h_channel(rgb, he):
    o = od(rgb).reshape(-1, 3)
    conc = np.linalg.lstsq(he.T, o.T, rcond=None)[0]  # (2, P)
    return conc[0].reshape(rgb.shape[:2])


def tile_features(h, gray):
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    from skimage.filters import gabor
    f = {}
    q = np.clip(h / 2.0 * 31, 0, 31).astype(np.uint8)  # H OD 0..2 -> 32 levels (fixed scale after Macenko)
    g = graycomatrix(q, [1, 3, 5], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True,
                     normed=True)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        v = graycoprops(g, prop)
        for di, d in enumerate((1, 3, 5)):
            f[f"glcm_{prop}_d{d}"] = float(v[di].mean())
    hq = (np.clip(h / 2.0, 0, 1) * 255).astype(np.uint8)
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(hq, P, R, "uniform")
        hist = np.bincount(lbp.astype(int).ravel(), minlength=P + 2) / lbp.size
        for j, v in enumerate(hist):
            f[f"lbp{P}_{R}_{j}"] = float(v)
    for fr in (0.08, 0.15, 0.3):
        en = []
        for th in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            re, im = gabor(h, frequency=fr, theta=th)
            en.append(np.sqrt(re ** 2 + im ** 2))
        en = np.stack(en)
        f[f"gabor_f{fr}_mean"] = float(en.mean())
        f[f"gabor_f{fr}_aniso"] = float((en.mean((1, 2)).max() - en.mean((1, 2)).min()) / (en.mean() + 1e-6))
    f["h_mean"], f["h_std"] = float(h.mean()), float(h.std())
    f["h_dense_frac"] = float((h > 0.6).mean())
    return f


def cmd_extract(i, n):
    i, n = int(i), int(n)
    tiles = np.load(B / "tiles_u8.npy", mmap_mode="r")
    st = np.load(T / "stain.npz", allow_pickle=True)
    mats = dict(zip(st["pids"], st["mats"]))
    idx = np.array_split(np.arange(len(META)), n)[i]
    t0 = time.time()
    rows = []
    for j in idx:
        h = h_channel(tiles[j], mats[META.patient_id[j]])
        rows.append(tile_features(h, None))
    df = pd.DataFrame(rows, index=idx)
    df.to_csv(T / f"tex_{i:03d}.csv.gz")
    print(i, len(idx), (time.time() - t0) / 60, "min")


def cmd_eval():
    from sklearn.ensemble import HistGradientBoostingClassifier
    import glob
    df = pd.concat([pd.read_csv(f, index_col=0) for f in sorted(glob.glob(str(T / "tex_*.csv.gz")))]).sort_index()
    assert len(df) == len(META)
    gate = np.load(B / "tissue_frac.npy") > 0.6
    df["patient_id"] = META.patient_id.values
    g = df[gate].groupby("patient_id")
    agg = pd.concat([g.mean().add_suffix("_mean"), g.std().add_suffix("_std"),
                     g.quantile(0.9).add_suffix("_p90")], axis=1)
    agg = agg.reindex(META.patient_id.unique())
    agg.to_csv(C.COMP / "texture_patient.csv")
    C.save_rep("texture", agg)
    meta = dict(hardware="CPU (htc-el10 array, 40 tasks)", interpretable="partly", family="texture")
    C.cv_patient_table("texture_lr", agg, pca=None, meta=dict(meta, rep="texture"))

    def gbm(X, y, g_, s):
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=10,
                                              l2_regularization=1.0, class_weight="balanced",
                                              random_state=s).fit(X, y)
    C.cv_patient_table("texture_gbm", agg, fit_fn=gbm, meta=dict(meta, rep="texture"))


if __name__ == "__main__":
    globals()["cmd_" + sys.argv[1]](*sys.argv[2:])
