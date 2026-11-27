"""Shared helpers: Macenko stain normalisation, tissue compartment masks and tile features.

Resolution ~1.1 um/px -> 1 px^2 ~ 1.21 um^2. A 224-px tile ~ 0.061 mm^2.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.color import rgb2hed
from skimage import morphology, measure

UM_PER_PX = 1.1
MM2_PER_PX = (UM_PER_PX * 1e-3) ** 2
IO = 240.0

# ----------------------------------------------------------------------------- Macenko


def _od(rgb):
    return -np.log((rgb.astype(np.float64) + 1) / IO)


def macenko_stains(rgb_pixels, beta=0.15, alpha=1.0):
    """Estimate H&E stain matrix (3x2, columns H, E) and 99th pct concentrations from Nx3 RGB pixels."""
    od = _od(rgb_pixels.reshape(-1, 3))
    od = od[(od > beta).all(1)]
    if len(od) < 500:
        return None, None
    _, vecs = np.linalg.eigh(np.cov(od.T))
    v = vecs[:, [1, 2]]
    if v[0, 0] < 0: v[:, 0] *= -1
    if v[0, 1] < 0: v[:, 1] *= -1
    proj = od @ v
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = v @ np.array([np.cos(lo), np.sin(lo)])
    v2 = v @ np.array([np.cos(hi), np.sin(hi)])
    he = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T   # H has larger red OD
    he /= np.linalg.norm(he, axis=0, keepdims=True)
    c = np.linalg.lstsq(he, od.T, rcond=None)[0]
    maxc = np.percentile(c, 99, axis=1)
    return he, maxc


def macenko_apply(rgb, he, maxc, he_ref, maxc_ref):
    h, w, _ = rgb.shape
    od = _od(rgb.reshape(-1, 3))
    c = np.linalg.lstsq(he, od.T, rcond=None)[0]
    c *= (maxc_ref / maxc)[:, None]
    out = IO * np.exp(-(he_ref @ c))
    return np.clip(out.T.reshape(h, w, 3), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- masks

# thresholds calibrated on Macenko-normalised train tiles (see QC overlays)
T_WHITE = 0.86        # smoothed gray > T and low saturation -> glass / lumen / fat
T_WHITE_SAT = 0.09
T_EPI_H = 0.022       # smoothed (sigma 4 px) hematoxylin OD (rgb2hed units) for H-dense epithelium
T_EPI_RATIO = 0.006   # smoothed (H - E/2) must exceed this (purple rather than pink)
T_MUCIN_GRAY = 0.74   # pale (but not glass-white): goblet / extracellular mucin ~0.80-0.86
T_MUCIN_SAT = 0.18
T_MUCIN_BR = -0.08    # blue - red above this -> grey/bluish rather than pink cytoplasm/stroma
T_MUCIN_TEX = 0.05    # local std of gray below -> smooth


def compartments(rgb, lymph_xy=None):
    """Return dict of boolean masks: white, tissue, epi (tumour/epithelium), mucin, stroma, lymph_region."""
    f = rgb.astype(np.float32) / 255.0
    gray = f.mean(2)
    hed = rgb2hed(f)
    H = ndi.gaussian_filter(hed[..., 0], 4)
    E = ndi.gaussian_filter(hed[..., 1], 4)
    sat = ndi.gaussian_filter(f.max(2) - f.min(2), 1)
    gs = ndi.gaussian_filter(gray, 1)
    white = (gs > T_WHITE) & (sat < T_WHITE_SAT)
    tissue = ~white
    # lymphocyte aggregates are also H-dense -> carve them out of the epithelium mask
    lymph_region = np.zeros_like(white)
    if lymph_xy is not None and len(lymph_xy):
        yy = np.clip(np.round(lymph_xy[:, 0]).astype(int), 0, 223)
        xx = np.clip(np.round(lymph_xy[:, 1]).astype(int), 0, 223)
        dens = np.zeros_like(gray)
        dens[yy, xx] = 1
        dens = ndi.gaussian_filter(dens, 6) * (2 * np.pi * 36)   # ~ lymph count within ~6px radius
        lymph_region = dens > 1.5
    epi = (H > T_EPI_H) & ((H - 0.5 * E) > T_EPI_RATIO) & tissue & ~lymph_region
    epi = morphology.remove_small_objects(morphology.binary_opening(epi, morphology.disk(2)), 150)
    # mucin: pale, smooth, slightly bluish (b > r) tissue
    tex = np.sqrt(np.clip(ndi.uniform_filter(gray ** 2, 9) - ndi.uniform_filter(gray, 9) ** 2, 0, None))
    bluish = ndi.gaussian_filter(f[..., 2] - f[..., 0], 2) > T_MUCIN_BR
    mucin = (gs > T_MUCIN_GRAY) & (sat < T_MUCIN_SAT) & ~white & (tex < T_MUCIN_TEX) & bluish & ~epi
    mucin = morphology.remove_small_objects(morphology.binary_opening(mucin, morphology.disk(1)), 100)
    stroma = tissue & ~epi & ~mucin & ~lymph_region
    return dict(white=white, tissue=tissue, epi=epi, mucin=mucin, stroma=stroma,
                lymph_region=lymph_region, H=H, E=E, gray=gray)


def lumen_stats(white):
    """White components not touching the tile border = lumina / gland spaces (or fat)."""
    lab = measure.label(white)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    areas = np.bincount(lab.ravel())
    ids = [i for i in range(1, lab.max() + 1) if i not in border and 60 <= areas[i] <= 8000]
    return len(ids), float(sum(areas[i] for i in ids))


# ----------------------------------------------------------------------------- tile features


def tile_features(rgb, nuc, is_lymph):
    """nuc: dict of arrays for this tile (y, x, area, eccentricity, solidity, h_od); is_lymph: bool array."""
    xy = np.c_[nuc["y"], nuc["x"]] if len(nuc["y"]) else np.zeros((0, 2))
    L = xy[is_lymph]
    O = xy[~is_lymph]
    m = compartments(rgb, L)
    n_px = rgb.shape[0] * rgb.shape[1]
    tissue_px = max(m["tissue"].sum(), 1)
    epi_px, stroma_px, mucin_px = m["epi"].sum(), m["stroma"].sum(), m["mucin"].sum()
    n_lumen, lumen_px = lumen_stats(m["white"])
    f = {
        "tissue_frac": tissue_px / n_px,
        "epi_frac": epi_px / tissue_px,
        "stroma_frac": stroma_px / tissue_px,
        "mucin_frac": mucin_px / tissue_px,
        "lymph_region_frac": m["lymph_region"].sum() / tissue_px,
        "n_lumen": n_lumen,
        "lumen_frac": lumen_px / n_px,
        "epi_px": float(epi_px), "stroma_px": float(stroma_px), "tissue_px": float(tissue_px),
        "n_nuclei": len(xy), "n_lymph": len(L),
    }
    f["lymph_density"] = len(L) / (tissue_px * MM2_PER_PX)            # per mm^2 tissue
    f["lymph_frac_nuclei"] = len(L) / max(len(xy), 1)
    # intra-epithelial vs stromal lymphocytes: epithelium dilated by ~4 px (~4 um) to catch IELs at the border
    epi_d = ndi.binary_dilation(m["epi"], iterations=4)
    if len(L):
        li = epi_d[np.clip(L[:, 0].astype(int), 0, 223), np.clip(L[:, 1].astype(int), 0, 223)]
    else:
        li = np.zeros(0, bool)
    f["n_lymph_epi"] = int(li.sum())
    f["n_lymph_str"] = int((~li).sum())
    f["til_epi_density"] = li.sum() / (max(epi_d.sum(), 1) * MM2_PER_PX) if epi_px >= 300 else np.nan
    f["til_str_density"] = (~li).sum() / (max(stroma_px, 1) * MM2_PER_PX) if stroma_px >= 300 else np.nan
    # spatial: lymph -> nearest non-lymph nucleus; lymph clustering
    if len(L) >= 2 and len(O) >= 1:
        f["lymph_nn_other"] = float(cKDTree(O).query(L, 1)[0].mean())
    else:
        f["lymph_nn_other"] = np.nan
    if len(L) >= 6:
        t = cKDTree(L)
        d, _ = t.query(L, 6)
        f["lymph_knn5"] = float(d[:, 5].mean())                       # px to 5th neighbour
        f["lymph_clustered"] = float((np.array([len(x) for x in t.query_ball_point(L, 12)]) - 1 >= 4).mean())
        # Clark-Evans aggregation index (R<1 clustered) on the tissue area
        exp_nn = 0.5 / np.sqrt(len(L) / tissue_px)
        f["lymph_clark_evans"] = float(d[:, 1].mean() / exp_nn)
    else:
        f["lymph_knn5"] = f["lymph_clustered"] = f["lymph_clark_evans"] = np.nan
    # non-lymph nuclear morphology (stromal / tumour nuclei that StarDist does find)
    oth = ~is_lymph
    if oth.sum() >= 3:
        a = nuc["area"][oth]
        f["oth_area_mean"] = float(a.mean())
        f["oth_area_cv"] = float(a.std() / a.mean())
        f["oth_ecc_mean"] = float(nuc["eccentricity"][oth].mean())
        f["oth_large_frac"] = float((a > 80).mean())                   # large (vesicular/tumour-like) nuclei
    else:
        f["oth_area_mean"] = f["oth_area_cv"] = f["oth_ecc_mean"] = f["oth_large_frac"] = np.nan
    # debris / "dirty necrosis" proxy: small, irregular H-dense fragments (StarDist objects with low solidity
    # or tiny area) plus tiny dark H blobs inside lumina / pale regions
    frag = (nuc["area"] < 9) | (nuc["solidity"] < 0.88)
    f["frag_density"] = frag.sum() / (tissue_px * MM2_PER_PX)
    hb = (m["H"] > 0.05) & ndi.binary_dilation(m["white"] | m["mucin"], iterations=3) & ~m["epi"]
    f["debris_frac"] = hb.sum() / tissue_px
    # stain intensity (only for leakage diagnostics; excluded from the biological set)
    f["H_mean_tissue"] = float(m["H"][m["tissue"]].mean())
    f["E_mean_tissue"] = float(m["E"][m["tissue"]].mean())
    return f
