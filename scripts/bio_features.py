#!/usr/bin/env python
"""Handcrafted biology per tile (WP3; docs/WORKPLAN.md WP3, notebooks/07_bio_features.ipynb section 0).

Implements the pre-registered definitions of notebook 07, sections 0.2-0.4, as amended there (amendment 1: one
pixel is 256/224 = 1.14 µm). Every threshold is a constant in µm or a per-tile rule; nothing is fitted to the
data and no label is read, so train and test tiles are measured by the same code (BOUNDARIES.md B8).

Per tile, measure_tile() returns the raw quantities in TILE_COLS: densities, area fractions, and the sums that
pooled patient values need (pooled = ratio of totals over a patient's tiles, notebook 07 section 0.3).
patient_features() turns one patient's tiles into the 17 pre-registered features. It runs inside fit_predict,
so the harness's 20-tile subsampling check (B10) recomputes SDs and tile fractions from the subsample.

Amendment 2 (notebook 07 section 0.7, label-free, committed before the first labelled run):
  - a lymphocyte no longer needs to be homogeneous: inside a nucleus of about 20 px, the H standard deviation
    tracks its darkness (within-tile r about 0.9), so "dark" and "homogeneous" exclude each other;
  - a lymphoid tile needs at least half of its darkest third to be lymphocytes, since lymphocytes are drawn
    from that third only and can never be half of all nuclei;
  - the tile's H mean and SD, and Otsu's threshold, use H winsorised at its 99th percentile over tissue: a few
    black specks (ink, pigment) otherwise push the threshold to 14-18 SD, no nucleus is found, and the whole
    tile passes as necrosis;
  - an object above 300 µm² (about 20 µm across; the 99.8th percentile in sharp tiles) is a clump of merged or
    blurred nuclei, not a nucleus. It counts as nuclear material only, so that no necrosis region holds it;
  - a tile whose nucleus detection failed is left out of every feature (qc_pass): Otsu's threshold above 1.5 SD
    (ink, pigment or a fold set it), or more than 90% of the nuclear foreground in clumps (a blurred smear).

Implementation choices the pre-registration leaves open (label-free, fixed before extraction):
  - total optical density: the sum over R, G, B of -log10(max(I, 1) / 255);
  - the H channel is z-scored over the tile's tissue pixels (not its background), and Otsu is computed there;
  - watershed markers: local maxima (5 x 5 px window) of the distance transform smoothed with a 1 px Gaussian;
  - "darkest third": a nucleus's mean z-scored H is at or above the 2/3 quantile of the tile's nuclei;
  - a lumen's 5 µm rim touches the epithelium when the region meets the epithelium dilated by 5 µm;
  - necrosis regions are the eosin-dominant, non-white tissue pixels with holes filled, so that the nuclear
    fragments inside them count as inside; a nucleus or fragment is inside when its centroid is;
  - GLCM pairs need both pixels inside large nuclei; contrast and homogeneity are summed over the 4 angles.

Usage (from the project root):

  .venv/bin/python -I scripts/bio_features.py --limit 200       # timing only, writes nothing
  .venv/bin/python -I scripts/bio_features.py --overlay 12 out.png   # label-free segmentation overlays
  .venv/bin/python -I scripts/bio_features.py                   # all 17,283 tiles -> derived/tile_bio.csv
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.feature import graycomatrix
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import disk
from skimage.segmentation import watershed

DATA = "participant_starter_kit/data"
OUT = "derived/tile_bio.csv"
PX = 256 / 224            # µm per pixel (notebook 07, amendment 1)
PX2 = PX * PX             # µm² per pixel


def px(um: float) -> int:
    """A length in µm as a whole number of pixels (at least 1)."""
    return max(1, round(um / PX))


# Thresholds of notebook 07 section 0.2, in µm
FRAGMENT_UM2 = 10             # objects below this are nuclear fragments
CLUMP_UM2 = 300               # objects above this are clumps (amendment 2)
WINSOR_PCT = 99               # H percentile that caps the tile's H statistics (amendment 2)
QC_OTSU_Z, QC_CLUMP = 1.5, 0.9  # a tile fails quality control above either (amendment 2)
LYM_DIAM_UM = (4.5, 8.5)      # lymphocyte equivalent diameter
LYM_ECC = 0.75                # lymphocyte: eccentricity at most this
LARGE_UM2 = 40                # large nucleus
EPI_DILATE_UM, EPI_MIN_NUCLEI = 5, 3
WHITE_OD = 0.15               # near-white: total optical density below this
LUMEN_UM2, RIM_UM = 50, 5
MUCIN_OD = (0.15, 0.6)
MUCIN_WINDOW_UM, MUCIN_SD = 5, 0.5
REGION_UM2 = 100              # minimum mucin and necrosis region
NECROSIS_MIN_FRAGMENTS = 3
SOLID_UM = 30                 # epithelium farther than this from any lumen is solid
LYMPHOID_MIN_NUCLEI, LYMPHOID_SHARE = 20, 0.5
CV_MIN_LARGE = 10             # nuc_area_cv: tiles with at least this many large nuclei
GLCM_LEVELS, GLCM_RANGE = 32, 3.0
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

# In the table for the record and for quality control (amendment 2), never in a bag
RECORD_COLS = ["n_lym_prereg", "n_clump", "otsu_z", "fg_frac", "clump_frac"]
TILE_COLS = ["tissue_um2", "n_nuclei", "n_dark", "n_lym", "n_iel", "n_large", "lym_density", "lymphoid",
             "mucin_frac", "lumen_frac", "gland_density", "epi_um2", "epi_far_um2", "nuc_density", "necrosis_frac",
             "large_area_sum", "large_area_mean", "large_area_cv", "large_ecc_sum", "glcm_n", "glcm_contrast_sum",
             "glcm_homog_sum"]

FEATURES = ["lym_density", "iel_share", "lymphoid_tile_frac", "mucin_frac", "lumen_frac", "gland_density",
            "solid_frac", "nuc_density", "necrosis_frac", "nuc_area_mean", "nuc_area_cv", "nuc_ecc_mean",
            "chrom_contrast", "chrom_homogeneity", "sd_lym_density", "sd_mucin_frac", "sd_nuc_area"]

# Expected direction in MSIMUT, and the strength of the prior (notebook 07 section 0.4)
EXPECTED = {"lym_density": (+1, "strong"), "iel_share": (+1, "strong"), "lymphoid_tile_frac": (+1, "strong"),
            "mucin_frac": (+1, "strong"), "lumen_frac": (-1, "weak"), "gland_density": (-1, "weak"),
            "solid_frac": (+1, "weak"), "nuc_density": (+1, "weak"), "necrosis_frac": (-1, "strong"),
            "nuc_area_mean": (+1, "weak"), "nuc_area_cv": (+1, "weak"), "nuc_ecc_mean": (-1, "weak"),
            "chrom_contrast": (+1, "weak"), "chrom_homogeneity": (-1, "weak"), "sd_lym_density": (+1, "strong"),
            "sd_mucin_frac": (+1, "strong"), "sd_nuc_area": (+1, "strong")}


def qc_pass(tiles: pd.DataFrame) -> pd.Series:
    """Amendment 2: tiles whose nucleus detection failed are left out of every feature, like gated
    tiles. Failed means a dark artefact (ink, pigment, a fold) set Otsu's threshold above QC_OTSU_Z SD, or more
    than QC_CLUMP of the nuclear foreground is clumps (a blurred smear, or a single dark blob)."""
    return (tiles.otsu_z <= QC_OTSU_Z) & (tiles.clump_frac <= QC_CLUMP)


def _centroid_hits(mask: np.ndarray, cy: np.ndarray, cx: np.ndarray) -> np.ndarray:
    return mask[np.round(cy).astype(int), np.round(cx).astype(int)] if len(cy) else np.zeros(0, bool)


def segment(rgb: np.ndarray) -> dict:
    """Every mask and object table of one tile (uint8 RGB, 224 x 224 x 3). measure_tile() summarises it."""
    hed = rgb2hed(rgb)
    H, E = hed[..., 0], hed[..., 1]
    od = -np.log10(np.maximum(rgb, 1) / 255.0).sum(-1)
    white = od < WHITE_OD
    lab_w, _ = ndi.label(white)
    edge = np.unique(np.concatenate([lab_w[0], lab_w[-1], lab_w[:, 0], lab_w[:, -1]]))
    background = np.isin(lab_w, edge[edge > 0])
    tissue = ~background
    s = {"H": H, "E": E, "od": od, "white": white, "background": background, "tissue": tissue}
    if tissue.sum() < 100 or H[tissue].std() == 0:
        return s

    # Amendment 2: the tile's H statistics and Otsu's threshold use H winsorised at its 99th percentile
    # over tissue, so that a few black specks (ink, pigment) cannot set the scale
    cap = np.percentile(H[tissue], WINSOR_PCT)
    hc = np.minimum(H[tissue], cap)
    if hc.std() == 0:
        return s
    z = (H - hc.mean()) / hc.std()
    s["z"] = z
    thr = threshold_otsu((hc - hc.mean()) / hc.std())
    nuc_mask = tissue & (z > thr)
    lab = _split_nuclei(nuc_mask)
    t = object_table(lab, z, H)
    t["area_um2"], t["diam_um"] = t.area * PX2, t.equivalent_diameter_area * PX
    t["clump"] = t.area_um2 > CLUMP_UM2  # amendment 2: merged or blurred nuclei, not one nucleus
    s.update(otsu_z=float(thr), fg_frac=float(nuc_mask.sum() / tissue.sum()),
             clump_frac=float(t.area[t.clump].sum() / max(nuc_mask.sum(), 1)))
    t["nucleus"] = (t.area_um2 >= FRAGMENT_UM2) & ~t.clump
    nuc = t[t.nucleus]
    t["dark"] = t.nucleus & (t.intensity_mean >= (nuc.intensity_mean.quantile(2 / 3) if len(nuc) else np.inf))
    homog = t.intensity_std < (nuc.intensity_std.median() if len(nuc) else -np.inf)
    # Amendment 2: no homogeneity rule; at this scale internal SD tracks darkness (r about 0.9)
    t["lym"] = t.dark & t.diam_um.between(*LYM_DIAM_UM) & (t.eccentricity <= LYM_ECC)
    t["lym_prereg"] = t.lym & homog  # the rule as first registered, kept for the record
    t["large"] = t.nucleus & ~t.lym & (t.area_um2 >= LARGE_UM2)
    s.update(labels=lab, objects=t)

    # Epithelium: large nuclei dilated by 5 µm, regions holding at least 3 of them
    large_px = np.isin(lab, t.label[t.large])
    epi_cc, n_epi = ndi.label(ndi.binary_dilation(large_px, disk(px(EPI_DILATE_UM))))
    lg = t[t.large]
    hits = epi_cc[np.round(lg["centroid-0"]).astype(int), np.round(lg["centroid-1"]).astype(int)]
    keep = [k for k, c in zip(*np.unique(hits[hits > 0], return_counts=True)) if c >= EPI_MIN_NUCLEI]
    epi = np.isin(epi_cc, keep)
    t["iel"] = t.lym & _centroid_hits(epi, t["centroid-0"], t["centroid-1"])
    s.update(large_px=large_px, epi=epi)

    # Lumens: enclosed near-white regions of at least 50 µm² within 5 µm of the epithelium
    enclosed, n_enc = ndi.label(white & tissue)
    near_epi = ndi.binary_dilation(epi, disk(px(RIM_UM))) if epi.any() else epi
    sizes = ndi.sum_labels(np.ones_like(enclosed), enclosed, range(1, n_enc + 1)) * PX2
    touch = ndi.maximum(near_epi, enclosed, range(1, n_enc + 1)) if n_enc else np.zeros(0)
    lumen_ids = [k + 1 for k in range(n_enc) if sizes[k] >= LUMEN_UM2 and touch[k]]
    lumen = np.isin(enclosed, lumen_ids)
    s.update(lumen=lumen, n_lumen=len(lumen_ids))
    far = (ndi.distance_transform_edt(~lumen) * PX > SOLID_UM) if lumen.any() else np.ones_like(lumen)
    s["epi_far"] = epi & far

    # Mucin: pale, smooth, H-dominant tissue in regions of at least 100 µm²
    w = 2 * (px(MUCIN_WINDOW_UM) // 2) + 1  # odd window, about 5 µm
    m1, m2 = ndi.uniform_filter(z, w), ndi.uniform_filter(z * z, w)
    smooth = np.sqrt(np.maximum(m2 - m1 * m1, 0)) < MUCIN_SD
    cand = tissue & (od >= MUCIN_OD[0]) & (od <= MUCIN_OD[1]) & smooth & (H > E)
    s["mucin"] = _min_regions(cand, REGION_UM2)

    # Necrosis: eosin-dominant regions of at least 100 µm² with no nucleus and at least 3 fragments inside
    eos = ndi.binary_fill_holes(tissue & ~white & (E > H))
    ncc, n_n = ndi.label(eos)
    necro = np.zeros_like(eos)
    if n_n:
        area = ndi.sum_labels(np.ones_like(ncc), ncc, range(1, n_n + 1)) * PX2
        at = ncc[np.round(t["centroid-0"]).astype(int), np.round(t["centroid-1"]).astype(int)]
        n_nuc = np.bincount(at[(t.nucleus | t.clump).to_numpy()], minlength=n_n + 1)  # a clump is nuclear too
        n_frag = np.bincount(at[(t.area_um2 < FRAGMENT_UM2).to_numpy()], minlength=n_n + 1)
        ok = [k for k in range(1, n_n + 1) if area[k - 1] >= REGION_UM2 and n_nuc[k] == 0
              and n_frag[k] >= NECROSIS_MIN_FRAGMENTS]
        necro = np.isin(ncc, ok)
    s["necrosis"] = necro
    return s


def _split_nuclei(nuc_mask: np.ndarray) -> np.ndarray:
    """Distance-transform watershed. Markers are the local maxima (5 x 5 px window, so at least 2 px apart) of
    the distance transform smoothed by a 1 px Gaussian; a connected object without a maximum is its own marker."""
    cc, n_cc = ndi.label(nuc_mask)
    dist = gaussian(ndi.distance_transform_edt(nuc_mask), sigma=1)
    peak = nuc_mask & (dist == ndi.maximum_filter(dist, size=5))
    markers, n_m = ndi.label(peak)
    lonely = np.setdiff1d(np.arange(1, n_cc + 1), cc[peak])
    if len(lonely):
        m = np.isin(cc, lonely)
        markers[m] = n_m + np.searchsorted(lonely, cc[m]) + 1
    return watershed(-dist, markers, mask=nuc_mask)


def object_table(lab: np.ndarray, z: np.ndarray, H: np.ndarray) -> pd.DataFrame:
    """Per labelled object, vectorised (regionprops is about 10x slower here): area (px), centroid, eccentricity
    as skimage defines it (from the second central moments), equivalent diameter (px), and the mean and SD of
    the z-scored H channel and of the raw H optical density inside the object."""
    idx, n = lab.ravel(), lab.max() + 1
    yy, xx = (a.ravel().astype(float) for a in np.indices(lab.shape))
    S = lambda w=None: np.bincount(idx, w, n)[1:]  # noqa: E731
    area = S()
    keep = area > 0
    ids = np.arange(1, n)[keep]
    area = area[keep]
    cy, cx = S(yy)[keep] / area, S(xx)[keep] / area
    vyy, vxx = S(yy * yy)[keep] / area - cy ** 2, S(xx * xx)[keep] / area - cx ** 2
    vxy = S(xx * yy)[keep] / area - cx * cy
    half, root = (vxx + vyy) / 2, np.sqrt(((vxx - vyy) / 2) ** 2 + vxy ** 2)
    l1, l2 = half + root, np.maximum(half - root, 0)
    ecc = np.where(l1 > 1e-12, np.sqrt(np.clip(1 - l2 / np.where(l1 > 1e-12, l1, 1), 0, 1)), 0)
    zf, hf = z.ravel(), H.ravel()
    zm, hm = S(zf)[keep] / area, S(hf)[keep] / area
    zs = np.sqrt(np.maximum(S(zf * zf)[keep] / area - zm ** 2, 0))
    hs = np.sqrt(np.maximum(S(hf * hf)[keep] / area - hm ** 2, 0))
    return pd.DataFrame({"label": ids, "area": area, "centroid-0": cy, "centroid-1": cx, "eccentricity": ecc,
                         "equivalent_diameter_area": np.sqrt(4 * area / np.pi), "intensity_mean": zm,
                         "intensity_std": zs, "h_mean": hm, "h_std": hs})


def _min_regions(mask: np.ndarray, min_um2: float) -> np.ndarray:
    cc, n = ndi.label(mask)
    if not n:
        return mask
    sizes = ndi.sum_labels(np.ones_like(cc), cc, range(1, n + 1)) * PX2
    return np.isin(cc, 1 + np.flatnonzero(sizes >= min_um2))


def glcm_sums(z: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Pair count, and contrast and homogeneity summed over pairs, for pixel pairs inside `mask`: 32 levels over
    +-3 SD of the z-scored H channel, distance 1 px, 4 angles."""
    q = np.clip(np.floor((z + GLCM_RANGE) / (2 * GLCM_RANGE) * GLCM_LEVELS), 0, GLCM_LEVELS - 1).astype(np.uint8)
    q[~mask] = GLCM_LEVELS  # an extra level for "outside", dropped below
    M = graycomatrix(q, [1], ANGLES, levels=GLCM_LEVELS + 1)[:GLCM_LEVELS, :GLCM_LEVELS, 0, :].sum(-1)
    d2 = np.subtract.outer(np.arange(GLCM_LEVELS), np.arange(GLCM_LEVELS)) ** 2
    return float(M.sum()), float((M * d2).sum()), float((M / (1 + d2)).sum())


def measure_tile(rgb: np.ndarray) -> dict:
    """The raw per-tile quantities in TILE_COLS and RECORD_COLS (NaN where undefined)."""
    s = segment(rgb)
    r = dict.fromkeys(TILE_COLS + RECORD_COLS, np.nan)
    tissue_um2 = s["tissue"].sum() * PX2
    r["tissue_um2"] = tissue_um2
    if "objects" not in s:
        return r
    t, mm2 = s["objects"], tissue_um2 / 1e6
    r.update(otsu_z=s["otsu_z"], fg_frac=s["fg_frac"], clump_frac=s["clump_frac"])
    lg = t[t.large]
    mucin_um2, lumen_um2 = s["mucin"].sum() * PX2, s["lumen"].sum() * PX2
    r.update(n_nuclei=int(t.nucleus.sum()), n_dark=int(t.dark.sum()), n_lym=int(t.lym.sum()),
             n_lym_prereg=int(t.lym_prereg.sum()), n_clump=int(t.clump.sum()), n_iel=int(t.iel.sum()),
             n_large=len(lg))
    r["lym_density"] = r["n_lym"] / mm2
    # Amendment 2: half of the darkest third, since lymphocytes are drawn from that third only
    r["lymphoid"] = float(r["n_nuclei"] >= LYMPHOID_MIN_NUCLEI and r["n_lym"] >= LYMPHOID_SHARE * r["n_dark"])
    r["mucin_frac"], r["lumen_frac"] = mucin_um2 / tissue_um2, lumen_um2 / tissue_um2
    r["gland_density"] = s["n_lumen"] / mm2
    r["epi_um2"], r["epi_far_um2"] = s["epi"].sum() * PX2, s["epi_far"].sum() * PX2
    rest = (tissue_um2 - mucin_um2 - lumen_um2) / 1e6
    r["nuc_density"] = len(lg) / rest if rest > 0 else np.nan
    r["necrosis_frac"] = s["necrosis"].sum() * PX2 / tissue_um2
    r["large_area_sum"], r["large_ecc_sum"] = lg.area_um2.sum(), lg.eccentricity.sum()
    if len(lg):
        r["large_area_mean"] = lg.area_um2.mean()
    if len(lg) >= CV_MIN_LARGE:
        r["large_area_cv"] = lg.area_um2.std(ddof=0) / lg.area_um2.mean()
    r["glcm_n"], r["glcm_contrast_sum"], r["glcm_homog_sum"] = glcm_sums(s["z"], s["large_px"])
    return r


def patient_features(bag: np.ndarray) -> np.ndarray:
    """The 17 FEATURES of one patient from its gated tiles (rows of TILE_COLS). NaN where undefined; the caller
    imputes the training fold's median (notebook 07 section 0.3).

    A tile's large_area_mean is defined only with at least one large nucleus, and its large_area_cv only with at
    least CV_MIN_LARGE; both are masked by n_large here, so a bag may hold any finite placeholder there (bag_matrix
    uses 0: the harness pools bags with plain means, which a NaN would break)."""
    c = {k: bag[:, i] for i, k in enumerate(TILE_COLS)}
    ratio = lambda a, b: a.sum() / b.sum() if b.sum() > 0 else np.nan  # noqa: E731  pooled
    mean = lambda a: np.nanmean(a) if np.isfinite(a).any() else np.nan  # noqa: E731
    sd = lambda a: np.nanstd(a, ddof=1) if np.isfinite(a).sum() >= 2 else np.nan  # noqa: E731
    area_mean = np.where(c["n_large"] > 0, c["large_area_mean"], np.nan)
    area_cv = np.where(c["n_large"] >= CV_MIN_LARGE, c["large_area_cv"], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.array([
            mean(c["lym_density"]), ratio(c["n_iel"], c["n_lym"]), mean(c["lymphoid"]), mean(c["mucin_frac"]),
            mean(c["lumen_frac"]), mean(c["gland_density"]), ratio(c["epi_far_um2"], c["epi_um2"]),
            mean(c["nuc_density"]), mean(c["necrosis_frac"]), ratio(c["large_area_sum"], c["n_large"]),
            mean(area_cv), ratio(c["large_ecc_sum"], c["n_large"]),
            ratio(c["glcm_contrast_sum"], c["glcm_n"]), ratio(c["glcm_homog_sum"], c["glcm_n"]),
            sd(c["lym_density"]), sd(c["mucin_frac"]), sd(area_mean)])


def bag_matrix(tiles: pd.DataFrame) -> pd.DataFrame:
    """TILE_COLS of tiles that pass quality control, ready for harness.make_bags: the two per-tile values that
    are undefined by design (see patient_features) are set to 0, and any other missing value is an error."""
    t = tiles[TILE_COLS].copy()
    t[["large_area_mean", "large_area_cv"]] = t[["large_area_mean", "large_area_cv"]].fillna(0)
    assert np.isfinite(t.to_numpy(float)).all(), "unexpected missing tile values"
    return tiles.drop(columns=TILE_COLS).join(t)


def patient_matrix(bags) -> np.ndarray:
    return np.stack([patient_features(b) for b in bags])


def _measure_path(path: str) -> dict:
    return measure_tile(np.asarray(Image.open(path).convert("RGB")))


def overlay(rgb: np.ndarray) -> np.ndarray:
    """The tile with its segmentation drawn on: lymphocytes green (IELs cyan), large nuclei red, other nuclei
    yellow, fragments white, clumps purple; epithelium outlined blue, lumens magenta, mucin orange, necrosis
    black."""
    s = segment(rgb)
    out = rgb.astype(float).copy()
    if "objects" not in s:
        return out.astype(np.uint8)
    t, lab = s["objects"], s["labels"]

    def tint(mask, colour, alpha):
        out[mask] = (1 - alpha) * out[mask] + alpha * np.array(colour)

    def edge(mask):
        return mask & ~ndi.binary_erosion(mask)

    tint(s["mucin"], (255, 140, 0), 0.45)
    tint(s["necrosis"], (0, 0, 0), 0.55)
    tint(edge(s["lumen"]) | edge(ndi.binary_dilation(s["lumen"])), (230, 0, 230), 1)
    tint(edge(s["epi"]), (0, 70, 255), 1)
    kinds = [(t.lym & ~t.iel, (0, 200, 0)), (t.iel, (0, 230, 230)), (t.large, (230, 0, 0)),
             (t.nucleus & ~t.lym & ~t.large, (240, 220, 0)), (t.area_um2 < FRAGMENT_UM2, (255, 255, 255)),
             (t.clump, (120, 0, 160))]
    for sel, colour in kinds:
        tint(edge(np.isin(lab, t.label[sel])), colour, 1)
    return out.astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="time this many tiles and write nothing")
    ap.add_argument("--overlay", nargs=2, metavar=("N", "PNG"), help="draw N random gated tiles' segmentation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    tiles = pd.read_csv("derived/tiles.csv")[["image_id", "patient_id", "split"]]
    paths = [os.path.join(DATA, f"images_{s}", f) for s, f in zip(tiles.split, tiles.image_id)]

    if args.overlay:
        import matplotlib.pyplot as plt
        n, png = int(args.overlay[0]), args.overlay[1]
        gate = pd.read_csv("derived/tile_tissue.csv")[["image_id", "gate"]]
        pick = tiles.merge(gate, on="image_id")
        pick = pick[pick.gate].sample(n, random_state=args.seed)
        cols = 4
        fig, axes = plt.subplots(-(-n // cols), 2 * cols, figsize=(2 * cols * 2.6, -(-n // cols) * 2.8))
        for ax in axes.flat:
            ax.set_axis_off()
        for k, (_, row) in enumerate(pick.iterrows()):
            rgb = np.asarray(Image.open(os.path.join(DATA, f"images_{row.split}", row.image_id)).convert("RGB"))
            m = measure_tile(rgb)
            a, b = axes.flat[2 * k], axes.flat[2 * k + 1]
            a.imshow(rgb)
            b.imshow(overlay(rgb))
            a.set_title(row.image_id.replace("_tile_", " "), fontsize=7)
            b.set_title(f"lym {m['n_lym']:.0f} (IEL {m['n_iel']:.0f}) large {m['n_large']:.0f} "
                        f"muc {m['mucin_frac']:.2f} lum {m['lumen_frac']:.2f} nec {m['necrosis_frac']:.2f}",
                        fontsize=6)
        fig.tight_layout()
        fig.savefig(png, dpi=110)
        print(f"-> {png}")
        return

    if args.limit:
        paths = paths[:args.limit]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(_measure_path, paths, chunksize=32))
    seconds = time.time() - t0
    print(f"{len(rows)} tiles in {seconds:.0f} s with {args.workers} workers "
          f"({seconds / len(rows) * 1000 * args.workers:.0f} ms per tile per worker)")
    if args.limit:
        print(pd.DataFrame(rows).describe().T.to_string())
        return
    out = pd.concat([tiles[["image_id"]], pd.DataFrame(rows)], axis=1)
    out.to_csv(OUT, index=False, float_format="%.5g")
    print(f"-> {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
