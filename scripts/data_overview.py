#!/usr/bin/env python
"""Data overview for the Imaging Track MSI challenge.

Regenerates every number, table and figure used in docs/DATA.md:

  derived/tiles.csv         one row per tile: split, patient, site, colour / quality statistics
  derived/patients.csv      one row per patient: split, site, institution, project, label, n_tiles, mean stats
  derived/sites.csv         one row per TSS code (hospital_site)
  derived/institutions.csv  one row per institution (several TSS codes can share one institution)
  derived/summary.json      headline numbers and data-integrity checks
  docs/figures/*.png        charts and tile montages

Usage (from the project root, takes about a minute on 8 threads):

  .venv/bin/python -I scripts/data_overview.py

The statistics here are descriptive (for documentation). They are NOT tuned model features.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.stats import mannwhitneyu
from skimage.color import rgb2hed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# ----------------------------------------------------------------------------- chart style
# Colours follow the dataviz reference palette (categorical slots 1-3, validated for
# colour-vision deficiency on all pairs in light mode). Orange and aqua are below 3:1
# contrast on white, so every chart has a table twin in docs/DATA.md.
SURFACE, INK, INK2, GRID, AXIS, BAND = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f4f4f4"
C_MSS, C_MSI, C_TEST = "#257de0", "#f47230", "#00b894"
DPI = 150
PX = 72 / DPI  # one output pixel, in points

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.0,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})

STAT_COLS = ["mean_r", "mean_g", "mean_b", "h_mean", "e_mean", "h_p90", "background_frac", "sharpness"]


# ----------------------------------------------------------------------------- per-tile statistics
def tile_stats(path: str) -> dict:
    with open(path, "rb") as f:
        return tile_stats_bytes(f.read())


def tile_stats_bytes(raw: bytes) -> dict:
    """tile_stats of a file's bytes (the demo app scores uploads that have no path)."""
    im = Image.open(io.BytesIO(raw))
    mode, (w, h) = im.mode, im.size
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    hed = rgb2hed(rgb)  # Ruifrok & Johnston colour deconvolution (H, E, DAB channels)
    gray = rgb.mean(axis=2)
    return {
        "md5": hashlib.md5(raw).hexdigest(),
        "mode": mode, "width": w, "height": h,
        "mean_r": float(rgb[..., 0].mean()), "mean_g": float(rgb[..., 1].mean()), "mean_b": float(rgb[..., 2].mean()),
        "h_mean": float(hed[..., 0].mean()), "e_mean": float(hed[..., 1].mean()),
        "h_p90": float(np.percentile(hed[..., 0], 90)),
        "background_frac": float((gray > 0.85).mean()),          # near-white pixels (lumen, fat, empty glass)
        "sharpness": float(ndimage.laplace(gray).var()),       # variance of Laplacian; low = blurry or featureless
    }


# ----------------------------------------------------------------------------- helpers
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def eta_squared(values: pd.Series, groups: pd.Series) -> float:
    """Share of variance explained by group membership (between-group SS / total SS)."""
    grand = values.mean()
    g = values.groupby(groups)
    ss_between = float((g.size() * (g.mean() - grand) ** 2).sum())
    ss_total = float(((values - grand) ** 2).sum())
    return ss_between / ss_total


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else round(float(o), 4)
    if isinstance(o, float):
        return None if np.isnan(o) else round(o, 4)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def style_axes(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def load_tile(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


# ----------------------------------------------------------------------------- figures
def fig_institution_overlap(pat: pd.DataFrame, out: str) -> pd.DataFrame:
    rows = []
    for inst, d in pat.groupby("institution_short"):
        tr, te = d[d.split == "train"], d[d.split == "test"]
        rows.append({
            "institution": inst,
            "train_codes": ", ".join(sorted(tr.tss_code.unique())),
            "test_codes": ", ".join(sorted(te.tss_code.unique())),
            "train_patients": len(tr),
            "train_msi": int((tr.label == "MSIMUT").sum()),
            "test_patients": len(te),
        })
    inst = pd.DataFrame(rows)
    inst["train_mss"] = inst.train_patients - inst.train_msi
    has_test = inst[inst.test_patients > 0].sort_values(["test_patients", "train_patients"])
    train_only = inst[inst.test_patients == 0].sort_values("train_patients")
    order = pd.concat([train_only, has_test], ignore_index=True)  # barh draws bottom-up: test block on top

    def label(r):
        if r.train_codes and r.test_codes:
            return f"{r.institution}  ({r.train_codes}; test {r.test_codes})"
        if r.test_codes:
            return f"{r.institution}  (test {r.test_codes})"
        return f"{r.institution}  ({r.train_codes})"

    n = len(order)
    y = np.arange(n, dtype=float)
    y[len(train_only):] += 0.8  # visual gap between the two blocks
    xmax_tr = order.train_patients.max() * 1.05
    xmax_te = order.test_patients.max() * 1.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 0.27 * n + 1.9), sharey=True,
                                   gridspec_kw={"width_ratios": [xmax_tr, xmax_te], "wspace": 0.06})
    bh = 0.56
    gap = dict(edgecolor=SURFACE, linewidth=2 * PX)
    m_mss, m_msi, m_te = order.train_mss > 0, order.train_msi > 0, order.test_patients > 0
    ax1.barh(y[m_mss], order.train_mss[m_mss], height=bh, color=C_MSS, **gap)
    ax1.barh(y[m_msi], order.train_msi[m_msi], left=order.train_mss[m_msi], height=bh, color=C_MSI, **gap)
    ax2.barh(y[m_te], order.test_patients[m_te], height=bh, color=C_TEST, **gap)
    for yi, v in zip(y, order.test_patients):
        if v > 0:
            ax2.text(v + xmax_te * 0.02, yi, f"{v}", va="center", ha="left", color=INK, fontsize=8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([label(r) for r in order.itertuples()], fontsize=8)
    ax1.set_xlim(0, xmax_tr)
    ax2.set_xlim(0, xmax_te)
    ax1.set_xlabel("Train patients")
    ax2.set_xlabel("Test patients")
    for ax in (ax1, ax2):
        style_axes(ax)
    top_block = y[len(train_only):]
    ax2.text(xmax_te * 0.98, top_block.max() + 0.75, "institutions with test patients", ha="right",
             va="bottom", color=INK2, fontsize=8)
    ax2.text(xmax_te * 0.98, y[len(train_only) - 1] + 0.75, "train-only institutions", ha="right",
             va="bottom", color=INK2, fontsize=8)
    handles = [Patch(color=C_MSS, label="Train, MSS"), Patch(color=C_MSI, label="Train, MSIMUT"),
               Patch(color=C_TEST, label="Test (label withheld)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=3, frameon=False,
               fontsize=8, handlelength=1.0, handleheight=1.0)
    fig.suptitle("7 of 8 test site codes come from institutions that also appear in train",
                 x=0.01, ha="left", y=0.995, fontsize=11, color=INK)
    fig.text(0.01, 0.965, "Patients per institution. Brackets list TSS codes (hospital_site). "
             "Only Albert Einstein (3L, 1 patient) is new.", color=INK2, fontsize=8.5, va="top")
    fig.subplots_adjust(left=0.30, right=0.98, top=0.90, bottom=0.07)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return inst


def fig_stain_by_site(pat: pd.DataFrame, out: str, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    order = pat.groupby("tss_code").h_mean.median().sort_values().index.tolist()
    meta = pat.groupby("tss_code").agg(inst=("institution_short", "first"), proj=("tcga_project", "first"),
                                       split=("split", "first"), n=("split", "size"))
    fig, ax = plt.subplots(figsize=(8.6, 0.25 * len(order) + 1.7))
    for i, code in enumerate(order):
        if meta.loc[code, "split"] == "test":
            ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0, linewidth=0)
        d = pat[pat.tss_code == code]
        for cls, color in (("MSS", C_MSS), ("MSIMUT", C_MSI), ("test", C_TEST)):
            dd = d[d.split == "test"] if cls == "test" else d[(d.split == "train") & (d.label == cls)]
            if len(dd) == 0:
                continue
            jitter = rng.uniform(-0.28, 0.28, len(dd))
            ax.scatter(dd.h_mean, i + jitter, s=16, color=color, edgecolors=SURFACE, linewidths=2 * PX,
                       zorder=3 if cls != "MSS" else 2)
        ax.plot([d.h_mean.median()] * 2, [i - 0.38, i + 0.38], color=INK, linewidth=1.2, zorder=4)
    labels = []
    for code in order:
        m = meta.loc[code]
        tag = "colon" if m.proj == "COAD" else "rectum"
        test = "   TEST" if m.split == "test" else ""
        labels.append(f"{code}  {m.inst} · {tag} · n={m.n}{test}")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Per-patient mean hematoxylin (skimage rgb2hed, H channel)")
    style_axes(ax)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=c, markeredgecolor=SURFACE,
                      label=l) for c, l in ((C_MSS, "Train, MSS"), (C_MSI, "Train, MSIMUT"),
                                            (C_TEST, "Test (label withheld)"))]
    handles.append(Line2D([], [], color=INK, linewidth=1.2, label="Site median"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Hematoxylin intensity still differs between sites after Macenko normalisation",
                 x=0.01, ha="left", y=0.995, fontsize=11)
    fig.text(0.01, 0.965, "One dot per patient. Sites sorted by median. Shaded rows are test sites.",
             color=INK2, fontsize=8.5, va="top")
    fig.subplots_adjust(left=0.33, right=0.98, top=0.91, bottom=0.06)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def montage(rows: list[tuple[str, list[str]]], out: str, title: str, subtitle: str, tile_in: float = 0.82,
            label_in: float = 2.5) -> None:
    ncol = max(len(paths) for _, paths in rows)
    fig_w = label_in + ncol * tile_in + 0.2
    fig_h = len(rows) * tile_in + 0.75
    fig = plt.figure(figsize=(fig_w, fig_h))
    top = 1 - 0.62 / fig_h
    for r, (lab, paths) in enumerate(rows):
        y0 = top - (r + 1) * tile_in / fig_h
        fig.text(0.01, y0 + tile_in / fig_h / 2, lab, va="center", ha="left", fontsize=7.5, color=INK)
        for c, p in enumerate(paths):
            ax = fig.add_axes([(label_in + c * tile_in) / fig_w, y0, (tile_in - 0.03) / fig_w, (tile_in - 0.03) / fig_h])
            ax.imshow(load_tile(p))
            ax.set_axis_off()
    fig.text(0.01, 1 - 0.08 / fig_h, title, va="top", fontsize=11, color=INK)
    fig.text(0.01, 1 - 0.34 / fig_h, subtitle, va="top", fontsize=8.5, color=INK2)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def bag_grid(paths: list[str], out: str, title: str, subtitle: str, ncol: int = 10, tile_in: float = 0.82) -> None:
    nrow = int(np.ceil(len(paths) / ncol))
    fig_w, fig_h = ncol * tile_in + 0.2, nrow * tile_in + 0.75
    fig = plt.figure(figsize=(fig_w, fig_h))
    top = 1 - 0.62 / fig_h
    for i, p in enumerate(paths):
        r, c = divmod(i, ncol)
        ax = fig.add_axes([(0.1 + c * tile_in) / fig_w, top - (r + 1) * tile_in / fig_h,
                           (tile_in - 0.03) / fig_w, (tile_in - 0.03) / fig_h])
        ax.imshow(load_tile(p))
        ax.set_axis_off()
    fig.text(0.1 / fig_w, 1 - 0.08 / fig_h, title, va="top", fontsize=11, color=INK)
    fig.text(0.1 / fig_w, 1 - 0.34 / fig_h, subtitle, va="top", fontsize=8.5, color=INK2)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="participant_starter_kit/data")
    ap.add_argument("--tss", default="reference/tcga_tss_codes.csv")
    ap.add_argument("--derived", default="derived")
    ap.add_argument("--figures", default="docs/figures")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.derived, exist_ok=True)
    os.makedirs(args.figures, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---------------- metadata
    tr = pd.read_csv(os.path.join(args.data, "train_metadata.csv"))
    te = pd.read_csv(os.path.join(args.data, "test_metadata.csv"))
    tr["split"], te["split"] = "train", "test"
    te["label"] = np.nan
    tiles = pd.concat([tr, te], ignore_index=True)
    tss = pd.read_csv(args.tss, dtype=str, keep_default_na=False)
    tiles = tiles.merge(tss[["tss_code", "institution", "institution_short", "tcga_project"]],
                        left_on="hospital_site", right_on="tss_code", how="left").drop(columns="tss_code")
    tiles["tile_no"] = tiles.image_id.str.extract(r"_tile_(\d+)\.png$")[0].astype(int)
    tiles["path"] = [os.path.join(args.data, f"images_{s}", f) for s, f in zip(tiles.split, tiles.image_id)]

    # ---------------- integrity checks (metadata level)
    checks = {}
    checks["train_columns"] = list(tr.columns.drop("split"))
    checks["test_columns"] = list(te.columns.drop(["split", "label"]))
    checks["image_id_unique"] = bool(tiles.image_id.is_unique)
    checks["one_site_per_patient"] = bool(tiles.groupby("patient_id").hospital_site.nunique().max() == 1)
    checks["site_equals_barcode_field"] = bool((tiles.patient_id.str.split("-").str[1] == tiles.hospital_site).all())
    checks["image_id_prefix_is_patient_id"] = bool((tiles.image_id.str.rsplit("_tile_", n=1).str[0]
                                                    == tiles.patient_id).all())
    checks["one_label_per_train_patient"] = bool(tr.groupby("patient_id").label.nunique().max() == 1)
    checks["label_values"] = sorted(tr.label.unique().tolist())
    checks["patients_in_both_splits"] = sorted(set(tr.patient_id) & set(te.patient_id))
    checks["sites_in_both_splits"] = sorted(set(tr.hospital_site) & set(te.hospital_site))
    checks["sites_missing_from_tss_map"] = sorted(tiles.loc[tiles.institution.isna(), "hospital_site"].unique())
    listed = {(s, f) for s, f in zip(tiles.split, tiles.image_id)}
    on_disk = {(s, f) for s in ("train", "test") for f in os.listdir(os.path.join(args.data, f"images_{s}"))}
    checks["listed_but_missing_on_disk"] = len(listed - on_disk)
    checks["on_disk_but_not_listed"] = len(on_disk - listed)

    rng_tab = tiles.groupby("patient_id").tile_no.agg(["min", "max", "count"]).sort_index()
    checks["tile_numbers_contiguous_within_patient"] = bool(((rng_tab["max"] - rng_tab["min"] + 1)
                                                              == rng_tab["count"]).all())
    gaps = (rng_tab["min"].shift(-1) - rng_tab["max"] - 1).dropna()
    checks["tile_numbers_global_and_sorted_by_patient_id"] = bool((gaps == 0).all() and rng_tab["min"].iloc[0] == 1)

    # ---------------- per-tile statistics (parallel)
    with Pool(args.workers) as pool:
        stats = pd.DataFrame(pool.map(tile_stats, tiles.path.tolist(), chunksize=64))
    tiles = pd.concat([tiles, stats], axis=1)
    # Colour outliers: robust z-score (median / MAD) of the tile's mean R, G, B; max over channels.
    # z > 5 = clear Macenko failures (neon green/yellow or pure violet); 4 < z <= 5 = suspect
    # (over-saturated violet, very dark or blurred tiles). Inspected visually on 2026-11-27.
    rgb_means = tiles[["mean_r", "mean_g", "mean_b"]].to_numpy()
    med = np.median(rgb_means, axis=0)
    mad = np.median(np.abs(rgb_means - med), axis=0) * 1.4826
    tiles["colour_robust_z"] = np.abs((rgb_means - med) / mad).max(axis=1)
    tiles["colour_flag"] = np.select([tiles.colour_robust_z > 5, tiles.colour_robust_z > 4],
                                     ["failure", "suspect"], default="ok")
    checks["image_sizes"] = tiles.groupby(["width", "height"]).size().to_dict()
    checks["image_modes"] = tiles["mode"].value_counts().to_dict()
    dup = tiles[tiles.md5.duplicated(keep=False)]
    checks["exact_duplicate_tiles"] = int(len(dup))
    checks["exact_duplicate_groups_spanning_patients"] = int(
        (dup.groupby("md5").patient_id.nunique() > 1).sum()) if len(dup) else 0

    # ---------------- patient / site / institution tables
    agg = {"split": ("split", "first"), "tss_code": ("hospital_site", "first"),
           "institution": ("institution", "first"), "institution_short": ("institution_short", "first"),
           "tcga_project": ("tcga_project", "first"), "label": ("label", "first"),
           "n_tiles": ("image_id", "size")}
    agg.update({c: (c, "mean") for c in STAT_COLS})
    pat = tiles.groupby("patient_id").agg(**agg).reset_index()
    site = pat.groupby("tss_code").agg(
        split=("split", "first"), institution=("institution", "first"),
        institution_short=("institution_short", "first"), tcga_project=("tcga_project", "first"),
        n_patients=("split", "size"), n_msi=("label", lambda s: int((s == "MSIMUT").sum())),
        n_tiles=("n_tiles", "sum"), h_mean=("h_mean", "mean"), e_mean=("e_mean", "mean"),
        background_frac=("background_frac", "mean"), sharpness=("sharpness", "median")).reset_index()
    site["msi_rate"] = np.where(site.split == "train", site.n_msi / site.n_patients, np.nan)
    site = site.sort_values(["split", "n_patients"], ascending=[False, False])

    # ---------------- headline numbers
    trp, tep = pat[pat.split == "train"], pat[pat.split == "test"]
    y = (trp.label == "MSIMUT").astype(int).to_numpy()
    summary = {"checks": checks}
    summary["counts"] = {
        "train_tiles": int((tiles.split == "train").sum()), "test_tiles": int((tiles.split == "test").sum()),
        "train_patients": len(trp), "test_patients": len(tep),
        "train_msi_patients": int(y.sum()), "train_mss_patients": int((1 - y).sum()),
        "train_msi_tiles": int((tiles.label == "MSIMUT").sum()), "train_mss_tiles": int((tiles.label == "MSS").sum()),
        "train_sites": trp.tss_code.nunique(), "test_sites": tep.tss_code.nunique(),
        "train_institutions": trp.institution.nunique(), "test_institutions": tep.institution.nunique(),
    }
    summary["tiles_per_patient"] = {
        s: {"min": int(d.n_tiles.min()), "median": float(d.n_tiles.median()), "mean": float(d.n_tiles.mean()),
            "max": int(d.n_tiles.max()), "n_below_50": int((d.n_tiles < 50).sum()),
            "n_below_20": int((d.n_tiles < 20).sum()),
            "smallest": d.nsmallest(5, "n_tiles")[["patient_id", "n_tiles"]].values.tolist()}
        for s, d in (("train", trp), ("test", tep))}
    summary["msi_by_project_train"] = {
        p: {"patients": len(d), "msi": int((d.label == "MSIMUT").sum()),
            "rate": float((d.label == "MSIMUT").mean())} for p, d in trp.groupby("tcga_project")}
    summary["test_patients_by_project"] = tep.tcga_project.value_counts().to_dict()
    rates = {p: v["rate"] for p, v in summary["msi_by_project_train"].items()}
    exp_msi_test = float(sum(rates[p] * n for p, n in summary["test_patients_by_project"].items()))
    summary["expected_test_msi_if_train_rates"] = exp_msi_test
    n_pos_te = int(round(exp_msi_test))
    summary["auroc_standard_error_at_0.75"] = {
        "test": hanley_mcneil_se(0.75, n_pos_te, len(tep) - n_pos_te),
        "train_cv_pooled": hanley_mcneil_se(0.75, int(y.sum()), int((1 - y).sum())),
    }
    tr_inst, te_inst = set(trp.institution_short), set(tep.institution_short)
    summary["institution_overlap"] = {"test_institutions_seen_in_train": sorted(te_inst & tr_inst),
                                      "test_institutions_new": sorted(te_inst - tr_inst)}
    summary["low_information_tiles"] = {
        "background_frac_gt_0.5": int((tiles.background_frac > 0.5).sum()),
        "background_frac_gt_0.25": int((tiles.background_frac > 0.25).sum()),
    }
    flagged = tiles[tiles.colour_flag != "ok"]
    summary["colour_outliers"] = {
        flag: {"tiles": int(len(d)), "patients": int(d.patient_id.nunique()),
               "by_split": d.split.value_counts().to_dict(),
               "by_label": d.label.fillna("test").value_counts().to_dict(),
               "by_site": d.hospital_site.value_counts().to_dict()}
        for flag, d in flagged.groupby("colour_flag")}
    small = pat[pat.n_tiles < 50]
    summary["small_bags_by_site"] = small.tss_code.value_counts().to_dict()
    summary["patient_auroc_ntiles_vs_label"] = auroc(
        (pat[pat.split == "train"].label == "MSIMUT").astype(int).to_numpy(),
        pat[pat.split == "train"].n_tiles.to_numpy())
    trt = tiles[tiles.split == "train"]
    summary["eta2_by_site_train_tiles"] = {c: eta_squared(trt[c], trt.hospital_site) for c in STAT_COLS}
    summary["eta2_by_institution_train_tiles"] = {c: eta_squared(trt[c], trt.institution) for c in STAT_COLS}

    # colour statistics vs label: raw, centred within institution, colon only
    centred = trp[STAT_COLS] - trp.groupby("institution")[STAT_COLS].transform("mean")
    coad = (trp.tcga_project == "COAD").to_numpy()
    summary["patient_auroc_colour_vs_label"] = {
        c: {"raw": auroc(y, trp[c].to_numpy()), "centred_within_institution": auroc(y, centred[c].to_numpy()),
            "colon_only": auroc(y[coad], trp[c].to_numpy()[coad])} for c in STAT_COLS}

    # how strongly do 7 simple colour statistics fingerprint the institution?
    big = trp.groupby("institution").filter(lambda d: len(d) >= 8)
    feats = ["mean_r", "mean_g", "mean_b", "h_mean", "e_mean", "h_p90", "background_frac"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pred = cross_val_predict(clf, big[feats], big.institution,
                             cv=StratifiedKFold(5, shuffle=True, random_state=args.seed))
    summary["institution_fingerprint"] = {
        "institutions_with_8plus_patients": int(big.institution.nunique()), "patients": len(big),
        "balanced_accuracy": balanced_accuracy_score(big.institution, pred),
        "chance": 1 / big.institution.nunique()}

    # ---------------- write tables
    tiles.drop(columns=["path"]).to_csv(os.path.join(args.derived, "tiles.csv"), index=False)
    pat.to_csv(os.path.join(args.derived, "patients.csv"), index=False)
    site.to_csv(os.path.join(args.derived, "sites.csv"), index=False)

    # ---------------- figures
    inst = fig_institution_overlap(pat, os.path.join(args.figures, "fig1_institution_overlap.png"))
    inst.to_csv(os.path.join(args.derived, "institutions.csv"), index=False)
    fig_stain_by_site(pat, os.path.join(args.figures, "fig2_hematoxylin_by_site.png"))

    def sample_tiles(pid: str, k: int) -> list[str]:
        d = tiles[tiles.patient_id == pid]
        return d.sample(min(k, len(d)), random_state=int(rng.integers(1_000_000))).sort_values("tile_no").path.tolist()

    full = trp[trp.n_tiles == 50]
    msi_p = full[full.label == "MSIMUT"].groupby("institution").head(1).sample(4, random_state=args.seed)
    mss_p = full[full.label == "MSS"].groupby("institution").head(1).sample(4, random_state=args.seed)
    rows = [(f"MSIMUT · {r.patient_id}\n{r.institution_short} ({r.tss_code}, "
             f"{'colon' if r.tcga_project == 'COAD' else 'rectum'})", sample_tiles(r.patient_id, 8))
            for r in msi_p.itertuples()]
    rows += [(f"MSS · {r.patient_id}\n{r.institution_short} ({r.tss_code}, "
              f"{'colon' if r.tcga_project == 'COAD' else 'rectum'})", sample_tiles(r.patient_id, 8))
             for r in mss_p.itertuples()]
    montage(rows, os.path.join(args.figures, "fig3_msi_vs_mss_examples.png"),
            "Random tiles from 4 MSIMUT and 4 MSS training patients",
            "8 random tiles per patient. The label belongs to the patient; most single tiles look alike.")

    bag_pid = msi_p.patient_id.iloc[0]
    bag = tiles[tiles.patient_id == bag_pid].sort_values("tile_no").path.tolist()
    bag_grid(bag, os.path.join(args.figures, "fig4_one_patient_bag.png"),
             f"One patient = one bag of tiles: all {len(bag)} tiles of {bag_pid} (MSIMUT)",
             "Tumour epithelium sits next to stroma, inflammation, mucin and background. "
             "Tile order carries no spatial meaning.")

    site_rows = []
    for code in ["AA", "AG", "D5", "G4", "CK", "DM", "CM", "A6", "EI", "F4"]:
        d = pat[pat.tss_code == code]
        paths = tiles[tiles.hospital_site == code].sample(8, random_state=int(rng.integers(1_000_000))).path.tolist()
        site_rows.append((f"{code} · {d.institution_short.iloc[0]} · "
                          f"{'colon' if d.tcga_project.iloc[0] == 'COAD' else 'rectum'}\n"
                          f"{d.split.iloc[0]}, {len(d)} patients", paths))
    montage(site_rows, os.path.join(args.figures, "fig5_tiles_by_site.png"),
            "Random tiles from 6 train sites and 4 test sites",
            "Colour is broadly harmonised (Macenko), but brightness, pinkness and tissue mix still vary by site.")

    ok = tiles[tiles.colour_flag == "ok"]
    low_bg = ok[ok.background_frac > 0.5].sample(8, random_state=args.seed).path.tolist()
    failures = tiles.nlargest(8, "colour_robust_z").path.tolist()
    low_h = ok.nsmallest(8, "h_p90").path.tolist()
    low_sharp = ok.nsmallest(8, "sharpness").path.tolist()
    montage([("Mostly background\n(> 50% near-white pixels)", low_bg),
             ("Colour-normalisation failures\n(largest colour robust z)", failures),
             ("Least hematoxylin\n(pale tissue, few dark\nnuclei)", low_h),
             ("Least sharp\n(lowest Laplacian variance)", low_sharp)],
            os.path.join(args.figures, "fig6_low_information_tiles.png"),
            "Not every tile shows tumour cells: candidates for gating",
            "Selected automatically from simple statistics in derived/tiles.csv.")

    with open(os.path.join(args.derived, "summary.json"), "w") as fh:
        json.dump(to_jsonable(summary), fh, indent=2)
    print(json.dumps(to_jsonable(summary), indent=2))


if __name__ == "__main__":
    main()
