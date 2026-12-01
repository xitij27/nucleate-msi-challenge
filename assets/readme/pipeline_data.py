#!/usr/bin/env python
"""Run this project's models on the README's H&E field and save what they return: gate.json and pipeline.json.

The field is CRC-Prim-HE-03 of Kather et al. 2016 (Mannheim, 0.495 um/px, CC BY 4.0, doi 10.5281/zenodo.53169). It is
not challenge data, and its MSI status is unknown. It was chosen for its mix of tumour and stroma, before any MSI
score was computed on it. Run from the project root, in this order:

  .venv/bin/python -I assets/readme/pipeline_data.py model TIF     # needs cache/demo/bundle.joblib (demo/README.md)
  git show luis-stardist-lymphocytes:stardist_lymphocytes/tissue_features.py > TISSUE_FEATURES.py
  STARDIST/bin/python -I assets/readme/pipeline_data.py segment TISSUE_FEATURES.py   # stardist and tensorflow-cpu

  model    the tumour gate on the 9 x 9 grid of 256 um tiles; then wp4_phikon_tumgate on the kept tiles shown: the mean
           of their frozen Phikon embeddings, standardised, into the logistic regression fitted on all training patients
  segment  branch luis-stardist-lymphocytes: StarDist nuclei, its lymphocyte rule (area 12-45 px, eccentricity < 0.8,
           hematoxylin at or above the median nucleus; there the patient's median, here the kept tiles') and its
           epithelium mask and tile features, both from its own tissue_features.py
The tile the camera visits was chosen for how many nuclei StarDist found in it: 132, against a mean of 92.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE, ROOT = Path(__file__).resolve().parent, Path.cwd()
TMP = ROOT / "cache/readme_tiles.npz"
T, OFF = 517, (5000 - 9 * 517) // 2   # 256 um in px; margin of the 9 x 9 grid
ROW0, ROWS, TARGET = 0, 4, (2, 2)     # the rows shown, and the tile the camera visits (row, column)


def model(tif):
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "external/surgen")]
    import embed_tiles
    import joblib
    import surgen
    import torch
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    bundle = joblib.load(ROOT / "cache/demo/bundle.joblib")
    im, ref = np.asarray(Image.open(tif).convert("RGB")), surgen.macenko_reference()
    src, X = surgen.macenko_fit(im[::8, ::8]), []
    for j in range(9):
        for i in range(9):
            t = im[OFF + j * T:OFF + (j + 1) * T, OFF + i * T:OFF + (i + 1) * T]
            X.append(surgen.macenko_apply(np.asarray(Image.fromarray(t).resize((224, 224), Image.LANCZOS)), src, ref))
    X = np.stack(X)
    fn, norm, _ = embed_tiles.phikon()
    mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in norm)
    x = (torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255 - mean) / std
    with torch.inference_mode():
        E = np.concatenate([fn(x[i:i + 27]).numpy() for i in range(0, 81, 27)])
    probe = bundle["tissue_probe"]
    P, C = probe.predict_proba(E), list(probe.classes_)
    tum = P[:, C.index("TUM")]
    (HERE / "gate.json").write_text(json.dumps({"field": Path(tif).name, "p_tumour": tum.round(4).tolist(),
                                                "tissue": [C[a] for a in P.argmax(1)]}) + "\n")
    kept = [k for k in range(ROW0 * 9, (ROW0 + ROWS) * 9) if tum[k] >= .5]
    m = bundle["final"]["model"]
    mu, sc = E[kept].mean(0, keepdims=True), m.named_steps["standardscaler"]
    (HERE / "pipeline.json").write_text(json.dumps({
        "kept": kept, "score": round(float(m.predict_proba(mu)[0, 1]), 4),
        "z": sc.transform(E[kept])[:, ::8].round(2).tolist(), "z_mean": sc.transform(mu)[0, ::8].round(2).tolist()}) + "\n")
    np.savez(TMP, tiles=X[kept])
    print(len(kept), "kept; score", m.predict_proba(mu)[0, 1])


def segment(tissue_features):
    import importlib.util
    from csbdeep.utils import normalize
    from skimage.color import rgb2hed
    from skimage.measure import approximate_polygon, find_contours, regionprops_table
    from skimage.transform import rescale
    from stardist.models import StarDist2D
    spec = importlib.util.spec_from_file_location("tissue_features", tissue_features)
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)
    net, tiles, nuc = StarDist2D.from_pretrained("2D_versatile_he"), np.load(TMP)["tiles"], []
    for rgb in tiles:
        big = rescale(normalize(rgb.astype(np.float32), 1, 99.8, axis=(0, 1)), 3, channel_axis=2, order=1)
        lab, det = net.predict_instances(big, verbose=False)
        hed = rgb2hed(rescale(rgb.astype(np.float32) / 255, 3, channel_axis=2, order=1))
        pr = regionprops_table(lab, intensity_image=hed[..., 0],
                               properties=("label", "centroid", "area", "eccentricity", "solidity", "intensity_mean"))
        nuc.append({"y": pr["centroid-0"] / 3, "x": pr["centroid-1"] / 3, "area": pr["area"] / 9, "eccentricity":
                    pr["eccentricity"], "solidity": pr["solidity"], "h_od": pr["intensity_mean"],
                    "poly": np.stack([det["coord"][l - 1][::-1].T / 3 for l in pr["label"]])})
    thr = np.median(np.concatenate([n["h_od"] for n in nuc]))
    for n in nuc:
        n["lym"] = (n["area"] >= 12) & (n["area"] <= 45) & (n["eccentricity"] < .8) & (n["h_od"] >= thr)
    d = json.loads((HERE / "pipeline.json").read_text())
    at = d["kept"].index((ROW0 + TARGET[0]) * 9 + TARGET[1])
    n, rgb = nuc[at], tiles[at]
    epi = tf.compartments(rgb, np.c_[n["y"], n["x"]][n["lym"]])["epi"]
    f = tf.tile_features(rgb, n, n["lym"])
    outline = [approximate_polygon(c[:, ::-1] - 1, .6).round(1).tolist() for c in find_contours(np.pad(epi, 1).astype(float), .5)]
    d.update(nuclei_per_tile=[len(m["x"]) for m in nuc], lymphocytes_per_tile=[int(m["lym"].sum()) for m in nuc],
             target={"nuclei": [{"lym": bool(l), "poly": q.round(1).tolist()} for l, q in zip(n["lym"], n["poly"])],
                     "epithelium": outline,
                     "features": {k: round(float(f[k]), 3) for k in ("lymph_frac_nuclei", "til_epi_density",
                                                                      "lymph_clark_evans", "epi_frac")}})
    (HERE / "pipeline.json").write_text(json.dumps(d) + "\n")
    print(sum(d["nuclei_per_tile"]), "nuclei,", sum(d["lymphocytes_per_tile"]), "lymphocytes; target", d["nuclei_per_tile"][at],
          d["lymphocytes_per_tile"][at], d["target"]["features"], len(outline))


if __name__ == "__main__":
    {"model": model, "segment": segment}[sys.argv[1]](sys.argv[2])
