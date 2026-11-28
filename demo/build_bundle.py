#!/usr/bin/env python
"""Build the demo's model bundle once: cache/demo/bundle.joblib (docs/superpowers/specs/2026-11-28-pitch-demo-design.md 8).

  - the tissue probe of scripts/tissue_probe.py, fitted on all CRC-VAL-HE-7K mosaics (tissue labels only, B11);
  - wp4_phikon_tumgate's final model (C chosen on all 265 training patients, as harness.frozen_logreg);
  - its five seed 0 fold models (harness.tuned_logreg with the model kept), so that a training patient is always
    scored by a model that never saw its institution;
  - the references the explanations compare against: seed 0's out-of-fold logits, per-patient tissue and concept
    shares, the B1 colour constants, the cut-off's sensitivity and specificity, and the ledger row.

It reads no test label (none exists) and checks itself against the logged numbers before writing.

  .venv/bin/python -I demo/build_bundle.py        (about 2 min on the laptop)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "demo"), str(ROOT / "scripts")]

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

import data  # noqa: E402

BUNDLE = ROOT / "cache" / "demo" / "bundle.joblib"
MODEL = "wp4_phikon_tumgate"
CONCEPTS = ["til", "mucinous", "necrosis"]


def fit_tissue_probe():
    import tissue_probe
    d = np.load(tissue_probe.MOSAICS)
    return tissue_probe.probe().fit(d["X"], d["cls"])


def fit_models(bags, y, inst):
    import harness
    X = harness.pool_mean(bags)
    C = harness.choose_C(X, y, inst)
    final = {"model": harness.logreg(C).fit(X, y), "C": float(C)}
    pat = harness.load_patients()
    folds, oof = [], np.zeros(len(y))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for tr, va in cv.split(bags, y, inst):
        Ck = harness.choose_C(X[tr], y[tr], inst[tr])
        m = harness.logreg(Ck).fit(X[tr], y[tr])
        oof[va] = m.decision_function(X[va])
        folds.append({"model": m, "C": float(Ck), "patients": pat.patient_id.iloc[va].tolist(),
                      "institutions": sorted(set(inst[va]))})
    return final, folds, oof


def references():
    """Per training patient: tissue-call shares over B1 tiles, and concept shares over B1 tiles passing WP3 QC."""
    import bio_features as bf
    import harness
    g = harness.gated_tiles()
    tis = g.merge(pd.read_csv("derived/tile_tissue_phikon.csv")[["image_id", "tissue"]], on="image_id")
    ref_tissue = pd.crosstab(tis.patient_id, tis.tissue, normalize="index")
    con = g.merge(pd.read_csv(bf.OUT)[["image_id", "otsu_z", "clump_frac"]], on="image_id")
    con = con[bf.qc_pass(con)].merge(pd.read_csv("derived/tile_concepts.csv"), on="image_id")
    ref_concepts = con.groupby("patient_id")[[f"plip_{k}" for k in CONCEPTS]].mean()
    ref_concepts.columns = CONCEPTS
    labels = harness.load_patients().set_index("patient_id").label
    return ref_tissue.join(labels), ref_concepts.join(labels)


def plip_prompts():
    import concepts_plip as cp
    model, proc, _ = cp.load_plip()
    T = cp.text_features(model, proc, [cp.TEMPLATE.format(c) for c in cp.PROMPTS.values()])
    return {"keys": list(cp.PROMPTS), "T": T, "logit_scale": float(model.logit_scale.exp().item())}


def build() -> dict:
    import harness
    import tissue_probe
    pat = harness.load_patients()
    y, inst = (pat.label == "MSIMUT").to_numpy(int), pat.institution.to_numpy()
    probe = fit_tissue_probe()
    bags = tissue_probe.tumgate_bags()
    final, folds, oof = fit_models(bags, y, inst)
    ref_tissue, ref_concepts = references()
    organ = pat.tcga_project.map({"COAD": "colon", "READ": "rectum"})
    oof_df = pd.DataFrame({"patient_id": pat.patient_id, "logit": oof, "label": pat.label, "organ": organ})
    pos = oof_df.label == "MSIMUT"
    row = pd.read_csv("results/experiments.csv").set_index("name").loc[MODEL]
    cat = data.catalog()
    return {
        "model_name": MODEL,
        "tissue_probe": probe,
        "final": final,
        "folds": folds,
        "patient_fold": {p: k for k, f in enumerate(folds) for p in f["patients"]},
        "oof": oof_df,
        "colour_med": cat.colour_med, "colour_mad": cat.colour_mad,
        "ref_tissue": ref_tissue, "ref_concepts": ref_concepts,
        "cut": {"sens": float((oof_df.logit[pos] >= 0).mean()), "spec": float((oof_df.logit[~pos] < 0).mean())},
        "ledger": {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()},
        "prompts": plip_prompts(),
        "n_train": int(len(pat)), "n_pos": int(y.sum()),
        "rectum": {"n": int((organ == "rectum").sum()), "pos": int(((organ == "rectum") & pos).sum())},
    }


def check(b: dict) -> None:
    logged = pd.read_csv(f"results/oof/{MODEL}.csv").set_index("patient_id").seed0
    diff = np.abs(b["oof"].set_index("patient_id").logit - logged).max()
    print(f"fold models vs results/oof/{MODEL}.csv seed0: max abs difference {diff:.1e}")
    assert diff < 1e-6, "the fold models do not reproduce the logged out-of-fold scores"
    e = np.load("cache/phikon.npz")
    P = b["tissue_probe"].predict_proba(e["X"])
    ref = pd.read_csv("derived/tile_tissue_phikon.csv").set_index("image_id").loc[e["image_id"]]
    cols = [f"p_{c}" for c in b["tissue_probe"].classes_]
    dp = np.abs(P - ref[cols].to_numpy()).max()
    print(f"tissue probe vs derived/tile_tissue_phikon.csv: max abs difference {dp:.1e}")
    assert dp < 1e-3


def load_bundle() -> dict:
    assert BUNDLE.exists(), f"missing {BUNDLE}: run .venv/bin/python -I demo/build_bundle.py"
    return joblib.load(BUNDLE)


def main() -> None:
    b = build()
    check(b)
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(b, BUNDLE)
    print(f"final C {b['final']['C']:g}; fold C {[f['C'] for f in b['folds']]}; cut-off sensitivity "
          f"{b['cut']['sens']:.2f}, specificity {b['cut']['spec']:.2f} -> {BUNDLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
