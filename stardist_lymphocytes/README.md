# Interpretable lymphocyte features (StarDist): MSI from H&E

A CPU-only, interpretable approach:
1. Find nuclei with StarDist.
2. Call lymphocytes with a simple rule.
3. Measure tumour, stroma and mucin areas.
4. Summarise each patient as a report card of 116 features.
5. Fit a regularised logistic regression.

**Headline:** patient AUROC **0.74 ± 0.02** (5 folds × 10 seeds). Read the caveats below before comparing it with the ledger.

| What | Where |
|---|---|
| Full write-up (numbers, feature definitions, limitations) | [`features_out/RESULTS.md`](features_out/RESULTS.md) |
| Slides (13, images compressed) | [`slides/MSI_interpretable_features.pptx`](slides/MSI_interpretable_features.pptx) |
| Test-set predictions (95 patients) | `features_out/submission_model.csv` |
| Out-of-fold predictions per model variant | `features_out/cv_oof_predictions.csv` |
| Patient feature tables | `features_out/patient_features.csv` (Macenko) and `features_out/patient_features_raw.csv` |
| Plots | `features_out/plots/`, `features_out/plots_explore/` |
| Segmentation quality check (sites AA, CM, EI, F4) | `features_out/qc/` |

## Results

The CV is `StratifiedGroupKFold` grouped by **hospital_site**, 5 folds × 10 seeds. Imputer, scaler, PCA and k-means are fitted inside folds. Hyperparameters were fixed beforehand.

| Features | Model | AUROC |
|---|---|---|
| 116 interpretable features (Macenko) | elastic-net LR | **0.738 ± 0.022** (95% CI 0.66–0.83) |
| same | L2 LR | 0.733 ± 0.026 |
| lymphocyte family only (31 features) | L2 LR | 0.738 ± 0.023 |
| all features except glands/solid growth | L2 LR | 0.742 ± 0.026 |
| 13 features picked from the literature | L2 LR | 0.680 ± 0.026 |
| ImageNet ResNet-50 mean embedding | L2 LR | 0.575 ± 0.037 |

- **What drives it:** lymphocytes in tumour-rich tiles. Their share of all nuclei is higher in MSI, and they are spread more evenly (Clark–Evans index ≈ 1.0 in MSI vs ≈ 0.94 in MSS). Every top feature points the same way in all 6 large sites. Within-site AUROC is 0.75–0.87 in AA, D5, G4, AZ, CK and AD.
- **Gland/solid-growth features don't transfer:** alone they score 0.40 on held-out sites, and dropping them helps slightly.
- **Mucin and necrosis features** add nothing measurable.
- **Site leakage** (balanced accuracy predicting hospital_site from patient features, chance 0.07): 0.35 for the bio features vs 0.39 for colour statistics. The hospital signal is reduced, not removed.

## Caveats relative to `docs/BOUNDARIES.md` (please read)

1. **Grouped by `hospital_site`, not by institution.** Per the data audit, 7 of 8 test site codes have sibling codes from the same institution in training. This CV is therefore less strict than the team harness, and **0.74 may be optimistic**. **Todo:** re-score in `scripts/harness.py` with institution-grouped CV and add a ledger row. That's why this is not yet in `results/experiments.csv`.
2. **Bag size:** `n_tiles` and `n_tumour_tiles` are excluded from the model. Per-patient summaries use medians and quantiles over tumour-rich tiles (≥ 5 per patient). Check whether p90-type features carry residual bag-size signal.
3. **The tiles are already Macenko-normalised (Kather release).** The extra per-patient Macenko step changes little (0.733 vs 0.727 raw).
4. **Colon vs rectum:** no colon-only AUROC reported yet.
5. **Hand-tuned thresholds.** The lymphocyte rule and the tumour-area thresholds were set by looking at train-tile overlays, without labels.

## Method notes

- **Resolution is ~1.1 µm/px, not 0.5** (a lymphocyte nucleus is ~6 px). StarDist `2D_versatile_he` finds almost nothing at native size, so tiles are upscaled **3×**. With 7 processes on an Apple M5 Pro it takes 21 min and finds 2.36 M nuclei on 15,318 tiles with `tissue_frac > 0.6`.
- **Lymphocyte rule:** area 12–45 px² (native), eccentricity < 0.8, hematoxylin OD ≥ the **patient's own median** nuclear OD. Comparing against the patient's own median makes the rule robust to how strongly each slide is stained.
- **Tumour/epithelium area:** smoothed hematoxylin OD > 0.022, purple rather than pink (H − E/2 > 0.006), lymphoid aggregates carved out, then a morphological clean-up. This is an epithelium mask: it cannot tell normal mucosa from tumour.
- **Known failure modes:**
  - Dense pale tumour nuclei are often missed by StarDist, so tumour is measured as an area, not a count.
  - Dark necrotic debris inside glands is partly counted as lymphocytes (see `plots_explore/10_examples_msi_vs_mss_q75.png`).

## How to run

Run from `participant_starter_kit/` (where `data/` lives), with this folder on `PYTHONPATH`. Outputs go to `participant_starter_kit/features_out/`; a snapshot of the results is committed under `stardist_lymphocytes/features_out/`.

```bash
cd participant_starter_kit
export PYTHONPATH=../stardist_lymphocytes
pip install stardist tensorflow umap-learn seaborn    # on top of requirements-lock.txt
python ../stardist_lymphocytes/explore_embeddings.py    # eda/features.npz (tissue_frac, ImageNet ResNet-50); needs torch
python ../stardist_lymphocytes/segment_nuclei.py        # StarDist 3x  -> features_out/nuclei.npz (~20 min, 7 workers)
python ../stardist_lymphocytes/build_patient_features.py  # Macenko, compartments, tile + patient features (~1 min)
python ../stardist_lymphocytes/train_eval.py            # CV, leakage, within-site, final model, submission_model.csv
python ../stardist_lymphocytes/explore_bio_features.py  # PCA/UMAP/clustermap/feature-family ablation plots
python ../stardist_lymphocytes/examples_msi_mss.py 0.75 # MSI vs MSS example tiles
# slides (optional): npm install pptxgenjs && node ../stardist_lymphocytes/make_results_slides.js
```

`nuclei.npz` (57 MB), `eda/features.npz` and the per-tile feature tables are not committed. They are ignored by `.gitignore` or too large, and the scripts above regenerate them.
