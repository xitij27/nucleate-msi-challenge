# MSI from H&E tiles: interpretable patient-level features

**Bottom line:** we hand-built biological features (nuclei, lymphocytes, tissue compartments) on CPU and tested them with leave-hospital-out validation. They reach a **patient AUROC of 0.74 ± 0.02** (best model 0.738; seed-averaged 0.750, 95% bootstrap CI 0.66–0.83). The benchmark is 0.69. An ImageNet-ResNet embedding reaches only 0.58 under the same validation. The signal holds **inside every large hospital**, so it is not site confounding.

Submission: `submission_model.csv` (95 test patients, `patient_id,prob_msi`). It comes from elastic-net logistic regression on all 116 biological features, trained on all 265 train patients.

## Pipeline (scripts in the working dir)
| step | script | runtime (M5 Pro) |
|---|---|---|
| StarDist `2D_versatile_he` with 3x upscaling, 7 processes × 2 threads, on 15,318 tissue-gated tiles (`tissue_frac>0.6`) → 2.36 M nuclei (median 147 per tile) | `segment_nuclei.py` | 21 min |
| Per-patient Macenko normalisation (reference = median of train-patient stain matrices). Tile compartments (epithelium/tumour, stroma, mucin-like, lymphoid aggregates, lumen), lymphocyte rule, spatial statistics. Patient aggregation. | `build_patient_features.py`, `tissue_features.py` | 40 s |
| Site leakage, univariate and within-site AUROC, site-grouped CV, final model, plots | `train_eval.py` | 1 min |

- **Lymphocyte rule** (`plots/nuclei_hist.png`, QC overlays in `qc/`): a nucleus counts as a lymphocyte if its area is 12–45 native px², its eccentricity is below 0.8, and its hematoxylin OD is at or above the **patient's median** nuclear H-OD. Comparing to the patient's own median makes the rule independent of how strongly each slide is stained.
- **Tumour area:** hematoxylin-dense regions (smoothed rgb2hed H > 0.022, purple rather than pink), with lymphoid aggregates removed using the StarDist lymphocyte density.
- **Tumour-rich tiles:** epithelium fraction above 0.25 (at least the top 5 tiles per patient). Statistics (mean/median/p75/p90/std) are computed over these tiles.
- **No leakage:**
  - The CV is `StratifiedGroupKFold` grouped by **hospital_site**, 5 folds × 10 seeds.
  - Imputer, scaler, PCA (ResNet) and k-means (composition) are fitted inside each fold.
  - Hyperparameters were fixed beforehand (L2 C=0.05; elastic-net C=0.1 with l1_ratio=0.5; small GBM) and not tuned.
  - The stain reference and the tile thresholds use train tiles only and no labels.

## Model comparison (patient AUROC, leave-hospital-out CV, 10 seeds) — `plots/cv_auroc_comparison.png`, `cv_results.csv`
| features | model | AUROC mean ± sd | 95% CI (seed-averaged OOF) |
|---|---|---|---|
| **bio (116 interpretable features, Macenko)** | **elastic-net LR** | **0.738 ± 0.022** | 0.66–0.83 |
| bio | L2 LR | 0.733 ± 0.026 | 0.65–0.83 |
| bio + ResNet PCA20 | L2 LR | 0.729 ± 0.023 | 0.65–0.82 |
| bio, raw stain (no Macenko) | L2 LR | 0.727 ± 0.022 | 0.65–0.82 |
| bio + ResNet PCA20 | GBM | 0.714 ± 0.039 | 0.65–0.82 |
| bio + k-means tissue composition | L2 LR | 0.712 ± 0.028 | 0.63–0.81 |
| bio | GBM | 0.707 ± 0.038 | 0.63–0.81 |
| compact (13 features chosen beforehand from the literature) | L2 LR | 0.680 ± 0.026 | 0.60–0.78 |
| ResNet-50 mean embedding (PCA20) | L2 LR | 0.575 ± 0.037 | 0.49–0.68 |
| ResNet-50 mean embedding | GBM | 0.568 ± 0.051 | 0.52–0.71 |
| k-means composition on ResNet only | L2 LR | 0.528 ± 0.033 | 0.44–0.62 |

**Within-site AUROC** of the out-of-fold predictions from the bio elastic-net model (the model never saw that hospital):

| site | AA | D5 | G4 | AZ | CK | AD |
|---|---|---|---|---|---|---|
| AUROC | 0.75 | 0.80 | 0.79 | 0.82 | 0.85 | 0.87 |

The model ranks MSI patients correctly inside every large hospital, so it is not just learning which sites have high MSI rates.

## Which biology carries the signal — `plots/feature_auroc.png`, `within_site_auroc.png`, `top_features_boxplots.png`
Every top feature points the same way in **6 of 6** large sites, and its pair-weighted within-site AUROC is about the same as its overall AUROC.

1. **Lymphocytes spread through the tumour (TIL pattern).**
   - The Clark–Evans index of lymphocytes in tumour tiles is higher in MSI (AUROC **0.74**, within-site 0.74). MSI lymphocytes are spread evenly through the tissue (index ≈ 1.0); MSS lymphocytes are more clumped (≈ 0.94).
   - Lymphocyte share of all nuclei: **0.71** (within-site 0.73).
   - Intra-epithelial lymphocyte density, median over tumour tiles: **0.71**.
   - Pooled Σ intra-epithelial lymphocytes / Σ tumour area: **0.70**.
   - Fraction of tumour tiles rich in lymphocytes: 0.64.
   - This matches the known MSI phenotype: tumour-infiltrating lymphocytes and a Crohn's-like reaction.
2. **Fewer large, elongated non-lymphocyte nuclei in MSI.**
   - Fraction of large nuclei (>80 px², ~100 µm²): AUROC **0.26** (MSI lower).
   - Eccentricity of non-lymphocyte nuclei: **0.27–0.30**.
   - Reading: fewer spindle-shaped, fibroblast-like nuclei (less desmoplastic stroma) and fewer big vesicular nuclei that StarDist manages to segment. This is partly compositional: more lymphocytes leave fewer other nuclei. Present it as "different nuclear landscape", not as "less pleomorphism".
3. **Heterogeneity:** tile-type entropy 0.60 and stroma share 0.59–0.60 are weakly higher in MSI. Mucin-like fraction (p75 over tumour tiles) is 0.59–0.63, weak and in the expected direction.

## Stain handling and site leakage — `plots/site_leakage.png`, `site_leakage.csv`
Leakage is measured as balanced accuracy for predicting the hospital from patient features: 14 sites with at least 7 patients, 5-fold CV over patients, chance 0.07.

| feature set | site bal.acc |
|---|---|
| colour statistics (RGB/HED means) — positive control | 0.39 |
| ResNet mean embedding | 0.39 |
| bio features, raw stain | 0.36 |
| bio features, **Macenko** | 0.35 |
| compact bio, raw → **Macenko** | 0.25 → **0.23** |

- Per-patient Macenko normalisation plus the patient-relative lymphocyte rule lower the site signature only slightly.
- Hospitals stay identifiable from morphology. Part of that is likely real (case mix, how the tiles were sampled) and part is scanner or processing differences.
- What matters for MSI is that this site signal **does not drive the predictions**: the within-site AUROCs above stay high, and the raw-stain and Macenko models perform about the same (0.727 vs 0.733).

## Limitations (say these honestly on the slides)
- **Small number of positives:** 48 MSI in training, and 27 of them come from 3 sites (AA 15, D5 5, G4 7). The 95% CI is wide (≈ 0.66–0.83). The held-out test AUROC will probably land below CV because the test sites are new.
- **Optimistic choice of best model:** picking the best of 11 configurations on CV is slightly optimistic. The gap to L2 or bio+ResNet is within one sd, so the choice hardly matters.
- **Tumour nuclei:** StarDist misses most of the dense, pale tumour nuclei in glands, so tumour is measured as an **area** (H-dense mask). The "other nuclei" features mostly describe stroma, gland borders and the more distinct tumour nuclei.
- **Mucin and debris proxies mostly failed:**
  - Mucin-like area is 0 in most tiles (99th percentile 0.07). Goblet and lilac mucin is hard to separate from pale stroma and glass by colour and texture alone.
  - The "dirty necrosis" debris fraction is about 0 everywhere and adds nothing.
  - Both are kept in the table but carry no signal.
- **Feature shift on test sites:** the share of large nuclei varies by site (median 0.008–0.058 per tile). The weakly stained test sites EI and F4 sit at the low end, which is the "MSI-like" direction. Their predicted MSI is higher on average (0.57 and 0.48, against 0.34–0.37 for CM and A6). This may be partly a site effect.
- **Probabilities are not calibrated:** the models use class weighting, so the outputs rank patients but are not true MSI probabilities. AUROC is unaffected.
- **Tile size:** the effective resolution is about 1.1 µm/px (not the 0.5 µm/px in the readme). All lengths and areas assume 1.1 µm/px.
- **ResNet k-means composition** mainly encodes stain and site and does not help (0.53).

## Suggested slides
1. Pipeline diagram: tissue gate → StarDist 3x → lymphocyte rule and H-dense tumour mask → tile features → patient aggregation → leave-hospital-out LR. Show `qc/overlay_*.png` examples, including weakly stained EI/F4.
2. `plots/cv_auroc_comparison.png`: interpretable features 0.74 vs ResNet 0.58 vs benchmark 0.69, under unseen-site CV.
3. `plots/top_features_boxplots.png` + `plots/feature_auroc.png`: TIL dispersion, lymphocyte share and intra-epithelial lymphocytes are higher in MSI.
4. `plots/within_site_auroc.png` + within-site model AUROC table: the signal holds inside every hospital.
5. `plots/site_leakage.png`: we measured how much the features reveal the hospital and how much normalisation reduces it.
6. Limitations (above).

## Files
- `features_out/nuclei.npz`: every nucleus with tile_idx, y, x, area, eccentricity, solidity, major_axis, h_od, prob (native 224-px coordinates).
- `tile_features_{norm,raw}.csv`, `patient_features.csv` (Macenko), `patient_features_raw.csv`, `patient_resnet.npz`, `stain_estimates.csv`.
- `cv_results.csv`, `cv_oof_predictions.csv`, `univariate_auroc.csv`, `site_leakage.csv`, `*_lr_coefficients.csv`.
- `stardist_model/`: a local copy of the pretrained model. Loading it with `from_pretrained` in parallel processes races on unzipping the archive.
