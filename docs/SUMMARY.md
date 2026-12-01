# Models, results and leakage in full

The front page shows these as figures. The figures are drawn by `assets/readme/make_art.py` from `results.csv`, `leakage.csv`, `pipeline.json` and `gate.json` in the same folder, and from `derived/summary.json`.

## How it works

Two separate models read the same tiles. Each has its own submission file.

**Model 1: interpretable features** (branch `luis-stardist-lymphocytes`)

1. **Segment.** StarDist finds the nuclei on every tile that is mostly tissue. It does not use the tumour gate.
2. **Classify.** Small, round, dark nuclei count as lymphocytes. Thresholds on the stain outline the epithelium.
3. **Score.** 116 features per patient, such as lymphocyte density in the epithelium, go to an elastic-net logistic regression.

**Model 2: tile embeddings** (shown as `wp4_phikon_tumgate`, on `main`)

1. **Gate.** A linear probe on Phikon embeddings keeps the tiles with P(tumour) ≥ 0.5. It is trained on the tissue-type labels of CRC-VAL-HE-7K, which carry no MSI information.
2. **Encode.** A frozen [Phikon](https://huggingface.co/owkin/phikon) ViT-B/16 turns each kept tile into 768 numbers.
3. **Score.** The patient's mean embedding goes to an L2 logistic regression, which gives one MSI score.

The submission file for Model 2 comes from an ensemble of three encoders (Midnight, kaiko ViT-B/8 and Phikon), on the branch `luis-overnight-findings`. No encoder is fine-tuned.

## Results

Our best model scores **0.866** in cross-validation (95% CI 0.81–0.94). Repeating its selection inside nested cross-validation gives **0.817** (0.76–0.91), the fairer estimate. The organisers quote 0.69 for a GPU CNN.

**Shared harness**

| Model | Run | Branch | AUROC (95% CI) |
|---|---|---|---|
| Organisers' baseline, re-scored | `baseline_rf_q75` | `main` | 0.562 (0.48–0.64) |
| ResNet50 | `probe_resnet50` | `main` | 0.734 (0.66–0.82) |
| Phikon | `probe_phikon` | `main` | 0.784 (0.72–0.86) |
| UNI | `probe_uni` | `miguel` | 0.810 (0.73–0.89) |
| Phikon, tumour tiles | `wp4_phikon_tumgate` | `main` | 0.812 (0.74–0.88) |
| Phikon + colon/rectum prior | `locprior_glmm` | `main` | 0.834 (0.77–0.90) |

**GPU comparison**

| Model | Run | Branch | AUROC (95% CI) |
|---|---|---|---|
| Organisers' baseline, re-scored | `baseline_starter` | `luis-overnight-findings` | 0.481 (0.38–0.57) |
| ResNet50 | `resnet_mean` | `luis-overnight-findings` | 0.680 (0.62–0.79) |
| Model 1: StarDist features | `trackA_bio_enet` | `luis-overnight-findings` | 0.772 (0.69–0.86) |
| Phikon 2×, tumour tiles | `fm_phikon_2x_tumoursel_lr` | `luis-overnight-findings` | 0.819 (0.77–0.91) |
| kaiko ViT-B/8, tumour tiles | `fm_kaikob8_1x_tumoursel_lr` | `luis-overnight-findings` | 0.836 (0.78–0.92) |
| Midnight, tumour tiles | `fm_midnight_1x_tumoursel0.7_lr` | `luis-overnight-findings` | 0.858 (0.80–0.93) |
| Midnight + ComBat (site-corrected) | `fm_midnight_1x_tumoursel_combat_lr` | `luis-overnight-findings` | 0.835 (0.77–0.91) |
| Model 2: 3-encoder ensemble | `ens_auto_top3w` | `luis-overnight-findings` | 0.866 (0.81–0.94) |
| Model 2, with selection nested | `nested_selection` | `luis-overnight-findings` | 0.817 (0.76–0.91) |

All scores are cross-validated on the 265 training patients (48 MSI), grouped by institution, 5 seeds. The test labels are held by the jury, so there is no test score here. The organisers' CNN is their own figure, not re-scored.

- **The two tables are not one ranking.** They use different folds and tile filters, and the same models score 0.03–0.08 lower in the GPU comparison (`docs/REVIEW.md` on the branch `salim-brainstorm`, section 5.2).
- **Special rows.** The colon/rectum prior is not image-only. The nested score is for the whole selection among 98 candidates. The other scores were compared on the same patients, so the highest are optimistic.

### Hospital leakage

A model can learn which hospital a slide came from instead of learning about MSI. We measured this and tested several corrections.

| Model | AUROC before → after | Hospital signal before → after |
|---|---|---|
| Midnight, tumour tiles + ComBat | 0.855 → 0.835 | 0.63 → **0.03** |
| kaiko ViT-B/8, tumour tiles + ComBat | 0.836 → 0.830 | 0.70 → **0.02** |
| Phikon 2×, tumour tiles + ComBat | 0.819 → 0.814 | 0.77 → **0.02** |
| ResNet50 + LDA site removal | 0.734 → 0.759 | passes the sibling check before and after |
| Phikon + LDA site removal | 0.784 → 0.758 | sibling shift −0.21 → −0.07 SD, still flagged |
| Phikon, tumour tiles only | 0.784 → 0.812 | sibling shift −0.21 → −0.09 SD, still flagged |

In the first three rows the hospital signal is the balanced accuracy of predicting the institution from the patient's embedding. The sibling check (`docs/BOUNDARIES.md`, B4) tests whether scores shift with the hospital.

- **ComBat removes the signal from the embeddings** at a cost of 0.005–0.02 AUROC. It is fitted without labels on training and test patients together. It also removes the colon/rectum difference, and it has not been through the sibling check.
- **The submission file for Model 2 does not use it.** The selection rule kept the uncorrected ensemble (0.866, hospital signal 0.77, that of its Phikon member), because no corrected model came within 0.02 of the best score.
- **UNI** has a sibling shift of −0.05 SD at 0.810. That meets the team's candidate rule, although the check still flags it.

## Key facts from the data audit

1. **The tiles are the Kather 2019 TCGA-CRC-DX release:** already Macenko colour-normalised, tumour regions detected automatically. The positive class `MSIMUT` means "MSI *or highly mutated*".
2. **Bag size leaks the label.** All 48 MSIMUT training patients have exactly 50 tiles; all 27 smaller bags are MSS. Never use tile counts as a feature, and watch max/top-k pooling.
3. **"Unseen hospitals" does not mean unseen institutions.** The 8 test site codes are new, but 7 belong to institutions that also contribute training patients under a sibling code. Cross-validate **grouped by institution**, not by `hospital_site`.
4. **The site code encodes colon vs rectum.** Training MSI rate is 24.1% in colon vs 2.7% in rectum; the test set has 75 colon and 20 rectal patients. Always report colon-only AUROC as well.
5. **Site fingerprints survive normalisation.**
   - Site explains up to 21% of tile-level colour and sharpness variance.
   - Seven colour statistics identify a patient's institution at 3.5× chance.
   - Raw colour's apparent link to the label shrinks once site is removed.
6. **Not every tile is tumour.** 20% of tiles are more than a quarter background, and 17 tiles are colour-normalisation failures (neon green or violet).
7. **The numbers are small.** CV AUROC has a standard error of about 0.04; test AUROC about 0.07. Differences below about 0.05 are noise.

## About the animation

The front page shows real output of this project's code on one public slide, computed by `assets/readme/pipeline_data.py`.

- The field was chosen for its mix of tumour and stroma, before any MSI score was computed on it. Its MSI status is unknown.
- The close-up was chosen for its many detected nuclei: 132, where the 20 kept tiles average 92. StarDist misses many of the dense tumour nuclei.
- Model 1 stops at its features, because its fitted model is not in the repository. Model 2 is shown with Phikon alone.
- Tissue: CRC-Prim-HE-03 from [Kather et al. 2016](https://doi.org/10.5281/zenodo.53169), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and annotated. It is not challenge data.
