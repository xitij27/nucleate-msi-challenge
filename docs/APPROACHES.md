# Approaches and validation plan

This document lists the approaches we are considering and how we will judge them. Read `DATA.md` first. Everything below builds on its findings, especially:
- the label leak through bag size;
- institution overlap between train and test;
- confounding between site, stain and colon/rectum.

Status: **proposals**, apart from what is implemented so far:
- the data audit (`scripts/data_overview.py`);
- the boundary checks (`scripts/boundary_checks.py`);
- the validation harness (`scripts/harness.py`, section 1);
- the baseline re-scored inside it (`scripts/baseline_cv.py`, section 1.4).

Every approach must follow the rules in `BOUNDARIES.md`.

Contents
0. What we are optimising
1. Validation protocol (build this first)
2. Approach catalogue (A–F)
3. Comparison at a glance
4. Decisions to make early
5. Roadmap and team split
6. Hard rules
7. References

---

## 0. What we are optimising

- **Output:** one MSI probability per test patient. The optional CSV is `submission_<TeamName>.csv` with columns `patient_id,prob_msi` and exactly 95 rows.
- **Primary metric:** patient-level AUROC, pooled over the 95 test patients. The organisers' references are random = 0.50 and a GPU CNN = 0.69.
- **The jury also scores:**
  - biological soundness;
  - rigour against data and hospital leakage;
  - clear interpretation of failure modes;
  - clarity of communication.

  The presentation is mandatory: (1) rationale + proposed solution, (2) methodology, (3) progress, findings and limitations, (4) validation + outlook.
- **Implication:** prefer methods whose signal we can explain biologically, and *prove* that the signal is not a site or bag-size shortcut. A slightly lower AUROC with a clean story beats a higher one we cannot defend.

---

## 1. Validation protocol (build this first)

Every model plugs into the same harness, so numbers stay comparable.

### 1.1 Splits

- `StratifiedGroupKFold(n_splits=5, shuffle=True)` with **groups = institution**, not `hospital_site` (`DATA.md` section 6.1). Stratify on the patient label.
- Repeat with 5–10 seeds and report the mean and spread.
- Optional extra: leave-one-institution-out for the large institutions (Indivumed, Greater Poland, Michigan, Roswell Park, IGC).
- Indivumed alone holds 95 of 265 patients, so one fold is dominated by it. That is realistic; do not "fix" it.
- Implemented as `oof_scores` in `scripts/harness.py`. How to plug a model in: section 1.4.

### 1.2 What to report for every experiment

`harness.evaluate` computes all of these. For item 5 it logs the runtime on whichever machine runs it, so run the final pipeline on both.

1. **Pooled out-of-fold AUROC** with a patient-bootstrap 95% CI. Scores from all folds are pooled before computing AUROC, which mirrors how the test set is scored.
2. **Colon-only AUROC.** It shows the signal is not just "recognise rectal sites" (24.1% vs 2.7% MSI).
3. **Per-institution AUROC** where an institution has at least 3 positives: Indivumed, Greater Poland, Roswell Park, Pittsburgh, Harvard, IGC.
4. **Leakage meter:**
   - (a) **Institution predictability** of the feature set: balanced accuracy of a logistic regression that predicts institution (institutions with ≥ 8 patients). Compare it with chance (0.09) and with raw colour statistics (0.32).
   - (b) **Residual site effect in the scores:** Kruskal–Wallis test of out-of-fold scores across institutions, MSS patients only.
   - (c) **Bag-size check:** AUROC of the scores against `n_tiles` within MSS patients, and the AUROC change when every bag is subsampled to 20 tiles.
   - (d) **Sibling check:** does training on an institution's other-organ code shift its held-out scores? This is the test-set structure, which grouped CV cannot see (`BOUNDARIES.md` section 2).
5. **CPU runtime** end to end, on the 15 W laptop and on the NucBox.

### 1.3 Noise floor

- With 48 positives, a pooled cross-validated AUROC around 0.75 has a standard error of about 0.04. The test AUROC (about 19 positives) has a standard error of about 0.07.
- Compare methods on the *same* out-of-fold predictions, using a paired bootstrap or the DeLong test, across repeated seeds.
- Treat differences below about 0.05 as ties. Between tied methods, pick the simpler or more interpretable one.

### 1.4 The harness in code, and the reference numbers

`scripts/harness.py` implements sections 1.1–1.3; `scripts/baseline_cv.py` is a complete example. A model is one function, and the harness does the rest:

```python
import harness                                   # scripts/harness.py

pat = harness.load_patients()                    # the 265 training patients, in a fixed order
bags = harness.make_bags(tiles, pat, cols)       # one tile-feature matrix per patient

def fit_predict(bags_tr, y_tr, bags_va):         # everything that learns stays in here (BOUNDARIES.md B5)
    ...                                          # return one logit or decision score per validation patient

harness.evaluate("my_model", fit_predict, bags, notes="features, and why")
harness.compare("baseline_rf_q75", "my_model")  # paired bootstrap on the same folds (section 1.3)
```

- `evaluate` prints everything in section 1.2, appends one row to `results/experiments.csv` and saves the out-of-fold scores to `results/oof/<name>.csv`.
- It raises these flags:
  - `sibling`: |z| ≥ 2 in the sibling check or in its control (B4);
  - `no-signal`: the AUROC does not beat the 95th percentile of permuted runs (B13a);
  - `perm-leak`, `inst-rate`: permuted runs centre above 0.55, globally or within institution (B13a, B13b).
- Every logged run counts towards the number of configurations we report (B6), so log the failures too. Use `log=False` only while debugging.
- One evaluation is about 950 fits, mostly the sibling check and the 50 + 50 permutations. For a slow model, debug with `n_perm=0` first; anything we present needs the full run.
- `python scripts/harness.py` checks the harness itself: it must reproduce `boundary_checks.py` on the colour-only model.

**Reference numbers (Phase 1).** The organisers' Python baseline, re-scored by `scripts/baseline_cv.py`. The re-implementation reproduces the original script's 95 test predictions exactly. Settings: 5 seeds, 50 + 50 permutations, run on the NucBox.

| | Baseline as shipped (5 nuclear + 2 colour features) | Without the 2 colour features |
|---|---|---|
| Pooled OOF AUROC (95% CI) | 0.562 (0.48–0.64) | 0.486 (0.40–0.57) |
| SD over seeds | 0.015 | 0.019 |
| Colon only / mean per fold | 0.532 / 0.578 | 0.497 / 0.503 |
| Training AUROC (in-sample) | 1.000 | 1.000 |
| Per institution: Indivumed, Greater Poland, Roswell Park, IGC, Pittsburgh, Harvard | 0.60, 0.40, 0.51, 0.74, 0.57, 0.49 | 0.55, 0.32, 0.48, 0.68, 0.80, 0.55 |
| (a) Institution predictability (chance 0.09) | 0.24 | 0.17 |
| (b) MSS scores across institutions (Kruskal–Wallis) | H 57, p 8e-8, ε² 0.27 | H 37, p 2e-4, ε² 0.18 |
| (c) Full vs small bags, MSS only / AUROC with bags cut to 20 tiles | 0.34 / 0.530 | 0.33 / 0.476 |
| (d) Sibling check z (control z) | **−10.4** (+3.8) | **−3.1** (+1.2) |
| Permuted runs: global mean, 95th percentile / within-institution mean | 0.471, 0.538 / 0.501 | 0.472, 0.537 / 0.461 |
| Flags | `sibling` | `sibling`, `no-signal` |
| Runtime | features 2.0 ms per tile on 16 threads (25 s for the training tiles); one fit 0.6 s | same |

The paired difference (as shipped minus without colour) is +0.076, 95% CI −0.027 to +0.187.

What this means:
- **The baseline barely beats chance, and only through its colour features.** Its AUROC of 0.56 is just above the permutation null's 95th percentile (0.54); colon-only it is 0.53. Without the colour features it is at chance. The paired difference is not significant, but it points the way `DATA.md` section 7.2 predicts.
- **It memorises institutions.** Its sibling-check z of −10.4 is far beyond the colour-only reference model's −3.8. Even the nuclear features alone fail (−3.1), because thresholding B − R tracks the stain. On the test set this pulls down the colon sites, whose training siblings are rectal and MSS-rich (`BOUNDARIES.md` section 2.1).
- **It memorises tiles:** training AUROC 1.0 against 0.56 out of fold (B16).
- **No sign that it uses the bag-size leak.** Cutting every bag to 20 tiles changes the AUROC by −0.03 and −0.01; with pure-noise features, that change has an SD of about 0.07. The low full-vs-small AUROC (0.34) is a site effect: 10 of the 27 small bags come from Greater Poland, whose MSS patients score high. Always read that number next to the per-institution results.
- **Greater Poland is ranked backwards** (0.40 and 0.32). It is the sibling of test site EI, so it is a first case for the failure-mode analysis.
- For comparison, the colour-only reference model scores 0.39 on institution predictability, ε² 0.51 on Kruskal–Wallis and z −3.8 / +3.8 on the sibling check (`python scripts/harness.py`).

---

## 2. Approach catalogue

Each family lists the idea, why it should work, how to do it, CPU cost, interpretability and risks. The families combine: a full pipeline is usually **A + B + (C and/or D) + E, validated with F**.

CPU costs below were measured on our laptop (Intel i7-1065G7, 8 threads, fp32, batch 32) for all 17,283 tiles. The NucBox (Ryzen 7 8845HS, 8 cores / 16 threads) should be about 3× faster; that is an estimate, still to be measured.

| Backbone | Laptop throughput | All tiles, laptop |
|---|---|---|
| ResNet50 | 12.9 img/s | ~22 min |
| ViT-S/16 | 23.5 img/s | ~12 min |
| ViT-B/16 | 5.6 img/s | ~51 min |
| ViT-L/16 | 1.3 img/s | ~3.7 h |

Embeddings are computed **once** and cached; all later modelling runs on the cache in seconds.

### A. Handle stain and site shift

*Why:* even after Macenko normalisation, site explains 10–21% of the variance in colour and sharpness. Simple colour statistics identify the institution at 3.5× chance (`DATA.md` section 7.1).

- **A1. Stain-robust features (default).**
  - Use per-tile colour deconvolution (`rgb2hed`, or per-tile Macenko/Vahadane stain vectors).
  - Z-score the hematoxylin channel within each tile.
  - Use adaptive (per-tile) thresholds.
  - Prefer shape, count and spatial features over raw colour.
  - Cost: negligible. Interpretable.
- **A2. Re-normalise to one reference** (Macenko, Vahadane or Reinhard). The tiles are already Macenko-normalised, so expect a small gain; measure it in CV. If you use a reference tile, pick it from training data only.
- **A3. Stain augmentation** (HED jitter, RandStainNA) for any network we train. For frozen encoders, average embeddings over a few colour-jittered copies (test-time augmentation).
- **A4. Per-site feature standardisation or ComBat.** Possible, but risky:
  - four test sites have only 1–3 patients (CL, AM, CI, 3L), so their site statistics are unreliable;
  - it also erases real case-mix differences, such as rectal sites having fewer MSI cases.

  Use it only with shrinkage, and only if CV shows a gain.
- **A5. Remove site directions.** Fit LDA on institution using **MSS patients only**, then project those directions out of the features or embeddings. Fitting within one class avoids removing label signal. For trained networks, use a domain-adversarial (DANN) loss with institution as the domain.
- **A6. Drop colour-normalisation failures** (`colour_flag == "failure"`, 17 tiles). Check results with and without the 29 `suspect` tiles.

### B. Tile gating and tissue composition

*Why:* automatic tumour detection was imperfect; bags contain stroma, muscle, debris, mucin, normal mucosa and background (`DATA.md` Figures 4 and 6). Several MSI hallmarks are themselves tissue *types*: lymphocyte-rich tissue, mucin, and debris (necrosis, which is *less* frequent in MSI).

- **B1. Rule-based gate.** Drop tiles with `background_frac` > 0.5, `colour_flag == "failure"` or extremely low `sharpness`. Free.
- **B2. Nine-class tissue classifier from NCT-CRC-HE-100K** (Kather et al. 2018/2019).
  - Same preparation as our tiles: 224 px, 0.5 µm/px, Macenko.
  - Built from different patients (NCT Biobank / UMM Mannheim, not TCGA), so there is no patient overlap. CC BY 4.0.
  - Classes: ADI (fat), BACK (background), DEB (debris/necrosis), LYM (lymphocytes), MUC (mucus), MUS (smooth muscle), NORM (normal mucosa), STR (tumour stroma), TUM (tumour epithelium).
  - Ready-made weights: TIAToolbox `resnet18-kather100k` (CC BY 4.0). Alternatively, train a logistic-regression probe on our cached embeddings. Validate on the separate CRC-VAL-HE-7K set.
  - Outputs:
    1. a **gate** (keep TUM tiles, or weight tiles by P(TUM));
    2. **composition features** per patient: %LYM, %MUC, %DEB, %STR, %NORM. These map one-to-one onto the hallmarks on slide 3 of the brief.
  - Cost: ResNet18 is lighter than ResNet50, roughly 10 min on the laptop. Interpretability: high.
  - Risk: the classifier's own domain shift onto TCGA. Spot-check its calls on our tiles.

### C. Handcrafted biological features on tumour tiles

*Why:* these are the features a pathologist would name, which gives the strongest biological story.

- **C1. Nuclear segmentation** (pick one):
  - H-channel Otsu + distance-transform watershed: minutes, classical, sensitive to stain.
  - StarDist `2D_versatile_he`: better nuclei. Upsample tiles ×2 to about 0.25 µm/px, which is what such models usually expect. Allow a few hours for all tiles on the laptop; less on the NucBox.
  - HoVer-Net (TIAToolbox; CoNSeP weights are colorectal, MoNuSAC has a lymphocyte class, PanNuke has an inflammatory class): gives **cell types**, but is too slow on CPU for all tiles. Use it on a subsample, or as a sanity check of the simpler lymphocyte detector.
- **C2. Tumour-infiltrating lymphocytes**, the strongest single H&E predictor:
  - A lymphocyte here is a small (~12–14 px), round, dark, homogeneous nucleus.
  - Features: lymphocyte density per tile, and the share of lymphocytes inside or touching epithelium (intraepithelial) vs in stroma.
- **C3. Mucin.** Pale blue-grey, low-optical-density, low-texture, non-white regions → mucin fraction per tile. Signet-ring cells are optional and hard.
- **C4. Architecture.**
  - Gland lumens: white regions enclosed by epithelium → lumen fraction and gland count.
  - Solid / medullary growth: high cellularity with few lumens.
  - Dirty necrosis: eosinophilic debris with nuclear fragments inside lumens; expected lower in MSI.
- **C5. Nuclear morphology and chromatin texture:** area, eccentricity, solidity, pleomorphism (coefficient of variation of area), and GLCM/LBP texture on the H channel.
- **C6. Spatial features within a tile:** nearest-neighbour distances, Delaunay-graph statistics, lymphocyte–tumour co-localisation.
- **C7. Within-patient heterogeneity:** SD and IQR of each feature across a patient's tiles (MSI tumours often mix growth patterns).
- **Patient model:** elastic-net logistic regression, or a shallow LightGBM with SHAP, on **20–30 patient-level features at most**. With only 48 positives, keep it small. Use fractions and means, never counts (bag-size leak).
- Cost: minutes (classical) to hours (StarDist). Interpretability: highest.
- Risk: segmentation errors that track stain shift. Check the leakage meter.

### D. Frozen deep features on CPU

*Why:* pretrained encoders capture morphology we cannot hand-engineer. A recent benchmark reports UNI at about 0.78 in TCGA cross-validation and 0.76 on an external cohort for MSI (Bilal et al.; check the paper for the exact metric). That is with whole slides; we have at most 50 tiles per patient.

- **D1. ImageNet CNN control:** a ResNet50 from timm or torchvision (~22 min on the laptop). Cheap baseline for "does pathology pretraining help?".
- **D2. Pathology foundation models.** Verify access and licence on each model card before relying on one.

  | Model (Hugging Face) | Encoder | Access | Pretraining data | CPU fit |
  |---|---|---|---|---|
  | `owkin/phikon` | ViT-B/16 | open weights | TCGA, ~40M tiles (iBOT) | good (≈ ViT-B) |
  | `MahmoodLab/UNI` | ViT-L/16 | gated, request access | Mass-100K (MGH/BWH); **excludes TCGA** | slow on laptop (≈ 3.7 h); NucBox |
  | `MahmoodLab/conch` | ViT-B/16 + text encoder | gated | 1.17M pathology image–caption pairs | good; enables zero-shot prompts |
  | `bioptimus/H0-mini` | ViT-B, distilled from H-optimus-0 | gated | – | good |
  | `histai/hibou-b` | ViT-B/14 | open (check licence) | proprietary | good |
  | `vinid/plip`, `wisdomik/QuiltNet-B-32` | CLIP ViT-B/32 | open | pathology image–text pairs (Twitter, YouTube) | fast; enables zero-shot prompts |
  | ViT-H / ViT-g models (UNI2-h, Virchow2, H-optimus-0, Prov-GigaPath) | 0.6–1.1B parameters | mostly gated | various | too slow on CPU for all tiles |

  **Request gated access on day 0**; approval can take time.
- **D3. Linear probe.** Pool tile embeddings per patient (mean, plus SD or quantiles), apply PCA (fit inside folds), then logistic regression.
- **D4. Interpretability bridges** (needed for the jury):
  - **Zero-shot concept scores** with CONCH, PLIP or QuiltNet. Score each tile against prompts such as "tumour-infiltrating lymphocytes", "mucinous adenocarcinoma", "signet ring cells", "necrotic debris", "solid sheets of tumour cells". Pool to patient level and fit a logistic regression on these named concepts (a *concept bottleneck*).
  - **Tissue-type probe** (B2) on the same embeddings.
  - **Top-scoring tiles** per patient, shown next to the bottom-scoring ones.
  - **Correlation** of tile scores with handcrafted lymphocyte density (C2).
- Caveats:
  - Models pretrained on TCGA (Phikon and others) saw our test *images* during self-supervised training, though not the labels. That is not label leakage, but declare it.
  - **Never** use a model fine-tuned on TCGA MSI labels (several public ones exist): the test patients' labels were in its training data.
- Risk: embeddings carry the site fingerprint. Run the leakage meter and consider A5.

### E. Patient-level aggregation (multiple-instance learning)

- **E1. Pool tile scores:** mean, median, a quantile (the baseline uses q75), top-k mean, fraction of tiles above a threshold, or mean logit. Tune the choice inside CV. Max and top-k are **bag-size sensitive** (`DATA.md` section 5).
- **E2. Pool feature distributions (recommended default):** per-patient means, SDs and quantiles of tile features → one patient-level model. This sidesteps noisy inherited tile labels and works with 265 patients.
- **E3. Bag of phenotypes:**
  1. Cluster all tiles (k-means, k ≈ 8–16) on features or embeddings, fitting the clusters inside folds.
  2. Describe each patient by its cluster-frequency histogram.
  3. Fit a logistic regression on the histograms.

  Clusters can be shown as tile montages ("lymphoid-rich", "mucinous", "solid"), so this is interpretable.
- **E4. Attention-MIL** (ABMIL; CLAM) on cached embeddings. It trains in minutes on CPU and its attention weights highlight decisive tiles. With 48 positives it overfits easily:
  - use a small attention head, dropout and weight decay;
  - early-stop on an inner validation fold;
  - average several seeds.
- **E5. Tile classifier on inherited labels + E1** (the baseline's design). Weakest option. If used, add class weights, use tumour tiles only, and use all tiles (not the first 15).

### F. Rigour and interpretation (what the jury scores)

- **Ablations:** colour-only vs morphology-only vs embeddings; gate on/off; normalisation on/off; with/without colour-failure tiles.
- **Leakage meter** (section 1.2) for the final model, plus a bag-size check.
- **Failure-mode analysis.** Look at:
  - out-of-fold false positives: inflamed MSS tumours with many TILs, mucinous MSS tumours, hypermutated MSS tumours if they are labelled MSS;
  - false negatives: glandular, TIL-poor MSI tumours, or bags dominated by non-tumour tiles;
  - small bags.

  Show tiles for each.
- **Biological sanity:** the signs of the patient-model coefficients should match the literature (TILs, mucin and heterogeneity up in MSI; necrosis down). A sign that contradicts biology is a red flag for a shortcut.

---

## 3. Comparison at a glance

"Expected signal" is our prior judgement, to be replaced with measured CV numbers.

| Approach | Interpretability | CPU cost (all tiles) | Expected signal | Main risk |
|---|---|---|---|---|
| Baseline (raw colour + crude nuclei, RF) | medium | minutes | low | site-confounded colour |
| B1 rule gate | – | free | enabler | over-pruning small bags |
| B2 tissue composition (Kather-100K classifier) | high | ~10 min | medium | classifier domain shift |
| C handcrafted TIL / nuclear / mucin / architecture | high | minutes to hours | medium | segmentation errors that track stain |
| D1 ImageNet embeddings + probe | low | ~22 min | low–medium | colour shortcuts |
| D2/D3 pathology foundation model + probe | low–medium | 12 min (ViT-S) to 3.7 h (ViT-L) on laptop | high | site fingerprint; gated access |
| D4 zero-shot concept scores | high | ~ViT-B cost | medium | prompt sensitivity |
| E3 bag of phenotypes | high | seconds on cached features | medium | unstable clusters |
| E4 attention-MIL | medium | minutes on cached embeddings | medium–high | overfitting (48 positives) |

---

## 4. Decisions to make early

1. **Colon/rectum prior.**
   - The site code reveals the tumour location, and the MsPath clinical score legitimately uses location.
   - It would probably lift test AUROC, since the 20 rectal test patients are probably almost all MSS. But it is metadata, not image analysis, and the brief warns against unexplained shortcuts.
   - Proposal: the main model is image-only, and "+ location prior" is shown as a separate, clearly labelled analysis. Ask the organisers whether the CSV may use it.
2. **Foundation-model access.** Request UNI, CONCH and H0-mini today if we want arm D with gated models.
3. **Compute.**
   - Run embeddings and segmentation on the NucBox K8 Plus.
   - Keep the laptop for docs, slides and light modelling.
   - Reproduce the environment from `requirements-lock.txt`.
   - Report the runtime of the final pipeline on the 15 W laptop as the "CPU-efficient" evidence.

---

## 5. Roadmap and team split

| Phase | Work | Output |
|---|---|---|
| 0 (done) | Data audit and documentation | `docs/`, `derived/`, figures |
| 1 (done) | Validation harness (section 1). Re-score the baseline inside it, with and without its colour features. | Local reference AUROC and leakage numbers (section 1.4) |
| 2 | Gate + tissue composition (B1, B2) | Tumour-tile gate; %LYM, %MUC, %DEB… per patient |
| 3 | Interpretable features (C2–C4, C7) → E2 → elastic net | **Main interpretable model** |
| 4 (parallel) | Embeddings (D1, then D2) → linear probe, ABMIL; concept scores (D4) | Performance arm + bridge to biology |
| 5 | Select by repeated grouped CV (ties → simpler). Lock the pipeline, retrain on all training patients, predict test, make figures. | `submission_<TeamName>.csv`, slides |

Suggested roles:
- **Harness and aggregation:** validation, leakage meter, E-family.
- **Handcrafted biology:** B and C families.
- **Embeddings:** D family, NucBox jobs.
- **Story:** figures, failure-mode montages, slides along the four-part template.

---

## 6. Hard rules

1. Never use test labels from any public source (TCGA, cBioPortal, the Kather Zenodo release).
2. Never use a model trained on TCGA MSI labels.
3. Never use bag size or tile counts as features.
4. Fit every learned step inside training folds. Never tune on the test set.
5. Output exactly one row per test patient (95 rows); every patient gets a score, including small or fully gated bags.
6. Keep the data and tile images inside the event.

The full set of rules, with the evidence behind each and a per-experiment checklist, is in `BOUNDARIES.md`.

---

## 7. References

- Kather JN et al. Deep learning can predict microsatellite instability directly from histology in gastrointestinal cancer. *Nat Med* 2019. <https://pmc.ncbi.nlm.nih.gov/articles/PMC7423299>
- Kather JN, Halama N, Marx A. 100,000 histological images of human colorectal cancer and healthy tissue (NCT-CRC-HE-100K, CRC-VAL-HE-7K). Zenodo 2018. <https://zenodo.org/record/1214456>
- TIAToolbox pretrained models (`resnet18-kather100k`, HoVer-Net variants). <https://tia-toolbox.readthedocs.io/en/stable/pretrained.html>
- Chen RJ et al. Towards a general-purpose foundation model for computational pathology (UNI). *Nat Med* 2024. <https://www.nature.com/articles/s41591-024-02857-3>
- Lu MY et al. A visual-language foundation model for computational pathology (CONCH). *Nat Med* 2024.
- Filiot A et al. Scaling self-supervised learning for histopathology with masked image modeling (Phikon). medRxiv 2023.
- Huang Z et al. A visual–language foundation model for pathology image analysis using medical Twitter (PLIP). *Nat Med* 2023.
- Ikezogwo WO et al. Quilt-1M: one million image-text pairs for histopathology (QuiltNet). *NeurIPS* 2023.
- Bilal et al. Benchmarking pathology foundation models for predicting microsatellite instability. <https://psau.sa.elsevierpure.com/en/publications/benchmarking-pathology-foundation-models-for-predicting-microsate/>
- Interpretable vs end-to-end MSI prediction from H&E (HoVer-Net features + LightGBM). *Sci Rep* 2022. <https://link.springer.com/10.1038/s41598-022-16283-3>
- Ilse M, Tomczak J, Welling M. Attention-based deep multiple instance learning. *ICML* 2018.
- Lu MY et al. Data-efficient and weakly supervised computational pathology on whole-slide images (CLAM). *Nat Biomed Eng* 2021.
- Schmidt U et al. Cell detection with star-convex polygons (StarDist). *MICCAI* 2018.
- Graham S et al. HoVer-Net: simultaneous segmentation and classification of nuclei. *Med Image Anal* 2019.
- Macenko M et al. *ISBI* 2009; Vahadane A et al. *IEEE TMI* 2016; Reinhard E et al. *IEEE CG&A* 2001 (stain normalisation).
- Tellez D et al. Quantifying the effects of data augmentation and stain color normalization in CNNs for computational pathology. *Med Image Anal* 2019.
- Shen Y et al. RandStainNA. *MICCAI* 2022.
- Ganin Y et al. Domain-adversarial training of neural networks. *JMLR* 2016.
- Johnson WE et al. Adjusting batch effects in microarray data using empirical Bayes methods (ComBat). *Biostatistics* 2007.
- DeLong ER et al. Comparing the areas under two or more correlated ROC curves. *Biometrics* 1988.
- Jenkins MA et al. MsPath. *Gastroenterology* 2007. <https://pubmed.ncbi.nlm.nih.gov/17631130>
