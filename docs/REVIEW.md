# Cross-branch review: where we stand and how to do better

This review reads every branch at the snapshot below, puts their results on common ground and proposes what to do next. It was written in the night of 27–28 November (snapshot 04:21) with an AI assistant (section 14). Its companion, `PRODUCT.md`, turns the same evidence into a product and a pitch.

- It changes no shared file: no ledger row, no notebook, no `RESULTS.md` section.
- Every number is a logged result (`results/experiments.csv` on `main` and `miguel`), a paired comparison of logged out-of-fold scores, or a label-free check.
- `scripts/review_checks.py` reproduces all of them in about 20 s (section 13). It fits no model, so nothing here counts against a package's configuration budget (`WORKPLAN.md` 2.3).

Contents
1. Snapshot
2. Summary
3. Where each branch stands
4. UNI: the first candidate at Phikon's level
5. Luis's cluster comparison, read against the harness
6. What moves the AUROC
7. Checks of Luis's pipeline
8. Track A (StarDist features)
9. The candidate rule depends on the score scale
10. A new idea: train on colon patients only
11. Housekeeping
12. Recommendations
13. Reproduce
14. Disclosure and sources

---

## 1. Snapshot

| Branch | Head | Last commit | State |
|---|---|---|---|
| `main` | `44baf6a`, 04:21 | xitij27: WP4 tissue map at matched scale fails the spot-check | the harness, the ledger and the docs |
| `miguel` | `28ee821`, 03:35 | Miguel: Hibou-b and H0-mini loaders, `probe_hibou_b` | not merged; **conflicts with `main`** (section 11.1) |
| `luis-cluster-comparison` | `f27ac93`, 02:10 | Luis: overnight final, new open encoders, `submission_final.csv` | its own pipeline; merges cleanly |
| `luis-stardist-lymphocytes` | `e1e8b81`, 27 Nov 23:28 | Luis: Track A, interpretable lymphocyte and tissue features | its own pipeline; merges cleanly |
| `sa#lim` | `a3443a6` | Salim: WP7 robust probes, white space, location prior, nested BO probe | merged into `main` (`d9b1c27`); remote branch deleted |

---

## 2. Summary

- **Two evaluation pipelines that do not talk to each other.**
  - `main` has the harness: institution-grouped CV, the leakage meter, the sibling check, permutation controls and one ledger.
  - Luis's branch has the widest search: 178 configurations, 108 of them institution-grouped, on its own folds and with its own checks.
  - Their numbers are not comparable. Luis's pipeline scores the same encoders 0.03–0.08 lower (section 5.2).
- **UNI is the first model that meets the candidate rule at Phikon's level**: 0.810 (0.73–0.89), with a sibling shift of −0.05 and a control shift of +0.07 score SD. It is WP2's nominated finalist. Hibou-b is not: 0.749, sibling shift +0.67 score SD.
- **Only the representation moves the AUROC.** Paired on Luis's folds:
  - Midnight beats Phikon by +0.092, and kaiko ViT-B/8 beats it by +0.073.
  - Phikon on 2× upsampled tiles gains +0.046.
  - Midnight's class token plus mean patch token beats its class token alone by +0.095.
  - Tumour-tile selection, ensembles, test-time augmentation, MIL and site correction all stay within ±0.02, as every head and debiasing method on `main` does.
- **Luis's best models have never faced the sibling check.** That branch selects on institution-grouped CV, which cannot see institution memory. Institution memory is the failure mode that points the wrong way for 94 of 95 test patients (`BOUNDARIES.md` 2.1).
- **A label-free look at Luis's test scores agrees** (B21, section 7.3).
  - Midnight alone ranks the rectal test patients where a good image model should.
  - The ensemble Luis submitted blurs this.
  - ComBat erases the colon/rectum split.
  - Track A ranks the rectal test sites highest.
- **The candidate rule depends on the score scale.**
  - UNI's raw sibling shift (−0.19 logit) is about Phikon's (−0.16). It looks 4× smaller in score SD only because UNI's scores spread 5× wider.
  - Notebook 11's proposed guard, "sibling |z| < 2", would reject UNI and leave ResNet50 (section 9).
- **A new idea: train on colon patients only** (section 10).
  - The institutions behind 74 of the 75 colon test patients are in training only through their rectal codes: 31 patients, 1 MSI.
  - Dropping the 74 rectal training patients, who include only 2 MSI, makes those institutions unseen. That is exactly the situation institution-grouped CV measures.
- **Open:**
  - the location-prior question to the organisers;
  - WP3's first labelled run;
  - WP4's tissue probe, which Luis's branch already has (section 7.1);
  - WP6's pre-specification and nested CV;
  - merging Miguel's branch.

---

## 3. Where each branch stands

### 3.1 `main`, with Miguel's two rows

| Experiment | AUROC (95% CI) | Colon only | Sibling / control shift (score SD) | Candidate (`WORKPLAN.md` 2.4) |
|---|---|---|---|---|
| `locprior_glmm` (not image-only) | 0.834 (0.77–0.90) | 0.800 | −0.05 / +0.15 | – (a separate analysis, B15) |
| `wp7_coral` | 0.810 (0.75–0.89) | 0.826 | −0.20 / +0.10 | no; its gain is fold calibration (notebook 11) |
| **`probe_uni`** (`miguel`) | **0.810** (0.73–0.89) | 0.822 | **−0.05 / +0.07** | **yes** |
| `wp7_tabpfn` | 0.802 (0.74–0.88) | 0.811 | −0.43 / −0.08 | no |
| `wp5_abmil_phikon` | 0.800 (0.73–0.88) | 0.802 | −0.24 / +0.17 | no |
| `wp7_glmm` | 0.791 (0.72–0.87) | 0.800 | −0.09 / +0.27 | no |
| `probe_phikon` | 0.784 (0.72–0.86) | 0.788 | −0.21 / +0.21 | no |
| `wp2_phikon_hedtta` | 0.777 (0.69–0.86) | 0.792 | −0.15 / +0.13 | no |
| `probe_phikon_bo` | 0.766 (0.70–0.86) | 0.785 | −0.01 / +0.01 | yes |
| `probe_hibou_b` (`miguel`) | 0.749 (0.68–0.83) | 0.746 | +0.67 / +0.15 | no |
| `probe_resnet50` | 0.734 (0.66–0.82) | 0.732 | −0.00 / +0.04 | yes |
| `wp5_phenotypes_k8` | 0.597 (0.49–0.69) | 0.594 | −0.00 / +0.00 | yes, but barely above the permutation null |
| `baseline_rf_q75` | 0.562 (0.48–0.64) | 0.532 | −0.88 / +0.55 | no |

- "Candidate" applies all four conditions, with condition 4 read as |AUROC − AUROC with bags cut to 20 tiles| ≤ 0.07.
- Notebook 11 reads condition 4 one-sidedly, as a drop of at most 0.07. Under that reading `wp7_quantile` also passes, because its AUROC rises from 0.667 to 0.741 with 20 tiles.
- Among candidates, the highest AUROC wins. **Today that is `probe_uni`.**

Status of the work packages:
- **WP1** (LDA removal of the institution): not run. WP7's INLP and DANN cover similar ground (notebook 11).
- **WP2:**
  - UNI is the nominated finalist; Hibou-b fails on condition 2; HED test-time augmentation on Phikon had no effect.
  - The loaders for H0-mini are on `miguel`.
  - Two of six configurations are used.
- **WP3:**
  - Pre-registered in notebook 07, section 0.
  - Tile features are extracted for all 17,283 tiles (`scripts/bio_features.py`, `derived/tile_bio.csv`).
  - Label-free checks are done: institution predictability is 0.30, below raw colour's 0.32. Amendment 2 is committed.
  - **The first labelled run is pending.**
- **WP4:**
  - The Kather-100K classifier fails the spot-check at native scale and at matched scale; at matched scale Indivumed is called 54% mucin.
  - The next route is a tissue probe on Phikon embeddings. Luis's branch already has one (section 7.1).
- **WP5:** phenotypes and attention-MIL are logged. Both tie with the probe or lose, so WP5 nominates no finalist.
- **WP6:** the location prior and white space are logged. The pre-specification (B19) and the nested CV (B6) are not yet done.
- **WP7** (Salim's robust probes): 8 configurations, no new candidate.
  - DANN is the cleanest lead.
  - GLMM halves the sibling shift.
  - CORAL's gain is fold calibration.

### 3.2 `miguel`

- `scripts/embed_tiles.py`:
  - loaders for UNI (timm `hf-hub`), Hibou-b and H0-mini;
  - Hibou-b's weights go into transformers' `Dinov2WithRegistersModel`, so no remote code runs;
  - a `--device` option (`mps`, `cuda`).
- `notebooks/06_new_encoders.ipynb`, with the same number as `main`'s HED-TTA notebook: `probe_uni` and `probe_hibou_b`, each with its "What this means".
- `participant_starter_kit/train_cnn_patient_split.py`: a tile-level CNN for Apple's MPS.
  - It validates on a fixed split of 5 institutions and keeps the epoch that scores best on that same split. That is selection on the validation data (B5), so its number is optimistic.
  - It is not in the ledger.

### 3.3 `luis-cluster-comparison`

- **Encoders.** 15 encoders embedded on the EMBL cluster's GPUs, at native scale and on tiles upsampled 2× (four 224 px crops, averaged). DINOv2-style models use the class token concatenated with the mean patch token.
- **Recipes:**
  - mean or mean-plus-quantile pooling;
  - tumour-tile selection by a tissue probe trained per encoder on NCT-CRC-HE-100K;
  - per-site standardisation and ComBat, applied transductively to the test sites;
  - test-time augmentation, and 1× + 2× multi-scale;
  - attention and top-k MIL, CNN fine-tuning, texture features, and PLIP zero-shot concepts.
- **Selection.** Ensembles average within-seed ranks. A pre-registered rule picks the final model; nested selection gives 0.817 ± 0.024. Outputs: `submission_final.csv` (calibrated) and `submission_best.csv`.
- **Controls:**
  - permuted labels give 0.50–0.51;
  - capping bags at 40 tiles changes nothing;
  - a site classifier confuses sibling codes 5× more often than chance.
- **Biology bridge.**
  - Midnight's tile score rises with intraepithelial lymphocytes and falls with large, elongated non-lymphocyte nuclei.
  - Midnight embeddings predict Track A's lymphocyte density per tile with R² 0.59.
- **Gated encoders** (UNI, UNI2-h, Virchow2, H-optimus-0 and -1, Hibou-b, CONCH) failed only for lack of a Hugging Face token. Their loaders exist in `cluster/embed.py`.

### 3.4 `luis-stardist-lymphocytes` (Track A)

StarDist (`2D_versatile_he`) nuclei feed 116 lymphocyte, tissue and nuclear features per patient, modelled by an elastic net. It scores 0.738 site-grouped and 0.772 institution-grouped (`trackA_bio_enet` in Luis's `results.csv`). There is also a 13-feature compact model and a slide deck. Section 8 has the details.

---

## 4. UNI: the first candidate at Phikon's level

`MahmoodLab/UNI`: a ViT-L/16, self-supervised (DINOv2) on Mass-100K (MGH, BWH, GTEx). It never saw TCGA and was trained without labels (B11). Its probe is the same as notebook 04's.

| | `probe_uni` | `probe_phikon` | `probe_resnet50` | `probe_hibou_b` |
|---|---|---|---|---|
| AUROC (95% CI) | **0.810** (0.73–0.89) | 0.784 (0.72–0.86) | 0.734 (0.66–0.82) | 0.749 (0.68–0.83) |
| Colon only / mean per fold | 0.822 / 0.848 | 0.788 / 0.820 | 0.732 / 0.778 | 0.746 / 0.839 |
| Training AUROC | 0.998 | 0.938 | 1.000 | 0.986 |
| Per institution (≥ 3 positives) | 0.81–0.91 | 0.75–0.89 | 0.66–0.89 | 0.80–0.88 |
| Institution predictability / MSS Kruskal–Wallis ε² | 0.79 / 0.49 | 0.81 / 0.41 | 0.55 / 0.26 | 0.82 / 0.55 |
| AUROC with bags cut to 20 tiles | 0.838 | 0.739 | 0.748 | 0.704 |
| Sibling shift, score SD (z) | −0.05 (−3.4) | −0.21 (−7.5) | −0.00 (−0.0) | **+0.67 (+14.1)** |
| Control shift, score SD (z) | +0.07 (+2.1) | +0.21 (+3.8) | +0.04 (+0.7) | +0.15 (+1.8) |
| Permuted runs: mean, 95th percentile | 0.514, 0.605 | 0.506, 0.599 | 0.504, 0.598 | 0.517, 0.582 |

- **Against the others:**
  - UNI minus Phikon is +0.026 (paired 95% CI −0.029 to +0.067): a tie.
  - UNI minus ResNet50 is +0.076 (+0.006 to +0.131): pathology pretraining without TCGA beats ImageNet.
- **The candidate rule, point by point:**
  1. only the `sibling` flag;
  2. −0.05 and +0.07 score SD, both within ±0.10;
  3. colon-only within 0.03, and every institution above 0.8;
  4. the AUROC with 20 tiles within 0.07.

  Every condition passes. Section 9 explains why condition 2 needs a closer look.
- **What UNI changes.** UNI recognises the hospital as well as Phikon does (0.79 vs 0.81). What changes is how much of that the MSI direction uses. Hibou-b also never saw TCGA, yet carries the strongest institution memory in the ledger. So the pretraining data alone does not make an encoder robust (Miguel's notebook 06, section 4).
- **Hibou-b ranks well within each hospital but not across them.** Its per-institution AUROCs are 0.80–0.88, yet its pooled AUROC is 0.749: whole institutions sit at different score levels (ε² 0.55). The test set is ranked as one block, so this is the failure that matters.
- **Caveats:**
  - Training AUROC is 0.998, with 1,024 features for 48 positives (B16).
  - UNI is selected on the same CV as every other row. The nested estimate is WP6's.
  - UNI's licence, CC-BY-NC-ND 4.0, allows research only (`PRODUCT.md` 8).
- **Next for WP2:**
  - Run UNI on 2× upsampled tiles, keeping the class token and the mean patch token, instead of the planned `wp2_uni_hedtta`. HED augmentation is already ruled out (`RESULTS.md` 8), and scale is the bigger lever (section 6).
  - Run H0-mini (loader ready).

---

## 5. Luis's cluster comparison, read against the harness

### 5.1 Headline numbers (selected on the same CV)

| Approach | AUROC (95% CI) | Colon only | Within institution | Institution leakage |
|---|---|---|---|---|
| `ens_auto_top3w`: Midnight-tumour 0.5, kaiko-B/8-tumour 0.25, Phikon-2×-tumour 0.25 | 0.866 (0.81–0.94) | 0.894 | 0.917 | 0.77 |
| `ens_auto_top2` | 0.864 (0.80–0.93) | 0.892 | 0.912 | 0.70 |
| `fm_midnight_1x_tumoursel0.7_lr` | 0.858 (0.80–0.93) | 0.895 | 0.935 | 0.65 |
| `ens_midnight_phikon` | 0.855 (0.80–0.93) | 0.892 | 0.922 | 0.63 |
| `fm_midnight_1x_tumoursel_lr` | 0.855 (0.79–0.93) | 0.889 | 0.930 | 0.63 |
| **Nested selection** (the honest number for this search) | **0.817 ± 0.024** | 0.867 | 0.878 | – |

- **Nested selection.**
  - Inside every outer fold, the pre-registered rule chose among 98 candidates using inner folds only. Per seed this gives 0.856, 0.810, 0.819, 0.779 and 0.822.
  - The gap to the naive best (0.866), 0.049, is the cost of choosing among about 100 models. That is of the order `BOUNDARIES.md` B6 predicts: 0.075 for the best of 20 independent configurations, less for correlated ones.
- **The rule** reads: "best single; ensemble if within 0.02; site-corrected if leakage > 0.3 and within 0.02".
  - It kept the 3-encoder ensemble at institution leakage 0.77, because no site-corrected option came within 0.02.
  - Its leakage criterion is institution predictability, not the sibling check (section 7.2).

### 5.2 The same encoders in both pipelines

| Encoder and recipe | Luis's pipeline, institution-grouped | Harness | Difference |
|---|---|---|---|
| Organisers' baseline | 0.481 | 0.562 | −0.081 |
| ImageNet ResNet50, mean embedding | 0.680 | 0.734 | −0.054 |
| Phikon, mean embedding | 0.752 | 0.784 | −0.031 |

Luis's pipeline is more pessimistic. Three likely reasons, not separated:
- the folds (section 5.3);
- a different tile gate (tissue fraction > 0.6);
- a 9-value grid for C instead of 5.

What transfers is the difference between encoders on the same folds (section 6), not the absolute numbers. Midnight's 0.855 there does not mean 0.855 here: it has to run through the harness.

### 5.3 Fold sizes

`StratifiedGroupKFold(5, shuffle=True)` grouped by institution, with Indivumed's 95 patients in one group, gives very uneven folds:

| Seed | Patients (MSI) per fold |
|---|---|
| 0 | 1 (0), 32 (6), 46 (15), 127 (18), 59 (9) |
| 1 | 2 (1), 41 (13), 60 (4), 39 (8), 123 (22) |
| 2 | 8 (0), 125 (18), 53 (11), 61 (14), 18 (5) |
| 3 | 7 (1), 13 (1), 53 (4), 132 (22), 60 (20) |
| 4 | 1 (0), 51 (12), 135 (21), 43 (13), 35 (2) |

- The harness's folds hold 33–95 patients and at least 6 MSI each (B3).
- Pooled AUROC is still defined. Per-fold AUROC is not, and training sets range from 130 to 264 patients.

### 5.4 Implementation notes

- **Inner CV.** The inner CV that chooses C is grouped by institution. The "by site" docstring of `fit_lr_inner` is stale: `group` follows the outer grouping.
- **Per-site standardisation and ComBat** are fitted on all 360 patients, training and test, before the CV split.
  - Being label-free, they cannot leak labels.
  - But B8 asks for the fit to be mirrored inside each fold.
  - The tiny test sites (AM 2 patients, CL 3, CI 2, 3L 1) need shrinkage (B8).

---

## 6. What moves the AUROC

Paired differences on Luis's institution-grouped folds: 5 seeds, 2,000 patient-bootstrap draws, from his logged out-of-fold scores.

| Change | Δ AUROC (paired 95% CI) | Reading |
|---|---|---|
| Midnight vs Phikon (native scale, mean) | **+0.092** (+0.032 to +0.153) | a better encoder |
| kaiko ViT-B/8 vs Phikon | **+0.073** (+0.040 to +0.107) | a better encoder |
| Phikon on 2× upsampled tiles vs native | **+0.046** (+0.012 to +0.079) | scale: Phikon learned at 0.5 µm/px; our tiles are about 1.1 µm/px (`DATA.md` 3.2) |
| Midnight, class token + mean patch token vs class token | **+0.095** (+0.061 to +0.134) | token pooling matters for Midnight |
| Phikon, class token + mean patch token vs class token | +0.012 (−0.014 to +0.037) | … but hardly for Phikon |
| Phikon 2×, tumour tiles vs all tiles | +0.021 (−0.002 to +0.044) | small |
| Midnight, tumour tiles vs all tiles | +0.011 (−0.005 to +0.030) | small |
| Best ensemble vs Midnight on tumour tiles | +0.011 (−0.011 to +0.034) | a tie |
| Midnight + ComBat vs Midnight | −0.020 (−0.049 to +0.006) | costs a little |
| Phikon vs ImageNet ResNet50 | +0.072 (+0.014 to +0.128) | the harness has +0.049 |

Luis's own summary adds four more ties:
- test-time augmentation with 8 flips and rotations (0.854 vs 0.855);
- 1× + 2× multi-scale (0.848);
- MIL with fixed epochs (0.851);
- CNN fine-tuning (0.673 ± 0.076, unstable).

What this means:
- **The representation is the only lever with effects above noise:** the encoder, the input scale for encoders trained at 20×, and the token pooling for DINOv2-style models.
- Everything downstream ties. That holds on `main` too: WP5's MIL and phenotypes, and WP7's eight robust probes.
- **The next experiments should change the representation**, inside the harness: Midnight, UNI at 2×, kaiko-B/8 and H-optimus-0 (section 12). They should not add more heads.

---

## 7. Checks of Luis's pipeline

### 7.1 The tumour-tile probes

Each encoder has a linear probe trained on NCT-CRC-HE-100K, with the tiles degraded to our scale. These are the share of each patient's tiles called tumour or mucin:

| Probe on | CRC-VAL-HE-7K accuracy | Tumour share by institution (≥ 7 patients) | Indivumed called mucin | Tumour share across institutions, MSS only (ε² = H/(n−1)) | Label AUROC of the tumour share |
|---|---|---|---|---|---|
| Midnight | 0.964 | 0.59 (Greater Poland) – 0.89 (ILSBio) | 1% | 0.30 (p 1e-8) | 0.465 |
| Phikon | 0.951 | 0.57 (MSKCC) – 0.85 (ILSBio) | 3% | **0.11** (p 0.03) | 0.490 |
| Phikon-v2 | 0.962 | 0.60 (Asterand) – 0.91 (ILSBio) | 3% | 0.13 (p 0.007) | 0.509 |

What this means:
- **None of them repeats the Kather classifier's artefact,** which called 34–54% of Indivumed's tiles mucin (`RESULTS.md` 3.3, notebook 08). The Phikon probe is the most even across institutions.
- **It is WP4's next route, already built** (notebook 08, section 2): port it rather than rebuild it. Its files are `cluster_comparison/tissue_phikon_*` and the probe code in `cluster/fm_eval.py` (`cmd_tissue`). The WP4 spot-check by montage still has to be done.
- **Its tumour share carries no label signal** (AUROC 0.47–0.51), so using it as a gate does not let the label in. Its gain is small, though: +0.01 to +0.02 (section 6).

### 7.2 Per-site standardisation and ComBat

- **They remove the hospital from the embeddings,** bringing institution leakage down from 0.6–0.8 to about 0.02. But they remove the organ with it.
  - A site code is one organ of one institution.
  - Centring each site therefore also centres the colon/rectum difference, which carries most of the prevalence difference (24.1% vs 2.7% MSI).
- **On the test set** this shows directly (section 7.3): with ComBat, rectal test patients rank as high as colon ones.
- **The cost in CV** is −0.020 (section 6). Institution-grouped CV cannot show the gain, because it never scores a model on an institution it trained on. Only the sibling check can (B4).
- **Verdict:** do not use site correction on its own. Combined with the location prior, which adds the organ back as a constant, it would be a clean design: within-site morphology plus organ prevalence. It needs the per-fold mirroring and the shrinkage of B8.

### 7.3 A label-free look at Luis's test scores (B21)

This is the mean percentile rank of the test patients among all 95, from test predictions Luis's branch had already written. No new test predictions were made (B20).

| Model | Colon (75) | Rectum (20) | Rectal patients among the top 20 |
|---|---|---|---|
| `submission_final` (the ensemble Luis submitted) | 0.52 | 0.45 | 2 |
| Midnight, tumour tiles | 0.54 | **0.39** | 2 |
| Midnight + ComBat | 0.50 | 0.53 | 3 |
| Phikon 2×, tumour tiles | 0.50 | 0.52 | 2 |
| Track A, elastic net | 0.47 | **0.65** | 8 |

| Test site (patients) | CM (31) | A6 (26) | F4 (15) | AM (2) | 3L (1) | EI (15) | CL (3) | CI (2) |
|---|---|---|---|---|---|---|---|---|
| `submission_final` | 0.61 | 0.40 | 0.52 | 0.94 | 0.11 | 0.47 | 0.34 | 0.48 |
| Midnight, tumour tiles | 0.66 | 0.40 | 0.51 | 0.93 | 0.09 | 0.39 | 0.35 | 0.39 |
| Midnight + ComBat | 0.52 | 0.48 | 0.51 | 0.61 | 0.14 | 0.53 | 0.49 | 0.54 |
| Phikon 2×, tumour tiles | 0.57 | 0.40 | 0.51 | 0.92 | 0.11 | 0.54 | 0.39 | 0.53 |
| Track A | 0.40 | 0.45 | 0.60 | 0.80 | 0.28 | 0.71 | 0.38 | 0.69 |

**How to read it.**
- The training rates imply about 18 MSI among the 75 colon test patients and about 0.5 among the 20 rectal ones.
- A perfect image-only ranker would put the MSI patients on top and the rest in random order. The rectal patients would then sit at a mean percentile of about 0.41.
- A good but imperfect model gives about 0.42–0.46. A model blind to organ gives 0.5.

What this means:
- **Midnight alone matches the pattern of a good image model** (rectum 0.39). Mixing in Phikon-2× moves the submitted ensemble to 0.45.
- **ComBat and Phikon-2× are organ-blind on the test set** (0.52–0.53). For ComBat, that is section 7.2 in action.
- **Track A ranks the rectal sites highest:** EI 0.71, CI 0.69, and 8 rectal patients in the top 20. That is what institution memory predicts. Rectal test sites have colon siblings in training at 20–38% MSI, and Track A's features recognise the site almost as well as raw colour does (section 8). Keep Track A out of any submission and any ensemble.
- **These are sanity checks, not a selection tool** (B20, B21). Choose by the pre-specified rule and the sibling check.

---

## 8. Track A (StarDist features)

| Feature set and model | AUROC, site-grouped (95% CI) | Institution-grouped (Luis's `results.csv`) |
|---|---|---|
| 116 biology features, elastic net | 0.738 (0.66–0.83) | 0.772 |
| 116 biology features, L2 logistic regression | 0.733 (0.65–0.83) | 0.736 |
| 13-feature compact set, L2 logistic regression | 0.680 (0.60–0.78) | 0.678 |
| Tissue composition | 0.528 | – |

| Features | Site predictability (balanced accuracy over 14 sites, chance 0.07) |
|---|---|
| Colour statistics (RGB/HED means) | 0.39 |
| Biology features, raw stain | 0.36 |
| Biology features, Macenko | 0.35 |
| Compact set, raw stain / Macenko | 0.25 / 0.23 |
| ResNet50 mean embedding (PCA 20) | 0.39 |

Coefficients of the compact model, in log-odds per SD:

| Positive (towards MSI) | Coefficient | Negative (towards MSS) | Coefficient |
|---|---|---|---|
| lymphocytes per mm² of tissue | +0.32 | clustered lymphocytes in tumour | −0.39 |
| lymphocytes per mm² of epithelium | +0.21 | large non-lymphocyte nuclei | −0.25 |
| mucin fraction | +0.16 | lymphoid regions | −0.12 |
| lymphocyte-rich tumour tiles | +0.15 | debris in tumour | −0.08 |
| solid tumour tiles | +0.11 | | |

What this means:
- **The biology points the right way** for lymphocytes, mucin and solid growth, which makes it a good source for the pitch's biology slide and for the bridge to the embedding models.
- **Three cautions:**
  - 116 features is well above the 20–30 candidate features that B16 allows for 48 positives.
  - The branch computes univariate label AUROCs on all training patients (`univariate_auroc.csv`). If the compact set was chosen after looking at them, its CV score carries that selection (B7).
  - The features recognise the site almost as well as raw colour does, and the test-score pattern (section 7.3) fits that.
- **WP3's pre-registered model is the clean interpretable arm.** Its features recognise the institution at 0.30. Track A's StarDist nuclei can serve as a robustness check of WP3's watershed nuclei.

---

## 9. The candidate rule depends on the score scale

`harness.evaluate` reports the sibling shift in score SD as the frozen model's raw shift divided by the SD of the **tuned** out-of-fold scores:

| Model | Raw sibling shift (logit) | Out-of-fold score SD (logit) | Shift in score SD | z | Training AUROC |
|---|---|---|---|---|---|
| `probe_uni` | −0.190 | 3.82 | −0.050 | −3.4 | 0.998 |
| `probe_phikon` | −0.157 | 0.76 | −0.208 | −7.5 | 0.938 |
| `probe_hibou_b` | +0.955 | 1.42 | +0.671 | +14.1 | 0.986 |
| `probe_resnet50` | −0.010 | 5.57 | −0.002 | −0.0 | 1.000 |

- **What the scaled shift measures.** UNI moves its scores by about as much as Phikon does. UNI chooses a weak penalty, though, so its scores spread 5× wider, and the same shift reorders fewer patients. For ranking, the scaled shift is the right quantity.
- **But the denominator can mislead.** It comes from different models than the numerator: tuned per fold rather than frozen. It also absorbs any drift in scale between folds. That is how `wp7_quantile` passed with a tiny shift (notebook 11).
- **Notebook 11's proposed fix, "sibling |z| < 2", would reject every Phikon and UNI model.** z mixes the shift with how much the model varies between draws, so it punishes precise models. Only `probe_resnet50` (z −0.04) would pass, and the rule would hand the final model to a 0.734 probe.
- **Proposal for WP6, to settle before M3:**
  1. Scale the shift by the SD of the **frozen model's own scores** on the held-out patients of the sibling check: the same model at the same scale, with no fold drift.
  2. Guard against scale problems with the gap between the mean per-fold and the pooled AUROC (B18), not with z. Today's gaps: UNI 0.038, Phikon 0.037, ResNet50 0.043, `probe_phikon_bo` 0.057, `wp5_phenotypes_k8` 0.073, Hibou-b 0.090, `wp7_quantile` 0.108. A threshold of about 0.05–0.06 separates the scale problems. Fix it before seeing the next results.

---

## 10. A new idea: train on colon patients only

| Test institution | Test patients | In training today | If training uses colon patients only |
|---|---|---|---|
| MSKCC | CM, colon, 31 | DC, rectum, 12 (1 MSI) | **none** |
| Christiana | A6, colon, 26 | AF, rectum, 10 (0 MSI) | **none** |
| Asterand | F4, colon, 15 | F5, rectum, 8 (0 MSI) | **none** |
| Cureline | AM, colon, 2 | EF, rectum, 1 (0 MSI) | **none** |
| Albert Einstein | 3L, colon, 1 | – | none |
| Greater Poland | EI, rectum, 15 | D5, colon, 25 (5 MSI) | unchanged: 20% MSI |
| Harvard | CL, rectum, 3 | CK, colon, 13 (5 MSI) | unchanged: 38% MSI |
| Pittsburgh | CI, rectum, 2 | AZ, colon, 14 (3 MSI) | unchanged: 21% MSI |

Training holds 191 colon patients (46 MSI, 24.1%) and 74 rectal patients (2 MSI, 2.7%).

**Why it should help.**
- With institution memory, the 74 colon test patients from MSKCC, Christiana, Asterand and Cureline are pulled down: their institutions appear in training only as MSS-rich rectal codes (31 patients, 1 MSI). The sibling check measures exactly this (Phikon: −0.21 score SD).
- Training on colon patients removes those institutions from training. The colon test patients then become patients from **unseen institutions**, which is the case institution-grouped CV estimates.
- The 20 rectal test patients keep their institutions' colon codes. Against a 24.1% colon base rate, memory would push EI (D5, 20%) and CI (AZ, 21%) slightly down, which is the right direction, and CL (CK, 38%, 3 patients) up.

**What it costs.** It removes 74 training patients, but only 2 positives. Most of the signal comes from the positives; what is lost is MSS diversity.

**Pre-registration draft** (one configuration; WP6 or its own tag, such as `wp6_colontrain_uni`):
- **The recipe.** The `probe_uni` recipe, with C tuned in inner institution-grouped CV and `frozen=`. Inside `fit_predict`, rectal training bags are dropped.
- **The organ column.** The organ is read from a constant bag column and stripped before the probe, as in `scripts/location_prior.py`. Validation patients of both organs are scored.
- **Comparison.** Colon-only AUROC against `probe_uni`'s 0.822, and pooled AUROC against 0.810.
- **Hypothesis**, fixed before the run: colon-only AUROC within 0.03 of 0.822.
- **Notes for the ledger.**
  - The sibling check becomes degenerate by design: the siblings are rectal and never trained on. Its "siblings kept" draws then train on fewer patients, which adds a small artificial shift. Report it and say so.
  - Prediction stays image-only. The organ only chooses the training patients; declare it (B9).

**With the location prior.** Colon-only training and the prior combine naturally. The image model learns MSI morphology in colon cancers, and the prior adds the organ's prevalence, which the request form always gives in practice.

---

## 11. Housekeeping

### 11.1 Merging Miguel's branch

`git merge-tree` shows two conflicts with `main`:
- `notebooks/06_new_encoders.ipynb`: both sides added it (`main`: HED-TTA on Phikon; `miguel`: UNI and Hibou-b).
- `scripts/embed_tiles.py`: `main` added `--hed-tta` and `encode(..., jitter=None)`; `miguel` added the UNI, Hibou-b and H0-mini loaders, `--device` and `encode(..., device="cpu")`.

A recipe:
1. Start the merge:

   ```bash
   git switch -c merge-miguel origin/main && git merge origin/miguel
   ```

2. In `embed_tiles.py`, keep both: `encode(model, norm, paths, batch=32, jitter=None, device="cpu")`. Move the jittered tensor `.to(device)` as well, and keep the loaders and the `--hed-tta` and `--device` options.
3. Rename one notebook instead of merging notebook JSON, for example Miguel's to `06b_new_encoders_uni_hibou.ipynb`. The notebook owners decide.
4. Run `harness.py`'s self-check. Then run both notebooks without `RERUN`, which checks that the code reproduces the logged scores.
5. The ledger merges by union. Run the duplicate-name check of `WORKPLAN.md` 2.1.

### 11.2 Configuration count (B6)

| Where | Configurations |
|---|---|
| Harness ledger, `main` + `miguel` | 25 |
| `luis-cluster-comparison`, `results.csv` | 178: 108 institution-grouped (one of them the nested selection), 70 site-grouped |
| `luis-stardist-lymphocytes`, `cv_results.csv` | 11 (feature set × model, site-grouped) |

- All of these count, and the total goes on the slides (B6.1).
- Luis's nested 0.817 is the honest estimate for that search. The harness's equivalent, WP6's nested CV over the finalists, is still to run.

### 11.3 For the organisers (mentoring, 09:00–11:00)

- **May the submission use the location prior** (`APPROACHES.md` 4.1)? It is +0.044 in CV, the location is known for every test patient, and the request form gives it in practice.
- **A finding to tell them, not a question:** the brief states about 0.5 µm/px. We measured about 1.1 µm/px (`DATA.md` 3.2, `scripts/resolution_check.py`).

### 11.4 Declarations for the new encoders (B11)

| Encoder | Pretraining data | TCGA | Labels | Licence (Hugging Face) |
|---|---|---|---|---|
| UNI | Mass-100K (MGH, BWH, GTEx) | no | no | CC-BY-NC-ND 4.0, gated |
| Hibou-b | about 1M proprietary HistAI slides | not listed | no | Apache-2.0 |
| Midnight-12k (`kaiko-ai/midnight`) | TCGA, about 12k slides | **yes**: it has seen our test slides, like Phikon | no | MIT |
| Phikon | about 40M TCGA tiles | yes | no | custom ("other") |
| kaiko ViT-B/8 (`1aurent` timm mirror) | check the kaiko card | check | no | kaiko non-commercial |
| H-optimus-0 | check the card | check | no | Apache-2.0, gated with automatic approval |

---

## 12. Recommendations

In priority order, with a suggested owner. Each new configuration is pre-registered in its notebook before it runs (B6, B7).

1. **Put the representation wins through the harness.** This is the largest measured effect, for about an hour of work.
   - Luis exports the cluster embeddings: Midnight took 5.7 min for all tiles at native scale. Add H-optimus-0 too: its gate approves automatically, so the cluster needs only a token.
   - A converter writes `cache/<model>.npz` in `derived/tiles.csv` order (sketch below).
   - Pre-register `probe_midnight` (class token + mean patch token, native scale) and `probe_uni_2x` (Miguel, on MPS; keep both token types). `probe_kaikob8` and `probe_hoptimus0` are optional.
2. **Colon-only training:** one configuration on the finalist (section 10).
3. **Ask the organisers about the location prior** at 09:00 (section 11.3).
4. **Fix the candidate rule before M3** (section 9). Otherwise the rule may discard UNI and any precise Midnight probe.
5. **WP3's first labelled run**, and **WP4 porting the Phikon tissue probe** from Luis's branch (section 7.1).
6. **WP6:**
   - the pre-specification (B19);
   - the nested CV of the finalists (UNI, plus Midnight if it passes);
   - the final CSV, predicted once (B20).
7. **Merge Miguel's branch** (section 11.1).

Stop:
- more heads, aggregators and debiasing on Phikon;
- HED augmentation;
- site correction without the location prior;
- CNN fine-tuning;
- ensembling for +0.01;
- Hibou-b.

Converter sketch, for Luis's files (`cluster/embed.py` writes rows in `train_metadata.csv` then `test_metadata.csv` order, as float16):

```python
import numpy as np
import pandas as pd

D = "participant_starter_kit/data"
ids = pd.concat([pd.read_csv(f"{D}/train_metadata.csv"), pd.read_csv(f"{D}/test_metadata.csv")]).image_id.to_numpy(str)
X = np.load("emb/midnight_1x.npy").astype(np.float32)      # 17,283 x 3,072: class token + mean patch token
if X.ndim == 3:                                             # the 2x files hold 4 crops per tile
    X = X.mean(1)
pos = pd.Series(np.arange(len(ids)), index=ids)
order = pos.loc[pd.read_csv("derived/tiles.csv").image_id].to_numpy()
np.savez("cache/midnight.npz", image_id=ids[order], X=X[order],
         cols=np.array([f"midnight_{i}" for i in range(X.shape[1])]))
```

The ledger notes should say that the embeddings were computed on a GPU in float16. They may differ from a CPU float32 encoding in the last digits.

---

## 13. Reproduce

```bash
git fetch --all
.venv/bin/python -I scripts/review_checks.py            # about 20 s; prints sections 1-12 below
```

| `review_checks.py` section | Used in |
|---|---|
| 1. branch heads | section 1 |
| 2. pooled ledger and candidate rule | sections 3.1, 4 |
| 3. score scale of the sibling shift | section 9 |
| 4. configuration counts | section 11.2 |
| 5. the same encoders in both pipelines; Luis's top rows | sections 5.1, 5.2 |
| 6. fold sizes | section 5.3 |
| 7. paired differences | section 6 |
| 8. tumour-tile probes | section 7.1 |
| 9. test scores by site and organ | section 7.3 |
| 10. sibling structure and colon-only training | section 10 |
| 11. MSI found in the top k% | `PRODUCT.md` 4.1 |
| 12. merge check | section 11.1 |

The rule-out numbers in `PRODUCT.md` 4.2 come from `scripts/triage_sim.py`. Run it from the project root; it writes a PNG there that git does not ignore, so delete it afterwards. UNI's out-of-fold file is on `miguel`:

```bash
git show origin/miguel:results/oof/probe_uni.csv > /tmp/probe_uni.csv
.venv/bin/python -I scripts/triage_sim.py oof /tmp/probe_uni.csv
.venv/bin/python -I scripts/triage_sim.py oof results/oof/probe_phikon.csv
.venv/bin/python -I scripts/triage_sim.py oof results/oof/locprior_glmm.csv
```

---

## 14. Disclosure and sources

- **Disclosure.** Written with an AI assistant (Claude, Anthropic), which read the branches, ran the checks in `scripts/review_checks.py` and drafted this text. Review it before relying on it (handbook p. 12: "Participants remain responsible for the accuracy ... including AI-generated outputs").
- **Team documents:** `BOUNDARIES.md`, `WORKPLAN.md`, `RESULTS.md`; notebooks 06 (`miguel`), 07, 08 and 11; `cluster_comparison/MORNING.md`, `COMPARISON.md` and `README.md` on `luis-cluster-comparison`; `stardist_lymphocytes/` on `luis-stardist-lymphocytes`.
- Midnight-12k model card: <https://huggingface.co/kaiko-ai/midnight>
- Karasikov et al. Training state-of-the-art pathology foundation models with orders of magnitude less data. 2025. <https://arxiv.org/abs/2504.05186>
- UNI licence (CC-BY-NC-ND 4.0): <https://huggingface.co/MahmoodLab/UNI2-h/blob/main/README.md>, <https://github.com/mahmoodlab/UNI>
- Licences of the other encoders: Hugging Face model metadata of `owkin/phikon`, `bioptimus/H-optimus-0`, `histai/hibou-b`, `paige-ai/Virchow2` and `1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms`, read on 28 November 2026.
