# Results so far

This document collects what we have measured. `APPROACHES.md` holds the plan and explains each check; `BOUNDARIES.md` sets the rules. Every number here comes from the validation harness (`scripts/harness.py`), and every run is logged in `results/experiments.csv`.

Contents
1. Summary
2. Phase 1: the organisers' baseline
3. Phase 2: tile gate and tissue composition
4. Phase 4: linear probes on frozen embeddings
5. Encoder runtimes
6. Location prior (separate analysis, not image-only)
7. Less white space
8. Stain test-time augmentation and aggregation beyond the mean (WP2 step 4, WP5)

---

## 1. Summary

Institution-grouped CV, 5 seeds, 50 + 50 permutations. The sibling check (`BOUNDARIES.md` B4) is given as the score shift in units of the model's own out-of-fold score SD, with z in brackets; |z| ≥ 2 raises the `sibling` flag. The scaled shift compares models; z also depends on how much a model varies between draws.

| Experiment | What | AUROC (95% CI) | Colon only | Sibling shift (z) | Control shift (z) | Flags |
|---|---|---|---|---|---|---|
| `baseline_rf_q75` | Organisers' baseline as shipped | 0.562 (0.48–0.64) | 0.532 | **−0.88** (−10.4) | +0.55 (+3.8) | `sibling` |
| `baseline_rf_q75_nocolour` | Baseline without its 2 colour features | 0.486 (0.40–0.57) | 0.497 | −0.31 (−3.1) | +0.21 (+1.2) | `sibling`, `no-signal` |
| `tissue_lym_muc_deb` | Lymphocyte, mucin and debris shares from the Kather-100K classifier | 0.589 (0.50–0.69) | 0.569 | **+0.53** (+48.2) | +0.04 (+4.0) | `sibling` |
| `probe_phikon` | Mean Phikon embedding, tuned logistic regression | **0.784** (0.72–0.86) | 0.788 | −0.21 (−7.5) | +0.21 (+3.8) | `sibling` |
| `probe_resnet50` | Mean ImageNet ResNet50 embedding, tuned logistic regression | 0.734 (0.66–0.82) | 0.732 | −0.00 (−0.0) | +0.04 (+0.7) | none |
| `wp2_phikon_hedtta` | `probe_phikon` on embeddings averaged over 4 HED-jittered copies per tile (section 8) | 0.777 (0.69–0.86) | 0.792 | −0.15 (−9.1) | +0.13 (+4.0) | `sibling` |
| `wp5_phenotypes_k8` | Shares of each patient's tiles in 8 k-means clusters of Phikon embeddings (section 8) | 0.597 (0.49–0.69) | 0.594 | −0.00 (−2.9) | +0.00 (+1.6) | `sibling` (z only) |
| `wp5_abmil_phikon` | Gated attention-MIL on Phikon tile embeddings (section 8) | 0.800 (0.73–0.88) | 0.802 | −0.24 (−7.1) | +0.17 (+2.4) | `sibling` |

Separate analysis, **not image-only** (section 6; `BOUNDARIES.md` B15): the same image models plus a fixed colon/rectum offset.

| Experiment | What | AUROC (95% CI) | Colon only | Sibling shift (z) | Control shift (z) | Flags |
|---|---|---|---|---|---|---|
| `locprior_phikon` | `probe_phikon` + location prior | 0.828 (0.77–0.90) | 0.788 | −0.12 (−7.5) | +0.12 (+3.8) | `sibling` |
| `locprior_glmm` | `wp7_glmm` (Phikon, institution random intercept) + location prior | **0.834** (0.77–0.90) | 0.800 | −0.05 (−1.3) | +0.15 (+3.3) | `sibling` (control) |

What we know so far:
- **Frozen embeddings carry real MSI signal.** Phikon reaches 0.78 and an ImageNet ResNet50 0.73, both far above the baseline (paired differences +0.22 and +0.17), in colon patients alone and inside every institution.
- **Institution memory is the main risk.** Grouped CV would have passed every model here. The sibling check flags all of them except the ResNet50: the baseline most (0.88 score SD), then the composition model (0.53) and Phikon (0.21). On the test set, where each site's training sibling is the other organ, that pushes scores the wrong way (`BOUNDARIES.md` section 2.1).
- **Best so far: a tie** between Phikon (higher AUROC, moderate institution memory) and ResNet50 (no measurable institution memory); Phikon minus ResNet50 is +0.049, paired 95% CI −0.010 to +0.109.

---

## 2. Phase 1: the organisers' baseline

The organisers' Python baseline, re-scored in `notebooks/02_baseline.ipynb`. The re-implementation reproduces the original script's 95 test predictions exactly.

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
| (d) Sibling check: shift in score SD, z (control) | **−0.88, z −10.4** (+0.55, z +3.8) | **−0.31, z −3.1** (+0.21, z +1.2) |
| Permuted runs: global mean, 95th percentile / within-institution mean | 0.471, 0.538 / 0.501 | 0.472, 0.537 / 0.461 |
| Flags | `sibling` | `sibling`, `no-signal` |
| Runtime (NucBox) | features 2.0 ms per tile on 16 threads; one fit 0.6 s | same |

The paired difference (as shipped minus without colour) is +0.076, 95% CI −0.027 to +0.187.

What this means:
- **The baseline barely beats chance, and only through its colour features.** Its AUROC of 0.56 is just above the permutation null's 95th percentile (0.54); colon-only it is 0.53. Without the colour features it is at chance. The paired difference is not significant, but it points the way `DATA.md` section 7.2 predicts.
- **It memorises institutions.** Its sibling shift is 0.88 of its own score SD (z −10.4), against 0.20 for the colour-only reference model (z −3.8). Even the nuclear features alone fail (0.31, z −3.1), because thresholding B − R tracks the stain.
- **It memorises tiles:** training AUROC 1.0 against 0.56 out of fold (B16).
- **No sign that it uses the bag-size leak.** Cutting every bag to 20 tiles changes the AUROC by −0.03 and −0.01; with pure-noise features, that change has an SD of about 0.07. The low full-vs-small AUROC (0.34) is a site effect: 10 of the 27 small bags come from Greater Poland, whose MSS patients score high. Always read that number next to the per-institution results.
- **Greater Poland is ranked backwards** (0.40 and 0.32). It is the sibling of test site EI, so it is a first case for the failure-mode analysis.
- For comparison, the colour-only reference model scores 0.39 on institution predictability, ε² 0.51 on Kruskal–Wallis, and −0.20 / +0.19 score SD (z −3.8 / +3.8) on the sibling check (`python scripts/harness.py`).

---

## 3. Phase 2: tile gate and tissue composition

Notebook: `notebooks/03_tissue_composition.ipynb`, after `scripts/embed_tiles.py kather100k` has cached the classifier's outputs.

### 3.1 The rule gate (B1)

Drops tiles that are more than 50% background or a colour-normalisation failure: 124 tiles from 76 patients; every patient keeps at least 6 tiles. There is no sharpness rule, because sharpness is the most site-dependent statistic we measured (`DATA.md` section 7.1), so it would gate by site. The gate is the `gate` column of `derived/tile_tissue.csv`.

### 3.2 The tissue classifier is right on its own data

TIAToolbox's `resnet18-kather100k`, a ResNet18 trained on NCT-CRC-HE-100K (non-TCGA patients, tissue-type labels only), loaded into torchvision without installing TIAToolbox.

On the public CRC-VAL-HE-7K set (`embed_tiles.py kather100k --check`):
- **Accuracy 0.78 overall, and 0.88 on the 8 tissue classes.** The background class fails because CRC-VAL's background patches are grey glass with specks, which the model calls debris. Blank images do go to background.
- Input scaling and class order are verified: RGB in [0, 1] is clearly best (ImageNet normalisation or BGR score 0.27–0.40), and every class except background sits on the diagonal.
- **The confusion that matters for us:** dense lymphocyte sheets are called debris 29% of the time. Lymphocytes and necrosis are hallmarks with opposite expected signs.
- CRC-VAL-HE-7K file names carry a "TCGA" prefix. We use it only to check a tissue classifier, and tissue-type labels are not MSI-related (B11).

### 3.3 It does not transfer to our tiles

*Figure 7 shows event tiles, so it is not published. Rebuild it locally with `notebooks/03_tissue_composition.ipynb` after copying the data (docs/SETUP.md, "Getting the data").*

*Figure 7. Ten random tiles per class called by the classifier on our tiles. Only the tumour and normal-mucosa calls look right.*

- **"Debris" (21% of tiles)** is mostly tumour and stroma; **"mucin" (12%)** is violet-stained tumour glands; **"lymphocytes"** are mostly solid tumour sheets; "muscle" and "background" calls are normal mucosa and stroma.
- **The calls follow the stain, not the tissue.** The classifier calls 34–48% of Indivumed's tiles mucin (AG 48%, AA 34%), against at most 8% at every other institution and at most 4% at every test site. Michigan's two codes come next, at 6–8%: sibling codes tend to move together.
- Likely cause: Macenko normalisation leaves institution-specific colour behind (`DATA.md` section 7.1), and a ResNet18 trained on one dataset without stain augmentation is sensitive to it.
- A second likely cause, found later: the classifier was trained at 0.5 µm/px, but our tiles are about 1.1 µm/px (`DATA.md` section 3.2), so it saw them at 2.3× too low a magnification. At that scale tumour nuclei are lymphocyte-sized, which fits its calling solid tumour sheets "lymphocytes".

### 3.4 The composition model

Per patient, the mean probability of lymphocytes, mucin and debris over gated tiles (features fixed from the hallmark table before looking at the labels, B7), in a logistic regression (`tissue_lym_muc_deb`):

| Check | Result |
|---|---|
| Pooled OOF AUROC (95% CI) / colon only / training | 0.589 (0.50–0.69) / 0.569 / 0.624 |
| Per institution: Indivumed, Greater Poland, Roswell Park, IGC, Pittsburgh, Harvard | 0.59, 0.48, 0.67, 0.62, 0.64, 0.67 |
| (a) Institution predictability / (b) Kruskal–Wallis ε² | 0.15 / 0.50 (p 8e-17) |
| (c) AUROC with bags cut to 20 tiles | 0.571 |
| (d) Sibling check: shift in score SD, z (control) | **+0.53, z +48.2** (+0.04, z +4.0): keeping Indivumed's rectal code in training moves its colon patients' scores up by 2.0 logits |
| Permuted runs: global mean, 95th percentile | 0.484, 0.559 |
| Coefficients (log-odds per SD), expected sign | lymphocytes **+0.50** (+), mucin −0.09 (+), debris +0.28 (−) |

What this means:
- The model beats the permutation null, and the lymphocyte coefficient has the sign biology predicts. But its features largely measure Indivumed's stain, so its scores depend on which institutions are in training. That is exactly the failure the sibling check exists for.
- Debris carries the "wrong" sign, which fits the classifier calling dense lymphocytes debris.
- **Decision:** do not use this classifier's composition as features, nor as a tumour gate. As a gate it would drop the third of all tiles it calls debris or mucin, which in Figure 7 are mostly tumour, and it would drop more at some institutions than others. The rule gate (3.1) stays.
- Ways to get a trustworthy tissue map, still to try:
  - the same classifier at matched scale: classify 224 px crops of our tiles upsampled 2.3× (`APPROACHES.md` B2);
  - a tissue probe on Phikon embeddings, trained on the labelled Kather tiles at matched scale and spot-checked on our tiles the same way;
  - re-normalising our tiles to the Kather colour target before classifying (A2);
  - zero-shot concept scores (D4).

---

## 4. Phase 4: linear probes on frozen embeddings

Notebook: `notebooks/04_embedding_probes.ipynb`, after `scripts/embed_tiles.py phikon` and `resnet50` have cached the embeddings.

One configuration per encoder, fixed before looking at any result:
- per patient, the mean embedding of its rule-gated tiles, standardised;
- a class-balanced L2 logistic regression whose strength C is chosen inside each training fold by a 4-fold institution-grouped CV (`harness.tuned_logreg`; B6, B16);
- no PCA, and no tumour gate (section 3);
- the sibling check runs with C frozen at the value chosen on all training patients (`BOUNDARIES.md` B4, step 5): 0.001 for Phikon, and 1, the top of the grid, for ResNet50.

| | Phikon (pathology, self-supervised on TCGA) | ResNet50 (ImageNet) |
|---|---|---|
| Pooled OOF AUROC (95% CI) | **0.784** (0.72–0.86) | 0.734 (0.66–0.82) |
| SD over seeds | 0.008 | 0.016 |
| Colon only / mean per fold / training | 0.788 / 0.820 / 0.938 | 0.732 / 0.778 / 1.000 |
| Per institution: Indivumed, Greater Poland, Roswell Park, IGC, Pittsburgh, Harvard | 0.82, 0.75, 0.83, 0.80, 0.89, 0.84 | 0.74, 0.66, 0.89, 0.76, 0.81, 0.73 |
| (a) Institution predictability (chance 0.09) | **0.81** | 0.55 |
| (b) MSS scores across institutions (Kruskal–Wallis) | H 86, p 3e-13, ε² 0.41 | H 55, p 2e-7, ε² 0.26 |
| (c) Full vs small bags, MSS only / AUROC with bags cut to 20 tiles | 0.34 / 0.739 | 0.44 / 0.748 |
| (d) Sibling check: shift in score SD, z (control) | **−0.21, z −7.5** (+0.21, z +3.8) | −0.00, z −0.0 (+0.04, z +0.7) |
| Permuted runs: global mean, 95th percentile / within-institution mean | 0.506, 0.599 / 0.488 | 0.504, 0.598 / 0.500 |
| Flags | `sibling` | none |
| Paired difference vs the baseline (95% CI) | +0.221 (+0.139 to +0.321) | +0.172 (+0.091 to +0.267) |

Phikon minus ResNet50: +0.049, paired 95% CI −0.010 to +0.109, which is a tie (`APPROACHES.md` section 1.3).

What this means:
- **The signal is real.** Both probes beat the permutation null (95th percentile 0.60) by a wide margin. They hold inside every institution (0.66–0.89) and in colon patients alone. Ranking patients *within* one institution cannot come from recognising the institution, so this is the strongest evidence that the probes read morphology.
- **Phikon also knows the hospital.** Its mean embeddings identify the institution at 0.81 balanced accuracy (raw colour statistics: 0.32), as the literature warned (`BOUNDARIES.md` section 5). Its sibling shift (0.21 score SD) matches the colour-only model's (0.20). On the test set that pulls the colon sites down; by the same logic it pushes the rectal sites up, a direction we cannot test.
- **ImageNet features come close, without measurable institution memory** (0.00 and 0.04 score SD), so pathology pretraining has not yet shown a clear gain. Two caveats: this model is barely regularised (C at the top of the grid, training AUROC 1.0), and its draws vary 14× more than Phikon's, so its z-test has little power. Read the scaled shift, not z.
- **No sign of the bag-size leak.** Cutting every bag to 20 tiles changes the AUROC by −0.045 (Phikon) and +0.014 (ResNet50), within noise for a mean over fewer tiles. The low full-vs-small AUROC among MSS patients is the same site effect as for every other model.
- Phikon was pretrained on TCGA images, including our test patients' slides, without labels: allowed, and declared (B11).
- **A first look inside** (notebook 04, section 4). The probe is linear, so a patient's score is the mean of its tiles' scores. In three example patients, solid sheets of poorly differentiated tumour cells score highest, both in an MSIMUT hit and in an MSS false alarm. A missed MSIMUT tumour from Indivumed is made of well-formed glands. Three examples, not yet a pattern.
- **A measurement lesson**, now `BOUNDARIES.md` B4 step 5. When C was re-tuned inside each sibling-check draw, Phikon looked clean (z −0.2), because C occasionally flips and the score scale jumps with it. With C frozen at the value we would submit, it is flagged (z −7.5). The harness now takes `frozen=` and reports the shift in score SD next to z.

Next for this arm:
- remove the institution directions from the Phikon embeddings inside each fold (A5: LDA on institution, fitted on MSS patients only), then re-run the sibling check;
- attention-MIL on the embeddings (E4), concept scores (D4), and stain-augmented embeddings (A3).

---

## 5. Encoder runtimes

Measured on the NucBox (Ryzen 7 8845HS, 16 threads, fp32, batch 32) for all 17,283 tiles (`scripts/embed_tiles.py`):

| Encoder | Output per tile | Tiles per second | ms per tile | All 17,283 tiles | Speed-up over the laptop |
|---|---|---|---|---|---|
| Kather-100K ResNet18 | 9 class probabilities | 101 | 9.9 | 2.9 min | – |
| Phikon (ViT-B/16) | 768 numbers | 13.3 | 75 | 22 min | 2.4× (laptop ViT-B: 5.6/s) |
| ImageNet ResNet50 | 2,048 numbers | about 40 | about 25 | about 7 min | 3.1× (laptop: 12.9/s) |
| Phikon, 4 HED-jittered copies | 768 numbers | 1.9 | 517 | 2 h 29 min | – (shared the CPU with a 2 h harness run; about 90 min alone) |

- The ResNet50 figure was measured on 64 tiles with the machine to itself. The full run shared the CPU with a probe and logged 15 tiles per second (19 min).
- Times include PNG decoding. 16 torch threads were about 10% faster than torch's default of 8.
- The probes themselves are cheap: one fit on all 265 patients takes 1–3 s, and a full harness evaluation about 7 min.

---

## 6. Location prior (separate analysis, not image-only)

Script: `scripts/location_prior.py glmm|phikon`. This uses metadata, so it is a separately labelled analysis (`BOUNDARIES.md` B15, `APPROACHES.md` section 4.1). The image-only numbers above stay the main result. Whether the submission may use it is still open: ask the organisers.

**Idea.** MSI is rare in rectal cancer: 2 of 74 rectal training patients (2.7%) against 46 of 191 in colon (24.1%). The site code gives the organ, so it is known for every test patient (75 colon, 20 rectal). AUROC has no threshold, so "a separate threshold for rectum" amounts to shifting every rectal score by one constant before the pooled ranking.

**Method, fixed before scoring.** The image model's score (a logit) plus, for rectal patients, the log odds ratio of MSI between rectum and colon in the training patients of the current fit:

`offset = logit(p_rectum) − logit(p_colon)`, with `p = (MSI + 0.5) / (patients + 1)`

- Nothing is tuned. Jeffreys smoothing keeps the offset finite in folds without a rectal MSI patient. On all 265 training patients it is −2.23 (unsmoothed −2.44).
- Separate models or thresholds per organ are not possible: 2 rectal positives cannot be fitted.
- In the harness, each bag carries one constant column that marks the organ. The wrapper strips it before the image model sees the bag, so subsampling, the sibling check and the permutation controls see the same model. With the same image model it reproduces the logged colon scores to 1e-6.

| | `locprior_phikon` | `locprior_glmm` |
|---|---|---|
| Image-only model, AUROC | `probe_phikon` 0.784 | `wp7_glmm` 0.791 |
| Pooled OOF AUROC with prior (95% CI) | 0.828 (0.77–0.90) | **0.834** (0.77–0.90) |
| Paired difference vs image-only (95% CI) | +0.044 (+0.002 to +0.077) | +0.043 (+0.005 to +0.076) |
| Colon only / mean per fold / training | 0.788 / 0.856 / 0.934 | 0.800 / 0.856 / 0.928 |
| Per institution: Indivumed, Greater Poland, Roswell Park, IGC, Pittsburgh, Harvard | 0.89, 0.75, 0.84, 0.91, 0.89, 0.84 | 0.88, 0.79, 0.83, 0.90, 0.86, 0.82 |
| (b) MSS scores across institutions, ε² (image-only) | 0.59 (0.41) | 0.53 (0.24) |
| (c) AUROC with bags cut to 20 tiles | 0.791 | 0.826 |
| (d) Sibling check: shift in score SD, z (control) | −0.12, z −7.5 (+0.12, z +3.8) | −0.05, z −1.3 (+0.15, z +3.3) |
| Permuted runs: global mean, 95th percentile | 0.504, 0.592 | 0.505, 0.598 |

`locprior_glmm` minus `locprior_phikon`: +0.006, paired 95% CI −0.009 to +0.015, a tie.

What this means:
- **The prior adds about +0.044 AUROC to both models.** The gain is below our 0.05 tie threshold, but the paired CI excludes zero for both, and it needs no tuning.
- **It works by ranking rectal MSS patients lower.** Their mean percentile among all scores falls from about 0.44 to 0.14. Colon-only AUROC is unchanged by construction.
- **It should help more on the test set than in CV.** The rectal test codes (EI, CL, CI) belong to institutions whose colon codes, with MSI rates of 20–38%, are in training. Institution memory would push those rectal patients up (`BOUNDARIES.md` section 2.1). The prior pushes them down.
- **The leakage meter reads differently here.** Per-institution AUROC and Kruskal–Wallis ε² rise because the offset falls on rectal site codes only, so institutions with rectal codes shift as a block. This is the intended organ effect, not new institution memory. The sibling check holds only colon codes out, so the offset does not touch it: the shifts in score units equal the image-only ones, and the score SD grows with the offset. The `sibling` flag on `locprior_glmm` comes from the control (z +3.3), as for `wp7_glmm`.
- **The rectal-only ranking is not informative.** With 2 rectal positives it is noise. It also moves slightly, because the offset differs between folds.
- **Limitation.** The training prevalence is a strong prior for 20 test patients. If a test rectal patient is MSI, the prior pushes it down as well. At 2.7% we expect about 0.5 of 20.

---

## 7. Less white space

Script: `scripts/white_space.py gate30|weighted glmm|phikon`.

**Question.** Near-white pixels (lumen, fat, empty glass; `background_frac`) carry no MSI signal: patient-level AUROC 0.52, colon only 0.46. But they differ between institutions: among MSS patients, Kruskal–Wallis ε² is 0.25 (p 5e-7), from 9% at MSKCC to 34% at Kansas. Does giving white space less weight lower Phikon's institution memory?

A ViT needs the whole tile, so the white pixels cannot be cut out of the cached embeddings. Two tile-level variants, fixed before scoring:
- **`gate30`:** stricter rule gate. Drop tiles with more than 30% near-white pixels, on top of B1 (> 50%). This keeps 86% of tiles, and every patient keeps at least 5. Above 30%, some patients drop to 2 tiles, and bag size would start to depend on the site.
- **`weighted`:** tile-weighted mean. Each tile counts with its tissue fraction, 1 − `background_frac`.

| | AUROC (95% CI) | Paired vs image model (95% CI) | Colon only | 20 tiles | (a) Inst. predictability | (b) KW ε² | Sibling shift (z) |
|---|---|---|---|---|---|---|---|
| `probe_phikon` (reference) | 0.784 (0.72–0.86) | – | 0.788 | 0.739 | 0.81 | 0.41 | −0.21 (−7.5) |
| `white_gate30_phikon` | 0.784 (0.72–0.86) | +0.001 (−0.016 to +0.010) | 0.788 | 0.745 | 0.83 | 0.41 | −0.18 (−6.8) |
| `white_weighted_phikon` | 0.780 (0.72–0.86) | −0.003 (−0.017 to +0.008) | 0.782 | 0.733 | 0.82 | 0.42 | −0.20 (−7.5) |
| `wp7_glmm` (reference) | 0.791 (0.72–0.87) | – | 0.800 | 0.782 | 0.81 | 0.24 | −0.09 (−1.3) |
| `white_gate30_glmm` | 0.790 (0.72–0.87) | −0.001 (−0.014 to +0.011) | 0.799 | 0.776 | 0.83 | 0.24 | −0.07 (−1.1) |
| `white_weighted_glmm` | 0.786 (0.72–0.86) | −0.005 (−0.012 to +0.011) | 0.793 | 0.777 | 0.82 | 0.29 | −0.09 (−1.3) |

All four keep the `sibling` flag; for the GLMM variants it comes from the control (z +3.1 to +3.3), as for `wp7_glmm`.

What this means:
- **No effect, in either direction.** AUROC, institution predictability, site effect and sibling shift stay where they were, to within about ±0.01 AUROC and a few hundredths of a score SD.
- **Phikon's institution memory does not come from the amount of white space.** It must sit in the tissue pixels themselves: stain, scanner and section thickness. White space is a site fingerprint in the raw statistics, but the embeddings hardly use it.
- **Decision:** keep the B1 gate (> 50%) and the plain mean. Pixel-level masking of white ViT patches (re-encoding with patch tokens) is not worth the re-encoding, given that the tile-level variants show nothing.

---

## 8. Stain test-time augmentation and aggregation beyond the mean (WP2 step 4, WP5)

Notebooks: `notebooks/06_new_encoders.ipynb` (after `scripts/embed_tiles.py phikon --hed-tta 4`) and `notebooks/09_aggregation.ipynb` (models in `scripts/mil.py`). Each configuration was fixed before its run. WP2's gated encoders (UNI, H0-mini, hibou-b) wait for Hugging Face access, so step 4 ran on Phikon, the plan's fallback.

- **`wp2_phikon_hedtta` (A3).** Each tile's Phikon embedding is averaged over 4 copies with random HED stain jitter (Tellez et al. 2019), then the `probe_phikon` recipe. The jitter strength is σ = 0.1, not their "light" 0.05: 0.05 moves a tile's mean colour by an SD of 0.015–0.02, half the spread of the institutions' mean colours (0.03–0.04), and averaging can only blur colour differences as wide as the jitter.
- **`wp5_phenotypes_k8` (E3).** k-means (k = 8) on the training fold's tile embeddings; each patient becomes its cluster shares; tuned logistic regression.
- **`wp5_abmil_phikon` (E4).** Gated attention-MIL: 64 hidden units, dropout 0.25, weight decay 1e-4, the mean of 5 initialisations, epochs (at most 30) by early stopping on an inner institution-grouped split. Before the logged run, the learning rate went from 1e-3 to 1e-4: on the inner split of one training fold, 1e-3 peaked at epoch 2 and then overfitted, while 1e-4 stayed flat from epoch 5 to 50. No outer-fold score had been computed.

| | AUROC (95% CI) | Paired vs `probe_phikon` (95% CI) | Colon only | 20 tiles | (a) Inst. predictability | (b) KW ε² | Sibling shift (z) | Control shift (z) | One CV |
|---|---|---|---|---|---|---|---|---|---|
| `probe_phikon` (reference) | 0.784 (0.72–0.86) | – | 0.788 | 0.739 | 0.81 | 0.41 | −0.21 (−7.5) | +0.21 (+3.8) | 23 s |
| `wp2_phikon_hedtta` | 0.777 (0.69–0.86) | −0.007 (−0.045 to +0.019) | 0.792 | 0.784 | 0.80 | 0.45 | −0.15 (−9.1) | +0.13 (+4.0) | 7 s |
| `wp5_phenotypes_k8` | 0.597 (0.49–0.69) | **−0.187** (−0.290 to −0.115) | 0.594 | 0.612 | (0.81) | 0.42 | −0.00 (−2.9) | +0.00 (+1.6) | 65 s |
| `wp5_abmil_phikon` | **0.800** (0.73–0.88) | +0.016 (−0.040 to +0.059) | 0.802 | 0.783 | (0.81) | 0.14 | −0.24 (−7.1) | +0.17 (+2.4) | 708 s |

Meter (a) reads the mean embeddings, so for the two WP5 models (in brackets) it describes Phikon, not the model. Permutation controls pass for all three (global means 0.50–0.51, within-institution means 0.49–0.52). The one-CV times of the WP5 models were measured while the HED encoding shared the CPU.

What this means:
- **Stain jitter does not remove Phikon's institution memory.** Institution predictability stays at 0.80 and the sibling check still flags it; the AUROC ties. With section 7, this rules out white space and stain colour as the carriers. Whatever Phikon recognises sits in tissue texture, sharpness or scanner cues. A3 costs 4 times the encoding for nothing and is dropped.
- **Aggregation beyond the mean does not help with 48 positives**, as WP5 expected. The cluster shares lose most of the signal. Attention-MIL ties the mean at 30 times the cost, keeps the same institution memory (−0.24 score SD) and reaches a training AUROC of 0.97. WP5 nominates no finalist; the mean-embedding probe stays.
- **The phenotypes' `sibling` flag is a technicality.** Their shift is −0.0007 score SD, far inside the candidate rule's ±0.10. C is tuned to its floor (1e-4), so scores barely move between draws and even that shift reaches z −2.9.
- **The clusters are readable** (notebook 09 montage; by eye, not a pathologist's reading). The most MSIMUT-leaning cluster is non-glandular (stroma, inflammatory cells, debris): 23% of an MSIMUT patient's tiles against 10% of an MSS patient's. Normal crypts and well-formed glands lean MSS. WP3 and WP4 can test this with numbers.
- **Leads for WP2 that need no login:**
  - Phikon at about 2× upsampling, since our tiles are about 1.1 µm/px and Phikon learned at 0.5 µm/px (`DATA.md` 3.2).
  - The open encoders on branch `luis-cluster-comparison` (kaiko ViT-B/8, Midnight). That branch's own pipeline reports 0.84 and 0.86; neither has run through this harness yet.
