# Boundaries: rules every approach must follow

This document sets the limits within which every model, feature and experiment must stay. The aim is that what we report is real signal, not:
- a site or bag-size shortcut;
- information leaked from validation into training;
- the luck of picking the best of many noisy runs.

It takes the known ways ML studies go wrong with splitting and validation (section 9) and applies them to our data. Read `DATA.md` (what the data is) and `APPROACHES.md` (what we plan to build) first; this document does not repeat them.

- **Status: binding.** Every rule is a *must* unless it says *should*.
- If an approach has to break a rule, write down why in the experiment ledger (rule B6) and say it in the slides.
- The numbers in sections 1, 2 and 5 come from `scripts/boundary_checks.py` (about 10 s) and from the fold check in rule B3.

Contents
1. The unit of independence is the institution
2. Mirror the test situation: same institution, other organ
3. Everything that learns stays inside the fold
4. What a model may see
5. Proving the signal is not a shortcut
6. Overfitting with 48 positives
7. The test set
8. Checklist for every experiment
9. Sources

---

## 1. The unit of independence is the institution

**B1. Split by institution.** Never split by tile, by patient alone, or by `hospital_site`.
- *Why:*
  - Tiles of one patient are samples of one tumour on one slide. Putting tiles of the same subject in both training and validation inflated scores by up to 41%, even inside a repeated-CV design (Bussola et al.).
  - Patients from one TCGA site share a stain and scanner fingerprint that networks detect even after colour normalisation and augmentation. Validating on patients from sites seen in training gives optimistic, biased estimates (Howard et al. 2021).
  - With grouped data, the split must follow the dependence structure (Roberts et al. 2017). Here that structure is the institution, because sibling site codes behave like one batch (`DATA.md` section 6.1).
- *Check:* in every fold, `assert not set(groups[tr]) & set(groups[va])` with `groups = institution`.

**B2. A patient's tiles travel together, and tile-level numbers are never performance.**
- Tile labels are inherited from the patient, so a tile-level AUROC measures nothing we are scored on.
- Augmentation, mixup, contrastive pairs, hard-negative mining and cluster fitting use only the training patients of the current fold.

**B3. Keep the folds as they fall, and check that they are usable.**
- Measured with `StratifiedGroupKFold(5)` on institution, seeds 0–9:
  - every fold has 33–95 patients and **at least 6 positives**, so per-fold AUROC is defined;
  - the Indivumed fold always holds 95 patients and 16 positives.
- Do not move patients between folds to balance them; that would break B1.
- 8 of 21 training institutions have no MSIMUT patient. Per-institution AUROC is reported only where an institution has at least 3 positives (`APPROACHES.md` section 1.2).

---

## 2. Mirror the test situation: same institution, other organ

### 2.1 What the test set really is

Every test site code belongs to an institution that is in training, but **under its other organ**:

| Test code | Organ | Test patients | Training sibling | Sibling MSIMUT rate | Organ rate in training |
|---|---|---|---|---|---|
| CM (MSKCC) | colon | 31 | DC, rectum | 1 / 12 (8%) | 24.1% |
| A6 (Christiana) | colon | 26 | AF, rectum | 0 / 10 | 24.1% |
| F4 (Asterand) | colon | 15 | F5, rectum | 0 / 8 | 24.1% |
| AM (Cureline) | colon | 2 | EF, rectum | 0 / 1 | 24.1% |
| EI (Greater Poland) | rectum | 15 | D5, colon | 5 / 25 (20%) | 2.7% |
| CL (Harvard) | rectum | 3 | CK, colon | 5 / 13 (38%) | 2.7% |
| CI (Pittsburgh) | rectum | 2 | AZ, colon | 3 / 14 (21%) | 2.7% |
| 3L (Albert Einstein) | colon | 1 | – | – | – |

**The failure mode institution-grouped CV cannot see.** B1 never scores a model on an institution it has trained on, so it cannot show *institution memory*: a model learning "this institution's look → its training MSI rate". On the test set, that rate comes from the other organ and points the wrong way for **94 of 95 patients**:
- 74 colon test patients would be pulled down, because their rectal siblings are MSS-rich.
- 20 rectal test patients would be pushed up, because their colon siblings are MSI-rich.

Institution memory therefore blurs exactly the colon/rectum split that carries most of the prevalence difference, and pooled test AUROC would suffer.

### 2.2 The sibling check

**B4. Every candidate representation and model passes the sibling check** (`sibling_check` in `scripts/boundary_checks.py`).

How it works:
1. Hold out the 5 colon codes whose rectal sibling is in training: AA, G4, AD, DM and CA (114 patients, 27 MSIMUT).
2. Compare their mean score in two settings:
   - siblings left out of training (AG, G5, AH, DY, DT: 43 patients, 1 MSIMUT);
   - siblings kept, with the same number of positives and negatives removed at random from the other patients, 200 draws.

   Training size and class balance are identical in both settings, so a shift can only come from the siblings.
3. Run a control: hold out colon codes of institutions with no other code in training (D5, CK, AZ) and swap the same siblings in and out.
4. **Flag** the model if |z| ≥ 2 in either run. Scores must be on a logit or decision scale.
5. **Freeze tuned hyperparameters.** For a model that tunes inside `fit_predict`, run the check with the hyperparameters frozen at the values chosen on all training patients, which is the model we would submit (`frozen=` in `harness.evaluate`). Re-tuning in each draw flips the hyperparameters, and the extra spread hides the shift. The Phikon probe reads z −0.2 when re-tuned and **−7.5** when frozen (`RESULTS.md` section 4).

Result on a colour-only reference model (logistic regression on the 8 per-patient colour and sharpness means):

| Features | Sibling codes: shift (z) | Unrelated codes: shift (z) | Institution-grouped CV AUROC |
|---|---|---|---|
| Colour + sharpness | **−0.20 logit (−3.8)** | **+0.19 logit (+3.8)** | 0.54 |
| Pure noise (control) | +0.02 (+0.3) | +0.00 (+0.0) | 0.50 |

How to read the result:
- With the MSS-rich rectal siblings in training, the colour model scores those institutions' colon patients lower and other institutions' patients higher. In other words, it has learned the institutions' look.
- Its grouped-CV AUROC gives no hint of this. That is why B4 exists alongside the leakage meter.
- **Limitation:** the reverse direction (rectal test codes with colon siblings) cannot be tested, because training holds only 2 rectal MSIMUT patients.

---

## 3. Everything that learns stays inside the fold

**B5. Fit every data-dependent step on the training patients of the fold only.** In our plans, "learning" hides in these places:

| Step | Where it appears in `APPROACHES.md` |
|---|---|
| Scaling, PCA, whitening | D3 |
| k-means phenotype clusters | E3 |
| Stain reference tile or normalisation target | A2 |
| ComBat or per-site standardisation | A4 |
| Site-direction removal (LDA on **MSS patients**: this uses labels) | A5 |
| Feature selection, including dropping features "that did not help" | C, D |
| Hyperparameters: C, k, PCA dimensions, pooling rule, gate thresholds tuned on AUROC | E1, B1 |
| Early stopping and epoch choice: use an inner split of the training fold, never the outer validation fold | E4 |
| Ensemble weights, calibration, choice of seed | – |

*Why:*
- Selecting genes before cross-validating gave near-zero error estimates (Ambroise & McLachlan 2002).
- Tuning on the CV error gave near-zero error even when the classes did not differ at all (Varma & Simon 2006).
- Regressing out a confound on the whole dataset biased results, sometimes below chance; doing it inside each fold fixed this (Snoek et al. 2019).
- Leakage of these kinds has been documented in at least 294 papers across 17 fields (Kapoor & Narayanan 2023).

*Check:* the global permutation control (B13a) catches most violations.

**B6. Model selection gets its own loop, and every attempt is logged.**
- A CV score used to *pick* a configuration is no longer an unbiased estimate of that configuration. With a CV standard error of about 0.04:
  - the best of 20 independent configurations beats its true AUROC by about 0.075 on average (the expected maximum of 20 standard normals is 1.87 SE);
  - correlated configurations inflate less, but the bias is always upward.
- Rules:
  1. Keep an **experiment ledger**: `results/experiments.csv`, which `harness.evaluate` appends to (`scripts/harness.py`). Log every configuration run with its CV result, not only the winners. That count goes on the slides.
  2. The number we present for the final pipeline comes from **nested CV**: an inner institution-grouped CV chooses the configuration inside each outer training fold (Varma & Simon 2006).
  3. Where nested CV is too expensive, write "selected on the same CV" next to the number.

**B7. Fix feature lists from biology, not from label exploration.**
- `DATA.md` section 7.2 already computed label AUROCs for colour statistics on all 265 training patients. A feature chosen *because* it looked good there carries that selection into every later CV score.
- Example: colour statistics reached single-statistic AUROCs up to 0.60 in that exploration. As a model under institution-grouped CV, all 8 together reach **0.54**, inside the band that label-permuted runs reach (95th percentile 0.585).
- Rules:
  - Candidate features come from the hallmark table (`DATA.md` section 8.3).
  - Enter each one in the ledger, with its reason, *before* computing its label association.
  - Any data-driven selection runs inside the folds (B5).

**B8. Label-free steps that use test images must be mirrored in CV.**
- Fitting on unlabelled tiles (PCA, k-means, stain statistics, site standardisation) may include test tiles in the final pipeline only if each CV fold does the same with its own validation tiles. "The same" means training plus validation tiles for that fold, never all training patients plus test at once.
- Tiny test sites (CL, AM, CI and 3L, with 1–3 patients each) give unreliable site statistics. Use shrinkage or skip them (`APPROACHES.md` A4).
- Known case: `colour_flag` in `derived/tiles.csv` uses a median and MAD over all 17,283 tiles, test included. It is label-free and barely depends on any one fold, so it is acceptable as a gate. Declare it anyway.

---

## 4. What a model may see

**B9. Image-derived inputs only.**
- The model must not receive:
  - `patient_id`, `hospital_site`, `institution` or `tcga_project`;
  - the image file name, tile number or tile order;
  - `n_tiles` or any other count.
- *Why:* these encode site, organ (24.1% vs 2.7% MSIMUT) or bag size (`DATA.md` section 5).
- A location prior is a separate, clearly labelled analysis (`APPROACHES.md` section 4.1) and never enters an "image-only" number.

**B10. Bags are unordered sets of varying size.**
- Every MSIMUT patient has 50 tiles; every smaller bag is MSS (`DATA.md` section 5).
- Pooling must not depend on bag size. Means, fractions, medians and normalised (softmax) attention are fine. Max, top-k, high quantiles, range and sums grow with bag size; use them only on bags subsampled to a fixed size.
- Never take "the first k tiles", as the baseline does: we do not know what the tile order means. Subsample at random with a fixed seed.
- Gating changes bag sizes. After a gate, describe a patient by *fractions* of kept tiles; "tiles kept" is a count.
- *Check:* the bag-size check of the leakage meter (`APPROACHES.md` section 1.2, item 4c).

**B11. External models and data must never have seen TCGA labels tied to MSI.**

| Status | Examples |
|---|---|
| Allowed | ImageNet weights. The NCT-CRC-HE-100K tissue classifier (non-TCGA patients). UNI (pretraining excludes TCGA). |
| Allowed, but declare it | Self-supervised models pretrained on TCGA images without labels, such as Phikon. They have seen our test images. Labelled cohorts without TCGA patients, under the conditions below. |
| Banned | Any model trained or fine-tuned on TCGA labels for MSI, MMR, TMB or hypermutation, BRAF, MLH1 methylation or consensus molecular subtype (CMS1 is the MSI-immune subtype). Kather's MSI models. Public MSI or MMR labels of TCGA patients, from any source (B22). |

For each external model, record in the ledger: its training data, whether TCGA was included, and whether labels were used. This is a light version of Kapoor & Narayanan's "model info sheet".

**Labelled cohorts without TCGA patients**, such as SurGen (`external/README.md`), may be used once the organisers agree, under these conditions:
- **No TCGA patients.** Record how the cohort's independence from TCGA is known.
- **Comparable specimens.** Use FFPE primary tumours only, as in TCGA-CRC-DX. Frozen sections (the public CPTAC-COAD slides) and metastases are a different domain. Record how the label was measured (MMR immunohistochemistry, PCR or sequencing): TCGA's `MSIMUT` also counts hypermutated tumours.
- **The challenge's tiling, as far as we know it,** fixed before any label is looked at: about 1.1 µm/px, 224 px, Macenko normalisation to a reference tile from our training data, tumour tiles only, and at most 50 random tiles per patient from a fixed seed.
- **One role per patient.**
  - As *external validation*, the locked pipeline scores those patients once, as in B20.
  - As *extra training data*, those patients join every training fold as their own institution group and never enter a validation fold. Out-of-fold AUROC, the leakage meter and the sibling check then still describe TCGA patients only.
  - To do both, split the cohort by patient before the first run.
- Every run with external data counts towards B6. Its ledger notes name the cohort, the label's definition and the role.

---

## 5. Proving the signal is not a shortcut

A shortcut is a decision rule that scores well on the benchmark but fails when conditions change (Geirhos et al. 2020). In TCGA histology, the site is learnable from almost anything:
- networks identify the submitting site after normalisation and augmentation (Howard et al. 2021);
- deep features predict the acquisition site with 70% (DenseNet121) and over 86% (KimiaNet) accuracy across more than 140 TCGA institutions (Dehkharghanian et al. 2023);
- slide origin was learned with 100% accuracy in a five-institute melanoma set (Schmitt et al. 2021);
- pathology foundation-model embeddings encode the medical centre linearly, and stain normalisation does not remove it (Kömen et al. 2024; de Jong et al. 2025).

When prevalence differs by site, recognising the site alone can look like skill. In chest X-rays, sorting images by hospital alone gave an AUROC of 0.861 for pneumonia (Zech et al. 2018). In our data, simple colour statistics identify the institution at 3.5× chance (`DATA.md` section 7.1).

**B12. Run the leakage meter and the sibling check on every representation and every set of scores.** This is not optional: `APPROACHES.md` section 1.2, item 4, plus B4. Run it on the features or embeddings (can they predict institution?) and on the out-of-fold scores (do they differ by institution within MSS patients?).

**B13. Run negative controls for the final pipeline and for anything we present.** Use `permutation_null` with at least 50 permutations, and permute labels around the *whole* pipeline, including selection.

| Control | What a pass looks like | Colour-only reference model |
|---|---|---|
| (a) Global permutation | The real AUROC exceeds the 95th percentile of permuted runs. Permuted runs themselves should centre near 0.5; if they do not, the pipeline leaks. | Real 0.538; permuted mean 0.490, 95th percentile 0.585. **No evidence of signal.** |
| (b) Within-institution permutation, which keeps each institution's MSI rate | Permuted runs centre near 0.5. A clearly higher centre means the pipeline learns an institution-level rate that transfers to unseen institutions, e.g. "pale-hematoxylin sites are MSI-rich" (`DATA.md` section 7.2). | Mean 0.489. No transfer to unseen institutions; this model's shortcut is institution *memory* (B4), which grouped CV cannot see. |

See Ojala & Garriga 2010 for the permutation test.

**B14. Confound removal is fitted inside the fold and then re-checked.**
- ComBat, per-site standardisation, LDA projection and DANN (A4, A5) are fitted on the training fold only (Snoek et al. 2019).
- Linear removal does not stop a non-linear model from recovering the site. After removal, re-run B12 and B4.

**B15. The signal must hold within strata.**
- Report colon-only AUROC and per-institution AUROC (`APPROACHES.md` section 1.2). A gain that disappears in colon-only patients is rectal-site recognition.
- Coefficient signs must agree with biology (`APPROACHES.md` F).

---

## 6. Overfitting with 48 positives

**B16. Respect the capacity budget.**
- Required sample size depends on events per candidate parameter and on the shrinkage the model will need; the "10 events per variable" rule is only a crude floor (Riley et al. 2020). With 48 events:
  - **unpenalised models: about 5 parameters at most;**
  - anything larger must be penalised or regularised, with the strength tuned in inner CV (B6);
  - at most 20–30 candidate patient-level features (`APPROACHES.md` C).
- Deep heads such as ABMIL follow `APPROACHES.md` E4: small, with dropout and weight decay, early-stopped on an inner fold, and averaged over at least 5 seeds.
- Log training AUROC next to validation AUROC. A training AUROC near 1 with a validation AUROC near chance means memorisation.

**B17. Know the noise floor.**
- Standard errors are about 0.04 for the CV AUROC and about 0.07 for the test AUROC (`DATA.md` section 9).
- Small samples give large CV error bars, and the spread across folds underestimates them (Varoquaux 2018). Report the patient-bootstrap CI of the pooled out-of-fold scores (`APPROACHES.md` section 1.1), never the fold standard deviation.
- *Should:* also give the spread of per-institution AUROCs, because the patient bootstrap ignores clustering by institution.
- In our setup, label-permuted runs reach AUROCs up to about 0.6 (95th percentile 0.585–0.615). **A CV AUROC below about 0.6 is not, on its own, evidence of signal.**
- Differences below 0.05 are ties. Compare methods paired on the same folds (`APPROACHES.md` section 1.3).
- Report the mean over seeds, never the best seed.

**B18. Report pooled and per-fold AUROC.**
- Pooled out-of-fold AUROC is primary, because it mirrors how the test set is scored.
- Also report the mean per-fold AUROC; every fold has at least 6 positives (B3).
- Papers and software compute cross-validated AUROC in incompatible ways (Forman & Scholz 2010). Pooling is biased downward when fold models score on different scales (Montoya Perez et al. 2018).
- A large gap between the two means the fold models do not share a score scale. That matters, because one model must rank patients across 8 test sites.

---

## 7. The test set

**B19. Pre-specify the final analysis.**
- Write down before the final run:
  - the pipeline;
  - the primary metric (pooled image-only AUROC);
  - which checks must pass (B4, B12, B13, B15).
- Few published deep-learning cancer studies define their primary analysis in advance (Kleppe et al. 2021).

**B20. Predict the test set once.**
- Use the locked pipeline, retrained on all 265 training patients with the settings CV chose.
- Do not iterate on test feedback. If any leaderboard exists, every look at it is a model selection on 95 patients with a standard error of about 0.07.

**B21. Look at test scores, but do not adjust them.**
- Label-free inspection of test scores by site is allowed as a sanity check. For example, high scores across EI would be consistent with institution memory (section 2.1).
- Shifting scores by site or organ is the location prior, a separately labelled analysis (`APPROACHES.md` section 4.1).

**B22. Never look up public labels** for test patients (`DATA.md` section 9, item 8; `APPROACHES.md` section 6).

---

## 8. Checklist for every experiment

Every ledger entry answers these. Anything presented must answer all of them.

| Question | Rule |
|---|---|
| Was CV grouped by institution, with the no-overlap assertion passing? | B1, B3 |
| Which steps learn from data, and is each fitted inside the fold? | B5, B14 |
| How many configurations were tried? Is the reported number nested, or flagged as "selected on the same CV"? | B6 |
| Were the features listed before their label association was looked at? | B7 |
| Does any step use test images? Is it mirrored in CV? | B8 |
| Are the inputs image-only, with no counts and size-invariant pooling? | B9, B10 |
| Are external models and data declared, with no TCGA MSI-related labels? For a labelled external cohort: which role, and are its specimens and labels comparable? | B11 |
| Leakage meter and sibling check: pass or flag? | B4, B12 |
| Permutation controls (for the final pipeline and anything presented)? | B13 |
| Colon-only and per-institution AUROC? | B15 |
| Parameter count vs 48 events; train vs validation AUROC? | B16 |
| Mean over seeds, bootstrap CI, pooled and per-fold AUROC? | B17, B18 |

---

## 9. Sources

Splitting, leakage and model selection:
- Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 2023. <https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/>
- Bussola N et al. AI slipping on tiles: data leakage in digital pathology. ICPR Workshops 2021. <https://arxiv.org/abs/1909.06539>
- Roberts DR et al. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography* 2017. <https://doi.org/10.1111/ecog.02881>
- Ambroise C, McLachlan GJ. Selection bias in gene extraction on the basis of microarray gene-expression data. *PNAS* 2002. <https://pmc.ncbi.nlm.nih.gov/articles/PMC124442/>
- Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 2006. <https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/>
- Snoek L, Miletić S, Scholte HS. How to control for confounds in decoding analyses of neuroimaging data. *NeuroImage* 2019. <https://doi.org/10.1016/j.neuroimage.2018.09.074>
- Varoquaux G. Cross-validation failure: small sample sizes lead to large error bars. *NeuroImage* 2018. <https://arxiv.org/abs/1706.07581>
- Forman G, Scholz M. Apples-to-apples in cross-validation studies: pitfalls in classifier performance measurement. *SIGKDD Explorations* 2010. <https://doi.org/10.1145/1882471.1882479>
- Montoya Perez I et al. Tournament leave-pair-out cross-validation for receiver operating characteristic analysis. 2018. <https://arxiv.org/abs/1801.09386>
- Ojala M, Garriga GC. Permutation tests for studying classifier performance. *JMLR* 2010. <https://www.jmlr.org/papers/v11/ojala10a.html>
- Riley RD et al. Calculating the sample size required for developing a clinical prediction model. *BMJ* 2020;368:m441.
- Kleppe A et al. Designing deep learning studies in cancer diagnostics. *Nat Rev Cancer* 2021. <https://www.nature.com/articles/s41568-020-00327-9>

Site signatures and shortcuts in pathology:
- Howard FM et al. The impact of site-specific digital histology signatures on deep learning model accuracy and bias. *Nat Commun* 2021. <https://pmc.ncbi.nlm.nih.gov/articles/PMC8292530/>
- Dehkharghanian T et al. Biased data, biased AI: deep networks predict the acquisition site of TCGA images. *Diagn Pathol* 2023. <https://pmc.ncbi.nlm.nih.gov/articles/PMC10189924/>
- Schmitt M et al. Hidden variables in deep learning digital pathology and their potential to cause batch effects. *J Med Internet Res* 2021. <https://pmc.ncbi.nlm.nih.gov/articles/PMC7886613/>
- Kömen J et al. Do histopathological foundation models eliminate batch effects? A comparative study. 2024. <https://arxiv.org/abs/2411.05489>
- de Jong ED et al. Current pathology foundation models are unrobust to medical center differences. 2025. <https://arxiv.org/abs/2501.18055>
- Zech JR et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLoS Med* 2018. <https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764/>
- Geirhos R et al. Shortcut learning in deep neural networks. *Nat Mach Intell* 2020. <https://arxiv.org/abs/2004.07780>
