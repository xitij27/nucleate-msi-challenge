# Dataset documentation: MSI from routine H&E (Imaging Track)

This document describes what data we have and where it comes from. It also covers how to read it and what can go wrong with it.

Every number here is produced by `scripts/data_overview.py`, which writes `derived/summary.json` and the figures in `docs/figures/`. Re-run the script if the data changes (section 3.4).

Contents
1. At a glance
2. Where the data comes from
3. Files, schema and derived tables
4. Integrity checks
5. Labels, patients and bags (including a label leak)
6. Hospitals, institutions and the train/test split
7. What the images look like
8. Biology primer
9. Pitfalls checklist
10. The provided baselines
11. Glossary
12. References

---

## 1. At a glance

| | Train | Test |
|---|---|---|
| Tiles | 12,690 | 4,593 |
| Patients (= prediction units) | 265 | 95 |
| MSIMUT / MSS patients | 48 / 217 (18.1% MSIMUT) | withheld |
| MSIMUT / MSS tiles | 2,400 / 10,290 (18.9% MSIMUT) | withheld |
| Hospital site codes (`hospital_site`) | 26 | 8, none shared with train |
| Institutions behind those codes | 21 | 8, of which **7 also contribute training patients** |
| Colon / rectum patients | 191 / 74 | 75 / 20 |
| Tiles per patient | median 50 (min 6) | median 50 (min 7) |

- **Task:** output one MSI probability per test patient (`patient_id,prob_msi`, 95 rows).
- **Primary metric:** patient-level AUROC pooled over all test patients. The organisers give two reference points: random = 0.50 and a GPU CNN = 0.69.
- **Judging:** biological soundness, rigour against data and hospital leakage, failure-mode interpretation, and clarity. A high score obtained through a site shortcut does not count.

---

## 2. Where the data comes from

**Source slides.** Diagnostic formalin-fixed, paraffin-embedded (FFPE) H&E whole-slide images of colorectal adenocarcinoma from The Cancer Genome Atlas. They come from the TCGA-COAD (colon) and TCGA-READ (rectum) projects. "DX" in the dataset name refers to these diagnostic slides.

**Tiling pipeline (Kather et al. 2019).** The tiles come from the public release "Histological images for MSI vs. MSS classification in gastrointestinal cancer, FFPE samples" (Zenodo, doi 10.5281/zenodo.2530835). That record describes these steps:

1. automatic detection of tumour regions;
2. tiling into 224 × 224 px patches at 0.5 µm/px (our tiles measure about 1.1 µm/px: section 3.2);
3. colour normalisation with the **Macenko** method;
4. assignment of each patient to **MSS** (microsatellite stable) or **MSIMUT** ("microsatellite instable or highly mutated");
5. patient-level randomisation into training and test sets (about 70/30). The **MSS tiles of the training set were randomly undersampled** to balance the classes.

The full CRC-DX release has 193,312 tiles. The training part has 46,704 MSIMUT and 46,704 MSS tiles; the test part has 29,335 MSIMUT and 70,569 MSS.

**This challenge's subset.** The challenge keeps at most 50 tiles per patient: 17,283 tiles from 360 patients. It splits train and test **by hospital site code**, so all patients from one site code fall on the same side. The tile numbering runs across train and test in patient-ID order (section 3.2). That suggests the organisers pooled the patients and then re-split them.

**The label is broader than MSI.** `MSIMUT` means "MSI *or highly mutated*". In TCGA colorectal cancer about 16% of tumours are hypermutated. About three quarters of those are MSI-high, mostly through MLH1 promoter silencing. About one quarter carry mismatch-repair-gene or *POLE* mutations without MSI-high (TCGA Network 2012). So the positive class is closer to "hypermutated" than to strict MSI-H. That matters for interpretation, because hypermutated tumours of both kinds tend to be rich in immune cells.

**Licence and use.** The Zenodo release is CC BY 4.0. The event adds a restriction: use the data for education and research within the hackathon and do not redistribute it outside the event. In practice:
- never push `participant_starter_kit/data/` to a public repository;
- never push the tile montages (`docs/figures/fig3`–`fig6`) to a public repository either.

---

## 3. Files, schema and derived tables

### 3.1 What the organisers gave us

```
participant_starter_kit/
├── data/
│   ├── train_metadata.csv      12,690 rows: image_id, patient_id, hospital_site, label
│   ├── test_metadata.csv        4,593 rows: image_id, patient_id, hospital_site
│   ├── images_train/           12,690 PNG tiles
│   └── images_test/             4,593 PNG tiles
├── baseline_bio_model.py       Python baseline (section 10)
├── baseline_bio_model.R        R baseline (R is not installed on our laptop)
├── requirements.txt            numpy, pandas, scikit-image, scipy, scikit-learn, tqdm
└── submission_baseline_r.csv   output of the R baseline: 95 rows, patient_id,prob_msi
```

| Column | Meaning | Example |
|---|---|---|
| `image_id` | File name, `<patient_id>_tile_<NNN>.png` | `TCGA-4N-A93T_tile_051.png` |
| `patient_id` | TCGA patient barcode, `TCGA-<TSS>-<participant>` | `TCGA-4N-A93T` |
| `hospital_site` | TCGA **Tissue Source Site (TSS) code**: the second field of the barcode. It identifies the contributing site **and** the TCGA project (colon or rectum; section 6). | `4N` |
| `label` | `MSIMUT` or `MSS` (train only). Inherited from the patient; no tile is labelled on its own. | `MSS` |

### 3.2 Image format and physical scale

- All 17,283 files are 224 × 224 px, 8-bit RGB PNG.
- **The resolution is about 1.1 µm per pixel, roughly a 10× objective, not the 0.5 µm/px of the source record** (section 2). Three observations agree:
  - **Measured** (`scripts/resolution_check.py`): small, round, dark nuclei packed together, mostly lymphocytes, are 4.8 px across in our tiles and 9.2–9.6 px in CRC-VAL-HE-7K, which the same lab documents at 0.5 µm/px. That gives 0.96–1.00 µm/px. The method recovers a known 2.28× shrink of the reference tiles as 2.25×.
  - **Documented:** the lab's later release of the same TCGA cohort cuts tiles of 256 µm edge length (Zenodo, doi 10.5281/zenodo.3832231). 256 µm in 224 px is 1.14 µm/px.
  - **Segmented:** StarDist nucleus areas on our tiles peak at about 20 px² (branch `luis-stardist-lymphocytes`). That is a lymphocyte at 1.1 µm/px, but smaller than any nucleus at 0.5 µm/px.
- One tile covers about 250 × 250 µm (0.06 mm²), so 50 tiles cover about 3 mm² of tissue. A whole diagnostic slide holds thousands of such tiles. Each patient is therefore represented by a small sample, which is one reason this task is harder than the full-slide setting of Kather et al. (external AUROC 0.84).
- Models trained at higher magnification see everything in our tiles too small: the Kather-100K tissue classifier was trained at 0.5 µm/px, 2.3× ours (`APPROACHES.md` B2, `RESULTS.md` section 3), and StarDist's H&E model on 40× images (`APPROACHES.md` C1).

Useful sizes at this resolution:

| Structure | Real size | Pixels |
|---|---|---|
| Lymphocyte nucleus | ~6–7 µm | ~5–6 px across, round, dark |
| Red blood cell | ~7 µm | ~6 px |
| Tumour epithelial nucleus | ~10–20 µm long | ~9–18 px, elongated, often stacked |

**Tile numbers carry no information we can use.** The number after `_tile_` is a running index over train and test combined, assigned in patient-ID order. For example, test patient `TCGA-3L-AA1B` has tiles 001–050 and train patient `TCGA-4N-A93T` has 051–100. Numbers are contiguous within each patient. There are **no spatial coordinates**: we do not know where a tile sat on the slide or which tiles were neighbours.

### 3.3 Tables we derived (`derived/`, `reference/`)

| File | One row per | Content |
|---|---|---|
| `reference/tcga_tss_codes.csv` | TSS code | Hand-curated from the GDC code table: institution, short name, TCGA project. |
| `derived/tiles.csv` | tile | Split, patient, site, institution, project, label, MD5, size, plus the statistics defined below |
| `derived/patients.csv` | patient | Split, TSS code, institution, project, label, `n_tiles`, mean of each tile statistic |
| `derived/sites.csv` | TSS code | Patients, MSIMUT count and rate, tiles, mean H/E, median sharpness |
| `derived/institutions.csv` | institution | Train and test codes, patient counts |
| `derived/summary.json` | – | Every headline number and integrity check in this document |

Tile statistics. These are **descriptive** statistics computed for documentation; they are not tuned features.

| Statistic | Definition |
|---|---|
| `mean_r`, `mean_g`, `mean_b` | Mean intensity of each channel, 0–1 |
| `h_mean`, `e_mean` | Mean hematoxylin and eosin signal from Ruifrok–Johnston colour deconvolution (`skimage.color.rgb2hed`) |
| `h_p90` | 90th percentile of the hematoxylin channel (dense, dark nuclei) |
| `background_frac` | Fraction of near-white pixels (mean RGB > 0.85): lumens, fat, empty glass |
| `sharpness` | Variance of the Laplacian of the grey image. Low means blurred or featureless. |
| `colour_robust_z` | For each channel, the robust z-score of the tile's mean colour, abs(x − median) / (1.4826 · MAD); the maximum over R, G, B is kept |
| `colour_flag` | `failure` if `colour_robust_z` > 5, `suspect` if 4–5, otherwise `ok` (section 7.3) |

### 3.4 Regenerate everything

```bash
.venv/bin/python -I scripts/data_overview.py   # about 45 s on the laptop (8 threads)
```

---

## 4. Integrity checks

All checks passed (`derived/summary.json → checks`):

- Every file listed in the metadata exists, and every image on disk is listed.
- `image_id` is unique.
- Each patient has exactly one `hospital_site`, and it equals the TSS field of the barcode.
- Each training patient has exactly one label (`MSIMUT` or `MSS`).
- No patient and no site code appears in both train and test.
- All images are 224 × 224 RGB.
- No two files are byte-identical (MD5).
- Tile numbers are contiguous within each patient and global across splits (section 3.2).

---

## 5. Labels, patients and bags

**Weak supervision.** Only patients are labelled. Each patient is a **bag** of up to 50 tiles that all carry the patient's label. MSI tumours are heterogeneous, so many tiles of an MSIMUT patient look like ordinary MSS tumour (Figure 3). This is a **multiple-instance learning** problem, not a tile-classification problem.

**Class balance.** 48 of 265 training patients are MSIMUT (18.1%); at tile level the share is 2,400 of 12,690 (18.9%).

**Bag sizes.** 27 training patients (10%) have fewer than 50 tiles and 8 have fewer than 20. The smallest is `TCGA-D5-6920` with 6 tiles. In the test set, 5 patients have fewer than 50 tiles: `TCGA-A6-2671` (35), `TCGA-A6-2681` (24), `TCGA-EI-7004` (17), `TCGA-EI-6917` (10) and `TCGA-CI-6622` (7).

> **Label leak: bag size.** Every one of the 48 MSIMUT patients has exactly 50 tiles. All 27 small bags belong to MSS patients. The likely cause is the source release (section 2): MSS tiles in its training split were randomly removed to balance the classes, so some MSS patients had fewer than 50 tiles left to sample. This is a property of the data release, not of the biology.
>
> Rules that follow from it:
> - Never use `n_tiles` (or any tile *count*) as a feature. Use fractions and means.
> - Be careful with extreme-value pooling (max, top-k, high quantiles). With more tiles, the maximum is naturally higher, so max-pooling indirectly rewards the full bags that all MSIMUT patients have. Check results with bags subsampled to a common size.
> - In the presentation, report this leak and show that our model does not rely on it.

Every test patient must still get a score, including small bags and patients whose tiles a gate removes.

---

## 6. Hospitals, institutions and the train/test split

### 6.1 Site codes are not institutions

`hospital_site` is the TCGA Tissue Source Site code. One institution can own several codes, typically one for its colon cases (TCGA-COAD) and one for its rectal cases (TCGA-READ):
- The 26 training codes map to **21 institutions**.
- The 8 test codes map to 8 institutions, and **7 of those also contribute training patients under a sibling code**.
- Only Albert Einstein Medical Center (`3L`, 1 patient) is new.

![Institution overlap](figures/fig1_institution_overlap.png)

*Figure 1. Patients per institution. Left: train, split by label. Right: test. The table below gives the same data.*

| Test code | Institution | Tumour site | Test patients | Train sibling code | Sibling patients (MSIMUT) |
|---|---|---|---|---|---|
| CM | MSKCC | colon | 31 | DC (rectum) | 12 (1) |
| A6 | Christiana Healthcare | colon | 26 | AF (rectum) | 10 (0) |
| EI | Greater Poland Cancer Center | rectum | 15 | D5 (colon) | 25 (5) |
| F4 | Asterand | colon | 15 | F5 (rectum) | 8 (0) |
| CL | Harvard | rectum | 3 | CK (colon) | 13 (5) |
| AM | Cureline | colon | 2 | EF (rectum) | 1 (0) |
| CI | University of Pittsburgh | rectum | 2 | AZ (colon) | 14 (3) |
| 3L | Albert Einstein Medical Center | colon | 1 | – | – |

Why this matters:

- **Local validation must group by institution, not by `hospital_site`.** If we hold out `AA` but train on `AG`, the model has still seen Indivumed's staining and scanning. Grouping by site code would overestimate how well we generalise to a new institution.
- **Sibling codes look alike.** In Figure 2, MSKCC's `DC` (train) and `CM` (test) are both among the highest-hematoxylin sites, and Greater Poland's `D5` and `EI` are both among the lowest. Median sharpness matches closely for Christiana (`AF` 0.0229, `A6` 0.0231) and MSKCC (`DC` 0.0331, `CM` 0.0335).
- **The test set is less out-of-distribution than "unseen hospitals" suggests.** That helps transfer, but it also means a site shortcut learned from a sibling code can carry over to test.

### 6.2 The site code also encodes colon vs rectum

| Training patients | Patients | MSIMUT | Rate |
|---|---|---|---|
| Colon (TCGA-COAD codes) | 191 | 46 | **24.1%** |
| Rectum (TCGA-READ codes) | 74 | 2 | **2.7%** |

This matches known biology: MSI-high colorectal cancer is concentrated in the right colon and is uncommon in the rectum. The test set has 75 colon and 20 rectal patients. If test prevalence resembles train, expect about 19 MSIMUT test patients (75 × 0.241 + 20 × 0.027 = 18.6).

Consequences:
- Any feature that tracks site also tracks prevalence. A model can gain AUROC simply by recognising rectal sites.
- Always report **colon-only AUROC** next to the overall AUROC.
- Using colon/rectum as an explicit prior is a team decision; see `APPROACHES.md` section 4.

<details>
<summary>Full table of the 34 site codes (from <code>derived/sites.csv</code>)</summary>

| Code | Split | Institution | Site | Patients | MSIMUT | MSIMUT % | Tiles |
|---|---|---|---|---|---|---|---|
| AA | train | Indivumed | colon | 61 | 15 | 24.6 | 3,018 |
| AG | train | Indivumed | rectum | 34 | 1 | 2.9 | 1,648 |
| D5 | train | Greater Poland | colon | 25 | 5 | 20.0 | 965 |
| DM | train | Michigan | colon | 18 | 0 | 0.0 | 862 |
| G4 | train | Roswell Park | colon | 16 | 7 | 43.8 | 800 |
| AZ | train | Pittsburgh | colon | 14 | 3 | 21.4 | 700 |
| CK | train | Harvard | colon | 13 | 5 | 38.5 | 650 |
| DC | train | MSKCC | rectum | 12 | 1 | 8.3 | 600 |
| AD | train | IGC | colon | 11 | 5 | 45.5 | 464 |
| AF | train | Christiana | rectum | 10 | 0 | 0.0 | 485 |
| CA | train | ILSBio | colon | 8 | 0 | 0.0 | 355 |
| F5 | train | Asterand | rectum | 8 | 0 | 0.0 | 400 |
| AY | train | UNC | colon | 7 | 1 | 14.3 | 350 |
| NH | train | Candler | colon | 7 | 1 | 14.3 | 350 |
| AH | train | IGC | rectum | 4 | 0 | 0.0 | 193 |
| 5M | train | Sao Paulo | colon | 3 | 1 | 33.3 | 150 |
| DY | train | Michigan | rectum | 3 | 0 | 0.0 | 150 |
| AU | train | St. Joseph's | colon | 2 | 1 | 50.0 | 100 |
| QG | train | Baylor | colon | 2 | 1 | 50.0 | 100 |
| 4N | train | Mary Bird Perkins | colon | 1 | 0 | 0.0 | 50 |
| DT | train | ILSBio | rectum | 1 | 0 | 0.0 | 50 |
| EF | train | Cureline | rectum | 1 | 0 | 0.0 | 50 |
| G5 | train | Roswell Park | rectum | 1 | 0 | 0.0 | 50 |
| QL | train | Chicago | colon | 1 | 0 | 0.0 | 50 |
| SS | train | Med. Coll. Georgia | colon | 1 | 0 | 0.0 | 50 |
| WS | train | Kansas | colon | 1 | 1 | 100.0 | 50 |
| CM | test | MSKCC | colon | 31 | – | – | 1,550 |
| A6 | test | Christiana | colon | 26 | – | – | 1,259 |
| EI | test | Greater Poland | rectum | 15 | – | – | 677 |
| F4 | test | Asterand | colon | 15 | – | – | 750 |
| CL | test | Harvard | rectum | 3 | – | – | 150 |
| AM | test | Cureline | colon | 2 | – | – | 100 |
| CI | test | Pittsburgh | rectum | 2 | – | – | 57 |
| 3L | test | Albert Einstein | colon | 1 | – | – | 50 |

</details>

---

## 7. What the images look like

*Figure 3 shows event tiles, so it is not published. Rebuild it locally with `scripts/data_overview.py` after copying the data (docs/SETUP.md, "Getting the data").*

*Figure 3. Eight random tiles from each of four MSIMUT and four MSS training patients. Single tiles are rarely diagnostic; the differences are in the distribution over a patient's bag.*

*Figure 4 shows event tiles, so it is not published. Rebuild it locally with `scripts/data_overview.py` after copying the data (docs/SETUP.md, "Getting the data").*

*Figure 4. All 50 tiles of one MSIMUT patient. The automatic tumour detection was imperfect: tumour epithelium appears next to stroma, smooth muscle, inflammation, necrotic debris, fat and lumen.*

*Figure 5 shows event tiles, so it is not published. Rebuild it locally with `scripts/data_overview.py` after copying the data (docs/SETUP.md, "Getting the data").*

*Figure 5. Random tiles from six training and four test sites. The colour is broadly harmonised, but brightness, pinkness, sharpness and tissue mix still differ.*

### 7.1 Site fingerprints survive Macenko normalisation

The table below shows the share of tile-level variance explained by the site code (η², training tiles). Grouping by institution instead gives almost the same values, because sibling codes behave like one batch.

| Statistic | η² by site |
|---|---|
| `sharpness` | 0.21 |
| `h_p90` | 0.17 |
| `h_mean` | 0.16 |
| `mean_b` | 0.14 |
| `mean_r` | 0.13 |
| `mean_g` | 0.10 |
| `background_frac` | 0.07 |
| `e_mean` | 0.03 |

We tested how well simple colour statistics identify a patient's institution. We used seven per-patient mean colour statistics and logistic regression with 5-fold cross-validation, on the 11 institutions with at least 8 patients. It reaches a balanced accuracy of **0.32**, against 0.09 by chance. Colour and sharpness carry a site fingerprint, and any model that sees raw colour or blur can learn it.

![Hematoxylin by site](figures/fig2_hematoxylin_by_site.png)

*Figure 2. Per-patient mean hematoxylin signal, one row per site code, sorted by median. Test sites are shaded. Sibling codes of the same institution sit close together.*

### 7.2 Colour versus label: a shortcut warning

The table shows the patient-level AUROC of single colour statistics against the label (training, 265 patients). Values below 0.5 mean the statistic is *lower* in MSIMUT patients.

| Statistic | Raw | Centred within institution | Colon patients only |
|---|---|---|---|
| `mean_r` | 0.60 | 0.55 | 0.55 |
| `mean_g` | 0.59 | 0.55 | 0.56 |
| `h_mean` | 0.39 | 0.43 | 0.44 |
| `h_p90` | 0.39 | 0.41 | 0.42 |
| `e_mean` | 0.42 | 0.46 | 0.41 |
| `background_frac` | 0.52 | 0.49 | 0.46 |

How to read the table:
- MSIMUT patients have slightly paler hematoxylin on average.
- Part of that comes from *where* they were collected. A low-hematoxylin site such as G4 is MSI-rich (44% MSIMUT), while high-hematoxylin rectal sites such as DC and AG are MSI-poor.
- Removing institution means pulls every statistic toward 0.5.

The test sites EI (rectal, Greater Poland) and F4 are low-hematoxylin like G4 and D5. A model that leans on colour would push their patients upward, and most of EI's are probably MSS. **Colour is a weak, partly confounded signal.** The baselines use raw colour features (section 10).

### 7.3 Low-information and broken tiles (candidates for gating)

*Figure 6 shows event tiles, so it is not published. Rebuild it locally with `scripts/data_overview.py` after copying the data (docs/SETUP.md, "Getting the data").*

*Figure 6. Tiles that carry little tumour information, picked automatically from `derived/tiles.csv`.*

- **Background.** 107 tiles are more than 50% near-white, and 3,416 tiles (20%) are more than 25% near-white. Many show normal mucosa, lumens or fat.
- **Colour-normalisation failures.** 17 tiles from 13 patients are neon green or yellow, or pure violet. These are Macenko failures, not tissue (`colour_flag == "failure"`).
  - 29 more tiles from 20 patients are `suspect`: over-saturated violet, very dark or blurred.
  - Failures cluster by institution: Asterand has 8 of the 17 (F5: 6, F4: 2). By label, 13 are MSS, 1 is MSIMUT and 3 are test tiles.
  - Drop failures before computing features, and check that results hold with and without the suspect tiles.
- **Pale tissue with few dark nuclei** and **blurred tiles** exist too. Sharpness is the most site-dependent statistic we measured (η² 0.21), so blur-sensitive features need care.

---

## 8. Biology primer

### 8.1 H&E staining

- **Hematoxylin** stains nucleic acids blue-purple, so nuclei appear dark.
- **Eosin** stains proteins pink-red: cytoplasm, collagen, smooth muscle, extracellular matrix.
- **Mucin** appears pale blue-grey or almost unstained.
- **Fat** appears as empty white holes; red blood cells are bright red.

The stain shows tissue structure. It does **not** measure MSI directly; MSI can only be inferred from the morphology it tends to produce.

### 8.2 MSI, MSS and dMMR

- **Microsatellites** are short tandem DNA repeats (1–6 bp motifs). DNA polymerase easily slips on them during replication.
- The **mismatch repair (MMR)** system (MLH1, MSH2, MSH6, PMS2) fixes those slips.
  - When MMR is deficient (**dMMR**), repeat lengths change at many loci. This is **microsatellite instability**; high-level instability is MSI-H.
  - Tumours with stable repeats are **MSS**.
- **Causes.** Most MSI colorectal cancers are sporadic, caused by MLH1 promoter hypermethylation (often with CIMP-high and BRAF V600E, older patients, right colon). A minority are hereditary: Lynch syndrome, a germline MMR mutation.
- **Hypermutated MSS tumours** exist. In tumours with *POLE* proofreading mutations, mutation burden is very high but the microsatellites are stable. They share the immune-rich phenotype. The challenge's `MSIMUT` class includes "highly mutated" tumours (section 2).
- **Prevalence.** In a US National Cancer Database analysis of 101,259 colorectal adenocarcinomas (2018–2019), 14.2% were MSI-H/dMMR. By stage I/II/III/IV the rates were 16.6 / 19.9 / 12.4 / 7.3%. MSI-H was associated with female sex, right-sided origin, poor differentiation, and medullary and mucinous subtypes.
- **Why it matters clinically:**
  - Immune checkpoint inhibitors for MSI-H/dMMR metastatic disease (pembrolizumab first line, KEYNOTE-177).
  - Prognosis and adjuvant-chemotherapy decisions in early stages.
  - Triage for Lynch syndrome testing.
  - Guidelines recommend MMR/MSI testing for every newly diagnosed colorectal cancer.
- **Testing.** Immunohistochemistry for the four MMR proteins, PCR of microsatellite markers, or next-generation sequencing. Each needs extra tissue, time and cost, whereas H&E is made for every case anyway. That is the motivation for predicting MSI from H&E.

### 8.3 Histological hallmarks of MSI, and what they look like in a 250 µm tile

| Hallmark | What a pathologist sees | In our tiles (~1.1 µm/px) | Computable proxy |
|---|---|---|---|
| **Tumour-infiltrating lymphocytes (TILs)**: the strongest single H&E predictor (Greenson 2003) | Small lymphocytes *inside* tumour epithelium | Round, dark, uniform nuclei of 5–6 px between elongated tumour nuclei | Density of small round dark nuclei; share inside epithelium vs stroma |
| **Crohn's-like lymphoid reaction** | Lymphoid aggregates at the invasive front | Sheets of densely packed small dark nuclei (lymphocyte-rich tissue) | Fraction of lymphocyte-rich tiles per patient. Tiles are tumour-centred, so these may be under-sampled. |
| **Mucinous differentiation** | Pools of extracellular mucin (> 50% of the tumour = mucinous adenocarcinoma) | Pale blue-grey, low-texture, acellular areas with floating tumour cells | Fraction of low-density, low-texture, non-white pixels or tiles |
| **Signet-ring cells** | Intracellular mucin pushing the nucleus to the edge | Round clear cells with crescent-shaped nuclei | Hard at this resolution; optional |
| **Poor differentiation; solid or medullary growth** | Sheets of cells without glands; medullary = syncytial cells with many TILs | Few lumens, high cellularity | Lumen fraction, gland count, nuclear density |
| **Histological heterogeneity** | Several growth patterns in one tumour | Very different-looking tiles within one bag | Spread (SD, IQR) of features across a patient's tiles |
| **Absence of "dirty" necrosis** | MSS tumours often show necrotic debris with nuclear fragments inside gland lumens | Eosinophilic debris with dark specks in lumens | Fraction of debris or necrosis tiles; expected to be *lower* in MSI |
| **Clinical context** | Right-sided colon, younger age in Lynch syndrome | Not visible in tiles | Colon vs rectum is encoded by the site code (section 6.2) |

Sources: Greenson et al. 2003; Shia et al. 2003; Jenkins et al. 2007 (MsPath). See section 12.

---

## 9. Pitfalls checklist

1. **Weak labels.** Labels belong to patients, not tiles.
2. **Bag size leaks the label** (section 5). Never use tile counts; watch max and top-k pooling.
3. **Site, stain and prevalence are confounded** (sections 6 and 7). Colour and blur carry a site fingerprint; site encodes colon vs rectum.
4. **Institution leakage through sibling site codes.** Group cross-validation by institution.
5. **Non-tumour and broken tiles** (section 7.3). Gate them out.
6. **Small numbers.** With 48 positive training patients, a pooled cross-validated AUROC of 0.75 has a standard error of about 0.04. With about 19 positive test patients, the test AUROC has a standard error of about 0.07 (Hanley–McNeil). Differences below about 0.05 are noise.
7. **No spatial information.** Tile numbers are not coordinates.
8. **Public labels exist.** MSI status for the test patients is public (TCGA, cBioPortal and the Kather Zenodo release itself). Never look it up. Never use any model trained on TCGA MSI labels either: that leaks the same way.
9. **Use restriction.** Do not share data or tile images outside the event.

---

## 10. The provided baselines

**Python (`baseline_bio_model.py`).**
1. Features per tile:
   - `eosin_signal` = mean(R − G) and `stain_ratio` = mean(B) / mean(R);
   - "nuclei" from an Otsu threshold on B − R, kept if 10–1,500 px in area;
   - nucleus count, mean and SD of area, mean eccentricity, and mean nearest-neighbour distance between centroids.
2. Training: the first 15 tiles of each patient; tiles with fewer than 5 detected objects are dropped. A random forest (200 trees) is trained on tile features with inherited labels.
3. Prediction: tile probabilities are pooled by the 75th percentile per patient. Patients with no valid tile get 0.25.

**R (`baseline_bio_model.R`).** Same idea with a coarser nucleus proxy: 8 × 8 px blocks that are more than 35% "nuclear" pixels. Features are `n_nuclei`, `nuc_pixel_frac`, `sd_density`, `eosin_signal`, `stain_ratio` and `nn_dist_mean`. `submission_baseline_r.csv` is its output.

**Known weaknesses.** These are what to improve and what to say in the talk:
- The colour features are site-confounded (section 7.2).
- B − R thresholding merges touching nuclei and shifts with stain.
- Only 15 tiles per patient are used.
- Tile labels are noisy.
- The scripts contain no site-aware validation.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| AUROC | Area under the ROC curve: the probability that a random positive patient is scored above a random negative one |
| Bag / MIL | Multiple-instance learning: a label on a set (bag) of instances (tiles), not on each instance |
| COAD / READ | TCGA colon / rectum adenocarcinoma projects |
| dMMR | Deficient mismatch repair |
| FFPE | Formalin-fixed, paraffin-embedded tissue (the routine diagnostic preparation) |
| HPF | High-power field (about 0.2 mm² at 40×) |
| Macenko | Colour normalisation that estimates per-image H and E stain vectors in optical-density space and maps them to a reference |
| MSI-H / MSS / MSIMUT | High microsatellite instability / microsatellite stable / this dataset's positive class ("MSI or highly mutated") |
| OD | Optical density, −log(intensity); stains add linearly in OD space |
| TIL | Tumour-infiltrating lymphocyte |
| TSS | TCGA Tissue Source Site code (`hospital_site`) |
| WSI | Whole-slide image |
| η² (eta squared) | Share of variance explained by group membership |

---

## 12. References

- Kather JN et al. Deep learning can predict microsatellite instability directly from histology in gastrointestinal cancer. *Nat Med* 2019;25:1054–1056. <https://pmc.ncbi.nlm.nih.gov/articles/PMC7423299>
- Kather JN. Histological images for MSI vs. MSS classification in gastrointestinal cancer, FFPE samples. Zenodo 2019. <https://zenodo.org/records/2530835>
- GDC. TCGA Tissue Source Site codes. <https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tissue-source-site-codes>
- Cancer Genome Atlas Network. Comprehensive molecular characterization of human colon and rectal cancer. *Nature* 2012;487:330–337. <https://pmc.ncbi.nlm.nih.gov/articles/PMC3401966>
- Greenson JK et al. Phenotype of microsatellite unstable colorectal carcinomas: well-differentiated and focally mucinous tumors and the absence of dirty necrosis correlate with microsatellite instability. *Am J Surg Pathol* 2003.
- Shia J et al. Value of histopathology in predicting microsatellite instability in hereditary nonpolyposis colorectal cancer and sporadic colorectal cancer. *Am J Surg Pathol* 2003.
- Jenkins MA et al. Pathology features in Bethesda guidelines predict colorectal cancer microsatellite instability: a population-based study (MsPath). *Gastroenterology* 2007. <https://pubmed.ncbi.nlm.nih.gov/17631130>
- MSI-H/dMMR prevalence by stage, US National Cancer Database 2018–2019. <https://pmc.ncbi.nlm.nih.gov/articles/PMC9928756>
- André T et al. Pembrolizumab in microsatellite-instability-high advanced colorectal cancer (KEYNOTE-177). *N Engl J Med* 2020.
- Macenko M et al. A method for normalizing histology slides for quantitative analysis. *ISBI* 2009.
- Ruifrok AC, Johnston DA. Quantification of histochemical staining by color deconvolution. *Anal Quant Cytol Histol* 2001.
- Hanley JA, McNeil BJ. The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology* 1982.
