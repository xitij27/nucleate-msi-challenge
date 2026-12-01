<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/hero-still.jpg">
  <img src="assets/readme/hero.svg" width="100%" alt="The pipeline on one H&E field. The tumour gate scores 36 tiles and keeps 20. Model 1: on one tile StarDist outlines 132 nuclei, 51 are called lymphocytes, the epithelium is outlined, and features go to an elastic net. Model 2: the kept tiles become Phikon embeddings, their mean goes to a logistic regression, and the score is 0.34.">
</picture>

<sub>Real output of this project's code on a public slide, computed by <a href="assets/readme/pipeline_data.py"><code>pipeline_data.py</code></a>. The field was chosen for its mix of tumour and stroma, and the close-up for its many detected nuclei (132; the 20 kept tiles average 92). StarDist misses many of the dense tumour nuclei. The field's MSI status is unknown. Tissue: CRC-Prim-HE-03 from <a href="https://doi.org/10.5281/zenodo.53169">Kather et al. 2016</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, cropped and annotated. It is not challenge data.</sub>

# MSI from routine H&E: Imaging Track, Nucleate × LAB³ Bio-Hackathon Mainz 2026

The challenge is to predict, **for each patient**, the probability that a colorectal tumour is microsatellite unstable. The input is at most 50 H&E tissue tiles per patient (TCGA-CRC-DX).

- The score is patient-level AUROC on 95 test patients from site codes not seen in training. The organisers' references are random = 0.50 and a GPU CNN = 0.69.
- The jury weighs biological soundness, rigour against leakage, failure-mode analysis and clarity as heavily as the score.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/results-dark.svg">
  <img src="assets/readme/results-light.svg" width="100%" alt="Patient-level AUROC with 95% CI. Shared harness: Organisers' baseline, re-scored 0.562 (0.48 to 0.64); ResNet50 0.734 (0.66 to 0.82); Phikon 0.784 (0.72 to 0.86); UNI 0.810 (0.73 to 0.89); Phikon, tumour tiles 0.812 (0.74 to 0.88); Phikon + colon/rectum prior 0.834 (0.77 to 0.90). GPU comparison: Organisers' baseline, re-scored 0.481 (0.38 to 0.57); ResNet50 0.680 (0.62 to 0.79); Model 1: StarDist features 0.772 (0.69 to 0.86); Phikon 2×, tumour tiles 0.819 (0.77 to 0.91); kaiko ViT-B/8, tumour tiles 0.836 (0.78 to 0.92); Midnight, tumour tiles 0.858 (0.80 to 0.93); Midnight + ComBat (site-corrected) 0.835 (0.77 to 0.91); Model 2: 3-encoder ensemble 0.866 (0.81 to 0.94); Model 2, with selection nested 0.817 (0.76 to 0.91). References: random 0.50, organisers' CNN 0.69.">
</picture>

All scores are cross-validated on the 265 training patients (48 MSI), grouped by institution, 5 seeds. The test labels are held by the jury, so there is no test score here. The organisers' CNN is their own figure, not re-scored.

- **The two panels are not one ranking.** They use different folds and tile filters, and the same models score 0.03–0.08 lower in the lower panel (`docs/REVIEW.md` on the branch `salim-brainstorm`, section 5.2).
- **Hollow points.** The colon/rectum prior is not image-only. The nested score is for the whole selection among 98 candidates. The other scores were compared on the same patients, so the highest are optimistic.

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
- **The submission file for Model 2 does not use it.** The selection rule kept the uncorrected ensemble (0.866, hospital signal 0.77), because no corrected model came within 0.02 of the best score.
- **UNI** has a sibling shift of −0.05 SD at 0.810. That meets the team's candidate rule, although the check still flags it.

## Start here

| Document | What it covers |
|---|---|
| [`docs/DATA.md`](docs/DATA.md) | What the data is: where it comes from, files and schema, integrity checks, the site and institution structure, what the images look like, a biology primer, pitfalls, and the provided baselines |
| [`docs/APPROACHES.md`](docs/APPROACHES.md) | How we will validate (institution-grouped CV, leakage meter), the catalogue of approaches A–F with costs and risks, decisions to make early, and the roadmap |
| [`docs/BOUNDARIES.md`](docs/BOUNDARIES.md) | Binding rules every approach must follow (splitting, leakage, shortcuts, overfitting, test-set use), the sibling check and permutation controls, and a per-experiment checklist |
| [`docs/RESULTS.md`](docs/RESULTS.md) | What we have measured so far: every experiment's CV AUROC and leakage checks, and what each one taught us |
| [`docs/WORKPLAN.md`](docs/WORKPLAN.md) | The remaining experiments as packages that teammates run on their own PCs, and how their results pool into one ledger |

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

## Repository layout

```
nucleate-hackathon/
├── README.md                     this file
├── docs/
│   ├── DATA.md                   dataset documentation
│   ├── APPROACHES.md             validation protocol + approach catalogue + roadmap
│   ├── BOUNDARIES.md             binding rules against leakage, shortcuts and overfitting
│   ├── RESULTS.md                what we have measured so far
│   ├── WORKPLAN.md               remaining work packages and how results pool across PCs
│   └── figures/                  charts (tile montages fig3–fig7 are rebuilt locally, not published)
├── reference/
│   └── tcga_tss_codes.csv        site code → institution, colon/rectum (curated from GDC)
├── derived/                      sites.csv, institutions.csv, summary.json (aggregates); the per-tile and
│                                 per-patient tables are rebuilt locally (see "Rebuild the derived tables")
├── notebooks/                    one notebook per experiment; they import the shared code in scripts/
│   ├── 01_train_eda.ipynb        the training data explained step by step
│   ├── 02_baseline.ipynb         Phase 1: the organisers' baseline re-scored inside the harness
│   ├── 03_tissue_composition.ipynb   Phase 2: rule gate, tissue classifier and composition model
│   └── 04_embedding_probes.ipynb     Phase 4: linear probes on Phikon and ResNet50 embeddings
├── scripts/                      shared code
│   ├── data_overview.py          data audit: checks, statistics, figures
│   ├── group_by_patient.py       one tile folder per patient (inside the git-ignored data folder)
│   ├── boundary_checks.py        sibling check + permutation controls (docs/BOUNDARIES.md)
│   ├── harness.py                validation harness: grouped CV, leakage meter, ledger (docs/APPROACHES.md 1)
│   └── embed_tiles.py            encodes every tile once (tissue classifier, Phikon, ResNet50) into cache/
├── results/
│   ├── experiments.csv           experiment ledger: one row per configuration run (BOUNDARIES.md B6)
│   └── oof/                      out-of-fold scores of each experiment, for paired comparisons
├── cache/                        git-ignored: encoder outputs, downloaded weights and external data
├── participant_starter_kit/      git-ignored: the organisers' starter kit, copied in locally
└── requirements-lock.txt         exact package versions of .venv
```

## Getting the data

The tile images and metadata are **not** in this repository; event rules forbid redistributing them. Copy the organisers' starter-kit `data/` folder into `participant_starter_kit/data/`. It should contain:

```
participant_starter_kit/data/
├── train_metadata.csv
├── test_metadata.csv
├── images_train/     12,690 PNG tiles
└── images_test/       4,593 PNG tiles
```

## Setup

The environment uses Python 3.11, CPU-only PyTorch, and timm, transformers, scikit-learn, scikit-image, LightGBM and matplotlib.

```bash
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

**Where to run things.** Heavy jobs (embeddings, nuclear segmentation, CV sweeps) belong on the NucBox K8 Plus (Ryzen 7 8845HS, 8 cores / 16 threads). Use the laptop (i7-1065G7, 4 cores / 8 threads, 15 W) for docs, slides and light modelling. Measured on the laptop, embedding all 17,283 tiles takes about 12 min with ViT-S, 51 min with ViT-B and 3.7 h with ViT-L.

To copy the project to the NucBox:

```bash
rsync -avP --exclude .venv ./ <user>@<nucbox-host>:~/nucleate-hackathon/
```

Then rebuild the environment there with the two commands above.

## Reproduce the data audit

```bash
.venv/bin/python -I scripts/data_overview.py      # about 45 s; rewrites derived/ and docs/figures/
```

## Rebuild the derived tables

The per-tile and per-patient tables carry training labels, so they are not in the repository. After copying the data, rebuild them in this order:

```bash
.venv/bin/python -I scripts/data_overview.py          # derived/tiles.csv, patients.csv, figures fig1-fig6
# notebooks/03_tissue_composition.ipynb                 derived/tile_tissue.csv (the rule gate)
.venv/bin/python -I scripts/tissue_probe.py           # derived/tile_tissue_phikon.csv
.venv/bin/python -I scripts/bio_features.py           # derived/tile_bio.csv
.venv/bin/python -I scripts/concepts_plip.py          # derived/tile_concepts.csv
```

The last three need the encoder caches from `scripts/embed_tiles.py` (below).

## Validate a model

Every model goes through `scripts/harness.py`. You write one `fit_predict` function, and `harness.evaluate` reports the CV AUROC, the leakage meter, the sibling check and the permutation controls, and logs the run to `results/experiments.csv`. How to plug in a model: `docs/APPROACHES.md`, section 1.4. What we have measured so far: `docs/RESULTS.md`.

**Each experiment is a notebook** in `notebooks/`, run in order: 02 (baseline), 03 (tissue composition, which also writes the tile gate), 04 (embedding probes). Open them in VS Code with the `.venv` kernel and run all cells. By default a notebook does not repeat its slow evaluation (7–17 min each). It checks that its code reproduces the logged scores, then shows the logged result. Set `RERUN = True` in its first cell to re-run; that replaces the experiment's row in the ledger. To run one without opening it:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline.ipynb
```

Before notebooks 03 and 04, encode every tile once from the terminal. Each encoder writes `cache/<encoder>.npz`. The tissue classifier's weights are downloaded by hand (the command is in the docstring of `scripts/embed_tiles.py`); Phikon and ResNet50 download themselves.

```bash
.venv/bin/python -I scripts/harness.py                  # harness self-check against boundary_checks.py, about 10 s
.venv/bin/python -I scripts/embed_tiles.py kather100k   # tissue classifier, about 3 min on the NucBox
.venv/bin/python -I scripts/embed_tiles.py phikon       # about 22 min
.venv/bin/python -I scripts/embed_tiles.py resnet50     # about 7 min
```

The notebooks are published without outputs, because their outputs show event tiles. Run them to see the results.

## Rules we follow

- **Never publish event data.** The event rules forbid redistributing the tiles, the per-tile and per-patient labels, and the organisers' brief. `.gitignore` keeps them out: `participant_starter_kit/`, `derived/tiles.csv`, `derived/patients.csv`, `derived/tile_*.csv`, `docs/figures/fig3`–`fig7`. Commit notebooks without outputs.
- Never use public MSI labels for test patients (TCGA, cBioPortal, the Kather Zenodo release), and never use models trained on TCGA MSI labels.
- The submission has exactly one row per test patient: `patient_id,prob_msi`, 95 rows.
