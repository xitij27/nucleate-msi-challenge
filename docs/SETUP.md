# Setup and reproduction

All commands run from the project root.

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

## Repository layout

```
nucleate-hackathon/
├── README.md                     the front page
├── docs/
│   ├── SUMMARY.md                models, results and leakage in full
│   ├── SETUP.md                  this file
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
