# Side-by-side comparison of MSI approaches (EMBL cluster)

Every approach was evaluated on the **same patient folds** (`splits.csv`): StratifiedGroupKFold(5) grouped by `hospital_site`, stratified by label, 5 seeds. All fitting happens inside the training folds.

- Full report: **[`COMPARISON.md`](COMPARISON.md)**
- All 70 configurations: `results.csv`
- Plots: `plots/`
- Recommended submission: **`submission_best.csv`**

The interpretable StarDist/lymphocyte approach ("Track A") lives on branch `luis-stardist-lymphocytes`, folder `stardist_lymphocytes/`.

## Headline

| Approach | CV AUROC | Site leakage | Notes |
|---|---|---|---|
| **Ensemble: Midnight-1x-tumour + Phikon-2x-tumour-ComBat** | **0.861 ± 0.010** | – | `submission_best.csv`; prob = average rank, not calibrated |
| Midnight (kaiko.ai, open), 1x, tumour tiles, LR | 0.846 ± 0.011 | 0.63 | best single model |
| Phikon, 2x, tumour tiles, ComBat | 0.826 ± 0.020 | 0.01 | site-corrected; safest under stain shift |
| Track A: 116 interpretable StarDist features | 0.743 ± 0.028 | 0.30 | CPU only, fully interpretable |
| ResNet-50 fine-tuned per fold ("Goliath") | 0.673 ± 0.076 | 0.44* | 26 GPU runs; unstable |
| ImageNet ResNet-50 mean embedding | 0.645 ± 0.055 | 0.44 | reference |
| Organisers' starter baseline | 0.453 ± 0.026 | 0.29 | below chance with hospitals held out |

\* Measured on the ImageNet mean embedding as a stand-in representation.

## Key insights

1. **Open pathology foundation models win clearly.** Midnight > Phikon > Phikon-v2 > PLIP, all far above ImageNet. Within-hospital AUROC for the best models is 0.85–1.0 in every large site, so the signal is not just the hospital.
2. **The recipe matters as much as the encoder.**
   - **Tumour-tile selection** (linear probe trained on NCT-CRC-HE-100K, 0.95 accuracy on CRC-VAL-HE-7K) helps every model.
   - **2x upscaling** helps the 0.5 µm/px-trained Phikon models (our tiles are ≈1.1 µm/px) but hurts the multi-resolution Midnight.
   - **Site correction** (per-site standardisation / ComBat, label-free, applied transductively to the test sites) cuts site leakage from 0.6–0.8 to ≈0.01. It improves Phikon (0.78 → 0.83) and costs Midnight only ~0.02.
3. **Simple beats complex with 48 positives.** Mean/quantile pooling + logistic regression beat attention-MIL, top-k MIL, DANN and CNN fine-tuning.
4. **Interpretable route:**
   - Track A (lymphocyte share and spread in tumour tiles) reaches 0.74 and explains *what* matters biologically.
   - PLIP zero-shot concepts point the right way (solid/medullary, signet ring and TILs are higher in MSI) but are weak (0.63).
   - Tissue composition alone does not transfer (0.40–0.55).
5. **What failed:** texture features (0.59), tissue-composition features, and the starter baseline (0.45).

## Caveats (please read)

- **CV is grouped by `hospital_site`, not by institution.** Per `docs/DATA.md`, several institutions have two site codes: AA+AG (Indivumed), G4+G5, AD+AH, DM+DY, CA+DT. This CV can therefore leak institution fingerprints, and all numbers may be optimistic. **Todo:** re-score with institution-grouped folds and add a colon-only AUROC.
- **Selection optimism.** The best model was picked out of ~70 configurations. Expect test AUROC a few hundredths lower; Midnight is robust across its variants (0.79–0.85).
- **Gated models not run** (no HF token): UNI/UNI2, CONCH, Virchow2, H-optimus-0/1, Hibou.
- **Wide CIs** (±0.07): 48 MSI patients, 27 of them from 3 hospitals.

## Layout and rerun

| File | Purpose |
|---|---|
| `common.py` | shared harness: splits, inner-CV LR, metrics, site leakage |
| `run_references.py` | starter baseline, ImageNet ResNet, Track A re-evaluation (local) |
| `cluster/embed.py` | GPU embeddings: Phikon, Phikon-v2, Midnight, PLIP at 1x/2x, plus NCT |
| `cluster/fm_eval.py` | pooling, tumour selection, site correction, zero-shot, tissue classifier |
| `cluster/mil.py`, `cluster/cnn_ft.py`, `cluster/texture.py` | MIL variants, CNN fine-tuning, texture |
| `cluster/slurm/*.sbatch`, `cluster/slurm/env.sh` | SLURM jobs (`htc-gpu-el10`, `htc-el10`) |
| `cluster/sync_up.sh`, `cluster/sync_down.sh` | rsync to/from the cluster |
| `ensembles.py`, `make_report.py` | `results.csv`, `within_site_auroc.csv`, `plots/`, `submission_best.csv` |
| `oof/`, `test_pred/`, `meta/` | out-of-fold scores, test predictions and run metadata per approach |

Cluster paths default to `/scratch/heinzlmeier/msi_hack`; override with `MSI_HACK=/your/scratch/dir`, and adapt the paths in `cluster/sync_*.sh` to your account.

Not committed: patient representations (`reps/`, 69 MB), caches, embeddings and the tile data (event rules).
