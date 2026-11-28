# MSI from H&E tiles: side-by-side comparison of all approaches

**Bottom line.** Embeddings from an open pathology foundation model clearly beat everything else under leave-hospital-out validation. Track A's hand-built biological features are second. The best single model reaches a **patient AUROC of 0.85 ± 0.01**:
- **Model:** kaiko.ai *Midnight*, native resolution, tumour tiles only, logistic regression.
- **Benchmark:** 0.69. Track A scores 0.74.
- **Best overall:** the average of two foundation-model tracks (Midnight + Phikon with site correction) reaches **0.86 ± 0.01**. It is the submission: `comparison/submission_best.csv`.

All numbers come from the **same patient folds** (`splits.csv`):
- `StratifiedGroupKFold(5)`, grouped by hospital, stratified by MSI, 5 seeds.
- Every scaler, PCA, regularisation choice, MIL model and CNN was fitted on the training folds only.
- C for the logistic regressions was chosen by an inner CV that also holds out hospitals.

## Main results (`results.csv`, `plots/auroc_comparison.png`)

Columns:
- **AUROC:** mean ± sd over 5 seeds.
- **95% CI:** patient bootstrap of the seed-averaged out-of-fold scores.
- **Site leakage:** balanced accuracy for predicting the hospital from the patient representation. 14 sites, chance = 0.07.
- **Tests saved:** the fraction of all 265 patients scored below the threshold that still finds ≥90% (or ≥95%) of the 48 MSI patients. These patients could skip the confirmatory lab test. At ≥90% sensitivity, 4 MSI are missed; at ≥95%, 2 are missed.

| approach | AUROC | 95% CI | site leakage | tests saved @90% / @95% sens. | runtime, hardware | interpretable |
|---|---|---|---|---|---|---|
| **Ensemble: Midnight-1x-tumour + Phikon-2x-tumour-ComBat** (rank average) | **0.861 ± 0.010** | 0.80–0.93 | 0.63 (Midnight part) | **54% / 17%** | ~34 GPU-min + 1 CPU-min | no |
| Midnight, 1x, tumour tiles, LR | 0.846 ± 0.011 | 0.78–0.92 | 0.63 | 41% / 18% | 28 min GPU embed (all 3 views) + 3 min CPU | no |
| Ensemble: Track A + Midnight + Phikon-ComBat | 0.844 ± 0.017 | 0.77–0.92 | 0.63 | 25% / 12% | + Track A (22 min CPU) | partly |
| Midnight, 1x, all tissue tiles (mean), LR | 0.837 ± 0.020 | 0.80–0.93 | 0.62 | 55% / 26% | same | no |
| Midnight, 1x, tumour tiles + ComBat | 0.828 ± 0.023 | 0.77–0.92 | **0.02** | 50% / 7% | same | no |
| Phikon, 2x, tumour crops + ComBat | 0.826 ± 0.020 | 0.77–0.91 | **0.01** | 38% / 22% | 2.6 min GPU + 3 min CPU | no |
| Midnight, 2x, tumour crops | 0.813 ± 0.006 | 0.75–0.90 | 0.62 | 32% / 11% | | no |
| Phikon, 2x, tumour crops (no site correction) | 0.779 ± 0.042 | 0.71–0.87 | 0.75 | 23% / 13% | | no |
| Attention-MIL, Phikon 2x, site-standardised | 0.752 ± 0.033 | 0.72–0.88 | 0.02 | 27% / 21% | <1 GPU-min per model | partly |
| **Track A**, 116 bio features, elastic-net (other agent) | 0.743 ± 0.028 | 0.66–0.83 | 0.30 | 19% / 13% | 22 min CPU (M5 Pro) | **yes** |
| Top-k MIL, Midnight 1x | 0.732 ± 0.061 | 0.70–0.85 | 0.62 | 23% / 16% | | partly |
| Phikon-v2, 2x, tumour crops | 0.744 ± 0.042 | 0.69–0.84 | 0.82 | 28% / 24% | 8 min GPU | no |
| ResNet-50 fine-tuned per fold ("Goliath") | 0.673 ± 0.076 | 0.65–0.81 | 0.44* | 23% / 20% | 26 runs × 2.8 GPU-min | no |
| PLIP embeddings, mean | 0.662 ± 0.050 | 0.60–0.78 | 0.57 | 17% / 14% | 1 min GPU | no |
| ImageNet ResNet-50 mean embedding (reference) | 0.645 ± 0.055 | 0.57–0.75 | 0.44 | 12% / 10% | (from eda/) | no |
| PLIP zero-shot concepts → LR | 0.628 ± 0.041 | 0.51–0.72 | 0.24 | 12% / 8% | 1 min GPU | **yes** |
| Texture (GLCM/LBP/Gabor on Macenko H) → LR | 0.587 ± 0.019 | 0.50–0.70 | 0.48 | 8% / 5% | 40 × 7 CPU-min (array job) | partly |
| Tissue composition from NCT-CRC classifier (Midnight) | 0.546 ± 0.044 | 0.45–0.65 | 0.26 | 10% / 6% | | yes |
| Starter `baseline_bio_model.py` logic | 0.453 ± 0.026 | 0.36–0.53 | 0.29 | 9% / 6% | 2 min CPU | partly |

\* The CNN's leakage column uses the ImageNet mean embedding as a stand-in representation.

All 70 configurations are in `results.csv`. All GPU work ran on SLURM `htc-gpu-el10`, on an RTX PRO 4500 Blackwell MIG 1g.16gb slice (1/7 of a GPU). CPU work ran on `htc-el10`. Runtimes in `results.csv` cover feature extraction plus the 5×5-fold evaluation where they were recorded. For MIL rows they cover the evaluation only (training on frozen embeddings), not the embedding step.

## Is the signal real biology, or just the hospital? (`within_site_auroc.csv`, `plots/leakage_vs_auroc.png`)

- **Within-hospital AUROC.** Each patient was scored by a model that never saw that patient's hospital. Within each of the 6 training hospitals that have ≥2 MSI and ≥2 MSS patients:

| hospital | AA | AD | AZ | CK | D5 | G4 | mean |
|---|---|---|---|---|---|---|---|
| Ensemble (best) | 0.91 | 1.00 | 1.00 | 0.88 | 0.94 | 0.90 | 0.94 |
| Midnight 1x tumour | 0.90 | 1.00 | 1.00 | 0.85 | 0.97 | 0.89 | 0.93 |
| Track A | 0.75 | 0.90 | 0.79 | 0.82 | 0.80 | 0.81 | 0.81 |
| ImageNet ResNet | 0.65 | 0.70 | 0.76 | 0.50 | 0.84 | 0.84 | 0.71 |

  The foundation models rank MSI patients well **inside** every hospital, so they are not just learning which hospitals have many MSI cases. (Few positives per site, so these per-site numbers are rough.)
- **Removing the hospital signature costs little.** Per-site standardisation of the embeddings and ComBat (batch = hospital):
  - Both use only images, never labels, so they can be applied to the unseen test hospitals.
  - Site leakage falls from 0.6–0.8 to 0.01–0.05.
  - For Phikon, the correction **helps**: 0.78 → 0.83.
  - For Midnight, it costs about 0.02 (0.85 → 0.83).

## What worked
1. **Pathology foundation models.**
   - Midnight (ViT-g) beats Phikon (ViT-B), which beats Phikon-v2 (ViT-L) and PLIP. All are far ahead of the ImageNet ResNet (0.64).
   - Phikon-v2 being below Phikon was unexpected. It is consistent across every pooling variant.
2. **Tumour-tile selection.**
   - The selector is a linear probe on the same embeddings, trained on NCT-CRC-HE-100K (800 tiles/class). The tiles were degraded to our ~1.1 µm/px.
   - Accuracy on CRC-VAL-HE-7K is 0.95–0.96 (balanced 0.94–0.95), see `tissue_*_crcval.json`.
   - Pooling only tumour tiles helps every model: Phikon 1x 0.71 → 0.75, Phikon 2x 0.76 → 0.78, Midnight 1x 0.84 → 0.85.
3. **2x upscaling (≈0.55 µm/px, four 224 crops per tile).**
   - Helps the 0.5 µm/px-trained Phikon models: Phikon 0.71 → 0.76 (mean pooling), Phikon-v2 0.67 → 0.71.
   - Hurts Midnight (0.84 → 0.80), which was trained on several resolutions.
4. **Site correction**, as above. It is the most useful idea for weaker encoders.
5. **Averaging two different encoders.** It gives the best and most stable result (sd 0.010).

## What did not work (honest list)
- **Attention MIL and top-k MIL** (0.63–0.75) were worse than simple pooling + logistic regression on every encoder. With 265 bags and 48 positives, the small networks overfit.
  - Early stopping uses an inner split that holds out whole hospitals. That split is often tiny or contains only one class, because the hospitals vary so much in size. This makes stopping noisy.
  - Domain-adversarial MIL did not help (0.72 vs 0.72).
- **The ResNet-50 fine-tuned per fold** (0.67 ± 0.08) is unstable. It is not worth its GPU cost here.
- **Zero-shot PLIP concepts** (0.63): the direction makes sense, but the signal is weak.
  - Solid/medullary 0.65, signet ring 0.65 and TILs 0.61 are higher in MSI.
  - Normal mucosa 0.34 and stroma 0.36 are higher in MSS.
  - CONCH (gated) would probably do better.
- **Tissue composition as features** (0.40–0.55): the NCT classes on their own do not predict MSI across hospitals. They work as a tumour filter, not as features.
- **Texture features** (0.59) and the starter baseline (0.45, worse than chance on unseen hospitals).

## Limitations
- **Optimistic choice of best model.** We picked the best of ~70 configurations by CV, and the ensemble members were chosen after seeing their scores. The real test AUROC will likely be lower; a few hundredths is a reasonable guess.
  - The Midnight result is robust across variants (0.79–0.85 over 12 pooling/resolution/site-correction settings), which reduces this worry. A pure "first-try" Midnight mean pooling already gets 0.84.
- **Few positives.** 48 MSI, 27 of them from 3 hospitals. The CIs are wide (±0.07).
- **Unseen test hospitals.** Their stain and case mix may differ. The site-corrected variants (leakage ≈0.01) are the safer fallback if the test hospitals look very different.
- **Not interpretable.** The best model is a black box. Track A (0.74) stays the interpretable story. The Track A + foundation-model ensemble (0.84) is a middle ground.
- **Submission scores are average ranks.** The best submission's `prob_msi` is an average of within-cohort percentile ranks: good for AUROC, but **not a calibrated probability**.

## Recommendation for the final submission
- **Main:** `comparison/submission_best.csv`, the Midnight + Phikon-ComBat ensemble. CV 0.86, 54% of tests saved at ≥90% sensitivity. It was refit on all 265 training patients; the per-site correction was applied transductively to the 8 test hospitals.
- **If the jury weighs interpretability:** present Track A for the biology (TILs, nuclear landscape) and show the foundation-model result as the "how far can it go" upper bound. Alternatively submit `test_pred/ens_trackA_midnight_phikon.csv` (0.84).

## Gated models: access needed (no HF token was available)
Request access on Hugging Face, then `huggingface-cli login` on the cluster, and rerun `sbatch -J emb_<m> slurm/embed.sbatch <m> --nct`:
- `MahmoodLab/UNI`, `MahmoodLab/UNI2-h`
- `MahmoodLab/CONCH` (also `pip install git+https://github.com/Mahmoodlab/CONCH`)
- `paige-ai/Virchow2`
- `bioptimus/H-optimus-0`, `bioptimus/H-optimus-1`
- `histai/hibou-b`

Models used, all open: `owkin/phikon`, `owkin/phikon-v2`, `kaiko-ai/midnight`, `vinid/plip`, torchvision ResNet-50.

## Files and how to rerun
- `common.py`: shared harness (splits, inner-CV logistic regression, metrics, site leakage).
- `run_references.py`: starter baseline, ImageNet ResNet, Track A re-evaluation. Runs locally.
- `cluster/`: the cluster scripts:
  - `embed.py`: GPU embeddings at 1x, 2x and NCT.
  - `fm_eval.py`: pooling, zero-shot, tissue classifier, site adjustment.
  - `mil.py`: ABMIL, top-k and DANN.
  - `texture.py`
  - `cnn_ft.py`
  - `slurm/*.sbatch`, `slurm/env.sh`
  - `sync_up.sh`, `sync_down.sh`
- `ensembles.py`, `make_report.py`: build `results.csv`, `within_site_auroc.csv`, `plots/` and `submission_best.csv`.
- Per approach: `oof/<name>.csv` (patient_id, seed, prob), `test_pred/<name>.csv`, `meta/<name>.json` (hardware, runtime), `reps/<name>.csv.gz` (patient representation used for leakage).

## Data on the cluster: how to delete
- **What is there:** everything is under `/scratch/heinzlmeier/msi_hack/` (chmod 700, owner only). It holds the copied dataset, `tiles_u8.npy`, the embeddings, the NCT-CRC download, the Python env and the caches. Nothing was written to `/home`.
- **To delete it all:** `ssh embl 'rm -rf /scratch/heinzlmeier/msi_hack'`.
