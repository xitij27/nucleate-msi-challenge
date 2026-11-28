# MSI prediction: overnight findings (EMBL cluster)

Comparison of ~100 MSI approaches on identical patient folds, re-checked with **institution-grouped** CV (sibling TCGA site codes such as Indivumed AA+AG are kept in the same fold), with controls and nested model selection.

- **Start here:** [`MORNING.md`](MORNING.md) (one page, plain language)
- Full report: [`COMPARISON.md`](COMPARISON.md), section "Overnight: institution-grouped results"
- All configurations: `results.csv` (columns `cv_grouping`, `colon_only_auroc`, `nested`)
- **Submission:** `submission_final.csv` (95 rows, calibrated `prob_msi`); the earlier `submission_best.csv` is kept for reference
- Interpretable StarDist/lymphocyte approach ("Track A"): branch `luis-stardist-lymphocytes`

## Headline

| Approach | Institution-grouped CV AUROC |
|---|---|
| **Ensemble Midnight + kaiko ViT-B/8 + Phikon-2x, tumour tiles (weights chosen inside CV)** → `submission_final.csv` | **0.866** |
| Midnight 1x, tumour tiles | 0.858 |
| Top-k MIL, fixed epochs, 5 seeds | 0.851 |
| kaiko ViT-B/8, tumour tiles | 0.836 |
| Midnight + ComBat (site leakage 0.03) | 0.835 |
| **Nested estimate of "pick the best" (honest expectation)** | **0.817 ± 0.024** |
| Track A interpretable features | 0.772 |
| ImageNet ResNet-50 / starter baseline | 0.680 / 0.481 |

## Key findings
1. **Institution grouping barely changes the ranking.** Scores stayed the same or rose slightly.
2. **Controls pass.**
   - Label permutation gives 0.50–0.51 (`control_perm.csv`).
   - Capping every patient at 40 tiles changes nothing (`control_bag.csv`).
   - The site classifier confuses sibling codes about 5× more than chance (`control_sibling.csv`), which justifies the institution grouping.
3. **Selection cost ≈ 0.05.** Nested CV gives 0.817 vs a naive best of 0.866.
4. **Recipe details.**
   - Midnight needs CLS + mean patch tokens (CLS alone: 0.76).
   - TTA and 1x+2x multi-scale do not help.
   - Among new open encoders, kaiko ViT-B/8 is best. CTransPath, Lunit ViT-S/8 and kaiko S/16 and L/14 reach 0.77–0.80.
5. **Biology bridge.**
   - Midnight's tile MSI score rises with intra-epithelial lymphocytes and falls with large elongated non-lymphocyte nuclei, matching Track A.
   - Midnight embeddings predict Track A's TIL density per tile with R² = 0.59 (`plots/bridge_montage.png`).

## Caveats
- **Wide CI:** about ±0.065 with only 48 MSI patients.
- **Test sites:** 94 of 95 test patients come from institutions seen in training under another code, so institution-grouped CV is the cautious estimate.
- **Rectum:** training has only 2 MSI rectal cases. Colon-only AUROC is 0.89; rectum performance is unknown.
- **Gated models not run** (no HF access): UNI, CONCH, Virchow, H-optimus, Hibou.

## Layout
| Path | Purpose |
|---|---|
| `common.py`, `nested.py`, `ensembles.py`, `make_report.py`, `run_references.py` | harness, nested selection, ensembles, report |
| `cluster/` | GPU embedding, evaluation, MIL, bridge scripts and SLURM jobs |
| `splits*.csv` | site- and institution-grouped folds |
| `oof*/`, `inner_inst/`, `meta*/`, `test_pred/` | out-of-fold scores, inner-CV scores, run metadata, test predictions |

Not committed: patient representations (`reps/`), caches, embeddings and tile data (event rules).
