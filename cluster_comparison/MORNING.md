# Good morning: what happened overnight

**Short version.**
- The foundation-model result holds up after the stricter, fairer re-check. The honest number to expect on new hospitals is **AUROC ≈ 0.82** (nested CV). The naive "best of many" number was 0.87.
- The final submission is `comparison/submission_final.csv`: 95 rows, with `prob_msi` now a real, calibrated probability.

## What changed
1. **Folds grouped by institution, not by site code.**
   - Some hospitals have two TCGA codes (e.g. Indivumed AA+AG), so the old folds could mix them.
   - The ranking barely moved, and most scores stayed the same or went slightly up. Midnight: 0.85 → 0.86. Track A: 0.74 → 0.77.
2. **Controls passed.**
   - Shuffled labels give AUROC 0.50–0.51.
   - Capping every patient at 40 tiles changes nothing (MSI patients all had 50 tiles; some MSS patients had fewer).
   - Sibling site codes look alike: the site classifier mixes them up about 5× more often than chance. This justifies the institution grouping.
3. **Honest model selection (nested CV).**
   - Inside every outer fold, the best model or ensemble was chosen with the pre-registered rule, using inner folds only. The result was then scored on the held-out institutions.
   - This gives **0.817 ± 0.024**, about 0.05 below the naive best (0.866). That gap is the cost of choosing among ~100 models.
4. **New open models.**
   - kaiko ViT-B/8 (0.84) is the best newcomer.
   - CTransPath, Lunit ViT-S/8, kaiko ViT-S/16 and ViT-L/14 are 0.77–0.80.
   - Gated models (UNI, CONCH, Virchow, H-optimus, Hibou) were skipped because there was no Hugging Face access.
   - Midnight needs both the CLS token and the patch-token mean: CLS alone gives 0.76.
   - Test-time augmentation (8 flips/rotations) and 1x+2x multi-scale did not help (0.854 and 0.848 vs 0.855).
5. **MIL fixed.** With a fixed 12 epochs and 5 averaged seeds instead of noisy early stopping, MIL goes from 0.73 to **0.85**. It is competitive, but not better than the simple recipe.
6. **Biology bridge.** Midnight's tile-level MSI score rises with intra-epithelial lymphocytes (TILs) and falls with large, elongated non-lymphocyte nuclei. These are the same features Track A found. Midnight embeddings predict Track A's TIL density per tile with R² = 0.59. See `plots/bridge_montage.png`.

## Final ranking (institution-grouped CV, mean of 5 seeds)
| # | approach | AUROC |
|---|---|---|
| 1 | Ensemble: Midnight-tumour + kaiko-B/8-tumour + Phikon-2x-tumour (weights 0.5/0.25/0.25, chosen inside CV) | 0.866 |
| 2 | Midnight 1x, tumour tiles (p > 0.7) | 0.858 |
| 3 | Midnight + Phikon ensemble (last night's submission) | 0.855 |
| 4 | Top-k MIL, fixed epochs, 5 seeds (Midnight) | 0.851 |
| 5 | kaiko ViT-B/8 tumour tiles | 0.836 |
| 6 | Midnight + ComBat (no hospital signal left: leakage 0.03) | 0.835 |
| – | **Nested estimate of "pick the best" (the honest number)** | **0.817** |
| – | Track A biological features | 0.772 |
| – | ImageNet ResNet / starter baseline | 0.680 / 0.481 |

## What the pre-registered rule picked
- **Rule:** take the best single model; prefer an ensemble if it is within 0.02; prefer a site-corrected variant if leakage > 0.3 and it is within 0.02.
- **Pick:** the 3-encoder ensemble (rank 1 above). Its leakage is high (0.76), but no site-corrected variant came within 0.02 (best one: 0.835), so the rule keeps it.
- **File:** `submission_final.csv`. `submission_best.csv` from last night is unchanged.

## Caveats
- **Wide uncertainty:** 48 MSI patients, so the 95% CI is about ±0.065.
- **Test hospitals:** 94 of 95 test patients come from institutions seen in training under another code. The test is probably closer to the original site-grouped CV, and institution-grouped CV is the cautious estimate.
- **Rectum:** 22 test patients have rectal cancer, and training has only 2 MSI rectal cases. Colon-only AUROC is 0.89; rectum performance is unknown.
- **Not interpretable:** the chosen model is a black box. For the jury, pair it with Track A and the biology-bridge montage.

Details: `COMPARISON.md`, section "Overnight: institution-grouped results"; `results.csv` (now with `cv_grouping`, `colon_only_auroc`, `nested` columns); `nested_summary.json`; `control_*.csv`.
