# MSI from routine H&E

Predicting microsatellite instability in colorectal cancer from at most 50 H&E tiles per patient. Imaging Track, Nucleate × LAB³ Bio-Hackathon Mainz 2026.

### Team

<table>
  <tr>
    <td align="center" width="16.6%"><h3>Kshitij<br>Parashar</h3><a href="https://github.com/xitij27">@xitij27</a></td>
    <td align="center" width="16.6%"><h3>Luis<br>Heinzlmeier</h3><a href="https://github.com/LuisHeinzlmeier">@LuisHeinzlmeier</a></td>
    <td align="center" width="16.6%"><h3>Miguel<br>Mioskowski</h3><a href="https://github.com/migge898">@migge898</a></td>
    <td align="center" width="16.6%"><h3>Salim<br>&nbsp;</h3>&nbsp;</td>
    <td align="center" width="16.6%"><h3>Lea<br>Badura</h3><a href="https://github.com/lea0336">@lea0336</a></td>
    <td align="center" width="16.6%"><h3>Venu<br>Gudipati</h3><a href="https://github.com/Venugudipati">@Venugudipati</a></td>
  </tr>
</table>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/hero-still.jpg">
  <img src="assets/readme/hero.svg" width="100%" alt="The pipeline on one H&E field. The tumour gate scores 36 tiles and keeps 20. Model 1: on one tile StarDist outlines 132 nuclei, 51 are called lymphocytes, the epithelium is outlined, and features go to an elastic net. Model 2: the kept tiles become Phikon embeddings, their mean goes to a logistic regression, and the score is 0.34.">
</picture>

<sub>Real model output on a public slide with selected views (<a href="docs/SUMMARY.md#about-the-animation">details</a>). Tissue: <a href="https://doi.org/10.5281/zenodo.53169">Kather et al. 2016</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, cropped and annotated. Not challenge data.</sub>

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/pipeline-dark.svg">
  <img src="assets/readme/pipeline-light.svg" width="100%" alt="Two models. Model 1: StarDist segments nuclei on every tissue tile, lymphocytes and epithelium are called, 116 features per patient are measured, and an elastic net gives one MSI score. Model 2: a gate keeps tiles with P(tumour) of at least 0.5, frozen Phikon encodes each into 768 numbers, they are averaged per patient, and a logistic regression gives one MSI score.">
</picture>

The final Model 2 uses three encoders: Midnight, kaiko ViT-B/8 and Phikon.

## Results

**0.866** AUROC in cross-validation, **0.817** when the model selection is nested. The organisers quote 0.69 for a GPU CNN.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/results-dark.svg">
  <img src="assets/readme/results-light.svg" width="100%" alt="Patient-level AUROC. Shared harness: Organisers' baseline, re-scored 0.562; ResNet50 0.734; Phikon 0.784; UNI 0.810; Phikon, tumour tiles 0.812. GPU comparison: Model 1: StarDist features 0.772; kaiko ViT-B/8, tumour tiles 0.836; Midnight, tumour tiles 0.858; Midnight + ComBat (site-corrected) 0.835; Model 2: 3-encoder ensemble 0.866; Model 2, with selection nested 0.817. References: random 0.50, organisers&#39; CNN 0.69.">
</picture>

<sub>265 training patients, 48 MSI, grouped by institution. The panels use different folds, so compare within a panel. No test score: the jury holds the labels.</sub>

## Does it learn the hospital?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/leakage-dark.svg">
  <img src="assets/readme/leakage-light.svg" width="100%" alt="Balanced accuracy of predicting the hospital from the embedding, without and with ComBat. Midnight 0.63 to 0.03, AUROC 0.855 to 0.835. kaiko ViT-B/8 0.70 to 0.02, AUROC 0.836 to 0.830. Phikon 2x 0.77 to 0.02, AUROC 0.819 to 0.814. The final ensemble is not corrected: 0.77, AUROC 0.866.">
</picture>

<sub>ComBat removes the hospital signal for at most 0.02 AUROC, but also the colon/rectum difference. The final ensemble is not corrected. <a href="docs/SUMMARY.md#hospital-leakage">All corrections and checks</a>.</sub>

## Traps we found in the data

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/traps-dark.svg">
  <img src="assets/readme/traps-light.svg" width="100%" alt="All 27 bags under 50 tiles are MSS, so tile count leaks the label. 24% of colon and 3% of rectal training patients are MSI, and the site code tells which. 7 of 8 unseen test hospitals are in training under another code. Colour alone identifies the hospital at 3.5 times chance, even after normalisation.">
</picture>

## Run it

```bash
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

The tiles are not included, because the event rules forbid sharing them. [Setup](docs/SETUP.md) covers the data, the notebooks and the harness. The [demo](demo/README.md) runs locally.

**Docs:** [Summary](docs/SUMMARY.md) · [Data](docs/DATA.md) · [Approaches](docs/APPROACHES.md) · [Rules](docs/BOUNDARIES.md) · [Results](docs/RESULTS.md) · [Work plan](docs/WORKPLAN.md)
