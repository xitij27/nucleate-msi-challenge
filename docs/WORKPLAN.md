# Work plan: the remaining work, split for parallel execution

This plan splits the remaining work into work packages (WP0–WP6) that team members run on their own PCs. Results pool through git: every package logs to the same ledger with the same folds, so any two experiments can be compared directly. `RESULTS.md` section 1 says where we stand.

- Status: **proposal**, to agree at kickoff. Fill in names and times in section 5.
- Every package follows `BOUNDARIES.md`. This document adds only the rules for working in parallel (section 2).

Contents
1. Where we stand and what is left
2. How we pool results
3. Before anyone starts (lead)
4. Work packages
5. Who does what, and when
6. Before you push

---

## 1. Where we stand and what is left

| Experiment | AUROC | Sibling shift (score SD) | Verdict |
|---|---|---|---|
| Organisers' baseline | 0.562 | −0.88 | barely above chance; memorises institutions |
| Kather-100K tissue composition | 0.589 | +0.53 | the classifier follows the stain, not the tissue; unusable |
| Phikon probe | **0.784** | −0.21 | best score, moderate institution memory |
| ResNet50 probe | 0.734 | −0.00 | ties with Phikon; no measurable institution memory |

The open questions, one per package:

| Question | Package |
|---|---|
| Q1. Can we remove Phikon's institution memory and keep its signal? | WP1 |
| Q2. Does a pathology encoder that never saw TCGA (UNI) keep the signal with less institution memory? | WP2 |
| Q3. How far does named biology (TILs, mucin, architecture, nuclei) get on its own? This is Phase 3, the main interpretable model. | WP3 |
| Q4. Can we tie the embedding signal to tissue types and concepts the jury can see? | WP4 |
| Q5. Does aggregation smarter than the mean help, with 48 positives? | WP5 |
| Q6. Which pipeline do we lock, what is its honest (nested) estimate, and how does it fail? | WP6 |

All packages can start at once. Each needs only the repository, the data and the cached embeddings that already exist; the later hand-offs are optional extensions (section 5.2).

---

## 2. How we pool results

### 2.1 One repository, one ledger, the same folds

- Everyone works on `main` of the private GitHub repository. Run `git pull --rebase` before you start and before every push, and push small commits often.
- The folds are fixed by the patient order (`harness.load_patients`) and the seeds. They are identical on every machine **if the environment is built from `requirements-lock.txt`**. Do not upgrade packages. A package that needs a new dependency asks WP6, who adds it to the lock file.
- `results/experiments.csv` merges by union (`.gitattributes`): when two teammates add rows, a pull keeps both, without a conflict. This works because the harness rewrites existing rows byte for byte (checked). Two consequences:
  - only WP6 changes the ledger's columns (`harness.evaluate`); a changed header breaks the union;
  - two machines logging the **same name** leave two rows. Check after every pull:

    ```bash
    .venv/bin/python -I -c "import pandas as pd; n = pd.read_csv('results/experiments.csv').name; assert n.is_unique, list(n[n.duplicated()])"
    ```

### 2.2 What goes where

| What | Where | In git? |
|---|---|---|
| Your experiment | `notebooks/NN_<topic>.ipynb`, with the number reserved in section 4. Same pattern as notebooks 02–04: a `RERUN` flag, and `harness.show` when not re-running | yes, with outputs |
| Shared or slow code (tile features, a new encoder) | `scripts/`, run from the terminal | yes |
| Ledger row and out-of-fold scores | `results/experiments.csv` and `results/oof/<name>.csv`, both written by `harness.evaluate` | yes |
| Small per-tile tables (features, concept scores; up to about 10 MB) | `derived/tile_<topic>.csv` | yes |
| Embeddings, weights, external data | `cache/` | no: the team drive, inside the team only |
| Tile images and the organisers' metadata | `participant_starter_kit/data/` | never |
| Findings | the closing "What this means" cell of your notebook; WP6 copies them into `RESULTS.md` | yes |

Ownership keeps merges clean:
- You own your notebooks, your scripts, and your ledger rows with their oof files. Do not edit or re-run someone else's notebook in place, because a merge conflict in notebook JSON is unreadable. To check a teammate's result, execute their notebook into a copy outside the repository (WP0, step 4).
- WP6 owns the shared files: `scripts/harness.py`, `scripts/boundary_checks.py`, `docs/RESULTS.md`, `README.md` and `requirements-lock.txt`.

### 2.3 Names and the configuration budget

- Experiment names are unique across the team. Each package in section 4 lists its planned names, which reserves them. Any extra name starts with the package tag, such as `wp5_abmil_uni`.
- Every logged run counts towards the number of configurations we report (`BOUNDARIES.md` B6), failures included.
  - **Budget: at most 6 logged configurations per package.**
  - Write each one in the package's notebook, with its reason, before it runs.
  - Debug with `log=False, n_perm=0`.
- A result enters the pool only as a full run:
  - 5 seeds, `n_perm=50`, `n_draws=200`;
  - `frozen=` for any model that tunes inside `fit_predict` (B4, step 5);
  - `notes` that name the features and why, and for any external model its training data, whether that includes TCGA, and whether labels were used (B11).

### 2.4 What makes a candidate

This rule is proposed now, so that every package aims at the same target. WP6 confirms it in the pre-specification (B19). A configuration is a **candidate for the final pipeline** if:
1. it beats the permutation null, and the permuted runs centre near 0.5: no `no-signal`, `perm-leak` or `inst-rate` flag (B13);
2. its sibling shift and its control shift are both within ±0.10 score SD, half of the colour-only model's 0.20 (Phikon today: −0.21 and +0.21; ResNet50: −0.00 and +0.04) (B4);
3. its colon-only AUROC is within 0.03 of its pooled AUROC, and no institution with at least 3 positives is ranked below 0.5 (B15);
4. its AUROC with bags cut to 20 tiles is within 0.07 of its full AUROC, the noise level for that change measured in `RESULTS.md` section 2 (B10).

Among candidates, the highest AUROC wins. Differences below 0.05 are ties, and ties go to the simpler or more interpretable model (`APPROACHES.md` 1.3). Today only `probe_resnet50` qualifies.

### 2.5 The test set

Only WP6 predicts the test set, once, with the locked pipeline (B20). No other notebook writes test predictions.

---

## 3. Before anyone starts (lead, about 30 min)

1. Commit and push the current state: notebooks 02–04, `scripts/embed_tiles.py`, `derived/tile_tissue.csv` (the rule gate every package uses), `results/oof/`, `docs/RESULTS.md`, `.gitattributes` and this plan. Add every teammate to the private repository.
2. Put these on the team drive, which stays inside the team (README, "Rules we follow"):
   - the organisers' `data/` folder (1.9 GB);
   - `cache/kather100k.npz`, `cache/phikon.npz` and `cache/resnet50.npz` (200 MB);
   - `cache/external/crc_val_he_7k/` (public, CC BY 4.0), for WP4.
3. Move the bag-building cell of notebook 04 into `scripts/harness.py` as one function, for example `gated_bags(encoder)`: the B1-gated training tiles of `cache/<encoder>.npz`, aligned with `load_patients()`. Use it in notebook 04. WP1, WP2, WP4 and WP5 then all build bags from the same tiles.
4. Ask the organisers whether the submitted CSV may use the colon/rectum location (`APPROACHES.md` section 4, item 1).
5. Gated models: WP2 and WP4 request access today with their own Hugging Face accounts (UNI, H0-mini, CONCH). Approval can take a day.

---

## 4. Work packages

Costs are wall-clock times on the NucBox (Ryzen 7 8845HS, 16 threads); a 4-core laptop takes about 2.5–3 times as long. One full harness evaluation is about 950 fits, which takes about 7 min for a linear probe.

### WP0. Setup (everyone, under an hour)

1. Clone the repository, copy the data folder from the team drive into `participant_starter_kit/data/`, and build `.venv` from the lock file (README, "Setup").
2. Copy the cache files your package needs into `cache/`. Do not re-encode them: copied embeddings reproduce our numbers exactly, but re-encoded ones may differ in the last digits.
3. `.venv/bin/python -I scripts/harness.py` must end with `self-check passed`.
4. Prove that your machine reproduces the logged results. This command executes notebook 04 into a copy and leaves the repository untouched:

   ```bash
   .venv/bin/jupyter nbconvert --to notebook --execute notebooks/04_embedding_probes.ipynb --output-dir /tmp/nbcheck
   ```

   If your environment differs, it fails with "this code does not reproduce the logged scores". Fix that before you log anything.

### WP1. Remove the institution from the embeddings (light; any laptop)

Answers Q1. Needs `cache/phikon.npz` and `cache/resnet50.npz`. Notebook `05_site_removal.ipynb`.

1. `wp1_phikon_lda` (A5, B14):
   - Inside `fit_predict`, fit a shrinkage LDA on institution (`LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")`) to the mean embeddings of the training fold's **MSS patients only**.
   - Orthonormalise its directions and project them out of the training and validation means, then fit `tuned_logreg`.
   - The frozen variant freezes C only. The LDA is refitted in every draw, because it is fitted, not tuned.
   - The harness's institution predictability (meter a) reads the raw bags. Compute it yourself on the projected means, fitted inside folds: re-checking after removal is B14's rule.
2. `wp1_resnet50_lda`: the same on ResNet50. Run it only if step 1 lowers Phikon's sibling shift.
3. `wp1_fusion`: Phikon and ResNet50 together, using whichever of the raw or step-1 features was cleaner.
   - Concatenate both encoders' columns per tile (the gated tiles are the same), and split them again inside `fit_predict`.
   - Fit one tuned probe on each encoder, and average their standardised scores with equal weights, so nothing extra is tuned.
4. `wp1_phikon_meansd`: the per-patient mean and SD of the embedding (E2). The SD measures heterogeneity (C7). Check `auroc_sub20`, because an SD over fewer tiles is noisier.

Done when either the best configuration meets the candidate rule (section 2.4) at an AUROC within 0.05 of Phikon's 0.784, or we know that removing the institution costs the signal. Either answer is a slide.

### WP2. New pathology encoders (heavy; the NucBox or the strongest PC)

Answers Q2. Needs the data and gated access. Encoders go in `scripts/embed_tiles.py`; the evaluation goes in notebook `06_new_encoders.ipynb`.

For each encoder:
1. Add a loader to `ENCODERS` in `scripts/embed_tiles.py`, following the `phikon` pattern, with the normalisation from the model card.
2. Encode all 17,283 tiles and upload `cache/<encoder>.npz` to the team drive.
3. In notebook 06, evaluate the same probe as notebook 04: `tuned_logreg` with `frozen=`.
4. Record the model's training data, whether that includes TCGA, and whether labels were used (B11).

| Order | Name | Model | Why | Access | Encoding time |
|---|---|---|---|---|---|
| 1 | `probe_uni` | `MahmoodLab/UNI`, ViT-L/16 (loads with timm; see the model card) | Its pretraining **excludes TCGA**, so it tests whether Phikon's institution memory comes from seeing TCGA slides | gated | about 1.5 h |
| 2 | `probe_h0mini` | `bioptimus/H0-mini`, ViT-B (timm) | Distilled from a much larger model, yet cheap enough for a CPU | gated | about 25 min |
| 3 | `probe_hibou_b` | `histai/hibou-b`, ViT-B/14 | Open, with a different, proprietary training set | open; needs `trust_remote_code`, so read its code first | about 30 min |
| 4 | `wp2_<best>_hedtta` | the best of 1–3, or Phikon | A3: average each tile's embedding over 4 HED-jittered copies with a fixed seed. Does stain augmentation lower the sibling shift? | – | 4× the encoder's time |

Done when each encoder's probe is logged and its cache file is on the drive. Hand-off: WP1, WP4 and WP5 may re-run their best configuration on the best new encoder, one configuration each from their budget.

### WP3. Handcrafted biology: the interpretable model (medium; any PC with 4+ cores)

Answers Q3. Needs only the data. Tile features go in `scripts/bio_features.py`; the model goes in notebook `07_bio_features.ipynb`.

1. **Pre-register the features first** (B7).
   - Write 15–25 patient-level features into the notebook's first cell, each with its definition, hallmark (`DATA.md` 8.3) and expected sign.
   - Commit and push that cell **before** computing any label association.
   - Use fractions, densities and means only, never counts (B9, B10).

   A suggested set, from `APPROACHES.md` C2–C7:
   - TILs: lymphocyte density per mm² of tissue, and the share of lymphocytes touching epithelium (intraepithelial);
   - mucin: fraction of the tissue area;
   - architecture: lumen fraction, and solid fraction (cellular area without lumens);
   - necrosis: area fraction of eosinophilic debris with nuclear fragments (expected lower in MSI);
   - nuclei: mean area, coefficient of variation of area (pleomorphism), eccentricity, and the H-channel GLCM contrast and homogeneity;
   - heterogeneity: the SD across a patient's tiles of lymphocyte density, mucin fraction and nuclear area (C7).
2. Write `scripts/bio_features.py`. Per tile:
   - colour deconvolution (`skimage.color.rgb2hed`), with the H channel z-scored **within each tile** (A1);
   - nuclei by Otsu thresholding plus a distance-transform watershed, measured with `regionprops`, and GLCM texture;
   - lymphocytes are small (about 12–14 px), round, dark, homogeneous nuclei.

   Run it on all 17,283 tiles with a process pool (minutes to an hour) and write `derived/tile_bio.csv` for train and test tiles.
3. Spot-check before modelling, as in `RESULTS.md` 3.3:
   - montages of the tiles with the highest and the lowest lymphocyte density and mucin fraction;
   - each feature's distribution by institution.

   A feature that jumps at one institution measures stain, so fix its threshold before going on. This is the lesson of the Kather classifier.
4. `wp3_bio_enet`: per-patient means over B1-gated tiles, then an elastic-net logistic regression with its strength tuned in an inner institution-grouped CV, and `frozen=`. Print the coefficient signs next to the expected ones (`APPROACHES.md` F).
5. `wp3_bio_til`: lymphocyte density alone, unpenalised, one parameter. How far does the strongest single hallmark go?
6. `wp3_bio_lgbm` (optional): a shallow LightGBM on the same features, with SHAP.

Done when `wp3_bio_enet` is logged with its coefficient signs and leakage meter. Its institution predictability should sit far below Phikon's 0.81 (raw colour: 0.32). Even at an AUROC of 0.65–0.70, a clean, sign-correct model is the biology half of the story. Hand-off: `derived/tile_bio.csv` for WP4 (step 5) and WP6 (failure modes).

### WP4. Tissue map and named concepts (medium; any PC)

Answers Q4. Needs `cache/phikon.npz` and the Kather validation tiles (`cache/external/crc_val_he_7k/`). Notebook `08_tissue_concepts.ipynb`.

1. **A tissue probe on Phikon embeddings**, the first open route in `RESULTS.md` 3.4.
   - Encode CRC-VAL-HE-7K (7,180 labelled tiles, about 9 min) with Phikon. `embed_tiles.py` needs a mode that encodes a folder of class subfolders; its `--check` path does this for `kather100k` only.
   - Fit a multinomial logistic regression and report its 5-fold accuracy per class.
   - Optional: train on the full NCT-CRC-HE-100K (about 11 GB, about 2 h to encode) and check on the 7K set.
2. **Spot-check it on our tiles** exactly as in `RESULTS.md` 3.3:
   - 10 random tiles per predicted class;
   - each class's call rate by institution and by test site.

   It passes if the montages look right and no institution stands out the way Indivumed's "mucin" did (34–48% of its tiles, against at most 8% elsewhere). If it fails, re-normalise our tiles to the Kather colour target (A2) and repeat once.
3. If it passes, run two configurations:
   - `wp4_tissue_lym_muc_deb`: notebook 03's composition model on the new tissue map, with the same three pre-registered features, so it compares directly with `tissue_lym_muc_deb`;
   - `wp4_phikon_tumgate`: the Phikon probe on tumour tiles only, the mean over tiles with P(TUM) ≥ 0.5. Patients with no such tile keep all gated tiles.
4. **Concept scores** (D4), with `vinid/plip`, a CLIP model that loads with `transformers`, so no new package:
   - Fix the prompts before scoring. Use those in `APPROACHES.md` D4 (tumour-infiltrating lymphocytes, mucinous adenocarcinoma, signet ring cells, necrotic debris, solid sheets of tumour cells), plus a neutral "normal colon mucosa".
   - Per tile, take the softmax over the prompts; per patient, take the mean. Fit a logistic regression on the named concepts: `wp4_concepts_plip`.
   - PLIP was trained on pathology images posted on Twitter; whether any come from TCGA is unknown, so declare that (B11).
   - CONCH (gated, with its own package) replaces PLIP if access arrives.
5. Bridge figures for the slides: correlate the Phikon tile scores with WP3's lymphocyte density and with the tissue map. The linear probe scores single tiles directly (notebook 04).

Done when the tissue probe has passed or failed its spot-check and the concept model is logged. Either way, the montages go into the failure-mode story.

### WP5. Aggregation beyond the mean (medium; long background runs)

Answers Q5. Needs `cache/phikon.npz` (and `cache/resnet50.npz`). Notebook `09_aggregation.ipynb`.

1. `wp5_phenotypes_k8` (E3):
   - k-means with k = 8, fitted on the training fold's tiles inside `fit_predict`. k is fixed now, not tuned (B6).
   - Each patient becomes its cluster-fraction histogram, then `tuned_logreg` with `frozen=`.
   - Show 10 tiles per cluster and name the clusters. This is the interpretable half of the package.
2. `wp5_abmil_phikon` (E4): gated attention-MIL in torch.
   - Keep it small: hidden size 64–128, dropout 0.25, weight decay 1e-4.
   - Choose the epoch count by early stopping on an inner institution-grouped split of the training fold, never on the outer fold (B5).
   - Average 5 initialisations inside `fit_predict`.
   - Softmax attention is size-invariant, but check `auroc_sub20` anyway (B10).
   - For `frozen=`, fix the epoch count at the value chosen on all training patients.
3. **Time it first.** Time one fit and multiply by about 950: that is one full evaluation. Debug with `n_perm=0, log=False`, then run the logged evaluation once, overnight or in the background (`nohup`).
4. One more configuration from the budget: the better of steps 1 and 2 on the best WP2 encoder, if there is one.

Done when both are logged and compared with `probe_phikon` (`harness.compare`). With 48 positives, a tie with the linear probe is the expected outcome, and a tie favours the simpler probe.

### WP6. Integration, final pipeline, submission and slides (light compute; continuous)

Answers Q6. Owns the shared files (section 2.2). Notebook `10_final.ipynb`.

1. **Pool continuously.** After each teammate's push:
   - pull and run the duplicate-name check;
   - `harness.compare` the new result with `probe_phikon` and `probe_resnet50`;
   - copy the package's findings into `RESULTS.md`: the summary table in section 1, and the details in one section per package.
2. **Test-prediction code.**
   - Retrain the locked pipeline on all 265 training patients and score all 95 test patients from their B1-gated tiles. Every test patient must get a score; a patient with no gated tile uses all its tiles.
   - Write `submission_<TeamName>.csv`. Assert that it has 95 unique `patient_id`s matching `test_metadata.csv`, and no missing values.
   - Test the plumbing on the organisers' baseline. Its test predictions are already known (`RESULTS.md` section 2), so this is not a look at the test set.
3. **Location prior** as a separate, clearly labelled analysis (`APPROACHES.md` section 4, item 1). It goes into the CSV only if the organisers allow it.
4. **Pre-specify** at M3 (B19). Write the pipeline, the primary metric, the candidate rule (section 2.4) and the required checks into `docs/PRESPEC.md`, and commit it before the final run.
5. **Nested CV** of the final choice (B6), `wp6_final_nested`:
   - a `fit_predict` that, inside each outer training fold, picks among the finalists (at most one per package) by an inner institution-grouped CV and the rule of section 2.4, then predicts;
   - run it with the full permutation controls around the whole pipeline, selection included (B13). This is the number on the slides.
6. **Failure modes** (`APPROACHES.md` F):
   - the final model's out-of-fold false positives and false negatives, with tile montages, explained with WP3's features;
   - Greater Poland, which the baseline ranks backwards and which is the sibling of test site EI;
   - small bags.
7. **Predict the test set once** (B20). Inspect the scores by test site without adjusting them (B21). Time the final pipeline end to end on the 15 W laptop.
8. **Slides** along the four-part template, with figures from WP3 and WP4.

---

## 5. Who does what, and when

### 5.1 Assignment by team size

Give WP2 the machine with the most cores. WP3 and WP5 come next, for the parallel feature extraction and the long MIL runs. WP1, WP4 and WP6 run on any laptop.

| People | Person 1 | Person 2 (most cores) | Person 3 | Person 4 | Person 5 |
|---|---|---|---|---|---|
| 3 | WP6, WP1 | WP2, WP5 | WP3, WP4 | | |
| 4 | WP6, WP1 | WP2, WP5 | WP3 | WP4 | |
| 5 | WP6 | WP2 | WP3 | WP4 | WP1, WP5 |

### 5.2 Hand-offs

| From | To | What | Needed for |
|---|---|---|---|
| Lead (section 3) | everyone | the pushed repository, the team drive, `harness.gated_bags` | WP0 |
| WP2 | WP1, WP4, WP5 | `cache/<encoder>.npz` of a better encoder | one optional re-run each |
| WP3 | WP4, WP6 | `derived/tile_bio.csv` | bridge figures, failure modes |
| every package | WP6 | one nominated finalist (its ledger name), by M3 | nested CV |

### 5.3 Milestones

Fill in the times at kickoff.

| Milestone | When | Done when |
|---|---|---|
| M1 Setup | | everyone passes WP0; WP3's feature list is pushed |
| M2 First results | | every package has pushed at least one full, logged configuration |
| M3 Freeze | | every package has nominated at most one finalist; the pre-specification is pushed; after this, no new configurations except WP6's |
| M4 Lock | | nested CV has run; the final pipeline is chosen by the pre-specified rule |
| M5 Submit | | the test set is predicted once, the CSV is checked, the slides are done |

---

## 6. Before you push

- [ ] `git pull --rebase`, then the duplicate-name check (section 2.1).
- [ ] Every logged run is a full run, with `frozen=` where the model tunes (section 2.3).
- [ ] `notes` name the features, why they were chosen, and any external model's training data (B11).
- [ ] Committed: your notebook with its outputs, your scripts, the ledger row, `results/oof/<name>.csv` and any `derived/tile_<topic>.csv`.
- [ ] Not committed: `cache/`, the data, and any file of another package that re-running changed (`git checkout` it).
- [ ] Your notebook's closing cell says what the result means and answers the checklist in `BOUNDARIES.md` section 8.
