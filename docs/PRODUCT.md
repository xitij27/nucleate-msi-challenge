# From research to product: what we pitch, and how

Written for the team on 28 November at about 05:00, eleven hours before the 16:00 freeze. It reads the event handbook (`HACKER_BioHackathon_2026_Handbook.pdf`) and TRON's challenge brief (`Imaging_Challenge_TRON_Readme.pdf`, `Imaging_Track_MSI_Challenge_Draft.pptx`) against what we have built (`REVIEW.md`). From that it proposes:
- a product;
- the evidence for it;
- a plan until 16:00;
- the deck;
- the questions to prepare.

Every number comes from the ledger, `scripts/triage_sim.py` or `scripts/review_checks.py`. All of them are **internal cross-validation on the 265 TCGA training patients, not test results**. Say so on every slide that shows one (handbook p. 11: "clearly distinguish preliminary findings ... from validated results").

Contents
1. What the event and the brief ask for
2. The product
3. How the product maps onto the brief
4. Two operating modes, with numbers
5. Safety by design
6. Target product profile
7. Cost on a CPU
8. Licences: the path from research to product
9. Precedent: MSIntuit CRC
10. Plan until 16:00
11. The demo
12. The deck
13. Questions to prepare
14. What we learned (for the collaboration slide)
15. Limitations (for the rigour slide)
16. Disclosure (required by the handbook)
17. Sources

---

## 1. What the event and the brief ask for

### 1.1 Deadlines (handbook pp. 3–4, 9)

| 28 November | What |
|---|---|
| 09:00–11:00 | Mentoring session 2, in person and online |
| **16:00** | Hacking ends; **final submission**: the deck in our assigned Google Slides, plus the brief's deliverables |
| 16:00–18:00 | Track evaluation behind closed doors: **10 min presentation + 5 min Q&A**; the top two teams per track go through |
| 19:45–20:45 | Finalist pitches in public: **5 min + 5 min Q&A**; one winner per track |

- After 16:00, "no additional development, analysis or new results are permitted"; finalists may only refine the presentation (p. 9).
- The latest version of our materials at 16:00 is the official submission. Judges must be able to open everything without anything confidential being made public (p. 9).

### 1.2 How we are judged (handbook p. 7)

| Criterion | Weight | What it asks |
|---|---|---|
| Problem–solution fit & scientific rationale | 25% | relevance, scientific reasoning |
| Solution design & feasibility | 25% | methodology, implementation feasibility |
| Progress, validation & scientific rigour | 20% | evidence, validation, limitations |
| Interdisciplinary collaboration & learning | 20% | integration of expertise, learning |
| Impact & future potential | 10% | applications, further development |

- The handbook wants "an entrepreneurial-style scientific innovation pitch rather than a conventional academic research presentation". No business model is required (p. 8).
- Its recommended structure:
  1. problem & motivation;
  2. solution & innovation;
  3. scientific & technical approach;
  4. demonstration & key findings;
  5. rigour & validation;
  6. collaboration & learning;
  7. impact & future potential.
- We must disclose significant AI and pre-existing resources (pp. 8, 12).

Collaboration and learning carry as much weight as rigour. That slide is easy to under-prepare (section 14).

### 1.3 What TRON's brief asks

- **Mission** (brief §1.4): "design and prototype a **CPU-efficient, biologically grounded pipeline** that overcomes these pitfalls and challenges the 0.69 GPU CNN benchmark – **without needing a GPU cluster**."
- **Pitfalls it names:** hospital staining bias, uninformative tiles, patient-level weak supervision.
- **Minimum objectives** (§2.1):
  - biological feature engineering;
  - domain-aware preprocessing;
  - patient-level aggregation;
  - leakage-free validation.
- **Stretch objectives** (§2.2):
  - beat 0.69 with a lightweight CPU classifier;
  - spatial cell sociology;
  - a stain-normalisation ablation.
- **The jury** (§6) weighs biological soundness, rigour against data and hospital leakage, interpretation of failure modes, and clarity.
- **Deliverables** (§5): the presentation, and optionally `submission_<TeamName>.csv` with columns `patient_id,prob_msi`, one row per test patient.
- **A correction to bring:** the brief gives about 0.5 µm per pixel. We measured about 1.1 µm per pixel (`DATA.md` 3.2, `scripts/resolution_check.py`). It changes which encoders and scales fit (`REVIEW.md` 6).

---

## 2. The product

**In one line.** A CPU-only MSI triage assistant for routine H&E:
- it ranks colorectal cancer patients by their likelihood of MSI, so confirmatory testing goes where it matters;
- it shows the tissue evidence behind each call;
- it checks itself before it is trusted at a new hospital.

**Intended use (draft).**
- Decision support for prioritising MSI/MMR testing in colorectal adenocarcinoma, from the H&E slide every patient already has.
- It never replaces IHC, PCR or NGS: every positive is confirmed.
- Research use only today.

**Who it serves.**
- **Pathologists and tumour boards in hospitals without a molecular lab.** They send tests out and wait. This is the brief's "disparities between major academic centers and smaller regional hospitals" (§1.2).
- **Oncologists.** MSI-H/dMMR decides checkpoint immunotherapy, adjuvant chemotherapy in stage II and the Lynch work-up (brief §1.1). Testing likely-MSI patients first means earlier decisions for exactly these patients. That is TRON's interest as an immunotherapy institute.
- **Lab managers where testing is universal:** fewer, better-targeted reflex tests.

**Where it sits.** After the diagnostic H&E slide is scanned, and before molecular testing is ordered. The tumour location (colon or rectum) comes from the request form.

**What it returns.**
1. **An MSI probability and a zone:** test first / test as usual / may defer (colon only).
2. **The evidence:**
   - the tiles that drive the score (the probe is linear, so the patient score is the mean of the tile scores);
   - hallmark readouts: lymphocytes in the tumour, mucin, solid growth.
3. **Flags:**
   - too little usable tissue;
   - this hospital's slides look unlike anything the model was validated on.

**Working name:** to choose. Check for clashes with existing products and trademarks first.

### 2.1 The modules

| # | Module | What it does | Built from |
|---|---|---|---|
| 1 | Tissue-quality gate | drops tiles that are > 50% background or colour-normalisation failures; too few tiles left → "insufficient tissue, test as usual" | notebook 03, `derived/tile_tissue.csv` (B1 rule gate) |
| 2 | Encoder | a frozen pathology foundation model turns each tile into an embedding, on the CPU | `scripts/embed_tiles.py` (Phikon, UNI; Midnight pending) |
| 3 | Score | standardised mean embedding → L2 logistic regression → probability; per-tile scores for the evidence panel | `harness.tuned_logreg` |
| 4 | Evidence panel | top tiles; hallmark readouts per patient against the training distribution | notebook 04 (tile scores), WP3 `derived/tile_bio.csv`, Track A |
| 5 | Clinical context | optional: tumour location shifts the score by the log odds of MSI between rectum and colon (−2.23 on all training patients) | `scripts/location_prior.py` |
| 6 | Zones | fixed thresholds: the top-20% cut for "test first", the ≥ 95%-sensitivity cut for "may defer"; rectal patients are never deferred | section 4; `scripts/triage_sim.py` |
| 7 | Monitoring | a label-free check that a hospital's slides resemble the validated ones; a random 10% audit of deferred patients | section 5 |

---

## 3. How the product maps onto the brief

| The brief asks for | Product module | Our evidence | Where |
|---|---|---|---|
| Domain-aware preprocessing: filter uninformative tiles | 1. tissue-quality gate | rule gate: > 50% background or colour failure (124 tiles); no sharpness rule, because sharpness tracks the site | `RESULTS.md` 3.1 |
| Domain-aware preprocessing: inter-hospital stain shifts | 7. hospital-shift check; models chosen by the sibling check | site fingerprints survive the colour normalisation; embeddings identify the institution at 0.79–0.81 balanced accuracy | `RESULTS.md` 4, 7, 8; `REVIEW.md` 7.2, 9 |
| Biological feature engineering, interpretable | 4. evidence panel | WP3's pre-registered hallmark features (institution predictability 0.30); Track A (0.74–0.77); Midnight's tile score tracks intraepithelial lymphocytes (R² 0.59) | notebook 07; `REVIEW.md` 3.3, 8 |
| Patient-level aggregation | 3. score = mean of tile scores | attention-MIL only ties it (0.800 vs 0.784) at 30× the compute; every tile's contribution stays visible | `RESULTS.md` 8 |
| Leakage-free validation | how we chose the model | institution-grouped CV (stricter than the brief's site-grouped CV, which leaks through sibling codes), sibling check, permutation nulls, one ledger of every configuration | `BOUNDARIES.md`; `REVIEW.md` 9 |
| Stretch: beat 0.69 with a lightweight CPU classifier | 3. the probe: a logistic regression, retrained in 0.1–3 s on a CPU | UNI 0.810, Phikon 0.784, ResNet50 0.734 (institution-grouped CV) against 0.69 (GPU CNN) and 0.562 (organisers' baseline) | ledger |
| Stretch: spatial cell sociology | 4. evidence panel | Track A: lymphocytes per mm² of epithelium, clustered lymphocytes; WP3: intraepithelial lymphocytes | Track A; notebook 07 |
| Stretch: stain-normalisation ablation | – | each tested against the plain probe, with no gain:<br>- HED stain jitter (−0.007)<br>- white-space gating (±0.01)<br>- per-hospital standardisation / ComBat (−0.020, and it erases the colon/rectum split) | `RESULTS.md` 7, 8; `REVIEW.md` 6, 7 |
| CPU-efficient, without a GPU cluster | the whole product | about 9 s per patient with Phikon on the 15 W laptop, about 40 s with UNI | section 7 |

---

## 4. Two operating modes, with numbers

### 4.1 Prioritise: testing is scarce

The share of MSI patients found when only the top k% of patients by score are tested. These are pooled out-of-fold scores, averaged over 5 seeds, with 95% patient-bootstrap CIs (`review_checks.py`, section 11):

| Model | Top 20% | Top 30% | Top 50% |
|---|---|---|---|
| random selection | 20% | 30% | 50% |
| organisers' baseline | 21% (8–31%) | 35% (23–48%) | 60% (45–74%) |
| ResNet50 probe | 44% (33–57%) | 62% (49–75%) | 75% (64–88%) |
| Phikon probe | 54% (42–67%) | 65% (52–77%) | 83% (73–94%) |
| **UNI probe** | **65% (51–78%)** | **71% (59–83%)** | 79% (68–91%) |
| Phikon GLMM + tumour location | 58% (47–71%) | 69% (58–83%) | **88% (80–98%)** |
| Hibou-b probe | 46% (35–60%) | 58% (45–71%) | 77% (66–88%) |

**The sentence for the slide:** if a hospital can send only one patient in five for testing, choosing them by the score finds about two thirds of the MSI patients instead of one fifth.

No threshold is fitted to labels here: k is fixed in advance. This is the cleanest claim we have.

### 4.2 Rule out: testing is universal

The threshold is the highest score that keeps ≥ 95% of MSI patients above it (2 of 48 below). A random 10% of the deferred patients is still tested. These come from `scripts/triage_sim.py`, 2,000 bootstrap draws with the threshold fixed:

| | UNI probe | Phikon probe | Phikon GLMM + tumour location |
|---|---|---|---|
| Patients in the "may defer" zone | 21.9% (17.0–27.2%) | 23.0% (18.1–27.9%) | **34.7%** (29.1–40.4%) |
| Tests saved, after the 10% audit | 19.7% (15.3–24.5%) | 20.7% (16.3–25.1%) | **31.2%** (26.2–36.3%) |
| Sensitivity for MSI | 95.8% (88.9–100%) | 95.8% (89.2–100%) | 95.8% (88.9–100%) |
| NPV of the deferred zone | 96.6% (91.1–100%) | 96.7% (91.7–100%) | 97.8% (94.4–100%) |
| MSS patients spared a test | 25.8% (20.1–31.8%) | 27.2% (21.5–33.2%) | **41.5%** (35.2–47.9%) |
| Per 1,000 patients (training prevalence): tests saved / audit tests / MSI missed | ~197 / ~22 / ~6.8 | ~207 / ~23 / ~6.8 | ~312 / ~35 / ~6.8 |

- **The tumour location is worth more in this mode than its +0.044 AUROC suggests.** The deferred zone grows from about a fifth to about a third at the same sensitivity, because almost all rectal patients are MSS.
- **But the product never defers a rectal patient** (section 5, guardrail 4). These numbers do not apply that rule yet.
  - Under it, every deferred zone shrinks.
  - The location-prior column shrinks most, because most of the patients it adds to the zone are rectal.
  - Recompute both modes with the rule once the model is locked, and quote those numbers on the slide.

### 4.3 How to read these numbers

- They come from internal CV on 265 TCGA patients with 48 MSI, from pooled out-of-fold scores averaged over 5 seeds.
- **The rule-out threshold is chosen on the same scores**, so its sensitivity is optimistic. A product locks the threshold before any validation, and monitors it (section 5).
- The tiles were pre-selected tumour regions, already colour-normalised by the Kather lab. Real slides need tumour detection first.
- With 2 MSI patients in training, the rectal performance is unknown.

---

## 5. Safety by design

1. **Never a diagnosis.** Every "test first" patient is confirmed by IHC or PCR. The product changes the order of testing, never the need for it.
2. **Tissue-quality gate.** Too few usable tiles means "test as usual".
3. **Hospital-shift check, label-free.**
   - Our embeddings identify the institution at 0.79–0.81 balanced accuracy (chance 0.09). So a new stain or scanner is detectable without any label.
   - A hospital whose slides fall outside the validated range gets "not validated here, test as usual" until it is calibrated locally.
   - This turns the problem we measured (institution memory) into a safety feature.
4. **Rectal cancers are never deferred.** Training holds 2 rectal MSI patients, so we cannot show a rectal sensitivity. This is a deliberate limit of the intended use; say it on the slide.
5. **Audit and drift.** `scripts/triage_sim.py` (Salim) quantifies what a 10% audit of the deferred zone can show, at 1,000 patients a year:
   - with 30, 100 or 300 audited patients and no MSI found, the true miss rate in the zone is below 10%, 3% or 1% (rule of three, 95%);
   - **a doubling of the miss rate (3.4% → 6.9%) takes about 270 audited patients, about 12 years, to detect with 80% power.** A quadrupling takes about 40, about 2 years.

   So the audit alone is far too slow. The label-free hospital-shift check of point 3 has to be the primary alarm, and the audit is the slow confirmation. This is a strong rigour slide.
6. **The model is chosen for robustness, not for CV alone.**
   - Among the models that pass the sibling check, the highest AUROC wins (`WORKPLAN.md` 2.4). Today that is UNI (`REVIEW.md` 4, 9).
   - If colon-only training holds up (`REVIEW.md` 10), it removes the main test-set failure by construction.

---

## 6. Target product profile

| | Target | Today (internal CV) |
|---|---|---|
| Input | one scanned H&E slide; the tumour location from the request form | ≤ 50 pre-selected tumour tiles per patient |
| Output | probability, zone, evidence tiles, hallmark readouts, flags | a probability per patient (CSV); tile scores in notebooks |
| Hardware | a standard laptop or pathology workstation, no GPU | the 15 W laptop CPU |
| Time per patient | under a minute | about 9 s (Phikon) or 40 s (UNI) to encode; under 0.1 s to score |
| Discrimination | AUROC ≥ 0.85 on an external cohort | 0.810 (UNI, image only); 0.834 with location (Phikon GLMM) |
| Prioritise mode | the top 20% finds ≥ two thirds of MSI patients | 65% (51–78%) with UNI |
| Rule-out mode | sensitivity ≥ 95% with about half of MSS patients deferred (the bar MSIntuit sets, section 9) | 96% with 26% of MSS deferred (UNI), 41% with location; threshold chosen on the same CV, before the rectal rule (section 4.2) |
| Robustness | sibling and control shifts within ±0.10 score SD; flagged hospitals never deferred | UNI −0.05 / +0.07 |
| Explainability | top tiles and hallmark readouts for every patient | per-tile scores (linear probe); WP3 and Track A features |
| Licence | a permissive encoder | UNI is research-only (section 8) |
| Regulatory | CE-IVD under the EU IVDR | research use |

---

## 7. Cost on a CPU

| Pipeline | NucBox (Ryzen 7, 16 threads) | 15 W laptop (i7-1065G7) | Source |
|---|---|---|---|
| Organisers' baseline features | 2 ms per tile → 0.1 s per patient | – | `RESULTS.md` 2 |
| ImageNet ResNet50 | ~40 tiles/s → ~1.3 s per patient | 12.9 tiles/s → ~3.9 s | `RESULTS.md` 5 |
| Phikon (ViT-B/16) | 13.3 tiles/s → ~3.8 s per patient | 5.6 tiles/s → ~9 s | `RESULTS.md` 5 |
| UNI (ViT-L/16) | ~3.2 tiles/s (estimate) → ~16 s per patient | ~1.3 tiles/s (ViT-L estimate) → ~38 s | `WORKPLAN.md` WP2, README |
| Midnight-12k (ViT-g, about 1.1B parameters) | not measured; measure it before claiming anything | not measured | Luis: 5.7 min for all tiles on a GPU slice |
| The probe | one fit on 265 patients 0.1–3 s; scoring under 0.1 s | similar | ledger `fit_s` |

**The message.** Inference runs on a laptop and the model retrains in seconds. The only GPU work in the product pipeline is the encoder's pretraining, done once by its authors. Our exploration did use GPUs, on Luis's cluster for embeddings and on Miguel's Apple GPU for UNI. Say so (section 16), and show that the product itself does not need them.

---

## 8. Licences: the path from research to product

| Encoder | Licence (Hugging Face, 28 Nov) | Gated | Our result | Product use |
|---|---|---|---|---|
| UNI | CC-BY-NC-ND 4.0; non-commercial research only, and the restriction extends to models trained on its outputs | yes, institutional e-mail | 0.810, candidate | research only |
| UNI2-h | CC-BY-NC-ND 4.0 | yes | not run | research only |
| Virchow2 | CC-BY-NC-ND 4.0 | automatic approval | not run | research only |
| Phikon | custom ("other") | no | 0.784, institution memory | check the licence |
| kaiko ViT-B/8 (`1aurent` mirror) | kaiko non-commercial | no | +0.073 over Phikon on Luis's folds | research only |
| **Midnight-12k** | **MIT** | no | +0.092 over Phikon on Luis's folds; harness pending | **permissive** |
| **H-optimus-0** | **Apache-2.0** | automatic approval | not run | **permissive** |
| Hibou-b | Apache-2.0 | automatic approval | 0.749, sibling shift +0.67 SD: fails | permissive, but not robust |
| ImageNet ResNet50 (torchvision) | permissive code; check the weights' terms | no | 0.734, no institution memory | probably usable |

**The path.**
- The hackathon uses research-licensed encoders, which the handbook allows (p. 12: comply with licensing conditions).
- The pipeline does not depend on the encoder. A product would swap in a permissive one and re-validate it with the same harness, which takes about an hour per encoder.
- **Midnight-12k and H-optimus-0 are the candidates.** Hibou-b would have been ideal: permissive, and as cheap as Phikon on a CPU. It fails the sibling check, which is itself a good example of why the check matters.

---

## 9. Precedent: MSIntuit CRC

- **What it is.** Owkin's AI pre-screening tool for MSI from H&E, now operated by Waiv (formerly Owkin Dx).
  - It is CE-IVD marked for diagnostic use in the EU and registered with the MHRA in the UK.
  - Elsewhere, including the US, it is for research use only.
- **Its validation** (Saillard et al., *Nat Commun* 2023):
  - 600 consecutive resected colorectal cancers, scanned on two scanners;
  - sensitivity 0.96–0.98 and specificity 0.46–0.47, so it rules out about half of the MSS patients;
  - agreement between the scanners: κ 0.82.

  Several authors are company employees.
- **What it tells us.** The rule-out use is real and regulated, and it sets the bar: ≥ 95% sensitivity with about half of the MSS patients deferred.
- **How we differ.** Keep these claims modest:
  - we use 50 tiles on a CPU, not whole slides on a GPU;
  - we lead with prioritisation for low-resource settings;
  - there is an evidence panel for the pathologist;
  - there is an explicit hospital-shift check;
  - the encoder can be swapped.

  This is not a head-to-head comparison: different data, whole slides, and far more training data.

---

## 10. Plan until 16:00

A proposal; owners follow the git history, so correct them as needed.

| When | What | Who (proposal) |
|---|---|---|
| now–09:00 | export the cluster embeddings: Midnight, plus H-optimus-0 if a token is available; convert them to `cache/` (`REVIEW.md` 12) | Luis |
| now–09:00 | UNI on 2× upsampled tiles, on MPS; class token + mean patch token | Miguel |
| now–09:00 | harness runs: `probe_midnight`, `probe_uni_2x`, the colon-only configuration (`REVIEW.md` 10); merge Miguel's branch (`REVIEW.md` 11.1) | xitij27, Salim |
| now–09:00 | the demo (section 11) and figures 1–3 (section 12.4) | Salim |
| 09:00–11:00 | mentoring:<br>- ask about the location prior;<br>- test "prioritise vs rule out" on the TRON mentors;<br>- do a demo dry run | everyone |
| 09:00–11:00 | WP3's first labelled run; WP4 ports Luis's Phikon tissue probe | xitij27 |
| **11:00** | **the last new configuration starts** | |
| 11:00–13:00 | WP6:<br>- the pre-specification (B19) and the candidate-rule fix (`REVIEW.md` 9);<br>- the nested CV of the finalists;<br>- the final CSV, predicted once (B20) | xitij27 |
| **13:00** | **numbers frozen** | |
| 13:00–15:30 | deck, figures 4–5, two rehearsals (10 min, 5 min), Q&A drill (section 13) | everyone |
| 15:30–16:00 | final upload to the team Drive folder; check the judges' access; check the CSV (95 rows, `patient_id,prob_msi`) | the team representative |

---

## 11. The demo

The handbook encourages "tangible progress ... prototypes, proofs of concept" (p. 8). A live report on the laptop is the strongest evidence of "CPU-efficient".

**Specification.** `scripts/msi_report.py <patient_id>` writes an HTML report in about 10–40 s on the 15 W laptop.

1. **Input.** A training patient's tiles from `participant_starter_kit/data/`.
   - Do not use test patients before the final CSV is locked (B20).
   - Choose the demo patient by a fixed rule, not for a pretty result. For example, the first MSI and the first MSS patient of the largest institution in `load_patients()` order.
2. **Gate.** The B1 rule from `derived/tile_tissue.csv`. For a new folder, compute the near-white fraction the same way as in `scripts/data_overview.py`.
3. **Encoder.** Phikon on the CPU, live; it needs no token. Show the elapsed time.
4. **Model.**
   - The probe is trained on all training patients **except those of the demo patient's institution**, so the score shown is an honest out-of-institution score.
   - C comes from the inner institution-grouped CV, as in `harness.frozen_logreg`.
5. **Evidence.**
   - Per-tile scores come from the probe's decision function on each tile's standardised embedding. The probe is linear, so the patient score is their mean.
   - Show the top 6 and bottom 3 tiles.
6. **Hallmarks.** The patient's WP3 features from `derived/tile_bio.csv`, as percentiles of the training distribution: lymphocyte density, intraepithelial lymphocytes, mucin fraction, lumen fraction.
7. **Hospital-shift check.** The distance of the patient's mean embedding to its nearest training patients, as a percentile of the training patients' own distances. Flag it above the 95th percentile.
8. **Zone.**
   - The "test first" threshold is the top-20% cut of the out-of-fold scores.
   - The "may defer" threshold is the 95%-sensitivity cut; it applies to colon patients only.
9. **Report.** The probability, the zone, the tiles, the hallmark bars, the flags and the runtime.

**Rules.**
- The demo shows tiles, so use it in the closed-door session only.
- Record a screen capture as a fallback.
- Finish it before 16:00: nothing may be built afterwards.

---

## 12. The deck

### 12.1 Ten minutes, behind closed doors (about 11 slides)

| # | Handbook component | Message | Content | Figure |
|---|---|---|---|---|
| 1 | Problem & motivation | Every colorectal cancer patient should be tested for MSI; many are not | MSI decides immunotherapy, chemotherapy and Lynch work-up; testing needs molecular labs, so it is unequal between hospitals; H&E is everywhere (brief §1.1–1.2) | – |
| 2 | Solution & innovation | An MSI triage assistant that runs on a laptop and checks itself | the one-liner, three outputs, two modes; "never replaces the test" | product sketch |
| 3 | Technical approach | Seven modules, mapped to the brief's four objectives | section 2.1; frozen encoder + linear probe; why simple beats complex with 48 positives | pipeline diagram |
| 4 | Demonstration | One patient, live, in seconds | the report (section 11) | live demo |
| 5 | Key findings | Beats the GPU benchmark on a CPU | baseline 0.56 → GPU CNN 0.69 → ResNet50 0.73 → Phikon 0.78 → UNI 0.81, institution-grouped CV with CIs; with location 0.83 | figure 1 |
| 6 | Key findings | Two thirds of MSI patients in the top fifth | section 4: prioritise and rule-out numbers, with the caveats | figure 2 |
| 7 | Key findings: biology | The evidence is the biology pathologists know | tiles that drive the score; lymphocytes, mucin, solid growth; R² 0.59 bridge; WP3/Track A signs | figure 4 (tiles) |
| 8 | Rigour & validation | We tested the failure that standard CV cannot see | 94 of 95 test patients come from hospitals seen under the other organ; the sibling check; it changed our choice (UNI over Phikon); permutation nulls; ~200 configurations counted; nested estimate | figure 3 |
| 9 | Rigour: failure modes | Where it breaks, and how we know | the interpretable model ranks rectal test patients highest; site correction erases the organ; rectal unknown; tiles pre-selected; "MSIMUT" = MSI *or* hypermutated | small table |
| 10 | Collaboration & learning | Five machines, one harness, one ledger | who brought what; the lessons of section 14; AI disclosure | team grid |
| 11 | Impact & future | Find MSI patients faster, everywhere | users; next steps: external cohort → whole-slide pipeline → silent-mode study at a regional hospital → CE-IVD; permissive encoder | roadmap |

### 12.2 Five minutes, in public (finalists)

| Time | Content |
|---|---|
| 0:00–0:30 | Problem: one patient's story, and the testing gap |
| 0:30–2:00 | The product, with the demo recording or one report screenshot (no tile images) |
| 2:00–2:45 | Two numbers: AUROC 0.81 on a laptop CPU against the 0.69 GPU benchmark; two thirds of MSI patients in the top fifth |
| 2:45–3:45 | Why trust it: the hospital trap we found and the check we built; the biology behind the score |
| 3:45–5:00 | Impact and next steps |

### 12.3 What not to show in public

- Tile images, montages and per-tile labels: the event data may not be redistributed outside the event (brief §3; README, "Rules we follow").
- The repository itself.

Use schematics and aggregate charts on the main stage. Tiles are fine behind closed doors.

### 12.4 Figures to make

1. **AUROC against CPU seconds per patient**, from section 7 and the ledger: baseline, ResNet50, Phikon, UNI and, if measured, Midnight, with the 0.69 GPU line.
2. **Prioritise and rule-out curves**, from `triage_sim.py` and section 4.1.
3. **The test set's sibling structure:** 8 test sites, their training siblings and the direction of the push (`BOUNDARIES.md` 2.1, `REVIEW.md` 10).
4. **Evidence montage:** the highest- and lowest-scoring tiles, with hallmark readouts. Closed doors only.
5. **The ledger:** all configurations, the selected one and the nested estimate. This makes "we counted our attempts" visible.

---

## 13. Questions to prepare

| Question | Answer |
|---|---|
| Phikon and Midnight were trained on TCGA. Isn't that leakage? | They were self-supervised on images, without labels; our rules allow that if declared (B11). UNI never saw TCGA and does as well (0.81), so the signal does not come from having seen the slides. |
| How do you know it works at new hospitals? | We hold out whole institutions, which is stricter than the brief's site grouping, because some hospitals have two codes. We also measured the failure grouped CV cannot see (the sibling check), and chose the model for passing it. |
| Why not train a CNN end to end? | 48 positives. Fine-tuned CNNs were unstable in our hands (0.67 ± 0.08). A frozen encoder and a logistic regression retrain in seconds on a CPU, which is the brief's "lightweight CPU classifier". |
| What do you do about stain differences? | The tiles are already colour-normalised, yet the hospital is still recognisable (0.79–0.81). Stain jitter and white-space gating did not remove it. Per-hospital standardisation does, but it also erases the colon/rectum difference. So we monitor the hospital instead of hiding it. |
| Is it interpretable? | The patient score is the mean of tile scores, so every tile's contribution is visible. The top tiles show lymphocytes, mucin and solid growth. A separate model on named hallmarks points the same way. |
| What about rectal cancer? | Only 2 rectal MSI patients in training. The product never defers a rectal patient, and we say we cannot measure rectal sensitivity. |
| Would this replace IHC or PCR? | No. It decides who is tested first, or, where everyone is tested, who may wait. Every positive is confirmed, and 10% of deferred patients are audited. |
| How sure is 0.81? | 95% CI 0.73–0.89, from 48 positives. On 95 test patients the standard error is about 0.07. We counted every configuration we tried, and the nested estimate is lower (`REVIEW.md` 5.1). |
| Is this CPU-efficient if you used a GPU cluster? | The exploration used GPUs, and we say so. The product runs on this laptop: about 9–40 s per patient, and the model retrains in seconds. |
| What would it take to make it a product? | An external cohort, a whole-slide pipeline, a silent-mode study at a hospital, a permissive encoder (Midnight-12k is MIT) and CE-IVD under the IVDR. A CE-IVD precedent exists for the rule-out use. |
| The brief says 0.5 µm per pixel. Does it matter? | We measured about 1.1 µm per pixel. Encoders trained at 0.5 µm per pixel do better on 2× upsampled tiles (+0.046 for Phikon), so scale is a real lever. |

---

## 14. What we learned (for the collaboration slide)

Seven lessons, each of which changed the design:
1. **The stated resolution was off by about 2×.** We measured about 1.1 µm per pixel, not 0.5. It changed which encoders and scales fit.
2. **An off-the-shelf tissue classifier followed the stain, not the tissue.** It called 34–54% of one hospital's tiles mucin. Every component needs a spot-check by institution.
3. **Grouping CV by site code leaks**, because some hospitals have two codes. So we group by institution.
4. **The test set has a hidden structure:** 94 of 95 patients come from hospitals seen in training under the other organ. Hence the sibling check.
5. **Re-tuning hid institution memory:** z −0.2 when re-tuned, −7.5 when frozen. Freeze what you submit, then test it.
6. **Never seeing TCGA does not make an encoder robust.** UNI and Hibou-b both recognise the hospital, and only UNI's MSI direction ignores it.
7. **Simple beats complex with 48 positives.** MIL, TabPFN, DANN and fine-tuning tie or lose.

How we worked:
- **One harness, one ledger, binding rules** (`BOUNDARIES.md`) and pre-registration.
- **Work packages in parallel on different machines:** a CPU mini-PC, an Apple GPU, the EMBL GPU cluster and laptops.
- **Integration through git.**

Roles, from the git history (correct and add backgrounds):
- **xitij27:** data audit, harness, rules, WP3 and WP4.
- **Salim:** robust probes (WP7), location prior, triage simulation, product.
- **Miguel:** new encoders on the Apple GPU (UNI, Hibou-b).
- **Luis:** GPU-cluster comparison of 15 encoders; StarDist biology (Track A).

The integration problem described in `REVIEW.md` 2 (two pipelines) is itself a learning point: the harness is what made the results comparable.

---

## 15. Limitations (for the rigour slide)

- **One cohort.** TCGA only: 265 training patients, 48 MSI. The 95% CIs are about ±0.07, and the test standard error is about 0.07.
- **Prepared tiles.** At most 50 tiles per patient, pre-selected from tumour regions and colour-normalised by the Kather lab. Real slides need tumour detection and their own normalisation.
- **The label.** "MSIMUT" means MSI or highly mutated. The product claims MSI-H/hypermutated, not dMMR specifically.
- **Rectal cancer.** 2 MSI patients in training: rectal sensitivity is unknown.
- **Institution memory.** It is reduced (UNI), not removed: the embeddings still recognise the hospital.
- **Selection.** About 200 configurations across the team. The selection-adjusted (nested) estimate is lower than the best single number.
- **Operating points.** The rule-out threshold is chosen on the same CV.
- **The location prior.** It uses metadata, so it is reported separately from the image-only numbers.

---

## 16. Disclosure (required by the handbook)

Draft text for the last slide or the speaker notes:

> **Pre-existing resources.** TCGA-CRC-DX tiles (Kather et al. 2019), provided by the organisers. Pretrained models, used without labels for MSI:
> - Phikon (Owkin);
> - UNI (Mahmood Lab);
> - Hibou-b (HistAI);
> - Midnight-12k and kaiko ViT models (kaiko.ai);
> - Phikon-v2 (Owkin), PLIP, CTransPath and Lunit DINO ViT-S/8 (in Luis's comparison);
> - ImageNet ResNet50 (torchvision);
> - StarDist `2D_versatile_he`;
> - TIAToolbox ResNet18 (Kather-100K).
>
> Public tissue-type data (NCT-CRC-HE-100K, CRC-VAL-HE-7K) were used for tissue probes only.
>
> **AI assistance.** Code, analyses and documents were drafted with AI coding assistants (Claude, Anthropic) and reviewed by the team.
>
> **Compute.** Exploration used GPUs (the EMBL cluster, an Apple laptop GPU). The pipeline we propose runs on a laptop CPU.

---

## 17. Sources

- Handbook: Nucleate × LAB³ Bio-Hackathon Mainz 2026, Participant Handbook (deadlines pp. 3–4, judging p. 7, deck p. 8, submission p. 9, rules pp. 11–12).
- TRON challenge brief: *Imaging Track Challenge: Predicting Microsatellite Instability (MSI) from Routine H&E Histopathology* (§1–7), and the organisers' slides `Imaging_Track_MSI_Challenge_Draft.pptx`.
- Saillard C et al. Validation of MSIntuit as an AI-based pre-screening tool for MSI detection from colorectal cancer histology slides. *Nat Commun* 2023. <https://www.nature.com/articles/s41467-023-42453-6>
- MSIntuit CRC case study (vendor): <https://www.owkin.com/case-studies/msintuit-crc>
- UNI licence: <https://huggingface.co/MahmoodLab/UNI2-h/blob/main/README.md>, <https://github.com/mahmoodlab/UNI>
- Midnight-12k: <https://huggingface.co/kaiko-ai/midnight>; Karasikov et al. 2025, <https://arxiv.org/abs/2504.05186>
- Other licences: the Hugging Face model metadata of `owkin/phikon`, `bioptimus/H-optimus-0`, `histai/hibou-b`, `paige-ai/Virchow2` and `1aurent/vit_base_patch8_224.kaiko_ai_towards_large_pathology_fms`, read on 28 November 2026.
- Team documents: `REVIEW.md`, `RESULTS.md`, `BOUNDARIES.md`, `WORKPLAN.md`, `DATA.md`; `scripts/triage_sim.py`; `scripts/review_checks.py`.
