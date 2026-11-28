# External data

Labelled cohorts from outside TCGA, kept apart from the challenge data. Nothing outside this folder reads from it, so
the main pipeline and every number in `docs/RESULTS.md` are unaffected by it. The rules are `docs/BOUNDARIES.md` B11.

| Folder | Role | Status |
|---|---|---|
| `surgen/test/` | **External test**: does the locked pipeline generalise to a hospital it has never seen? | approved |
| `surgen/train/` | **Extra training data** | optional: **delete this folder to drop it** |

The two roles use different case series, so no patient can be in both.

## SurGen

FFPE H&E whole-slide images of colorectal cancers from Glasgow, with mismatch-repair (MMR) status: Myles et al.,
*GigaScience* 2025, doi [10.1093/gigascience/giaf086](https://doi.org/10.1093/gigascience/giaf086); data at EMBL-EBI
[S-BIAD1285](https://doi.org/10.6019/S-BIAD1285); CC BY 4.0. Each slide was cut from the FFPE block used for the MMR
test. The two case series are separate (427 + 416 = the dataset's 843 cases), and none of them is in TCGA.

| | `test/`: SR386 | `train/`: SR1482 |
|---|---|---|
| Specimens | primary resections | resections and biopsies (metastases and polyps excluded) |
| Label | MMR loss by immunohistochemistry | MMR loss by immunohistochemistry or MSI-high by PCR (disagreements, partial or patchy loss, and untested cases excluded) |
| Excluded | 53 treated before surgery (radio- or chemotherapy, or `yp` staging) | 57 metastases, 14 untested, 4 polyps, 2 partial or patchy losses |
| Cases kept | **374, of which 31 MMR-deficient** (colon 29 of 258, rectum 2 of 114, 2 of unknown site) | **339, of which 43 positive** (resections 39 of 244, biopsies 4 of 95); 151 cases have two slides |

Our label `MSIMUT` is "MSI or highly mutated" (`docs/DATA.md` section 2); SurGen's is MMR deficiency, which matches
MSI-high in most but not all tumours. Each folder's `cases.csv` lists every case with `include` and `exclude_reason`.

## How the tiles are made

Each step imitates how the challenge tiles were made (`docs/DATA.md` sections 2 and 3.2). Everything was fixed
before any SurGen label was looked at.

1. **Reading.** Each slide is a 40–90 GB zipped OME-Zarr. `surgen.py` reads only what it needs over HTTP range
   requests: the zip's central directory, a thumbnail at about 14 µm/px, and 24 chunks of 1024 × 1024 px at 0.89 µm/px
   per round (step 2). That is about 25–45 s and some tens of MB per round.
2. **Where.** The chunks are drawn at random among those that are at least half tissue on the thumbnail. A
   case with two slides gets half the chunks from each.
   - Resections are mostly muscle, subserosa and normal mucosa. With 24 chunks, only 23% of candidates were tumour,
     and the median case got 32 tumour tiles.
   - So the fetch runs in rounds: a case still short of 50 tumour tiles gets the next 24 chunks of the same random
     order, for up to 4 rounds (96 chunks). It stays a uniform random sample of the tissue, with a label-free
     stopping rule, much as the source pipeline drew its 50 from all of a slide's tumour tiles.
3. **Scale.** Each chunk holds 3 × 3 tiles of 288 px (256 µm), resized to 224 px. That is 1.14 µm/px, the edge
   length the source lab documents for our tiles.
4. **Colour.** Each tile is Macenko-normalised separately, as our tiles were, to stain vectors fitted on 200 of
   our training tiles (`surgen/macenko_reference.json`; no labels used). A tile with too little stain for its own
   estimate uses its slide's estimate instead (`stain_fit` column).
5. **Gate B1.** As for our tiles: at most half near-white pixels.
6. **Tumour gate.** The challenge tiles come from automatically detected tumour regions. Here a linear probe on
   Phikon embeddings classifies each tile's centre into the nine NCT-CRC-HE-100K tissue classes, and only tiles
   called tumour are kept.
   - The probe is the recipe of branch `luis-cluster-comparison`: trained on NCT-CRC-HE-100K degraded to our
     resolution, and validated on CRC-VAL-HE-7K, whose patients are different (`surgen/gate_phikon.json`).
   - It uses the first 800 tiles per class by file name, not the branch's seeded draw. The names are random codes,
     so this is still a random sample, and these tiles sit together in the Zenodo zip: 9 range requests instead of
     thousands, which Zenodo rate-limits.
7. **Bag.** At most 5 tiles per chunk, so that a full bag comes from at least 10 places, and at most 50 per case.
   All random draws are seeded by the slide number.

## Running it

From the project root. Fetching uses its own small environment, so external data never changes
`requirements-lock.txt`. The models run in the main `.venv`.

```bash
python3.11 -m venv external/.venv && external/.venv/bin/pip install -r external/requirements.txt
.venv/bin/python -I external/surgen/surgen.py cases     # cases.csv for both roles
.venv/bin/python -I external/surgen/surgen.py gate      # once: train and validate the tumour gate
external/surgen/run.sh test                             # fetch, rounds 2-4, select, embed; resumable
```

`run.sh` calls `surgen.py fetch ROLE [--round N]`, `select ROLE` and `embed ROLE phikon` in turn. The logs are
`external/surgen/<role>.*.log`. Use `run.sh test train` for both roles.

`gate`, `select` and `embed` take `--device cuda` (and `--batch`) to run the encoder on an NVIDIA GPU. Other
encoders on SurGen's tiles, for example `embed test midnight --device cuda`, are covered in `docs/GPU.md`.

## Using the external test

- Score **only the locked pipeline**, once, as for the challenge test set (B20). Report the pooled AUROC with a
  bootstrap CI, and colon only. With 31 positives the standard error is about 0.05.
- If it is used to choose between models, it becomes a validation set and stops being a test. Say so if that
  happens.
- Known differences from the challenge data, to state with any result:
  - the label (MMR immunohistochemistry against `MSIMUT`);
  - the scanner (Zeiss, 40×) and one hospital's staining. Macenko normalisation reduces this but does not remove it;
  - our tumour gate in place of the source pipeline's tumour detector.
