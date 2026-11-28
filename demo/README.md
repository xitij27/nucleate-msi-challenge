# Pitch demo

A local web app for the pitch. Pick a patient from the challenge data or drop in their tiles. It scores them with `wp4_phikon_tumgate` and builds the explanation one panel at a time.

- Design: `docs/superpowers/specs/2026-11-28-pitch-demo-design.md`.
- Plan: `docs/superpowers/plans/2026-11-28-pitch-demo.md`.

## Set up the GPU PC (once)

1. Build `.venv` with the CUDA torch build, as `docs/GPU.md` section 1 describes.
2. Copy over `participant_starter_kit/data/`. The tiles stay inside the team.
3. Copy over these caches:
   - `cache/phikon.npz`, `cache/plip.npz`, `cache/external/crc7k_phikon_mosaic.npz`;
   - the Phikon weights in `~/.cache/huggingface/hub/models--owkin--phikon`;
   - the PLIP weights in `cache/hf/`.
4. From the project root:

```bash
uv pip install --python .venv/bin/python -r demo/requirements.txt
.venv/bin/python -I demo/build_bundle.py      # fits the models; stops unless they reproduce the ledger (about 15 s)
.venv/bin/python -I demo/server.py --selftest # Phikon on the GPU must match cache/phikon.npz
.venv/bin/python -m pytest demo/tests -q      # about 1 min on a CPU
```

## Run it

```bash
.venv/bin/python -I demo/server.py            # then open http://127.0.0.1:8000
```

The status dot turns green when the models are loaded and the six examples are scored. The server listens on 127.0.0.1 only. It never goes online, and it keeps every score in memory only, never on disk.

## During the pitch

The verdict sits on top. Below it is one image viewer: the selected tile, large, and the patient's tiles as thumbnails, most MSI-like first. The switches are filters on those images.

| Key | Layer |
|---|---|
| 1 | MSI heatmap (occlusion: what drives the tile's score) |
| 2 | Lymphocytes (WP3 nucleus segmentation) |
| 3 | Tumour nuclei (large nuclei) |
| 4 | Mucin |
| 5 | Necrosis |
| 6 | Nuclear stain only (hematoxylin channel) |
| 7 | Score per tile on the thumbnails |
| 8 | Tissue type on the thumbnails |
| 9 | Dim skipped tiles |
| 0 | All layers off |
| ← / → | Previous or next tile (a presenter remote's PageUp/PageDown work too) |
| Esc | Back to the start screen |

Layers 2–6 come from classical image analysis, not from the classifier; the page says so. The heatmap is computed when first switched on (a few seconds per tile on a CPU). The examples are in `demo/examples.json`: edit the IDs and notes freely. A training patient is always scored by the fold model that never saw its institution, and its true label is shown.

## Before the pitch, check

1. `build_bundle.py` prints max abs difference 0 against `results/oof/wp4_phikon_tumgate.csv`.
2. `--selftest` says `ok` on cuda.
3. With the network off, the page still loads and scores a random patient.
4. A 50-tile patient takes under 5 s on the GPU, and a heatmap under 1 s.
