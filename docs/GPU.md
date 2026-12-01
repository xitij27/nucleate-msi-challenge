# Running the encoders on an NVIDIA GPU

For the RTX 4060 laptop (8 GB). The NucBox has no usable GPU: its Radeon iGPU is slower than its own CPU for
our encoders. A GPU makes the **encoders** fast: embedding tiles, and the SurGen tumour gate. It does not speed up the
SurGen **fetch**, which waits on the network, so that stays on the NucBox.

| Job | Where | Why |
|---|---|---|
| SurGen fetch (`external/surgen/run.sh`) | NucBox | Network-bound; already running there |
| New encoders on our 17,283 tiles: Midnight, then UNI, Virchow2, CONCH | **GPU** | ViT-L/H/g models take hours to days on the CPU, and minutes to tens of minutes on the GPU (estimates, not yet measured) |
| The same encoders on SurGen's tiles | **GPU** | Same |
| Phikon, ResNet50, Kather-100K | either | Their caches already exist; no need to redo them |

## 1. Set up the laptop

On Windows, use WSL2 with Ubuntu; the commands below are for Linux. Install the NVIDIA driver on Windows itself, not
inside WSL.

1. In WSL, `nvidia-smi` must list the RTX 4060, and the "CUDA Version" at its top right must be **13.2 or higher**,
   because the torch build below is cu132. If it is lower, update the Windows driver.
2. Get the code: `git clone` the repository, or `git pull --rebase` in an existing copy.
3. Build `.venv` exactly as in `docs/SETUP.md`, but with the CUDA build of the same torch and torchvision versions:

   ```bash
   uv venv -p 3.11 .venv
   grep -vE '^(torch|torchvision)==' requirements-lock.txt > /tmp/requirements-gpu.txt
   uv pip install --python .venv/bin/python -r /tmp/requirements-gpu.txt \
       torch==2.15.0+cu132 torchvision==0.29.2+cu132 \
       --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
   .venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
   ```

   Every other package has the NucBox's version. Do not commit any change to `requirements-lock.txt`.
4. Copy the data, which is not in git. Copy it directly from the NucBox (`rsync` or a USB disk), not through a cloud
   service, because event rules keep the tiles inside the team (`docs/SETUP.md`):
   - `participant_starter_kit/data/`: the organisers' tiles;
   - `cache/phikon.npz`: needed only for the check in section 2.
5. For gated models, log in with `hf auth login`, after requesting access on each model's page (section 3.2).

## 2. Check that the GPU gives the CPU's numbers

`--device cuda` switches TF32 off, so the GPU computes in full fp32 like the CPU. Run this once:

```bash
.venv/bin/python -I -c "
import os, sys; sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd, embed_tiles as et
t = pd.read_csv('derived/tiles.csv').head(64)
paths = [os.path.join(et.DATA, f'images_{s}', f) for s, f in zip(t.split, t.image_id)]
b = et.use_device('cuda'); m, norm, _ = et.phikon()
X, _ = et.encode(m, norm, paths, batch=b)
print('max abs difference from cache/phikon.npz:', np.abs(X - np.load('cache/phikon.npz')['X'][:64]).max())"
```

Expect a difference around 1e-4: the values reach about 14, and the GPU adds up in a different order. Anything
above 1e-2 means something is wrong.

## 3. Tasks

### 3.1 Midnight through our harness (open weights; start here)

Midnight scored best on branch `luis-cluster-comparison` (0.86, and 0.817 honest after nested selection). But that
was the branch's own pipeline. It has never faced this repository's sibling check and permutation controls, so its
number is not comparable with the ledger. On the CPU it is impractical (1.1 billion parameters).

```bash
.venv/bin/python -I scripts/embed_tiles.py midnight --device cuda --batch 32   # writes cache/midnight.npz (3072 numbers per tile)
```

- If you get `CUDA out of memory`, lower `--batch`. The fp32 weights alone take about 4.4 GB of the 8 GB.
- Then evaluate it like `wp2_phikon_hedtta` in notebook 06:
  - `harness.gated_bags("midnight")`, `harness.tuned_logreg`, and `frozen=harness.frozen_logreg(...)`;
  - write the configuration in the notebook **before** the run, as one of WP2's 6 (`WORKPLAN.md` 2.3).
- The branch's best variant also kept only tumour tiles. That is a second configuration; log it separately.
- Ledger notes (B11): Midnight was trained on TCGA and other slides without labels, so it has seen our test images.
  Declare it, as for Phikon.

### 3.2 Gated encoders: UNI, Virchow2, CONCH

These are the top of the 2025 benchmark of 19 pathology foundation models (Neidlinger et al., *Nat Biomed Eng*): CONCH
first, Virchow2 second, and the two together better still. Request access on each model's Hugging Face page first:
UNI and CONCH (`MahmoodLab/UNI`, `MahmoodLab/conch`) and Virchow2 (`paige-ai/Virchow2`).

```bash
.venv/bin/python -I scripts/embed_tiles.py uni --device cuda        # 1024 numbers per tile
.venv/bin/python -I scripts/embed_tiles.py virchow2 --device cuda   # 2560 numbers per tile
```

- The `uni` and `virchow2` loaders come from the branch and follow the model cards, but **have not run yet**
  (no access). On the first run, check the output size against the numbers above and the normalisation against
  the model card.
- **CONCH** is not in `ENCODERS`: it needs its own package (`pip install git+https://github.com/Mahmoodlab/CONCH.git`).
  Install that in the laptop's `.venv` only, and ask WP6 before anything enters `requirements-lock.txt`. Then add a
  loader that follows the model card: CONCH sees 448-px images, and its image embedding comes from `encode_image`.
- B11: UNI's pretraining excludes TCGA (allowed). For Virchow2 and CONCH, record from their cards what they were
  trained on.

### 3.3 The same encoders on SurGen's tiles

The NucBox makes the SurGen tiles and runs the tumour gate and Phikon itself (`external/README.md`). Do not run
`select` on both machines: their gate tables would diverge. When the NucBox has finished a role:

1. Copy `external/surgen/test/candidates/` and `external/surgen/test/tiles.csv` to the laptop.
2. Run:

   ```bash
   .venv/bin/python -I external/surgen/surgen.py embed test midnight --device cuda --batch 32   # external/surgen/test/midnight.npz
   ```

Do the same for `train`. Score the external test only with the locked pipeline, once (`external/README.md`).

## 4. Sharing results

- Embedding caches (`*.npz`) are not in git. Put `cache/<encoder>.npz` on the team drive (`WORKPLAN.md` 2.2).
- Ledger rows come from `harness.evaluate`. Before every push, run `git pull --rebase` and the duplicate-name check
  (`WORKPLAN.md` 2.1).
