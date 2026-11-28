#!/usr/bin/env python
"""Encode every tile once and cache the result (docs/APPROACHES.md B2, D1, D2).

  kather100k  9 tissue-class probabilities per tile. TIAToolbox's resnet18-kather100k: a ResNet18 trained on
              NCT-CRC-HE-100K (NCT/UMM patients, not TCGA; CC BY 4.0). Prepared like our tiles (224 px, Macenko),
              but at 0.5 um/px, about 2.3x the magnification of ours (~1.1 um/px, DATA.md 3.2); run here at our
              scale. Weights from TIAToolbox, see WEIGHTS below.
  phikon      768-d embedding per tile (CLS token). owkin/phikon: a ViT-B/16 trained self-supervised on about
              40M TCGA tiles at 20x (0.5 um/px), without labels; run here at our scale. It has seen our test
              images: declare it (BOUNDARIES.md B11).
  resnet50    2048-d ImageNet ResNet50 features per tile: the "does pathology pretraining help?" control (D1).

Writes cache/<encoder>.npz with image_id (all 17,283 tiles, in derived/tiles.csv order), X (tiles x d) and
cols (column names). `--check DIR` instead scores kather100k on a folder of class subfolders, such as the
public CRC-VAL-HE-7K set, which confirms the input scaling and the class order. `--hed-tta N` instead writes
cache/<encoder>_hedtta.npz: each tile's embedding averaged over N HED-jittered copies (APPROACHES.md A3), with
jitter drawn once from seed 0 in tile order, so it does not depend on the batch size.

Usage (from the project root; NucBox times):

  .venv/bin/python -I scripts/embed_tiles.py kather100k --check cache/external/crc_val_he_7k/CRC-VAL-HE-7K
  .venv/bin/python -I scripts/embed_tiles.py kather100k
  .venv/bin/python -I scripts/embed_tiles.py phikon
  .venv/bin/python -I scripts/embed_tiles.py resnet50
  .venv/bin/python -I scripts/embed_tiles.py phikon --hed-tta 4      (about 90 min)

`--device cuda` runs the encoder on an NVIDIA GPU (docs/GPU.md). TF32 is switched off there, so embeddings match the
CPU's to float precision.
"""
from __future__ import annotations

import argparse
import os
import time
from glob import glob

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from skimage.color import hed_from_rgb, rgb_from_hed
from torch import nn

DATA = "participant_starter_kit/data"
# curl -L -o cache/weights/tiatoolbox/resnet18-kather100k.pth \
#      https://tiatoolbox.dcs.warwick.ac.uk/models/pc/resnet18-kather100k.pth   (sha256 5d80d1f7...cd8f49)
WEIGHTS = "cache/weights/tiatoolbox/resnet18-kather100k.pth"
KATHER_CLASSES = ["BACK", "NORM", "DEB", "TUM", "ADI", "MUC", "MUS", "STR", "LYM"]  # TIAToolbox's order
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class Kather(nn.Module):
    """TIAToolbox's CNNModel layout, so its state dict loads unchanged."""

    def __init__(self):
        super().__init__()
        self.feat_extract = nn.Sequential(*list(torchvision.models.resnet18().children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, len(KATHER_CLASSES))

    def forward(self, x):
        return torch.softmax(self.classifier(self.pool(self.feat_extract(x)).flatten(1)), 1)


def kather100k():
    m = Kather()
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return m.eval().to(DEVICE), ([0, 0, 0], [1, 1, 1]), KATHER_CLASSES  # TIAToolbox feeds RGB in [0, 1], unnormalised


def phikon():
    from transformers import AutoImageProcessor, ViTModel

    proc = AutoImageProcessor.from_pretrained("owkin/phikon")
    assert proc.size == {"height": 224, "width": 224}, proc.size  # our tiles need no resizing
    vit = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval().to(DEVICE)
    return (lambda x: vit(pixel_values=x).last_hidden_state[:, 0]), (proc.image_mean, proc.image_std), None


def resnet50():
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Identity()
    return m.eval().to(DEVICE), IMAGENET, None


# Large encoders, for --device cuda (docs/GPU.md). Loaders ported from branch luis-cluster-comparison
# (cluster/embed.py), which ran midnight (AUROC 0.86 there); uni and virchow2 are gated and have not run yet.
def midnight():
    """kaiko-ai/midnight: ViT-g/14, 1.1B parameters, open weights; CLS + mean patch token, 3072 numbers.
    Self-supervised on TCGA and other slides, without labels: it has seen our test images (declare, B11)."""
    from transformers import AutoModel
    m = AutoModel.from_pretrained("kaiko-ai/midnight").eval().to(DEVICE)

    def f(x):
        h = m(pixel_values=x).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)
    return f, ([0.5] * 3, [0.5] * 3), None


def uni():
    """MahmoodLab/UNI (gated): ViT-L/16, 1024 numbers. Pretrained on Mass-100K, which excludes TCGA (B11: allowed)."""
    import timm
    m = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
    return m.eval().to(DEVICE), IMAGENET, None


def virchow2():
    """paige-ai/Virchow2 (gated): ViT-H/14 with 4 register tokens; CLS + mean patch token, 2560 numbers.
    Pretrained on 3.1M slides from Memorial Sloan Kettering, without labels: check the card for TCGA (B11)."""
    import timm
    m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True, mlp_layer=timm.layers.SwiGLUPacked,
                          act_layer=torch.nn.SiLU).eval().to(DEVICE)

    def f(x):
        o = m(x)
        return torch.cat([o[:, 0], o[:, 5:].mean(1)], dim=-1)  # token 0 is CLS, 1-4 are registers
    return f, IMAGENET, None


ENCODERS = {"kather100k": kather100k, "phikon": phikon, "resnet50": resnet50,
            "midnight": midnight, "uni": uni, "virchow2": virchow2}
DEVICE = "cpu"  # set by --device before an encoder is loaded
# Tellez et al. 2019's HED jitter on optical density (natural log). Their "light" 0.05 moves a tile's mean colour by
# SD 0.015-0.02; 0.1 moves it by 0.03-0.04, the SD of the institutions' mean colours (derived/patients.csv), so the
# averaged copies span the colour differences between sites. Fixed before any label was looked at.
HED_SIGMA = 0.1


def hed_jitter(x, u):
    """HED-light jitter of uint8 RGB images x (n, h, w, 3), given uniform draws u (n, 2, 3) in [0, 1): each stain's
    optical density is scaled by 1 +- sigma and shifted by +- sigma. Done on raw optical density, because
    skimage's rgb2hed divides it by 13.8 and clips negative values, which would change the jitter's size."""
    od = -np.log(np.maximum(x / 255, 1e-6)) @ hed_from_rgb
    a, b = (1 + HED_SIGMA * (2 * u[:, 0] - 1))[:, None, None], (HED_SIGMA * (2 * u[:, 1] - 1))[:, None, None]
    return np.clip(np.exp(-((od * a + b) @ rgb_from_hed)), 0, 1).astype(np.float32)


def encode(model, norm, paths, batch=32, jitter=None):
    """jitter: None, or uniform draws (copies, tiles, 2, 3); the embedding is then the mean over the copies."""
    mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in norm)
    run = lambda t: model(t.to(DEVICE)).cpu().numpy()  # inputs are prepared on the CPU, on every device
    out, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(paths), batch):
            x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
            if jitter is None:
                out.append(run((torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - mean) / std))
            else:
                out.append(np.mean([run((torch.from_numpy(hed_jitter(x, u[i:i + batch])).permute(0, 3, 1, 2)
                                         - mean) / std) for u in jitter], 0))
            if (i // batch) % 50 == 0:
                done = i + len(x)
                print(f"  {done}/{len(paths)} tiles, {done / (time.time() - t0):.1f} img/s", flush=True)
    return np.concatenate(out).astype(np.float32), time.time() - t0


def use_device(device: str) -> int:
    """Run encoders on `device` from now on; returns a batch size that suits it."""
    global DEVICE
    DEVICE = device
    torch.set_num_threads(os.cpu_count())  # all hardware threads: about 10% faster than torch's default here
    if device.startswith("cuda"):
        assert torch.cuda.is_available(), "this torch has no CUDA: see docs/GPU.md"
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # full fp32, as on the CPU
        return 128
    return 32


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoder", choices=ENCODERS)
    ap.add_argument("--check", metavar="DIR", help="score kather100k on DIR/<class>/*.tif instead")
    ap.add_argument("--hed-tta", type=int, default=0, metavar="N", help="average over N HED-jittered copies")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda (docs/GPU.md)")
    ap.add_argument("--batch", type=int, help="tiles per batch (default 32 on cpu, 128 on cuda)")
    args = ap.parse_args()
    default_batch = use_device(args.device)
    batch = args.batch or default_batch
    model, norm, cols = ENCODERS[args.encoder]()
    print(f"{args.encoder}: {args.device}, {torch.get_num_threads()} torch threads, batch {batch}", flush=True)

    if args.check:
        assert args.encoder == "kather100k", "--check needs a tissue classifier"
        files = sorted(glob(os.path.join(args.check, "*", "*.tif")))
        truth = np.array([os.path.basename(os.path.dirname(f)) for f in files])
        P, _ = encode(model, norm, files, batch=batch)
        pred = np.array(KATHER_CLASSES)[P.argmax(1)]
        print(f"\naccuracy {np.mean(pred == truth):.3f} on {len(files)} images\n")
        print(pd.crosstab(pd.Series(truth, name="true"), pd.Series(pred, name="predicted")))
        return

    tiles = pd.read_csv("derived/tiles.csv")
    paths = [os.path.join(DATA, f"images_{s}", f) for s, f in zip(tiles.split, tiles.image_id)]
    jitter, name = None, args.encoder
    if args.hed_tta:
        x = np.asarray(Image.open(paths[0]).convert("RGB"))[None]
        assert np.abs(hed_jitter(x, np.full((1, 2, 3), 0.5)) * 255 - x).max() < 0.5, "zero jitter must be a no-op"
        jitter, name = np.random.default_rng(0).uniform(size=(args.hed_tta, len(paths), 2, 3)), f"{name}_hedtta"
    X, seconds = encode(model, norm, paths, batch=batch, jitter=jitter)
    cols = cols or [f"{name}_{i}" for i in range(X.shape[1])]
    os.makedirs("cache", exist_ok=True)
    np.savez(f"cache/{name}.npz", image_id=tiles.image_id.to_numpy(str), X=X, cols=np.array(cols))
    print(f"{name}: {len(X)} tiles x {X.shape[1]} in {seconds:.0f} s "
          f"({len(X) / seconds:.1f} img/s, {seconds / len(X) * 1000:.1f} ms per tile) -> cache/{name}.npz")


if __name__ == "__main__":
    main()
