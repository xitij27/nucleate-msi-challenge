#!/usr/bin/env python
"""Encode every tile once and cache the result (docs/APPROACHES.md B2, D1, D2).

  kather100k  9 tissue-class probabilities per tile. TIAToolbox's resnet18-kather100k: a ResNet18 trained on
              NCT-CRC-HE-100K (NCT/UMM patients, not TCGA; CC BY 4.0). Same preparation as our tiles
              (224 px, 0.5 um/px, Macenko). Weights from TIAToolbox, see WEIGHTS below.
  phikon      768-d embedding per tile (CLS token). owkin/phikon: a ViT-B/16 trained self-supervised on about
              40M TCGA tiles, without labels. It has seen our test images: declare it (BOUNDARIES.md B11).
  resnet50    2048-d ImageNet ResNet50 features per tile: the "does pathology pretraining help?" control (D1).
  uni         1024-d embedding per tile (CLS token). MahmoodLab/UNI: a ViT-L/16 trained self-supervised
              (DINOv2) on about 100M tiles from Mass-100K (MGH, BWH, GTEx); its pretraining EXCLUDES TCGA, no
              labels used (B11). Gated on Hugging Face: request access, then `huggingface-cli login` (WP2).

Writes cache/<encoder>.npz with image_id (all 17,283 tiles, in derived/tiles.csv order), X (tiles x d) and
cols (column names). `--check DIR` instead scores kather100k on a folder of class subfolders, such as the
public CRC-VAL-HE-7K set, which confirms the input scaling and the class order.

Usage (from the project root; NucBox times):

  .venv/bin/python -I scripts/embed_tiles.py kather100k --check cache/external/crc_val_he_7k/CRC-VAL-HE-7K
  .venv/bin/python -I scripts/embed_tiles.py kather100k
  .venv/bin/python -I scripts/embed_tiles.py phikon
  .venv/bin/python -I scripts/embed_tiles.py resnet50
  .venv/bin/python -I scripts/embed_tiles.py uni --device mps     # Apple Silicon GPU; cuda also works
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
    return m.eval(), ([0, 0, 0], [1, 1, 1]), KATHER_CLASSES  # TIAToolbox feeds RGB in [0, 1], unnormalised


def phikon():
    from transformers import AutoImageProcessor, ViTModel

    proc = AutoImageProcessor.from_pretrained("owkin/phikon")
    assert proc.size == {"height": 224, "width": 224}, proc.size  # our tiles need no resizing
    vit = ViTModel.from_pretrained("owkin/phikon", add_pooling_layer=False).eval()
    return (lambda x: vit(pixel_values=x).last_hidden_state[:, 0]), (proc.image_mean, proc.image_std), None


def resnet50():
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Identity()
    return m.eval(), IMAGENET, None


def uni():
    import timm

    # model card: timm 'hf-hub:MahmoodLab/uni', ImageNet normalisation, 224 px input (our tiles need no resizing)
    m = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)
    return m.eval(), IMAGENET, None


ENCODERS = {"kather100k": kather100k, "phikon": phikon, "resnet50": resnet50, "uni": uni}


def encode(model, norm, paths, batch=32, device="cpu"):
    mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1).to(device) for v in norm)
    out, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(paths), batch):
            x = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
            x = (torch.from_numpy(x).permute(0, 3, 1, 2).float().to(device) / 255 - mean) / std
            out.append(model(x).float().cpu().numpy())
            if (i // batch) % 50 == 0:
                done = i + len(x)
                print(f"  {done}/{len(paths)} tiles, {done / (time.time() - t0):.1f} img/s", flush=True)
    return np.concatenate(out).astype(np.float32), time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoder", choices=ENCODERS)
    ap.add_argument("--check", metavar="DIR", help="score kather100k on DIR/<class>/*.tif instead")
    ap.add_argument("--device", default="cpu", help="cpu (default, reproduces the cached files), mps or cuda")
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())  # all hardware threads: about 10% faster than torch's default here
    model, norm, cols = ENCODERS[args.encoder]()
    if args.device != "cpu":
        model = model.to(args.device) if isinstance(model, nn.Module) else model
        assert isinstance(model, nn.Module), f"--device {args.device} is not wired up for {args.encoder}"
    print(f"{args.encoder}: {torch.get_num_threads()} torch threads, device {args.device}", flush=True)

    if args.check:
        assert args.encoder == "kather100k", "--check needs a tissue classifier"
        files = sorted(glob(os.path.join(args.check, "*", "*.tif")))
        truth = np.array([os.path.basename(os.path.dirname(f)) for f in files])
        P, _ = encode(model, norm, files, device=args.device)
        pred = np.array(KATHER_CLASSES)[P.argmax(1)]
        print(f"\naccuracy {np.mean(pred == truth):.3f} on {len(files)} images\n")
        print(pd.crosstab(pd.Series(truth, name="true"), pd.Series(pred, name="predicted")))
        return

    tiles = pd.read_csv("derived/tiles.csv")
    X, seconds = encode(model, norm, [os.path.join(DATA, f"images_{s}", f) for s, f in zip(tiles.split, tiles.image_id)],
                        device=args.device)
    cols = cols or [f"{args.encoder}_{i}" for i in range(X.shape[1])]
    os.makedirs("cache", exist_ok=True)
    np.savez(f"cache/{args.encoder}.npz", image_id=tiles.image_id.to_numpy(str), X=X, cols=np.array(cols))
    print(f"{args.encoder}: {len(X)} tiles x {X.shape[1]} in {seconds:.0f} s "
          f"({len(X) / seconds:.1f} img/s, {seconds / len(X) * 1000:.1f} ms per tile) -> cache/{args.encoder}.npz")


if __name__ == "__main__":
    main()
