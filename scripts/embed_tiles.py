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
              labels used (B11). Gated on Hugging Face: request access, then `hf auth login` (WP2).
  h0mini      1536-d per tile: CLS token + mean patch token (as the model card recommends). bioptimus/H0-mini:
              a ViT-B/14 distilled from H-optimus-0, which was trained self-supervised on >500K slides from 4,000+
              clinical centres; whether those include TCGA is not stated, so declare it as unknown (B11). Gated.
  hibou_b     768-d embedding per tile (CLS token). histai/hibou-b: a ViT-B/14 (DINOv2) trained self-supervised
              on about 1M proprietary slides (HistAI); not TCGA as far as the model card says, no labels (B11).
              Open. Its own modelling code needs transformers < 5, so the weights are loaded into the
              built-in Dinov2WithRegistersModel (no remote code runs).

Writes cache/<encoder>.npz with image_id (all 17,283 tiles, in derived/tiles.csv order), X (tiles x d) and
cols (column names). `--check DIR` instead scores kather100k on a folder of class subfolders, such as the
public CRC-VAL-HE-7K set, which confirms the input scaling and the class order.

Usage (from the project root; NucBox times):

  .venv/bin/python -I scripts/embed_tiles.py kather100k --check cache/external/crc_val_he_7k/CRC-VAL-HE-7K
  .venv/bin/python -I scripts/embed_tiles.py kather100k
  .venv/bin/python -I scripts/embed_tiles.py phikon
  .venv/bin/python -I scripts/embed_tiles.py resnet50
  .venv/bin/python -I scripts/embed_tiles.py uni --device mps     # Apple Silicon GPU; cuda also works
  .venv/bin/python -I scripts/embed_tiles.py hibou_b --device mps
  .venv/bin/python -I scripts/embed_tiles.py h0mini --device mps
"""
from __future__ import annotations

import argparse
import os
import re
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


class H0Mini(nn.Module):
    """CLS token concatenated with the mean of the patch tokens (H0-mini model card)."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        t = self.vit.forward_features(x)
        return torch.cat([t[:, 0], t[:, self.vit.num_prefix_tokens:].mean(1)], dim=1)


def h0mini():
    import timm

    m = timm.create_model("hf-hub:bioptimus/H0-mini", pretrained=True,
                          mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    cfg = timm.data.resolve_data_config({}, model=m)
    assert cfg["input_size"][1:] == (224, 224), cfg  # our tiles need no resizing
    return H0Mini(m).eval(), (cfg["mean"], cfg["std"]), None


class HFCls(nn.Module):
    """CLS token of a Hugging Face vision transformer."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(pixel_values=x).last_hidden_state[:, 0]


def _hibou_rename(sd, target):
    """Map transformers-4 Dinov2 weight names (Hibou's checkpoint) onto the transformers-5 layout of
    Dinov2WithRegistersModel. The SwiGLU input projection is one matrix in v4 (x1, x2 = chunk(2); silu(x1) * x2)
    and two in v5 (silu(gate_proj) * up_proj), so it is split in half; shapes are checked when loading."""
    out = {}
    for k, v in sd.items():
        k2 = (k.replace("attention.attention.query", "attention.q_proj")
               .replace("attention.attention.key", "attention.k_proj")
               .replace("attention.attention.value", "attention.v_proj")
               .replace("attention.output.dense", "attention.o_proj"))
        if ".mlp.weights_in." in k2 and k2 not in target:
            gate, up = v.chunk(2, dim=0)
            out[k2.replace("weights_in", "gate_proj")] = gate
            out[k2.replace("weights_in", "up_proj")] = up
            continue
        if ".mlp.weights_out." in k2 and k2 not in target:
            k2 = k2.replace("weights_out", "down_proj")
        out[k2] = v
    return out


def hibou_b():
    """histai/hibou-b ships its own modelling code (trust_remote_code), which imports transformers.onnx and so
    fails on transformers 5. Its weights are a DINOv2 ViT-B/14 with register tokens, so we load them into
    transformers' built-in Dinov2WithRegistersModel instead, and fail loudly if any weight does not fit."""
    import json

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

    repo = "histai/hibou-b"
    raw = json.load(open(hf_hub_download(repo, "config.json")))
    pre = json.load(open(hf_hub_download(repo, "preprocessor_config.json")))
    keep = {k: v for k, v in raw.items() if k in Dinov2WithRegistersConfig().to_dict()
            and k not in ("model_type", "architectures", "auto_map", "transformers_version")}
    cfg = Dinov2WithRegistersConfig(**keep)
    assert cfg.num_register_tokens == raw.get("num_register_tokens", 0), raw
    m = Dinov2WithRegistersModel(cfg)
    try:
        sd = load_file(hf_hub_download(repo, "model.safetensors"))
    except Exception:  # older repos ship only pytorch_model.bin
        sd = torch.load(hf_hub_download(repo, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    sd = _hibou_rename({k.removeprefix("dinov2."): v for k, v in sd.items()}, m.state_dict())
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("pooler")]
    if missing or unexpected:
        pat = lambda ks: sorted({re.sub(r"layer\.\d+\.", "layer.N.", k) for k in ks})
        raise RuntimeError(f"hibou_b weights do not fit.\n missing: {pat(missing)}\n unexpected: {pat(unexpected)}")
    print(f"hibou_b: {len(sd)} tensors loaded, {cfg.num_register_tokens} register tokens, patch {cfg.patch_size}, "
          f"processor size {pre.get('size')} crop {pre.get('crop_size')}; tiles fed at 224 px", flush=True)
    return HFCls(m).eval(), (pre["image_mean"], pre["image_std"]), None


ENCODERS = {"kather100k": kather100k, "phikon": phikon, "resnet50": resnet50, "uni": uni,
            "h0mini": h0mini, "hibou_b": hibou_b}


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
