#!/usr/bin/env python
"""PLIP image embeddings for zero-shot concept scores (WP4 step 4; docs/APPROACHES.md D4).

PLIP (`vinid/plip`) is a CLIP ViT-B/32 fine-tuned on pathology image-text pairs posted on Twitter (OpenPath).
Whether any of those images come from TCGA is unknown, so declare it (BOUNDARIES.md B11); it never saw MSI
labels. Its model card limits it to research use, not deployment.

It encodes every tile once with PLIP's image tower and caches the L2-normalised 512-d image embeddings, without
labels or prompts. --score then writes each tile's softmax over the prompts of notebook 08 section 0 (PROMPTS
below, as amended there before the labelled run, B7) to derived/tile_concepts.csv, and --evaluate logs the model.

Writes cache/plip.npz with image_id (all 17,283 tiles, in derived/tiles.csv order), X (tiles x 512) and cols.

Usage (from the project root; laptop times):

  .venv/bin/python -I scripts/concepts_plip.py --limit 64   # timing only, writes nothing
  .venv/bin/python -I scripts/concepts_plip.py              # about 17 min
  .venv/bin/python -I scripts/concepts_plip.py --score      # seconds
  .venv/bin/python -I scripts/concepts_plip.py --evaluate   # wp4_concepts_plip, a few minutes
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script folder off sys.path
from embed_tiles import DATA, encode  # noqa: E402

MODEL = "vinid/plip"
HF_CACHE = "cache/hf"
OUT = "derived/tile_concepts.csv"
# Notebook 08 section 0, as amended there (amendment 1): three named concepts and two references. The softmax
# runs over all five prompts; the model uses the three concepts (the five shares sum to one).
TEMPLATE = "an H&E image of {}."
PROMPTS = {"til": "tumor-infiltrating lymphocytes", "mucinous": "mucinous adenocarcinoma",
           "necrosis": "necrotic debris", "adeno": "colorectal adenocarcinoma", "normal": "normal colon mucosa"}
CONCEPTS = ["til", "mucinous", "necrosis"]


def load_plip():
    """PLIP's CLIP model and processor. Our tiles are 224 px, so the processor's resize and crop do nothing and
    encode() only needs its normalisation."""
    from transformers import CLIPModel, CLIPProcessor

    proc = CLIPProcessor.from_pretrained(MODEL, cache_dir=HF_CACHE)
    model = CLIPModel.from_pretrained(MODEL, cache_dir=HF_CACHE).eval()
    ip = proc.image_processor
    assert ip.crop_size == {"height": 224, "width": 224}, ip.crop_size
    return model, proc, (ip.image_mean, ip.image_std)


def image_features(model, x: torch.Tensor) -> torch.Tensor:
    f = model.get_image_features(pixel_values=x)
    f = getattr(f, "pooler_output", f)  # some transformers versions wrap the projection in an output object
    return torch.nn.functional.normalize(f, dim=-1)


def text_features(model, proc, prompts: list[str]) -> np.ndarray:
    """L2-normalised text embeddings of the prompts (prompts x 512)."""
    with torch.inference_mode():
        f = model.get_text_features(**proc.tokenizer(prompts, padding=True, return_tensors="pt"))
        f = getattr(f, "pooler_output", f)
        return torch.nn.functional.normalize(f, dim=-1).numpy()


def score_tiles() -> pd.DataFrame:
    """Per tile, the softmax over PROMPTS of PLIP's scaled cosine similarities (columns plip_<key>), for all
    tiles of cache/plip.npz. Reads no label."""
    model, proc, _ = load_plip()
    T = text_features(model, proc, [TEMPLATE.format(c) for c in PROMPTS.values()])
    e = np.load("cache/plip.npz")
    logits = model.logit_scale.exp().item() * e["X"] @ T.T
    S = np.exp(logits - logits.max(1, keepdims=True))
    S /= S.sum(1, keepdims=True)
    return pd.DataFrame(S, columns=[f"plip_{k}" for k in PROMPTS]).assign(image_id=e["image_id"])[
        ["image_id", *[f"plip_{k}" for k in PROMPTS]]]


def load_bags() -> np.ndarray:
    """The three concept shares of each training patient's B1-gated tiles that pass WP3's quality control."""
    import bio_features as bf
    import harness
    t = harness.gated_tiles().merge(pd.read_csv(bf.OUT)[["image_id", "otsu_z", "clump_frac"]], on="image_id")
    t = t[bf.qc_pass(t)].merge(pd.read_csv(OUT), on="image_id", validate="1:1")
    return harness.make_bags(t, harness.load_patients(), [f"plip_{k}" for k in CONCEPTS])


NOTES = ("WP4 (D4): zero-shot concept scores from PLIP (vinid/plip, CLIP ViT-B/32 fine-tuned on pathology "
         "image-text pairs from Twitter; TCGA content unknown, declared B11; no MSI labels): per tile the softmax over "
         "5 prompts 'an H&E image of {}.' (tumor-infiltrating lymphocytes, mucinous adenocarcinoma, necrotic debris, "
         "and the references colorectal adenocarcinoma and normal colon mucosa; notebook 08, amendment 1), mean of the "
         "3 concept shares over B1-gated tiles passing WP3 quality control; standardised, class-balanced logistic "
         "regression with C = 1 (harness.pooled_logreg), nothing tuned")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="time this many tiles and write nothing")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--score", action="store_true", help=f"write the prompt softmax of every tile to {OUT}")
    ap.add_argument("--evaluate", action="store_true", help="log wp4_concepts_plip through the harness")
    ap.add_argument("--ledger", help="with --evaluate: log to this file instead of results/experiments.csv")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.score:
        score_tiles().to_csv(OUT, index=False, float_format="%.4g")
        print(f"-> {OUT}")
        return
    if args.evaluate:
        import harness
        if args.ledger:
            harness.LEDGER = args.ledger
        harness.evaluate("wp4_concepts_plip", harness.pooled_logreg, load_bags(), NOTES)
        return
    model, _, norm = load_plip()
    tiles = pd.read_csv("derived/tiles.csv")
    paths = [os.path.join(DATA, f"images_{s}", f) for s, f in zip(tiles.split, tiles.image_id)]
    X, seconds = encode(lambda x: image_features(model, x), norm, paths[:args.limit] if args.limit else paths)
    print(f"plip: {len(X)} tiles x {X.shape[1]} in {seconds:.0f} s ({len(X) / seconds:.1f} img/s)")
    if args.limit:
        return
    np.savez("cache/plip.npz", image_id=tiles.image_id.to_numpy(str), X=X,
             cols=np.array([f"plip_{i}" for i in range(X.shape[1])]))
    print("-> cache/plip.npz")


if __name__ == "__main__":
    main()
