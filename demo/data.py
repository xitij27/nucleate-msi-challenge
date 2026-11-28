"""What the demo knows about the challenge data: which tile is which, and the B1 gate (notebook 03) from raw bytes.

Every path is relative to the project root, which the server and the tests make the working directory.
"""
from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # python -I leaves the script folder off sys.path

from data_overview import tile_stats_bytes  # noqa: E402,F401  (re-exported for the engine)

DATA = ROOT / "participant_starter_kit" / "data"
TILE_PX = 224
BACKGROUND_MAX = 0.5   # B1: at most half the pixels near-white
COLOUR_Z_MAX = 5.0     # B1: colour robust z above 5 is a Macenko failure (data_overview.py)
PATIENT_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}")


@dataclass(frozen=True)
class Catalog:
    tiles: pd.DataFrame      # derived/tiles.csv: one row per tile, with split, label, institution, tcga_project
    patients: pd.DataFrame   # derived/patients.csv, indexed by patient_id
    by_md5: dict             # md5 -> image_id
    colour_med: np.ndarray   # median of mean R, G, B over all 17,283 tiles
    colour_mad: np.ndarray   # 1.4826 x MAD of the same


@lru_cache(maxsize=1)
def catalog() -> Catalog:
    tiles = pd.read_csv(ROOT / "derived" / "tiles.csv")
    patients = pd.read_csv(ROOT / "derived" / "patients.csv").set_index("patient_id")
    rgb = tiles[["mean_r", "mean_g", "mean_b"]].to_numpy()
    med = np.median(rgb, axis=0)
    mad = np.median(np.abs(rgb - med), axis=0) * 1.4826
    by_md5 = dict(zip(tiles.md5, tiles.image_id))
    return Catalog(tiles.set_index("image_id", drop=False), patients, by_md5, med, mad)


def md5(raw: bytes) -> str:
    return hashlib.md5(raw).hexdigest()


def identify(digest: str, filename: str) -> dict:
    """Which challenge tile and patient a file is: by content first, then by a patient ID in its name."""
    cat = catalog()
    image_id = cat.by_md5.get(digest)
    if image_id is not None:
        return {"image_id": image_id, "patient_id": cat.tiles.at[image_id, "patient_id"], "origin": "dataset"}
    m = PATIENT_RE.search(filename or "")
    if m and m.group(0) in cat.patients.index:
        return {"image_id": None, "patient_id": m.group(0), "origin": "filename"}
    return {"image_id": None, "patient_id": None, "origin": "unknown"}


def tile_path(image_id: str) -> Path:
    split = catalog().tiles.at[image_id, "split"]
    return DATA / f"images_{split}" / image_id


def patient_tiles(patient_id: str) -> list[str]:
    """The patient's image IDs in file order."""
    t = catalog().tiles
    return t[t.patient_id == patient_id].sort_values("tile_no").image_id.tolist()


def colour_z(stats: dict, med: np.ndarray | None = None, mad: np.ndarray | None = None) -> float:
    cat = catalog()
    med = cat.colour_med if med is None else med
    mad = cat.colour_mad if mad is None else mad
    rgb = np.array([stats["mean_r"], stats["mean_g"], stats["mean_b"]])
    return float(np.abs((rgb - med) / mad).max())


def b1_status(stats: dict, z: float) -> str:
    """'ok', 'blank' (more than half near-white) or 'colour' (a colour-normalisation failure)."""
    if stats["background_frac"] > BACKGROUND_MAX:
        return "blank"
    if z > COLOUR_Z_MAX:
        return "colour"
    return "ok"


def patient_info(patient_id: str | None) -> dict:
    """Split, organ and label (training patients only) of a patient; empty fields when unknown."""
    if patient_id is None or patient_id not in catalog().patients.index:
        return {"patient_id": patient_id, "split": None, "organ": None, "label": None, "institution": None}
    p = catalog().patients.loc[patient_id]
    return {"patient_id": patient_id, "split": p.split, "organ": {"COAD": "colon", "READ": "rectum"}[p.tcga_project],
            "label": p.label if p.split == "train" else None, "institution": p.institution_short}
