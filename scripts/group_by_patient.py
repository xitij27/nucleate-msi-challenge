#!/usr/bin/env python
"""Group the tiles into one folder per patient, plus a patient-level metadata file.

Writes (inside the git-ignored data folder, so nothing is committed):

  <data>/by_patient/<patient_id>/*.png   that patient's tiles, ordered by tile number
  <data>/by_patient/patients.csv         one row per patient:
                                         patient_id, split, hospital_site, label (blank for test),
                                         n_tiles, folder, image_ids (';'-separated, in tile order)

Tiles are hardlinked, not copied, so no extra disk space is used. Hardlinks behave as normal
files when zipped or rsynced. Do not edit tiles in place: an edit changes the original too.

The tiles have NO spatial coordinates (docs/DATA.md section 3.2), so stitching gives a grid
montage of the bag, not a reconstruction of the slide.

Usage (from the project root, re-running is safe):

  .venv/bin/python -I scripts/group_by_patient.py
"""
from __future__ import annotations

import argparse
import os
import shutil

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="participant_starter_kit/data")
    args = ap.parse_args()
    out = os.path.join(args.data, "by_patient")

    tiles = pd.concat([pd.read_csv(os.path.join(args.data, f"{s}_metadata.csv")).assign(split=s)
                       for s in ("train", "test")], ignore_index=True)
    tiles["tile_no"] = tiles.image_id.str.extract(r"_tile_(\d+)\.png$")[0].astype(int)
    tiles = tiles.sort_values(["patient_id", "tile_no"])
    # One flat folder per patient is only safe if no patient is in both splits.
    assert tiles.groupby("patient_id").split.nunique().max() == 1, "patient appears in both train and test"

    for split, image_id, pid in zip(tiles.split, tiles.image_id, tiles.patient_id):
        src = os.path.join(args.data, f"images_{split}", image_id)
        dst = os.path.join(out, pid, image_id)
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:  # e.g. output on another filesystem
            shutil.copy2(src, dst)

    pat = (tiles.groupby("patient_id", sort=True)
           .agg(split=("split", "first"), hospital_site=("hospital_site", "first"), label=("label", "first"),
                n_tiles=("image_id", "size"), image_ids=("image_id", ";".join))
           .reset_index())
    pat.insert(5, "folder", "by_patient/" + pat.patient_id)
    pat.to_csv(os.path.join(out, "patients.csv"), index=False)

    on_disk = {pid: len(os.listdir(os.path.join(out, pid))) for pid in pat.patient_id}
    bad = [pid for pid, n in zip(pat.patient_id, pat.n_tiles) if on_disk[pid] != n]
    assert not bad, f"tile count mismatch for {bad[:5]}"
    print(f"{len(pat)} patient folders ({(pat.split == 'train').sum()} train, {(pat.split == 'test').sum()} test), "
          f"{pat.n_tiles.sum()} tiles -> {out}/")


if __name__ == "__main__":
    main()
