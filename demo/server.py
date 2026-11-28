#!/usr/bin/env python
"""Pitch demo: a local web app that scores a patient's H&E tiles for MSI and shows why
(docs/superpowers/specs/2026-11-28-pitch-demo-design.md).

Run from the project root, on the machine with the GPU (docs/GPU.md builds its .venv; demo/README.md has the rest):

  uv pip install --python .venv/bin/python -r demo/requirements.txt
  .venv/bin/python -I demo/build_bundle.py         once: fits the models, checks them against the ledger
  .venv/bin/python -I demo/server.py               then open http://127.0.0.1:8000
  .venv/bin/python -I demo/server.py --selftest    Phikon on 8 tiles, compared with cache/phikon.npz

The server listens on 127.0.0.1 only, so nobody else on the venue network can reach it. It never goes online:
the Hugging Face hub is put in offline mode before any model library is imported, so every weight comes from the
local cache. Inputs are the challenge tiles only (participant_starter_kit/data); they never leave this machine, and
scores are kept in memory only.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # use the local cache; never download at the venue

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # scripts/ read paths relative to the project root
sys.path[:0] = [str(ROOT / "demo"), str(ROOT / "scripts")]  # python -I leaves the script folder off sys.path

import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from huggingface_hub import try_to_load_from_cache  # noqa: E402
from PIL import Image  # noqa: E402

import data  # noqa: E402
import explain  # noqa: E402

STATIC = ROOT / "demo" / "static"
PLIP_CACHE = ROOT / "cache" / "hf"  # scripts/concepts_plip.py keeps PLIP here; Phikon sits in the default HF cache
EXPECTED_TILES = {"train": 12_690, "test": 4_593}
EXAMPLES = json.loads((ROOT / "demo" / "examples.json").read_text())

app = FastAPI(title="MSI demo", docs_url=None, redoc_url=None, openapi_url=None)
state = {"engine": None, "error": None, "examples": {}, "examples_ready": False}


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def cached(repo: str, cache_dir: Path | None = None) -> bool:
    """True if the repo's config and weights are in the local Hugging Face cache."""
    kw = {"cache_dir": str(cache_dir)} if cache_dir else {}
    has = lambda f: isinstance(try_to_load_from_cache(repo, f, **kw), str)
    return has("config.json") and (has("model.safetensors") or has("pytorch_model.bin"))


def count_tiles(split: str) -> int:
    folder = data.DATA / f"images_{split}"
    return sum(1 for e in os.scandir(folder) if e.name.endswith(".png")) if folder.is_dir() else 0


def load_engine() -> None:
    """Load the models in the background, so the page answers at once, then score the examples once."""
    try:
        from engine import Engine
        state["engine"] = Engine()
        for ex in EXAMPLES:
            state["examples"][ex["patient_id"]] = state["engine"].score_patient(ex["patient_id"])
        state["examples_ready"] = True
    except Exception as e:  # shown by /api/health and the page
        state["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()


def engine():
    if state["engine"] is None:
        raise HTTPException(503, state["error"] or "the models are still loading")
    return state["engine"]


def payload(r) -> dict:
    eng = state["engine"]
    out = r.public()
    for t in out["tiles"]:
        t["src"] = f"/api/tile/{t['image_id']}" if t["image_id"] else f"/api/result/{r.rid}/tile/{t['i']}"
    out["panels"] = explain.panels(r, eng.bundle)
    out["model_name"] = eng.bundle["model_name"]
    return out


@app.get("/api/health")
def health() -> dict:
    tiles = {s: count_tiles(s) for s in EXPECTED_TILES}
    return {
        "device": device(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "tiles": tiles,
        "tiles_complete": tiles == EXPECTED_TILES,
        "weights": {"phikon": cached("owkin/phikon"), "plip": cached("vinid/plip", PLIP_CACHE)},
        "models_ready": state["engine"] is not None,
        "examples_ready": state["examples_ready"],
        "error": state["error"],
    }


@app.get("/api/patients")
def patients() -> dict:
    notes = {e["patient_id"]: e for e in EXAMPLES}
    cat = data.catalog()
    pat = cat.patients
    thumb = cat.tiles.sort_values("tile_no").groupby("patient_id").image_id.first()
    rows = [{**data.patient_info(p), "n_tiles": int(pat.at[p, "n_tiles"]), "thumb": thumb[p],
             "example": notes.get(p)} for p in sorted(pat.index)]
    for r in rows:
        r.pop("institution")
    return {"patients": rows, "examples": EXAMPLES}


@app.post("/api/score/patient/{patient_id}")
def score_patient(patient_id: str) -> dict:
    if patient_id not in data.catalog().patients.index:
        raise HTTPException(404, f"no patient {patient_id} in the challenge data")
    r = state["examples"].get(patient_id)
    if r is None or r.rid not in engine().results:
        r = engine().score_patient(patient_id)
        if patient_id in state["examples"]:
            state["examples"][patient_id] = r
    return {"result": payload(r)}


@app.post("/api/score/upload")
async def score_upload(files: list[UploadFile] = File(...)) -> dict:
    raw = [(f.filename or "file", await f.read()) for f in files]
    results, rejected = engine().score_files(raw)
    return {"results": [payload(r) for r in results], "rejected": rejected}


@app.get("/api/tile/{image_id}")
def tile(image_id: str):
    if image_id not in data.catalog().tiles.index:  # looked up by ID, never used as a path
        raise HTTPException(404, "unknown tile")
    return FileResponse(data.tile_path(image_id), media_type="image/png")


@app.get("/api/result/{rid}/tile/{i}")
def result_tile(rid: str, i: int):
    try:
        rgb = engine().get(rid)._rgb[i]
    except (KeyError, IndexError):
        raise HTTPException(404, "no such tile in memory")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.get("/api/heatmap/{rid}/{i}")
def heatmap(rid: str, i: int) -> dict:
    eng = engine()
    try:
        r = eng.get(rid)
        return eng.heatmap(r, i)
    except KeyError:
        raise HTTPException(404, "this result has expired; score the patient again")
    except (IndexError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/layers/{rid}/{i}")
def layers(rid: str, i: int) -> dict:
    eng = engine()
    try:
        return eng.layers(eng.get(rid), i)
    except KeyError:
        raise HTTPException(404, "this result has expired; score the patient again")
    except IndexError as e:
        raise HTTPException(400, str(e))


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


def selftest(n: int = 8) -> None:
    """docs/GPU.md section 2 on a few tiles: the live encoder must reproduce the cached embeddings."""
    import numpy as np
    import pandas as pd
    import embed_tiles as et

    t = pd.read_csv("derived/tiles.csv").head(n)
    paths = [os.path.join(et.DATA, f"images_{s}", f) for s, f in zip(t.split, t.image_id)]
    batch = et.use_device(device())
    model, norm, _ = et.phikon()
    X, seconds = et.encode(model, norm, paths, batch=batch)
    ref = np.load("cache/phikon.npz")
    assert list(ref["image_id"][:n]) == list(t.image_id), "cache/phikon.npz is not in derived/tiles.csv order"
    diff = float(np.abs(X - ref["X"][:n]).max())
    print(f"Phikon on {device()}: {n} tiles in {seconds:.1f} s; max abs difference from cache/phikon.npz {diff:.1e} "
          f"({'ok' if diff < 1e-2 else 'WRONG: above 1e-2'})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--selftest", action="store_true", help="check the encoder against the cache, then exit")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    threading.Thread(target=load_engine, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
