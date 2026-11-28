#!/usr/bin/env python
"""SurGen as an external cohort (docs/BOUNDARIES.md B11, external/README.md).

SurGen: FFPE H&E whole-slide images of colorectal cancers from Glasgow, with mismatch-repair (MMR) labels
(Myles et al., GigaScience 2025, doi 10.1093/gigascience/giaf086; CC BY 4.0; EMBL-EBI S-BIAD1285). Two separate
case series (427 + 416 = 843 cases):
  SR386   primary resections, MMR by immunohistochemistry       -> test/   the external test
  SR1482  resections, biopsies, metastases; MMR or PCR MSI       -> train/  extra training data, in its own folder
                                                                            so that deleting it drops it

Run from the project root, in this order:
  cases               test/cases.csv, train/cases.csv from the dataset's label tables      external/.venv or .venv
  fetch ROLE          candidate tiles like ours, read from each slide's zipped OME-Zarr     external/.venv
                      by HTTP range requests (only the chunks needed)
  gate                tumour-tile gate: Phikon + linear probe on NCT-CRC-HE-100K, validated  .venv
                      on CRC-VAL-HE-7K (the recipe of branch luis-cluster-comparison)
  select ROLE         keep the candidates the gate calls tumour, at most 50 per case         .venv
  embed ROLE ENCODER  embeddings of the selected tiles, like scripts/embed_tiles.py          .venv

  external/.venv/bin/python -I external/surgen/surgen.py fetch test
  .venv/bin/python -I external/surgen/surgen.py select test

Every choice below was fixed before any SurGen label was looked at.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import http.client
import io
import json
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BIOSTUDIES = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files"
NCT_ZIP = "https://zenodo.org/api/records/1214456/files/NCT-CRC-HE-100K.zip/content"
CRC_VAL = ROOT / "cache/external/crc_val_he_7k/CRC-VAL-HE-7K"
GATE = ROOT / "cache/external/surgen_gate_phikon.joblib"
TILE_UM = 256      # um per 224-px tile: the source lab's documented edge length, 1.14 um/px (docs/DATA.md 3.2)
THUMB_UM = 16      # thumbnail pixel size for the tissue mask
CHUNKS_PER_ROUND = 24  # 1024-px chunks of 9 candidate tiles, per case and round; later rounds only for cases
MAX_ROUNDS = 4         # still short of N_TILES tumour tiles: the next chunks of the same random order
CASE_WORKERS = 3       # cases fetched at once, each with 8 threads for its chunks
PER_CHUNK = 5      # selected tiles per chunk at most, so a full bag comes from at least 10 places
N_TILES = 50       # tiles per case, as in the challenge
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
DEVICE = "cpu"     # --device: where gate, select and embed run the encoder
BATCH = None       # --batch: tiles per batch; None = 32 on cpu, 128 on cuda
CAND_COLS = ["case_id", "image_id", "level", "um_per_px", "x", "y", "chunk", "background_frac", "stain_fit"]


# ---------------------------------------------------------------------------------------------- remote files
def get_range(url: str, a: int, b: int, tries: int = 6) -> bytes:
    """Bytes [a, b) of url. Refuses any reply that is not exactly that range: a full or compressed reply would
    start streaming a 40-90 GB file."""
    for k in range(tries):
        wait = 2 ** k
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=600) as r:
                if r.status == 206 and int(r.headers.get("Content-Length", -1)) == b - a:
                    data = r.read()
                    if len(data) == b - a:
                        return data
        except urllib.error.HTTPError as e:  # 429: the server asks us to slow down
            wait = max(wait, int(e.headers.get("Retry-After", 0) or 0)) if e.code == 429 else wait
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            pass
        time.sleep(wait)
    raise RuntimeError(f"range {a}-{b} of {url} failed {tries} times")


class _RemoteFile(io.RawIOBase):
    """Seekable view of a remote file, one range request per read: zipfile then fetches only the central
    directory."""

    def __init__(self, url):
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"})
        for k in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                break
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                time.sleep(2 ** k)
        else:
            raise RuntimeError(f"cannot get the size of {url}")
        self.url, self.pos = url, 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        end = min(self.size, self.pos + len(b))
        if end <= self.pos:
            return 0
        data = get_range(self.url, self.pos, end)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


class RemoteZip:
    """A zip on a web server: its central directory once, then single entries or byte ranges of them."""

    def __init__(self, url):
        self.url = url
        self.info = {i.filename: i for i in zipfile.ZipFile(_RemoteFile(url)).infolist()}
        self._start = {}

    def read(self, name: str, a: int = 0, b: int | None = None) -> bytes:
        """Entry `name`, or bytes [a, b) of a stored (uncompressed) entry."""
        zi = self.info[name]
        if name not in self._start:  # local header: 30 bytes, then name and extra field of their own lengths
            n, m = struct.unpack("<HH", get_range(self.url, zi.header_offset, zi.header_offset + 30)[26:30])
            self._start[name] = zi.header_offset + 30 + n + m
        s = self._start[name]
        if b is not None:
            assert zi.compress_type == zipfile.ZIP_STORED, "byte ranges need a stored entry"
            return get_range(self.url, s + a, s + b)
        raw = get_range(self.url, s, s + zi.compress_size)
        return raw if zi.compress_type == zipfile.ZIP_STORED else zlib.decompress(raw, -15)


# --------------------------------------------------------------------------------- OME-Zarr v3 (sharded)
class Slide:
    """One SurGen slide: OME-NGFF v0.5, zarr v3 with sharding, axes (t, c, z, y, x), zstd chunks."""

    def __init__(self, zarr_zip: str):
        self.z = RemoteZip(f"{BIOSTUDIES}/{zarr_zip}")
        self.root = Path(zarr_zip).name.removesuffix(".zip")
        ms = json.loads(self.z.read(f"{self.root}/zarr.json"))["attributes"]["ome"]["multiscales"][0]
        self.levels = [(d["path"], [t for t in d["coordinateTransformations"] if t["type"] == "scale"][0]["scale"][-1])
                       for d in ms["datasets"]]  # (path, um per pixel)
        self._meta, self._index = {}, {}

    def level(self, um_max: float) -> tuple[str, float]:
        """The coarsest level whose pixels are no larger than um_max."""
        return max((lv for lv in self.levels if lv[1] <= um_max), key=lambda lv: lv[1])

    def meta(self, path):
        if path not in self._meta:
            self._meta[path] = json.loads(self.z.read(f"{self.root}/{path}/zarr.json"))
        return self._meta[path]

    def shape(self, path: str) -> tuple[int, int]:
        return tuple(self.meta(path)["shape"][3:])

    def inner(self, path: str) -> tuple[int, int]:
        """Chunk size (y, x): 1024 x 1024, but smaller on levels smaller than that."""
        return tuple(self.meta(path)["codecs"][0]["configuration"]["chunk_shape"][3:])

    def chunk(self, path: str, c: int, cy: int, cx: int) -> np.ndarray | None:
        """Inner chunk (cy, cx) of channel c, or None where the image has no data."""
        import zstandard  # only in external/.venv; one decompressor per call, as they are not thread-safe
        j = self.meta(path)
        cfg = j["codecs"][0]["configuration"]
        assert j["codecs"][0]["name"] == "sharding_indexed" and cfg["index_location"] == "end", j["codecs"]
        assert [x["name"] for x in cfg["codecs"]] == ["bytes", "zstd"], cfg["codecs"]
        inner = cfg["chunk_shape"]
        per = [s // i for s, i in zip(j["chunk_grid"]["configuration"]["chunk_shape"], inner)]
        g = [0, c, 0, cy, cx]
        sh = [g[k] // per[k] for k in range(5)]
        name = f"{self.root}/{path}/c/" + "/".join(map(str, sh))
        if name not in self.z.info:
            return None
        if name not in self._index:  # (offset, nbytes) uint64 pairs, then a crc32c
            n, size = int(np.prod(per)), self.z.info[name].file_size
            self._index[name] = np.frombuffer(self.z.read(name, size - 16 * n - 4, size - 4), "<u8").reshape(n, 2)
        off, nb = self._index[name][np.ravel_multi_index([g[k] - sh[k] * per[k] for k in range(5)], per)]
        if off == 2 ** 64 - 1:
            return None
        raw = zstandard.ZstdDecompressor().decompress(self.z.read(name, int(off), int(off + nb)),
                                                      max_output_size=inner[3] * inner[4])
        return np.frombuffer(raw, np.uint8).reshape(inner[3], inner[4])

    def rgb_chunk(self, path, cy, cx) -> np.ndarray | None:
        ch = [self.chunk(path, c, cy, cx) for c in range(3)]
        return None if any(x is None for x in ch) else np.stack(ch, -1)

    def rgb_level(self, path) -> np.ndarray:
        """A whole (small) level as one image, white where there is no data."""
        (H, W), (h, w) = self.shape(path), self.inner(path)
        img = np.full((-(-H // h) * h, -(-W // w) * w, 3), 255, np.uint8)
        for cy in range(-(-H // h)):
            for cx in range(-(-W // w)):
                k = self.rgb_chunk(path, cy, cx)
                if k is not None:
                    img[cy * h:(cy + 1) * h, cx * w:(cx + 1) * w] = k
        return img[:H, :W]


# ----------------------------------------------------------------------------------- colour normalisation
def _od(rgb):
    return -np.log((rgb.reshape(-1, 3).astype(np.float64) + 1) / 240)


def macenko_fit(rgb: np.ndarray, beta=0.15, alpha=1.0):
    """Macenko et al. 2009: H and E optical-density vectors (columns) and each stain's 99th-percentile
    concentration."""
    od = _od(rgb)
    od = od[(od > beta).all(1)]
    if len(od) < 2000:
        raise ValueError(f"{len(od)} stained pixels are too few for a stain estimate")
    _, v = np.linalg.eigh(np.cov(od.T))
    v = v[:, [2, 1]] * np.sign(v[0, [2, 1]] + 1e-12)  # top two directions, pointing into positive OD
    phi = np.arctan2(od @ v[:, 1], od @ v[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    a, b = v @ [np.cos(lo), np.sin(lo)], v @ [np.cos(hi), np.sin(hi)]
    he = np.stack([a, b] if a[0] > b[0] else [b, a], 1)  # haematoxylin first: it absorbs more red
    he /= np.linalg.norm(he, axis=0)
    return he, np.percentile(np.linalg.lstsq(he, od.T, rcond=None)[0], 99, axis=1)


def macenko_apply(rgb: np.ndarray, src, ref) -> np.ndarray:
    (he, mx), (he_r, mx_r) = src, ref
    c = np.linalg.lstsq(he, _od(rgb).T, rcond=None)[0] * (mx_r / mx)[:, None]
    return np.clip(240 * np.exp(-(he_r @ c)).T.reshape(rgb.shape), 0, 255).astype(np.uint8)


def macenko_reference():
    """Stain vectors of our own training tiles (label-free), so that SurGen tiles take on their colours."""
    path = HERE / "macenko_reference.json"
    if path.exists():
        d = json.loads(path.read_text())
        return np.array(d["he"]), np.array(d["max_c"])
    t = pd.read_csv(ROOT / "derived/tiles.csv")
    t = t[(t.split == "train") & (t.background_frac < 0.3)].sample(200, random_state=0)
    mosaic = np.concatenate([np.asarray(Image.open(ROOT / f"participant_starter_kit/data/images_train/{f}").convert("RGB"))
                             for f in t.image_id], 0)
    ref = macenko_fit(mosaic)
    err = np.abs(macenko_apply(mosaic, ref, ref).astype(int) - mosaic).mean()
    assert err < 15, f"Macenko round trip changes our own tiles by {err:.1f} grey levels"  # self-check
    path.write_text(json.dumps({"he": ref[0].tolist(), "max_c": ref[1].tolist(), "from": "200 training tiles, seed 0",
                                "round_trip_mean_abs_error": round(float(err), 2)}, indent=1))
    return ref


def background_frac(rgb: np.ndarray) -> float:
    """As tile_stats in scripts/data_overview.py: the share of near-white pixels."""
    return float((rgb.astype(np.float32).mean(2) / 255 > 0.85).mean())


# ------------------------------------------------------------------------------------------------- cases
def read_remote_csv(name, **kw):
    return pd.read_csv(io.BytesIO(urllib.request.urlopen(f"{BIOSTUDIES}/{name}", timeout=120).read()), **kw)


def sr1482_label(mmr, msi):
    """(1 = deficient MMR or MSI-high, 0 = proficient or stable, NaN = unusable; source or reason)."""
    m, s = str(mmr).strip().lower(), str(msi).strip().lower()
    loss = m.startswith("loss of") or m == "pms2 loss" or m.startswith("ss of nuclear staining")  # one is truncated
    if not loss and ("partial" in m or "patchy" in m):
        return np.nan, "MMR loss partial or patchy"
    pos, neg = loss or s == "msi high", m == "no loss" or s in ("no msi", "msi low")
    if pos and neg:
        return np.nan, "MMR and MSI disagree"
    src = " + ".join(n for n, hit in (("MMR IHC", loss or m == "no loss"),
                                      ("MSI PCR", s in ("msi high", "no msi", "msi low"))) if hit)
    return (1, src) if pos else (0, src) if neg else (np.nan, "not tested")


def cmd_cases():
    assert sr1482_label("Loss of MLH1 & PMS2", "Not performed") == (1, "MMR IHC")  # self-checks of the rule
    assert sr1482_label("No loss", "MSI HIgh")[1] == "MMR and MSI disagree"
    assert sr1482_label("Not performed", "MSI Low") == (0, "MSI PCR")
    assert sr1482_label("Patchy loss of MSH6", "Not performed")[1] == "MMR loss partial or patchy"
    assert sr1482_label("Not performed", "Failed")[1] == "not tested"

    files = read_remote_csv("ome-zarr_file_list_v02.tsv", sep="\t")
    zarr = dict(zip(files.source_image, files.Files))
    slides = lambda s: ";".join(zarr[x] for x in s.split(";"))  # a case with several slides lists them all
    case_id = lambda s: Path(s.split(";")[0]).stem.rsplit("_", 1)[0]  # SR386_40X_HE_T001_01 -> SR386_40X_HE_T001
    a = read_remote_csv("SR386_labels_v02.csv")
    treated = ((a["pre-op_radio"] == "Y") | (a["pre-op_chemo"] == "Y")
               | a.pT.astype(str).str.startswith("yp") | a.pN.astype(str).str.startswith("yp"))
    site = a.site_of_tumour_grouping
    test = pd.DataFrame({
        "case_id": a.source_image.map(case_id), "zarr": a.source_image.map(slides), "label": a.mmr_loss_binary,
        "label_source": "MMR IHC", "site": site,
        "organ": np.where(site.isna(), "unknown", np.where(site == "rectum", "rectum", "colon")),
        "include": ~treated, "exclude_reason": np.where(treated, "treated before surgery", "")})

    b = read_remote_csv("SR1482_labels_v02.csv")
    where = b.tumour_site.astype(str).str.lower()
    lab = [sr1482_label(m, s) for m, s in zip(b.MMR, b.MSI)]
    label = pd.Series([x[0] for x in lab], dtype=float)
    reason = np.select([where.str.contains("liver|lung|peritone|node|ovar|omentum|metast"), where.str.contains("polyp"),
                        label.isna()], ["metastasis", "polyp", pd.Series([x[1] for x in lab])], "")
    train = pd.DataFrame({
        "case_id": b.source_image.map(case_id), "zarr": b.source_image.map(slides), "label": label,
        "label_source": [x[1] if x[0] == x[0] else "" for x in lab], "tumour_site": b.tumour_site,
        "specimen": np.where(where.str.contains("biopsy"), "biopsy", "resection"),
        "include": reason == "", "exclude_reason": reason})
    assert not set(test.case_id) & set(train.case_id) and test.case_id.is_unique and train.case_id.is_unique
    train["slides"] = train.zarr.str.count(";") + 1
    for role, d in (("test", test), ("train", train)):
        (HERE / role).mkdir(exist_ok=True)
        d.to_csv(HERE / role / "cases.csv", index=False)
        k = d[d.include]
        print(f"{role}: {len(k)} of {len(d)} cases included, {int(k.label.sum())} positive; excluded: "
              f"{d.exclude_reason[~d.include].value_counts().to_dict()}")


# ------------------------------------------------------------------------------------------------- fetch
def _seed(case_id: str) -> int:
    return int(case_id.split("_T")[1].split("_")[0])  # the slide number: fixed per case, independent of run order


def fetch_case(case: pd.Series, out: Path, ref, rng: np.random.Generator, rnd: int) -> tuple[list[dict], int, int]:
    """Round `rnd` of a case: the next chunks of each slide's random order, the budget split between its slides.
    Returns the candidates, the chunks read and the tissue chunks still unread."""
    slides = case.zarr.split(";")
    per = -(-CHUNKS_PER_ROUND // len(slides))
    (out / case.case_id).mkdir(parents=True, exist_ok=True)
    rows, n_read, n_left = [], 0, 0
    for k, z in enumerate(slides):
        r, a, b = fetch_slide(z, f"{case.case_id}/s{k}", (rnd - 1) * per, rnd * per, out, ref, rng)
        rows, n_read, n_left = rows + r, n_read + a, n_left + b
    return rows, n_read, n_left


def fetch_slide(zarr_zip: str, prefix: str, start: int, stop: int, out: Path, ref, rng: np.random.Generator):
    s = Slide(zarr_zip)
    lv, um = s.level(TILE_UM / 224)  # 0.89 um/px for SurGen's 40x scans
    tv, um_t = s.level(THUMB_UM)
    thumb = s.rgb_level(tv).astype(np.int16)
    tissue = ((thumb.max(2) - thumb.min(2)) > 20) & (thumb.mean(2) < 220)
    (H, W), (C, C2) = s.shape(lv), s.inner(lv)
    f, px = um / um_t, round(TILE_UM / um)  # thumbnail pixels per tile-level pixel; 288 px per tile
    assert C == C2 and C >= 3 * px, (C, C2, px)
    cells = [(cy, cx) for cy in range(H // C) for cx in range(W // C)  # whole chunks only: no padding
             if tissue[int(cy * C * f):int((cy + 1) * C * f), int(cx * C * f):int((cx + 1) * C * f)].mean() >= 0.5]
    order = [cells[i] for i in rng.permutation(len(cells))]  # the same order in every round
    cells, left = order[start:stop], max(0, len(order) - stop)
    with cf.ThreadPoolExecutor(8) as ex:
        got = [(c, k) for c, k in zip(cells, ex.map(lambda c: s.rgb_chunk(lv, *c), cells)) if k is not None]
    if not got:
        return [], len(cells), left
    pix = np.concatenate([k[::8, ::8].reshape(-1, 3) for _, k in got]).astype(np.int16)
    pix = pix[((pix.max(1) - pix.min(1)) > 20) & (pix.mean(1) < 220)].astype(np.uint8)
    slide_fit = macenko_fit(pix[None]) if len(pix) > 5000 else ref  # fallback for tiles with little stain
    off, rows = (C - 3 * px) // 2, []
    case_id = prefix.split("/")[0]
    for (cy, cx), k in got:
        for i in range(3):
            for j in range(3):
                raw = np.asarray(Image.fromarray(k[off + i * px:off + (i + 1) * px, off + j * px:off + (j + 1) * px])
                                 .resize((224, 224), Image.LANCZOS))
                try:  # per tile, as the source pipeline normalised our tiles
                    src, fit = macenko_fit(raw), "tile"
                except (ValueError, np.linalg.LinAlgError):
                    src, fit = slide_fit, "slide"
                tile = macenko_apply(raw, src, ref)
                bg = background_frac(tile)
                if bg > 0.5:  # the B1 gate, as for our tiles (notebook 03)
                    continue
                name = f"{prefix}_{cy:03d}_{cx:03d}_{i}{j}.png"
                Image.fromarray(tile).save(out / name)
                rows.append(dict(case_id=case_id, image_id=name, level=lv, um_per_px=um,
                                 x=cx * C + off + j * px, y=cy * C + off + i * px,
                                 chunk=f"{prefix.split('/')[1]}_{cy}_{cx}", background_frac=round(bg, 4), stain_fit=fit))
    return rows, len(cells), left


def cmd_fetch(role: str, limit: int | None, rnd: int):
    """Round 1: every included case. Round 2 and later: the cases `select` left short (short.csv) whose slides
    still have unread tissue chunks."""
    ref = macenko_reference()
    cases = pd.read_csv(HERE / role / "cases.csv")
    cases = cases[cases.include].sort_values("case_id")
    out, table, log = HERE / role / "candidates", HERE / role / "candidates.csv", HERE / role / "rounds.csv"
    rounds = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["case_id", "round", "chunks_read", "chunks_left"])
    if rnd == 1:
        done = set(pd.read_csv(table).case_id) if table.exists() else set()
    else:
        prev = rounds[rounds["round"] == rnd - 1]
        exhausted = set(prev.case_id[prev.chunks_left == 0])
        cases = cases[cases.case_id.isin(pd.read_csv(HERE / role / "short.csv").case_id) & ~cases.case_id.isin(exhausted)]
        done = set(rounds.case_id[rounds["round"] == rnd])
    cases = cases[~cases.case_id.isin(done)][:limit]
    lock = threading.Lock()  # cases run in parallel; their rows are appended one case at a time

    def one(n, case):
        t0 = time.time()
        try:
            rows, n_read, n_left = fetch_case(case, out, ref, np.random.default_rng([0, _seed(case.case_id)]), rnd)
        except Exception as e:  # one bad slide must not stop the run; it stays out of the tables and is retried
            with lock:
                print(f"{case.case_id}: FAILED {e!r}", flush=True)
            return
        with lock:
            if rows or rnd == 1:  # in round 1 an empty case still gets a row, which marks it done
                pd.DataFrame(rows or [dict(case_id=case.case_id)], columns=CAND_COLS).to_csv(
                    table, mode="a", header=not table.exists(), index=False)
            pd.DataFrame([dict(case_id=case.case_id, round=rnd, chunks_read=n_read, chunks_left=n_left)]).to_csv(
                log, mode="a", header=not log.exists(), index=False)
            print(f"round {rnd}, {n + 1}/{len(cases)} {case.case_id}: {len(rows)} candidates, "
                  f"{time.time() - t0:.0f} s", flush=True)

    with cf.ThreadPoolExecutor(CASE_WORKERS) as ex:  # network latency dominates, so a few cases at once
        list(ex.map(lambda x: one(*x), enumerate(r for _, r in cases.iterrows())))


# --------------------------------------------------------------------------------------------------- gate
def _degrade(im: Image.Image) -> Image.Image:
    """An NCT tile (0.5 um/px) at our resolution, shown at twice our scale, as on branch luis-cluster-comparison."""
    return im.resize((224, 224), Image.BICUBIC).resize((102, 102), Image.BICUBIC).resize((224, 224), Image.BICUBIC)


def _centre_2x(im: Image.Image) -> Image.Image:
    """The centre of one of our tiles at twice its scale, matching _degrade."""
    return im.convert("RGB").crop((56, 56, 168, 168)).resize((224, 224), Image.BICUBIC)


def _encoders():
    """scripts/embed_tiles.py, switched to --device; and the batch size (--batch, or the device's default)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import embed_tiles as et
    default = et.use_device(DEVICE)
    return et, BATCH or default


def _phikon_embed(images) -> np.ndarray:
    import torch
    if not hasattr(_phikon_embed, "m"):
        et, batch = _encoders()
        _phikon_embed.m = (*et.phikon(), batch, et.DEVICE)
    model, norm, _, batch, device = _phikon_embed.m
    mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in norm)
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.stack([np.asarray(im.convert("RGB")) for im in images[i:i + batch]]))
            out.append(model(((x.permute(0, 3, 1, 2).float() / 255 - mean) / std).to(device)).cpu().numpy())
    return np.concatenate(out)


def cmd_gate():
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    z = RemoteZip(NCT_ZIP)
    train, ys = [], []
    for c in sorted(CLASSES):
        # The first 800 per class by file name. The names are random codes, so this is a random sample; and these
        # entries sit together in the zip, so one range request per class instead of thousands, which Zenodo
        # rate-limits. (The branch drew 800 at random with seed 0.)
        fs = sorted((i for n, i in z.info.items() if n.startswith(f"NCT-CRC-HE-100K/{c}/") and n.endswith(".tif")),
                    key=lambda i: i.filename)[:800]
        lo = min(i.header_offset for i in fs)
        blob = get_range(NCT_ZIP, lo, max(i.header_offset + 30 + len(i.filename.encode()) + 1024 + i.compress_size
                                          for i in fs))  # 1 KB of slack for each entry's extra field
        for i in fs:
            o = i.header_offset - lo
            n, m = struct.unpack("<HH", blob[o + 26:o + 30])
            raw = blob[o + 30 + n + m:o + 30 + n + m + i.compress_size]
            raw = raw if i.compress_type == zipfile.ZIP_STORED else zlib.decompress(raw, -15)
            train.append(_degrade(Image.open(io.BytesIO(raw))))
            ys.append(c)
        print(f"{c}: {len(fs)} training tiles", flush=True)
    val, vy = [], []
    for c in sorted(CLASSES):
        for p in sorted((CRC_VAL / c).glob("*.tif")):
            val.append(_degrade(Image.open(p)))
            vy.append(c)
    print(f"NCT-CRC-HE-100K: {len(train)} training tiles; CRC-VAL-HE-7K: {len(val)} validation tiles", flush=True)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(_phikon_embed(train), ys)
    pv = clf.predict(_phikon_embed(val))
    cm, tum = confusion_matrix(vy, pv, labels=CLASSES), CLASSES.index("TUM")
    rep = dict(encoder="phikon", train="NCT-CRC-HE-100K, the first 800 per class by file name", val="CRC-VAL-HE-7K, all tiles",
               acc=accuracy_score(vy, pv), bal_acc=balanced_accuracy_score(vy, pv),
               tum_precision=cm[tum, tum] / cm[:, tum].sum(), tum_recall=cm[tum, tum] / cm[tum].sum(),
               classes=CLASSES, confusion=cm.tolist())
    (HERE / "gate_phikon.json").write_text(json.dumps(rep, indent=1))
    print({k: round(v, 3) for k, v in rep.items() if isinstance(v, float)})
    assert rep["acc"] > 0.9, "the gate is much worse than on the branch (0.95)"
    GATE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, GATE)


# ------------------------------------------------------------------------------------------ select, embed
def cmd_select(role: str):
    import joblib
    clf = joblib.load(GATE)
    c = pd.read_csv(HERE / role / "candidates.csv")
    fetched = c.case_id.unique()  # includes cases without any candidate so far
    c = c.dropna(subset=["image_id"])
    gated = HERE / role / "candidates_gate.csv"  # appended block by block, so an interrupted run resumes
    todo = c[~c.image_id.isin(pd.read_csv(gated).image_id)] if gated.exists() else c
    for i in range(0, len(todo), 1024):
        ids = todo.image_id.iloc[i:i + 1024]
        p = clf.predict_proba(_phikon_embed([_centre_2x(Image.open(HERE / role / "candidates" / f)) for f in ids]))
        pd.DataFrame({"image_id": ids, "p_tum": p[:, list(clf.classes_).index("TUM")].round(4),
                      "tissue": clf.classes_[p.argmax(1)]}).to_csv(gated, mode="a", header=not gated.exists(), index=False)
        print(f"gate: {i + len(ids)}/{len(todo)}", flush=True)
    c = c.merge(pd.read_csv(gated), on="image_id", validate="1:1")
    keep = []
    for case, d in c[c.tissue == "TUM"].groupby("case_id"):
        d = d.sample(frac=1, random_state=np.random.default_rng([1, _seed(case)]))  # random order, then the caps
        keep.append(d[d.groupby("chunk").cumcount() < PER_CHUNK].head(N_TILES))
    t = pd.concat(keep).sort_values(["case_id", "image_id"])
    t.to_csv(HERE / role / "tiles.csv", index=False)
    n = t.groupby("case_id").size().reindex(fetched, fill_value=0)
    n[n < N_TILES].rename("tiles").rename_axis("case_id").to_csv(HERE / role / "short.csv")  # for the next fetch round
    print(f"{role}: {len(t)} tiles from {(n > 0).sum()} of {len(n)} cases; per case median {n.median():.0f}, "
          f"under 50: {(n < 50).sum()}, under 20: {(n < 20).sum()}; candidates called tumour: {(c.tissue == 'TUM').mean():.0%}")


def cmd_embed(role: str, encoder: str):
    et, batch = _encoders()
    t = pd.read_csv(HERE / role / "tiles.csv")
    model, norm, cols = et.ENCODERS[encoder]()
    X, sec = et.encode(model, norm, [str(HERE / role / "candidates" / f) for f in t.image_id], batch=batch)
    cols = cols or [f"{encoder}_{i}" for i in range(X.shape[1])]
    np.savez(HERE / role / f"{encoder}.npz", image_id=t.image_id.to_numpy(str), X=X, cols=np.array(cols))
    print(f"{role}/{encoder}.npz: {X.shape} in {sec:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cases", "fetch", "gate", "select", "embed"])
    ap.add_argument("role", nargs="?", choices=["test", "train"])
    ap.add_argument("encoder", nargs="?")
    ap.add_argument("--limit", type=int, help="fetch: only the first N cases (a smoke test)")
    ap.add_argument("--round", type=int, default=1, choices=range(1, MAX_ROUNDS + 1),
                    help="fetch: round 2 and later read more chunks for the cases select left short")
    ap.add_argument("--device", default="cpu", help="gate, select, embed: cpu (default) or cuda (docs/GPU.md)")
    ap.add_argument("--batch", type=int, help="gate, select, embed: tiles per batch (default 32 on cpu, 128 on cuda)")
    a = ap.parse_args()
    DEVICE, BATCH = a.device, a.batch
    {"cases": cmd_cases, "gate": cmd_gate, "fetch": lambda: cmd_fetch(a.role, a.limit, a.round),
     "select": lambda: cmd_select(a.role), "embed": lambda: cmd_embed(a.role, a.encoder)}[a.cmd]()
