"""Scores challenge tiles with wp4_phikon_tumgate and keeps what the explanations need (design doc section 6).

One Engine per server: it loads the bundle, Phikon and PLIP once, and runs them under one lock, so a second
request waits instead of competing for the GPU. Results live in memory only (the last RESULTS_KEPT), so test-patient
scores are never written anywhere (BOUNDARIES.md B20, B21).
"""
from __future__ import annotations

import io
import threading
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

import data
from build_bundle import load_bundle

MAX_FILES = 200
MAX_BYTES = 2 * 1024 * 1024
RESULTS_KEPT = 30
TUM_MIN = 0.5            # tumour gate: P(TUM) >= 0.5 (tissue_probe.tumgate_bags)
WINDOW, STRIDE = 56, 28  # occlusion: 7 x 7 windows over a 224 px tile
BLUR_SIGMA = 10.0        # the occluded window shows a strong blur of itself: colour kept, structure gone
CONCEPTS = ["til", "mucinous", "necrosis"]


@dataclass
class GroupResult:
    rid: str
    patient_id: str | None
    split: str | None
    organ: str | None
    label: str | None
    institution: str | None
    origin: str                  # dataset | filename | unknown (how the tiles were identified)
    route: str                   # fold | final
    fold: int | None
    logit: float | None
    score: float | None
    message: str | None
    tiles: list[dict]
    duplicates: int = 0
    _rgb: list = field(default_factory=list, repr=False)
    _model: object = field(default=None, repr=False)
    _heat: dict = field(default_factory=dict, repr=False)

    def public(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


def sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


class Engine:
    def __init__(self, device: str | None = None):
        import concepts_plip as cp
        import embed_tiles as et

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch = et.use_device(self.device)
        self.bundle = load_bundle()
        self._phikon, self._phikon_norm, _ = et.phikon()
        plip, _, self._plip_norm = cp.load_plip()
        self._plip = plip.to(self.device)
        self._plip_feat = lambda x: cp.image_features(self._plip, x)
        self.lock = threading.Lock()
        self.results: OrderedDict[str, GroupResult] = OrderedDict()
        self.classes = list(self.bundle["tissue_probe"].classes_)
        self._pool = ThreadPoolExecutor(4)

    # ------------------------------------------------------------------ encoders
    def _run(self, fn, norm, rgb: np.ndarray) -> np.ndarray:
        """fn on uint8 RGB tiles (n, 224, 224, 3), batched, on the engine's device."""
        mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in norm)
        rgb = np.ascontiguousarray(rgb).copy() if not rgb.flags.writeable else rgb
        out = []
        with self.lock, torch.inference_mode():
            for i in range(0, len(rgb), self.batch):
                x = (torch.from_numpy(rgb[i:i + self.batch]).permute(0, 3, 1, 2).float() / 255 - mean) / std
                out.append(fn(x.to(self.device)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def embed(self, rgb: np.ndarray) -> np.ndarray:
        return self._run(self._phikon, self._phikon_norm, rgb)

    def concepts(self, rgb: np.ndarray) -> np.ndarray:
        """Per tile the PLIP softmax over the five prompts, in bundle['prompts']['keys'] order."""
        pr = self.bundle["prompts"]
        L = pr["logit_scale"] * self._run(self._plip_feat, self._plip_norm, rgb) @ pr["T"].T
        S = np.exp(L - L.max(1, keepdims=True))
        return S / S.sum(1, keepdims=True)

    # ------------------------------------------------------------------ requests
    def score_patient(self, patient_id: str) -> GroupResult:
        ids = data.patient_tiles(patient_id)
        if not ids:
            raise KeyError(patient_id)
        items = [self._item(i, data.tile_path(i).read_bytes()) for i in ids]
        return self._score_group(patient_id, "dataset", items)

    def score_files(self, files: list[tuple[str, bytes]]) -> tuple[list[GroupResult], list[dict]]:
        rejected, groups, seen, dups = [], {}, set(), {}
        for n, (name, raw) in enumerate(files):
            if n >= MAX_FILES:
                rejected.append({"filename": name, "reason": f"more than {MAX_FILES} files in one upload"})
                continue
            if len(raw) > MAX_BYTES:
                rejected.append({"filename": name, "reason": "larger than 2 MB"})
                continue
            try:
                item = self._item(name, raw)
            except Exception:
                rejected.append({"filename": name, "reason": "not a readable image"})
                continue
            s = item["stats"]
            if (s["width"], s["height"]) != (data.TILE_PX, data.TILE_PX):
                rejected.append({"filename": name, "reason": f"not a challenge tile: {s['width']} × {s['height']}"})
                continue
            who = data.identify(item["md5"], name)
            key = who["patient_id"] or "unknown"
            if item["md5"] in seen:
                dups[key] = dups.get(key, 0) + 1
                continue
            seen.add(item["md5"])
            item["image_id"] = who["image_id"]
            groups.setdefault(key, {"origin": who["origin"], "items": []})
            g = groups[key]
            g["items"].append(item)
            if who["origin"] != "dataset":
                g["origin"] = "unknown" if key == "unknown" else "filename"
        results = []
        for key, g in groups.items():
            r = self._score_group(None if key == "unknown" else key, g["origin"], g["items"])
            r.duplicates = dups.get(key, 0)
            results.append(r)
        return results, rejected

    def get(self, rid: str) -> GroupResult:
        return self.results[rid]

    # ------------------------------------------------------------------ scoring
    def _item(self, name: str, raw: bytes) -> dict:
        stats = data.tile_stats_bytes(raw)
        rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
        image_id = name if name in data.catalog().tiles.index else None
        return {"filename": name, "md5": stats["md5"], "stats": stats, "rgb": rgb, "image_id": image_id}

    def _route(self, patient_id, split, origin):
        b = self.bundle
        if split == "train" and origin != "unknown" and patient_id in b["patient_fold"]:
            k = b["patient_fold"][patient_id]
            return "fold", k, b["folds"][k]["model"]
        return "final", None, b["final"]["model"]

    def _score_group(self, patient_id, origin, items) -> GroupResult:
        info = data.patient_info(patient_id)
        route, fold, model = self._route(patient_id, info["split"], origin)
        b = self.bundle
        tiles = []
        for i, it in enumerate(items):
            z = data.colour_z(it["stats"], b["colour_med"], b["colour_mad"])
            tiles.append({"i": i, "image_id": it["image_id"], "md5": it["md5"], "filename": it["filename"],
                          "status": data.b1_status(it["stats"], z), "logit": None, "tissue": None, "p": None,
                          "concepts": None, "qc": None})
        ok = [t["i"] for t in tiles if t["status"] == "ok"]
        rid = uuid.uuid4().hex[:12]
        r = GroupResult(rid, patient_id, info["split"], info["organ"], info["label"], info["institution"], origin,
                        route, fold, None, None, None, tiles, _rgb=[it["rgb"] for it in items], _model=model)
        if not ok:
            r.message = "no usable tiles: every tile is mostly blank or a colour-normalisation failure"
            return self._keep(r)
        rgb = np.stack([items[i]["rgb"] for i in ok])
        emb = self.embed(rgb)
        P = b["tissue_probe"].predict_proba(emb)
        tum = P[:, self.classes.index("TUM")] >= TUM_MIN
        scored = tum if tum.any() else np.ones(len(ok), bool)
        tile_logit = model.decision_function(emb)
        S = self.concepts(rgb)
        qc = list(self._pool.map(lambda x: self._qc(x), list(rgb)))
        keys = b["prompts"]["keys"]
        for j, i in enumerate(ok):
            t = tiles[i]
            t["p"] = {c: float(P[j, k]) for k, c in enumerate(self.classes)}
            t["tissue"] = self.classes[int(P[j].argmax())]
            t["concepts"] = {k: float(S[j, keys.index(k)]) for k in CONCEPTS}
            t["qc"] = qc[j]
            if scored[j]:
                t["status"], t["logit"] = "scored", float(tile_logit[j])
            else:
                t["status"] = "not_tumour"
        logit = float(model.decision_function(emb[scored].mean(0, keepdims=True))[0])
        assert abs(logit - tile_logit[scored].mean()) < 1e-6, "the probe is not linear in the tiles"
        r.logit, r.score = logit, sigmoid(logit)
        if not tum.any():
            r.message = "no tile was called tumour, so every usable tile is scored (as in training)"
        return self._keep(r)

    @staticmethod
    def _qc(rgb: np.ndarray) -> bool:
        import bio_features as bf
        m = bf.measure_tile(rgb)
        return bool(m["otsu_z"] <= bf.QC_OTSU_Z and m["clump_frac"] <= bf.QC_CLUMP)

    def _keep(self, r: GroupResult) -> GroupResult:
        self.results[r.rid] = r
        while len(self.results) > RESULTS_KEPT:
            self.results.popitem(last=False)
        return r

    # ------------------------------------------------------------------ image layers
    def layers(self, r: GroupResult, i: int) -> dict:
        """Transparent PNG overlays of one tile from WP3's label-free segmentation (scripts/bio_features.py):
        lymphocytes, large (tumour-like) nuclei, mucin, necrosis, plus the hematoxylin channel as an image.
        These are classical image analysis, not the classifier; they show what is in the tile."""
        key = ("layers", i)
        if key in r._heat:
            return r._heat[key]
        import base64
        import bio_features as bf
        rgb = r._rgb[i]
        s = bf.segment(rgb)
        empty = np.zeros(rgb.shape[:2], bool)
        lab, t = s.get("labels"), s.get("objects")
        pick = (lambda col: np.isin(lab, t.label[t[col]])) if t is not None else (lambda col: empty)
        masks = {"lymphocytes": pick("lym"), "tumour_nuclei": pick("large"),
                 "mucin": s.get("mucin", empty), "necrosis": s.get("necrosis", empty)}
        colours = {"lymphocytes": (25, 195, 125, 230), "tumour_nuclei": (255, 176, 0, 200),
                   "mucin": (63, 169, 245, 140), "necrosis": (150, 70, 200, 150)}

        def b64(img: Image.Image) -> str:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

        out = {}
        for name, m in masks.items():
            m = np.asarray(m, bool)
            rgba = np.zeros((*m.shape, 4), np.uint8)
            rgba[m] = colours[name]
            out[name] = {"src": b64(Image.fromarray(rgba, "RGBA")),
                         "count": int(t[{"lymphocytes": "lym", "tumour_nuclei": "large"}[name]].sum())
                         if name in ("lymphocytes", "tumour_nuclei") and t is not None else None,
                         "frac": float(m.mean())}
        H = s["H"]
        lo, hi = np.percentile(H, [1, 99.5])
        h = np.clip((H - lo) / max(hi - lo, 1e-6), 0, 1)
        out["hematoxylin"] = {"src": b64(Image.fromarray((255 * (1 - h)).astype(np.uint8), "L")), "count": None,
                              "frac": None}
        r._heat[key] = out
        return out

    # ------------------------------------------------------------------ heatmap
    def heatmap(self, r: GroupResult, i: int) -> dict:
        """Occlusion: how much the tile's logit drops when each 56 px window is blurred out (design doc 7.3)."""
        if i in r._heat:
            return r._heat[i]
        t = r.tiles[i]
        if t["status"] != "scored":
            raise ValueError("only scored tiles have a heatmap")
        rgb = r._rgb[i]
        blur = np.stack([ndimage.gaussian_filter(rgb[..., c].astype(np.float32), BLUR_SIGMA) for c in range(3)], -1)
        blur = np.clip(blur.round(), 0, 255).astype(np.uint8)
        starts = list(range(0, data.TILE_PX - WINDOW + 1, STRIDE))
        variants = []
        for y in starts:
            for x in starts:
                v = rgb.copy()
                v[y:y + WINDOW, x:x + WINDOW] = blur[y:y + WINDOW, x:x + WINDOW]
                variants.append(v)
        base = float(r._model.decision_function(self.embed(rgb[None]))[0])
        occluded = r._model.decision_function(self.embed(np.stack(variants)))
        grid = (base - occluded).reshape(len(starts), len(starts))
        out = {"grid": grid.round(4).tolist(), "window": WINDOW, "stride": STRIDE, "base": base,
               "max_drop": float(grid.max()), "max_rise": float(-grid.min()),
               "n_tiles": sum(tt["status"] == "scored" for tt in r.tiles)}
        r._heat[i] = out
        return out
