"""Step 1: StarDist nuclei segmentation on all tissue-gated tiles (train + test).

- Tiles are percentile-normalised (csbdeep.normalize 1/99.8) and upscaled 3x (224 -> 672 px)
  because at native resolution (~1.1 um/px) StarDist's 2D_versatile_he model misses most nuclei.
- Runs N worker processes, each with its own TF model and few threads.
- Per nucleus we keep: tile index, centroid (native 224-px coords), area (native px^2),
  eccentricity, solidity, major axis (native px), mean hematoxylin OD (rgb2hed), StarDist prob.
- Output: features_out/nuclei.npz (+ features_out/tiles_index.csv) and QC overlays in features_out/qc/.

Usage: python segment_nuclei.py [--workers 7] [--limit N]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")   # avoid oversubscription: every worker would otherwise use all cores
import sys
import time
import argparse
import numpy as np
import pandas as pd

OUT = "features_out"
TISSUE_GATE = 0.6
SCALE = 3
MODEL_DIR = "stardist_model"


def ensure_local_model():
    if not os.path.exists(f"{MODEL_DIR}/2D_versatile_he/weights_best.h5"):
        import shutil
        from stardist.models import StarDist2D
        m = StarDist2D.from_pretrained("2D_versatile_he")
        shutil.copytree(str(m.logdir), f"{MODEL_DIR}/2D_versatile_he", dirs_exist_ok=True)


def tile_table():
    tr = pd.read_csv("data/train_metadata.csv").assign(split="train")
    te = pd.read_csv("data/test_metadata.csv").assign(split="test", label="unknown")
    meta = pd.concat([tr, te], ignore_index=True)
    meta["path"] = np.where(meta.split == "train", "data/images_train/", "data/images_test/") + meta.image_id
    z = np.load("eda/features.npz", allow_pickle=True)
    assert (z["image_id"] == meta.image_id.values).all()
    hand = pd.DataFrame(z["hand"], columns=z["hand_cols"])
    meta["tissue_frac"] = hand.tissue_frac.astype(float).values
    meta["tile_idx"] = np.arange(len(meta))
    meta["gated"] = meta.tissue_frac > TISSUE_GATE
    return meta


def load_rgb(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.size != (224, 224):
        im = im.resize((224, 224))
    return np.asarray(im)


def segment(model, rgb, return_labels=False):
    from csbdeep.utils import normalize
    from skimage.transform import rescale
    from skimage.color import rgb2hed
    from skimage.measure import regionprops_table
    x = normalize(rgb.astype(np.float32), 1, 99.8, axis=(0, 1))
    x = rescale(x, SCALE, channel_axis=2, order=1)
    lab, det = model.predict_instances(x, verbose=False)
    hed = rgb2hed(rescale(rgb.astype(np.float32) / 255.0, SCALE, channel_axis=2, order=1))
    if lab.max() == 0:
        props = None
    else:
        props = regionprops_table(lab, intensity_image=hed[..., 0],
                                  properties=("label", "centroid", "area", "eccentricity", "solidity",
                                              "major_axis_length", "intensity_mean"))
        prob = np.zeros(lab.max() + 1, np.float32)
        prob[1:len(det["prob"]) + 1] = det["prob"]
        props["prob"] = prob[props["label"]]
    return (props, lab) if return_labels else props


def worker(args):
    wid, idxs, paths, threads = args
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    from stardist.models import StarDist2D
    chunk_fn = f"{OUT}/seg_chunks/chunk_{wid:02d}_{len(idxs)}.npz"
    if os.path.exists(chunk_fn):               # resume: this worker's share is already done
        z = np.load(chunk_fn)
        return {k: z[k] for k in z.files}
    # local copy of the pretrained model (from_pretrained re-extracts the zip -> race between processes)
    model = StarDist2D(None, name="2D_versatile_he", basedir=MODEL_DIR)
    cols = {k: [] for k in ["tile_idx", "y", "x", "area", "eccentricity", "solidity", "major_axis", "h_od", "prob"]}
    t0 = time.time()
    for n, (ti, p) in enumerate(zip(idxs, paths)):
        props = segment(model, load_rgb(p))
        if props is None:
            continue
        k = len(props["label"])
        cols["tile_idx"].append(np.full(k, ti, np.int32))
        cols["y"].append(props["centroid-0"] / SCALE)
        cols["x"].append(props["centroid-1"] / SCALE)
        cols["area"].append(props["area"] / SCALE ** 2)
        cols["eccentricity"].append(props["eccentricity"])
        cols["solidity"].append(props["solidity"])
        cols["major_axis"].append(props["major_axis_length"] / SCALE)
        cols["h_od"].append(props["intensity_mean"])
        cols["prob"].append(props["prob"])
        if wid == 0 and n % 200 == 0:
            el = time.time() - t0
            print(f"[w0] {n}/{len(idxs)} tiles, {el:.0f}s, ETA {el / max(n, 1) * (len(idxs) - n):.0f}s", flush=True)
    res = {k: (np.concatenate(v).astype(np.float32 if k != "tile_idx" else np.int32) if v else np.zeros(0))
           for k, v in cols.items()}
    np.savez(chunk_fn, **res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(f"{OUT}/seg_chunks", exist_ok=True)
    ensure_local_model()
    meta = tile_table()
    meta.drop(columns="path").to_csv(f"{OUT}/tiles_index.csv", index=False)
    todo = meta[meta.gated]
    if a.limit:
        todo = todo.sample(a.limit, random_state=0)
        import shutil; shutil.rmtree(f"{OUT}/seg_chunks"); os.makedirs(f"{OUT}/seg_chunks")
    print(f"{len(todo)} gated tiles of {len(meta)}; {a.workers} workers x {a.threads} threads", flush=True)
    # interleave so every worker gets a mix of sites
    chunks = [(w, todo.tile_idx.values[w::a.workers], todo.path.values[w::a.workers], a.threads)
              for w in range(a.workers)]
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(worker, chunks)
    out = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    order = np.lexsort((out["x"], out["tile_idx"]))
    out = {k: v[order] for k, v in out.items()}
    out["segmented_tiles"] = todo.tile_idx.values.astype(np.int32)
    fn = f"{OUT}/nuclei.npz" if not a.limit else f"{OUT}/nuclei_test{a.limit}.npz"
    np.savez_compressed(fn, **out)
    print(f"done: {len(out['tile_idx'])} nuclei in {time.time() - t0:.0f}s -> {fn}")


if __name__ == "__main__":
    main()
