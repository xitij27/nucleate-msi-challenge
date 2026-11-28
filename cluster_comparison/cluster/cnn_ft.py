"""Approach 7: 'Goliath' reference - ResNet-50 (ImageNet) fine-tuned at tile level with patient labels.

SLURM array: task t in 0..25. t < 25 -> seed t//5, fold t%5 (OOF); t == 25 -> refit on all train -> test.
Heavy GPU-side augmentation: flips, rot90, random resized crop, brightness/contrast/saturation, HED-like
per-channel optical-density jitter, blur. Class-balanced tile sampling. Early stopping on an inner split of
held-out SITES (patient AUROC of mean tile probability). Patient score = mean (and top-5 mean) of tile probs.
python cnn_ft.py run <t>     ;     python cnn_ft.py merge
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

B = Path(os.environ.get("MSI_HACK", "/scratch/heinzlmeier/msi_hack"))
PART = C.COMP / "cnn_parts"
PART.mkdir(exist_ok=True, parents=True)
DEV = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def augment(x):
    """x: (b,3,224,224) float in [0,1] on GPU."""
    b = x.shape[0]
    # HED-like OD jitter
    od = -torch.log(x.clamp(min=1 / 255))
    od = od * (1 + 0.15 * (torch.rand(b, 3, 1, 1, device=DEV) * 2 - 1)) + 0.05 * (
        torch.rand(b, 3, 1, 1, device=DEV) * 2 - 1)
    x = torch.exp(-od.clamp(min=0)).clamp(0, 1)
    # brightness / contrast / saturation
    x = x * (1 + 0.2 * (torch.rand(b, 1, 1, 1, device=DEV) * 2 - 1))
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * (1 + 0.2 * (torch.rand(b, 1, 1, 1, device=DEV) * 2 - 1)) + m
    gray = x.mean(1, keepdim=True)
    x = (x - gray) * (1 + 0.3 * (torch.rand(b, 1, 1, 1, device=DEV) * 2 - 1)) + gray
    x = x.clamp(0, 1)
    # random resized crop (scale 0.6-1) via affine grid, flips, rot90
    s = torch.sqrt(torch.rand(b, device=DEV) * 0.4 + 0.6)
    tx = (1 - s) * (torch.rand(b, device=DEV) * 2 - 1)
    ty = (1 - s) * (torch.rand(b, device=DEV) * 2 - 1)
    k = torch.randint(0, 4, (b,), device=DEV).float() * (np.pi / 2)
    fl = torch.where(torch.rand(b, device=DEV) < 0.5, -1.0, 1.0)
    th = torch.zeros(b, 2, 3, device=DEV)
    th[:, 0, 0] = s * torch.cos(k) * fl
    th[:, 0, 1] = -s * torch.sin(k)
    th[:, 1, 0] = s * torch.sin(k) * fl
    th[:, 1, 1] = s * torch.cos(k)
    th[:, 0, 2], th[:, 1, 2] = tx, ty
    grid = F.affine_grid(th, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    blur = torch.rand(b, device=DEV) < 0.2
    if blur.any():
        kern = torch.tensor([1., 2., 1.], device=DEV)
        kern = (kern[:, None] * kern[None]) / 16
        xb = F.conv2d(F.pad(x[blur], (1, 1, 1, 1), mode="reflect"), kern.expand(3, 1, 3, 3), groups=3)
        x[blur] = xb
    return x


def to_input(u8):
    x = torch.from_numpy(np.ascontiguousarray(u8)).to(DEV, non_blocking=True).permute(0, 3, 1, 2).float() / 255
    return x


@torch.no_grad()
def tile_probs(net, tiles, idx, bs=256):
    net.eval()
    out = []
    for i in range(0, len(idx), bs):
        x = to_input(tiles[np.sort(idx[i:i + bs])] if False else tiles[idx[i:i + bs]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(net((x - MEAN) / STD).float().squeeze(-1)).cpu().numpy())
    return np.concatenate(out)


def patient_scores(p, tile_pid, pids):
    d = pd.DataFrame({"pid": tile_pid, "p": p})
    g = d.groupby("pid").p
    mean = g.mean().reindex(pids).values
    top = g.apply(lambda s: np.sort(s.values)[-5:].mean()).reindex(pids).values
    return mean, top


def run(t):
    import torchvision
    t = int(t)
    t0 = time.time()
    tiles = np.load(B / "tiles_u8.npy", mmap_mode="r")
    tiles = np.asarray(tiles)  # load to RAM (2.6 GB)
    gate = np.load(B / "tissue_frac.npy") > 0.6
    tr_m, te_m = C.load_meta()
    tile_pid = np.concatenate([tr_m.patient_id.values, te_m.patient_id.values])
    sp = C.get_splits()
    y_p = dict(zip(sp.patient_id, sp.y.astype(int)))
    site_p = dict(zip(sp.patient_id, sp.site))
    if t < 25:
        seed, fold = t // 5, t % 5
        f = sp[f"fold_seed{seed}"].values
        train_p, eval_p = sp.patient_id[f != fold].values, sp.patient_id[f == fold].values
    else:
        seed, fold = 0, -1
        train_p, eval_p = sp.patient_id.values, te_m.patient_id.unique()
    rs = seed * 100 + fold if fold >= 0 else 12345
    torch.manual_seed(rs)
    rng = np.random.default_rng(rs)
    inner = StratifiedGroupKFold(4, shuffle=True, random_state=2000 + seed)
    a, b = next(inner.split(train_p, [y_p[p] for p in train_p], [site_p[p] for p in train_p]))
    fit_p, val_p = train_p[a], train_p[b]
    fit_idx = np.where(np.isin(tile_pid, fit_p) & gate)[0]
    val_idx = np.where(np.isin(tile_pid, val_p) & gate)[0]
    yt = np.array([y_p[p] for p in tile_pid[fit_idx]])
    w = np.where(yt == 1, 0.5 / (yt == 1).sum(), 0.5 / (yt == 0).sum())
    net = torchvision.models.resnet50(weights="IMAGENET1K_V2")
    net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 1))
    net = net.to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4)
    steps_per_ep, bs, max_ep = 60, 128, 10
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps_per_ep * max_ep, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, hist = -1, None, []
    for ep in range(max_ep):
        net.train()
        for _ in range(steps_per_ep):
            bi = rng.choice(fit_idx, bs, p=w)
            x = augment(to_input(tiles[bi]))
            yy = torch.tensor([y_p[p] for p in tile_pid[bi]], device=DEV, dtype=torch.float32)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(((x - MEAN) / STD).contiguous(memory_format=torch.channels_last)).float().squeeze(-1)
            loss = lossf(out, yy)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        pv = tile_probs(net, tiles, val_idx)
        mv, _ = patient_scores(pv, tile_pid[val_idx], val_p)
        yv = np.array([y_p[p] for p in val_p])
        auc = roc_auc_score(yv, mv) if len(np.unique(yv)) == 2 else 0.5
        hist.append(round(float(auc), 4))
        if auc > best:
            best = auc
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    ev_idx = np.where(np.isin(tile_pid, eval_p) & gate)[0]
    missing = [p for p in eval_p if p not in set(tile_pid[ev_idx])]
    ev_idx = np.concatenate([ev_idx, np.where(np.isin(tile_pid, missing))[0]]).astype(int)
    pe = tile_probs(net, tiles, ev_idx)
    mean, top = patient_scores(pe, tile_pid[ev_idx], eval_p)
    pd.DataFrame({"patient_id": eval_p, "seed": seed, "fold": fold, "mean": mean, "top5": top}).to_csv(
        PART / f"part_{t:02d}.csv", index=False)
    json.dump(dict(t=t, val_auc_hist=hist, minutes=(time.time() - t0) / 60, gpu=torch.cuda.get_device_name(0)),
              open(PART / f"part_{t:02d}.json", "w"))
    print(t, hist, (time.time() - t0) / 60)


def merge():
    parts = pd.concat([pd.read_csv(PART / f"part_{t:02d}.csv") for t in range(26)])
    info = [json.load(open(PART / f"part_{t:02d}.json")) for t in range(26)]
    mins = sum(i["minutes"] for i in info)
    oof = parts[parts.fold >= 0]
    test = parts[parts.fold < 0]
    for agg in ("mean", "top5"):
        C.save_preds(f"cnn_resnet50_ft_{agg}",
                     oof[["patient_id", "seed", agg]].rename(columns={agg: "prob"}),
                     test[["patient_id", agg]].rename(columns={agg: "prob_msi"}),
                     meta=dict(hardware=f"GPU ({info[0]['gpu']}), 26 jobs", gpu_minutes_total=round(mins, 1),
                               feat_runtime_min=round(mins, 1), interpretable="no", family="CNN fine-tune",
                               rep="resnet_mean", aggregation=agg))


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else merge()
