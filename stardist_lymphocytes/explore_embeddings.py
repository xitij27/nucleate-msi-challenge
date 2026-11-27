"""Exploratory PCA/UMAP of all tiles (train + test) under three representations:

  raw     - pixels downsampled to 32x32 RGB (3072-d), no feature extraction
  hand    - ~20 handcrafted colour / H&E-deconvolution / texture statistics
  resnet  - ImageNet ResNet-50 penultimate-layer embeddings (2048-d)

Features are cached to eda/features.npz so later modelling can reuse them.
Plots go to eda/*.png.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from skimage.color import rgb2hed
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from tqdm import tqdm

OUT = "eda"
os.makedirs(OUT, exist_ok=True)
CACHE = f"{OUT}/features.npz"

tr = pd.read_csv("data/train_metadata.csv").assign(split="train")
te = pd.read_csv("data/test_metadata.csv").assign(split="test", label="unknown")
meta = pd.concat([tr, te], ignore_index=True)
meta["path"] = np.where(meta.split == "train", "data/images_train/", "data/images_test/") + meta.image_id


def handcrafted(a):
    f = a.astype(np.float32) / 255.0
    gray = f.mean(2)
    hed = rgb2hed(f)
    tissue = gray < 0.8
    out = {}
    for i, c in enumerate("RGB"):
        out[f"{c}_mean"], out[f"{c}_std"] = f[..., i].mean(), f[..., i].std()
    for i, c in enumerate("HED"):
        out[f"{c}_mean"], out[f"{c}_std"] = hed[..., i].mean(), hed[..., i].std()
    out["tissue_frac"] = tissue.mean()
    out["H_over_E"] = hed[..., 0].mean() / (abs(hed[..., 1].mean()) + 1e-4)
    out["dark_frac"] = (gray < 0.35).mean()          # dense nuclei proxy
    gy, gx = np.gradient(gray)
    out["grad_mag"] = np.hypot(gx, gy).mean()        # texture / edge density
    out["sat_mean"] = (f.max(2) - f.min(2)).mean()
    return out


def load_all():
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return z["raw"], pd.DataFrame(z["hand"], columns=z["hand_cols"]), z["resnet"]

    import torch, torchvision
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet50(weights=w)
    net.fc = torch.nn.Identity()
    net.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    raw, hand, emb, batch = [], [], [], []

    def flush():
        x = torch.from_numpy(np.stack(batch)).to(dev).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            emb.append(net((x - mean) / std).cpu().numpy())
        batch.clear()

    for p in tqdm(meta.path, desc="features"):
        im = Image.open(p).convert("RGB")
        if im.size != (224, 224):
            im = im.resize((224, 224))
        a = np.asarray(im)
        raw.append(np.asarray(im.resize((32, 32), Image.BILINEAR)).reshape(-1))
        hand.append(handcrafted(a))
        batch.append(a)
        if len(batch) == 128:
            flush()
    if batch:
        flush()

    raw = np.stack(raw).astype(np.uint8)
    hand = pd.DataFrame(hand)
    resnet = np.concatenate(emb).astype(np.float32)
    np.savez_compressed(CACHE, raw=raw, hand=hand.values, hand_cols=hand.columns.values,
                        resnet=resnet, image_id=meta.image_id.values)
    return raw, hand, resnet


raw, hand, resnet = load_all()
reps = {
    "raw pixels (32x32)": raw.astype(np.float32) / 255.0,
    "handcrafted colour/H&E": hand.values.astype(np.float32),
    "ResNet-50 ImageNet": resnet,
}

# ---- PCA per representation ---------------------------------------------------
pcs, evr = {}, {}
for name, X in reps.items():
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(50, X.shape[1]), random_state=0).fit(Xs)
    pcs[name], evr[name] = pca.transform(Xs), pca.explained_variance_ratio_

# colour schemes
top_sites = meta.hospital_site.value_counts().index[:12]
site_col = meta.hospital_site.where(meta.hospital_site.isin(top_sites), "other")
pal = plt.get_cmap("tab20").colors


def scatter(ax, P, cat, order, colors, title, s=2):
    idx = np.random.default_rng(0).permutation(len(P))  # random draw order, avoid overplot bias
    P, cat = P[idx], np.asarray(cat)[idx]
    for k, c in zip(order, colors):
        m = cat == k
        ax.scatter(P[m, 0], P[m, 1], s=s, c=[c], alpha=.5, lw=0, label=f"{k} ({m.sum()})", rasterized=True)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]), ax.set_yticks([])


def legend(ax):
    lg = ax.legend(markerscale=5, fontsize=7, frameon=False, loc="best")
    for h in lg.legend_handles:
        h.set_alpha(1)


label_cols = {"MSS": "#4c72b0", "MSIMUT": "#dd4444", "unknown": "#bbbbbb"}
colorings = [
    ("MSI label (train only)", meta.label, ["unknown", "MSS", "MSIMUT"], [label_cols[k] for k in ["unknown", "MSS", "MSIMUT"]]),
    ("hospital site (top 12)", site_col, list(top_sites) + ["other"], list(pal[:12]) + ["#dddddd"]),
    ("train vs test (unseen sites)", meta.split, ["train", "test"], ["#4c72b0", "#e08a1e"]),
]

fig, axes = plt.subplots(3, 4, figsize=(20, 14))
for r, (name, P) in enumerate(pcs.items()):
    for c, (cname, cat, order, cols) in enumerate(colorings):
        ax = axes[r, c]
        scatter(ax, P, cat, order, cols, f"{cname}")
        if c == 0:
            ax.set_ylabel(f"{name}\nPC2 ({evr[name][1]:.0%})", fontsize=10)
        ax.set_xlabel(f"PC1 ({evr[name][0]:.0%})", fontsize=8)
        if r == 0:
            legend(ax)
    # continuous: tissue fraction
    ax = axes[r, 3]
    sc = ax.scatter(P[:, 0], P[:, 1], s=2, c=hand.tissue_frac, cmap="viridis", lw=0, rasterized=True)
    ax.set_title("tissue fraction (non-background)", fontsize=10)
    ax.set_xticks([]), ax.set_yticks([])
    plt.colorbar(sc, ax=ax, fraction=.04)
fig.suptitle("PCA of all 17,283 tiles - rows: representation, columns: colouring", fontsize=14)
fig.tight_layout()
fig.savefig(f"{OUT}/pca_grid.png", dpi=110)

# ---- UMAP on ResNet embeddings (PCA-50 first) ---------------------------------
import umap
U = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(pcs["ResNet-50 ImageNet"])
np.save(f"{OUT}/umap_resnet.npy", U)
fig, axes = plt.subplots(1, 4, figsize=(24, 6))
for ax, (cname, cat, order, cols) in zip(axes, colorings):
    scatter(ax, U, cat, order, cols, cname)
    legend(ax)
sc = axes[3].scatter(U[:, 0], U[:, 1], s=2, c=hand.tissue_frac, cmap="viridis", lw=0, rasterized=True)
axes[3].set_title("tissue fraction"); axes[3].set_xticks([]); axes[3].set_yticks([])
plt.colorbar(sc, ax=axes[3], fraction=.04)
fig.suptitle("UMAP of ResNet-50 embeddings", fontsize=14)
fig.tight_layout()
fig.savefig(f"{OUT}/umap_resnet.png", dpi=110)

# ---- Quantify: how much site vs MSI signal is in the top PCs? -----------------
trm = (meta.split == "train").values
y_site = site_col[trm].values
y_msi = (meta.label[trm] == "MSIMUT").astype(int).values
pat = meta.patient_id[trm].values
site_grp = meta.hospital_site[trm].values
rows = []
for name, P in pcs.items():
    X = P[trm, :20]
    # site: patient-grouped CV (can we tell which hospital a tile comes from?)
    pred = cross_val_predict(LogisticRegression(max_iter=2000), X, y_site, groups=pat, cv=GroupKFold(5))
    site_bacc = balanced_accuracy_score(y_site, pred)
    # MSI: hospital-grouped CV, tile probs mean-pooled per patient
    prob = cross_val_predict(LogisticRegression(max_iter=2000, class_weight="balanced"), X, y_msi,
                             groups=site_grp, cv=GroupKFold(5), method="predict_proba")[:, 1]
    df = pd.DataFrame({"p": pat, "y": y_msi, "prob": prob}).groupby("p").mean()
    rows.append({"representation": name,
                 "PC1+PC2 var": f"{evr[name][:2].sum():.0%}",
                 "site bal.acc (13 cls, chance 0.08)": round(site_bacc, 3),
                 "MSI patient AUROC (site-CV)": round(roc_auc_score(df.y, df.prob), 3)})
summary = pd.DataFrame(rows)
summary.to_csv(f"{OUT}/summary.csv", index=False)
print(summary.to_string(index=False))
