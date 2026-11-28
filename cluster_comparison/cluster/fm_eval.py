"""Patient-level evaluation of foundation-model embeddings (CPU job, after embed.py).

python fm_eval.py pool <model>          mean / mean+quantile pooling (1x and 2x) -> inner-CV L2 LR
python fm_eval.py zeroshot plip         zero-shot concept scores -> patient aggregates -> LR
python fm_eval.py tissue <model>        NCT-CRC linear probe -> tumour-tile selection + composition features
python fm_eval.py siteadj <model> <res> per-site standardisation / ComBat-style adjustment, leakage before/after
All tiles are gated with tissue_frac > 0.6 (fallback: all tiles of a patient if none pass).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

B = Path(os.environ.get("MSI_HACK", "/scratch/heinzlmeier/msi_hack"))
EMB = B / "emb"
TR, TE = C.load_meta()
META = pd.concat([TR, TE], ignore_index=True)
PID = META.patient_id.values
GATE = np.load(B / "tissue_frac.npy") > 0.6
PATS = C.patients()
STATUS = lambda m: json.loads((EMB / "status" / f"{m}.json").read_text())


def hw(model, extra=""):
    st = STATUS(model)
    return dict(hardware=f"GPU ({st.get('gpu')}) embed + CPU LR", feat_runtime_min=st.get("total_min"),
                interpretable="no", family="foundation model" + extra, fm=model)


def load(model, res):
    z = np.load(EMB / f"{model}_{res}.npy").astype(np.float32)
    if z.ndim == 3:
        z = z.mean(1)
    return z


def pool(z, how, mask=None):
    """Patient pooling over gated tiles. how: mean | meanq (mean, std, p10, p50, p90)."""
    mask = GATE if mask is None else mask
    out = {}
    for p in PATS.patient_id:
        sel = (PID == p) & mask
        if sel.sum() == 0:
            sel = PID == p
        x = z[sel]
        if how == "mean":
            out[p] = x.mean(0)
        else:
            out[p] = np.concatenate([x.mean(0), x.std(0), *np.percentile(x, [10, 50, 90], axis=0)])
    return pd.DataFrame.from_dict(out, orient="index")


def cmd_pool(model):
    for res in ("1x", "2x"):
        if not (EMB / f"{model}_{res}.npy").exists():
            continue
        z = load(model, res)
        for how in ("mean", "meanq"):
            name = f"fm_{model}_{res}_{how}_lr"
            if (C.COMP / "oof" / f"{name}.csv").exists():
                continue
            rep = pool(z, how)
            C.save_rep(name, pool(z, "mean") if how == "meanq" else rep)
            C.cv_patient_table(name, rep, pca=None if how == "mean" else 64,
                               meta=dict(hw(model), rep=name, res=res, pooling=how))


# ---------------------------------------------------------------------------- zero-shot concepts
CONCEPTS = {
    "tils": ["tumor infiltrating lymphocytes", "lymphocytes infiltrating tumor epithelium",
             "dense lymphocytic infiltrate in carcinoma"],
    "lymphoid_agg": ["lymphoid aggregate", "Crohn-like lymphoid reaction", "lymphocytes"],
    "mucinous": ["mucinous adenocarcinoma", "extracellular mucin pools", "mucin"],
    "signet": ["signet ring cell carcinoma", "signet ring cells"],
    "solid_medullary": ["solid medullary carcinoma", "poorly differentiated solid tumor sheets",
                        "medullary carcinoma"],
    "glandular": ["well formed glands of adenocarcinoma", "gland forming colorectal adenocarcinoma",
                  "tubular adenocarcinoma"],
    "dirty_necrosis": ["dirty necrosis", "necrotic debris in gland lumen", "necrosis"],
    "stroma": ["desmoplastic stroma", "fibrous stroma", "cancer-associated stroma"],
    "muscle": ["smooth muscle", "muscularis propria"],
    "normal_mucosa": ["normal colon mucosa", "normal colonic crypts"],
    "fat": ["adipose tissue", "fat"],
    "background": ["background", "blank slide", "out of focus area"],
}
TEMPLATES = ["an H&E image of {}.", "a histopathology image showing {}.", "{}"]


def text_embed(model):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained("vinid/plip").eval()
    proc = CLIPProcessor.from_pretrained("vinid/plip")
    T = []
    with torch.no_grad():
        for c, phr in CONCEPTS.items():
            txt = [t.format(p) for p in phr for t in TEMPLATES]
            tok = proc(text=txt, return_tensors="pt", padding=True)
            e = m.text_projection(m.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]).pooler_output)
            e = torch.nn.functional.normalize(e, dim=-1).mean(0)
            T.append(torch.nn.functional.normalize(e, dim=0).numpy())
    return np.stack(T), float(m.logit_scale.exp())


def cmd_zeroshot(model="plip"):
    t0 = time.time()
    T, scale = text_embed(model)
    names = list(CONCEPTS)
    for res in ("1x", "2x"):
        z = np.load(EMB / f"{model}_{res}.npy").astype(np.float32)
        if z.ndim == 2:
            z = z[:, None]
        z = z / np.linalg.norm(z, axis=-1, keepdims=True)
        logits = scale * z @ T.T  # (N, k, K)
        pr = np.exp(logits - logits.max(-1, keepdims=True))
        pr = (pr / pr.sum(-1, keepdims=True)).mean(1)  # crop-averaged concept probabilities
        np.save(C.COMP / f"zs_{model}_{res}_tileprobs.npy", pr.astype(np.float16))
        am = pr.argmax(1)
        rows = {}
        for p in PATS.patient_id:
            sel = (PID == p) & GATE
            if sel.sum() == 0:
                sel = PID == p
            x = pr[sel]
            f = {}
            for j, n in enumerate(names):
                f[f"{n}_mean"] = x[:, j].mean()
                f[f"{n}_p90"] = np.percentile(x[:, j], 90)
                f[f"{n}_frac_top"] = (am[sel] == j).mean()
            rows[p] = f
        tab = pd.DataFrame.from_dict(rows, orient="index")
        tab.to_csv(C.COMP / f"zs_{model}_{res}_patient.csv")
        name = f"zeroshot_{model}_{res}_lr"
        C.save_rep(name, tab)
        C.cv_patient_table(name, tab, meta=dict(hw(model, " zero-shot"), interpretable="yes", rep=name, res=res,
                                                family="zero-shot concepts"))
        # univariate AUROC of each concept feature (train patients)
        from sklearn.metrics import roc_auc_score
        sp = C.get_splits().set_index("patient_id")
        u = {c: roc_auc_score(sp.y, tab.loc[sp.index, c]) for c in tab.columns}
        pd.Series(u).sort_values().to_csv(C.COMP / f"zs_{model}_{res}_univariate_auroc.csv")
    print("zeroshot", (time.time() - t0) / 60, "min")


# ---------------------------------------------------------------------------- tissue classifier
NCT_CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def cmd_tissue(model):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = np.load(EMB / f"{model}_nct.npz")
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    clf.fit(d["train_x"].astype(np.float32), d["train_y"])
    pv = clf.predict(d["val_x"].astype(np.float32))
    rep = dict(model=model, acc=accuracy_score(d["val_y"], pv), bal_acc=balanced_accuracy_score(d["val_y"], pv),
               classes=list(clf.classes_), confusion=confusion_matrix(d["val_y"], pv, labels=clf.classes_).tolist())
    (C.COMP / f"tissue_{model}_crcval.json").write_text(json.dumps(rep, indent=1))
    print("CRC-VAL-HE-7K", rep["acc"], rep["bal_acc"])
    z2 = np.load(EMB / f"{model}_2x.npy").astype(np.float32)  # (N,4,D)
    n = z2.shape[0]
    pc = clf.predict_proba(z2.reshape(n * 4, -1)).reshape(n, 4, -1)
    cls = list(clf.classes_)
    tile_p = pc.mean(1)
    np.save(C.COMP / f"tissue_{model}_tileprobs.npy", tile_p.astype(np.float16))
    # (b) composition features
    am = tile_p.argmax(1)
    comp = {}
    for p in PATS.patient_id:
        sel = (PID == p) & GATE
        if sel.sum() == 0:
            sel = PID == p
        f = {f"mean_{c}": tile_p[sel, j].mean() for j, c in enumerate(cls)}
        f.update({f"frac_{c}": (am[sel] == j).mean() for j, c in enumerate(cls)})
        f["crop_frac_TUM"] = (pc[sel].argmax(-1) == cls.index("TUM")).mean()
        comp[p] = f
    comp = pd.DataFrame.from_dict(comp, orient="index")
    comp.to_csv(C.COMP / f"tissue_{model}_composition.csv")
    C.save_rep(f"tissue_comp_{model}", comp)
    C.cv_patient_table(f"tissue_comp_{model}_lr", comp,
                       meta=dict(hw(model, " tissue"), interpretable="yes", rep=f"tissue_comp_{model}",
                                 family="tissue composition", crcval_acc=rep["acc"]))
    # (a) tumour-tile selection before pooling: crops classified TUM, pooled at crop level
    tum = pc.argmax(-1) == cls.index("TUM")  # (N,4)
    np.save(EMB / f"{model}_tumcrops.npy", tum)
    for res in ("1x", "2x"):
        rows = {}
        z = load(model, "1x") if res == "1x" else None
        for p in PATS.patient_id:
            idx = np.where(PID == p)[0]
            if res == "2x":
                m = tum[idx] & GATE[idx, None]
                rows[p] = z2[idx][m].mean(0) if m.sum() >= 4 else z2[idx].reshape(-1, z2.shape[-1]).mean(0)
            else:
                m = (tile_p[idx, cls.index("TUM")] > 0.5) & GATE[idx]
                rows[p] = z[idx][m].mean(0) if m.sum() >= 3 else z[idx][GATE[idx]].mean(0) if GATE[idx].any() \
                    else z[idx].mean(0)
        t = pd.DataFrame.from_dict(rows, orient="index")
        name = f"fm_{model}_{res}_tumoursel_lr"
        C.save_rep(name, t)
        C.cv_patient_table(name, t, meta=dict(hw(model, " tumour-selected"), rep=name, res=res,
                                              pooling="mean over TUM tiles/crops"))


# ---------------------------------------------------------------------------- site adjustment
def site_standardise(z, sites, shrink=0.0):
    """Per-site standardisation of tile embeddings. Uses only images (no labels), so it may be applied
    transductively to unseen test sites. shrink in [0,1]: empirical-Bayes-like pull of site stats to global."""
    z = z.copy()
    gm, gs = z.mean(0), z.std(0) + 1e-6
    for s in np.unique(sites):
        m = sites == s
        n = m.sum()
        w = n / (n + shrink * 200) if shrink else 1.0
        mu = w * z[m].mean(0) + (1 - w) * gm
        sd = w * (z[m].std(0) + 1e-6) + (1 - w) * gs
        z[m] = (z[m] - mu) / sd * gs + gm
    return z


def combat(X, batch):
    """Classic ComBat (Johnson 2007, parametric EB, no covariates) on a patient x feature matrix."""
    X = np.asarray(X, float)
    gm, gs = X.mean(0), X.std(0) + 1e-8
    Z = (X - gm) / gs
    bs = np.unique(batch)
    gam = np.array([Z[batch == b].mean(0) for b in bs])
    dl2 = np.array([Z[batch == b].var(0) + 1e-8 for b in bs])
    gbar, t2 = gam.mean(1), gam.var(1) + 1e-8
    a = np.array([(2 * d.mean() ** 2 + d.var()) / (d.var() + 1e-8) for d in dl2])
    bb = np.array([(d.mean() ** 3 + d.mean() * d.var()) / (d.var() + 1e-8) for d in dl2])
    out = Z.copy()
    for i, b in enumerate(bs):
        m = batch == b
        n = m.sum()
        g, d = gam[i].copy(), dl2[i].copy()
        for _ in range(50):
            g_new = (n * t2[i] * gam[i] + d * gbar[i]) / (n * t2[i] + d)
            ss = ((Z[m] - g_new) ** 2).sum(0)
            d_new = (bb[i] + 0.5 * ss) / (n / 2 + a[i] - 1)
            if np.max(np.abs(g_new - g)) < 1e-4 and np.max(np.abs(d_new - d)) < 1e-4:
                g, d = g_new, d_new
                break
            g, d = g_new, d_new
        if n == 1:
            g, d = np.zeros_like(g), np.ones_like(d)
        out[m] = (Z[m] - g) / np.sqrt(d)
    return out * gs + gm


def cmd_siteadj(model, res):
    t0 = time.time()
    z = load(model, res)
    sites = META.hospital_site.values
    base = f"fm_{model}_{res}"
    # (i) per-site tile standardisation -> mean pooling
    zs = site_standardise(z, sites)
    rep = pool(zs, "mean")
    C.save_rep(f"{base}_sitestd", rep)
    C.cv_patient_table(f"{base}_sitestd_lr", rep, meta=dict(hw(model, " + site std"), rep=f"{base}_sitestd",
                                                             res=res, pooling="mean", siteadj="per-site std"))
    # (ii) ComBat on patient mean embeddings (batch = site, all patients incl. test, no labels used)
    pm = pool(z, "mean")
    psite = PATS.set_index("patient_id").loc[pm.index, "site"].values
    cb = pd.DataFrame(combat(pm.values, psite), index=pm.index)
    C.save_rep(f"{base}_combat", cb)
    C.cv_patient_table(f"{base}_combat_lr", cb, meta=dict(hw(model, " + ComBat"), rep=f"{base}_combat", res=res,
                                                           pooling="mean", siteadj="ComBat"))
    np.save(EMB / f"{model}_{res}_sitestd.npy", zs.astype(np.float16))
    print("siteadj", (time.time() - t0) / 60)


def tum_pool(z2, tum):
    rows = {}
    for p in PATS.patient_id:
        idx = np.where(PID == p)[0]
        m = tum[idx] & GATE[idx, None]
        rows[p] = z2[idx][m].mean(0) if m.sum() >= 4 else z2[idx].reshape(-1, z2.shape[-1]).mean(0)
    return pd.DataFrame.from_dict(rows, orient="index")


def cmd_siteadj_tum(model):
    """Site adjustment on the 2x tumour-crop representation: (i) per-site standardisation of crop
    embeddings before pooling, (ii) ComBat on the pooled patient vectors, (iii) both."""
    z2 = np.load(EMB / f"{model}_2x.npy").astype(np.float32)
    tum = np.load(EMB / f"{model}_tumcrops.npy")
    n, k, d = z2.shape
    sites = np.repeat(META.hospital_site.values, k)
    zs = site_standardise(z2.reshape(n * k, d), sites).reshape(n, k, d)
    np.save(EMB / f"{model}_2x_crops_sitestd.npy", zs.astype(np.float16))
    psite = lambda rep: PATS.set_index("patient_id").loc[rep.index, "site"].values
    base = f"fm_{model}_2x_tumoursel"
    variants = {}
    variants["sitestd"] = tum_pool(zs, tum)
    raw = tum_pool(z2, tum)
    variants["combat"] = pd.DataFrame(combat(raw.values, psite(raw)), index=raw.index)
    variants["sitestd_combat"] = pd.DataFrame(combat(variants["sitestd"].values, psite(raw)), index=raw.index)
    for v, rep in variants.items():
        C.save_rep(f"{base}_{v}", rep)
        C.cv_patient_table(f"{base}_{v}_lr", rep, meta=dict(hw(model, f" tumour-selected + {v}"),
                                                             rep=f"{base}_{v}", res="2x", siteadj=v))


def cmd_siteadj_tum1x(model):
    """Same as siteadj_tum, for the native-resolution (1x) tumour-tile representation (tile TUM prob > 0.5)."""
    z = load(model, "1x")
    tile_p = np.load(C.COMP / f"tissue_{model}_tileprobs.npy").astype(np.float32)
    tum = tile_p[:, NCT_CLASSES.index("TUM")] > 0.5

    def tpool(zz):
        rows = {}
        for p in PATS.patient_id:
            idx = np.where(PID == p)[0]
            m = tum[idx] & GATE[idx]
            rows[p] = zz[idx][m].mean(0) if m.sum() >= 3 else zz[idx][GATE[idx]].mean(0) if GATE[idx].any() \
                else zz[idx].mean(0)
        return pd.DataFrame.from_dict(rows, orient="index")
    zs = site_standardise(z, META.hospital_site.values)
    raw = tpool(z)
    psite = PATS.set_index("patient_id").loc[raw.index, "site"].values
    variants = {"sitestd": tpool(zs), "combat": pd.DataFrame(combat(raw.values, psite), index=raw.index)}
    variants["sitestd_combat"] = pd.DataFrame(combat(variants["sitestd"].values, psite), index=raw.index)
    base = f"fm_{model}_1x_tumoursel"
    for v, rep in variants.items():
        C.save_rep(f"{base}_{v}", rep)
        C.cv_patient_table(f"{base}_{v}_lr", rep, meta=dict(hw(model, f" tumour-selected + {v}"),
                                                             rep=f"{base}_{v}", res="1x", siteadj=v))


if __name__ == "__main__":
    globals()["cmd_" + sys.argv[1]](*sys.argv[2:])
