"""Overnight re-scoring under a chosen CV grouping (MSI_GROUP=institution), with everything needed for
nested model selection and the controls.

python rescore.py list                       -> print all config names
python rescore.py full <name>                -> outer OOF (5 seeds x 5 folds), inner OOF (for nested selection),
                                                test predictions (refit on all train)
python rescore.py perm <name> <i0> <i1>      -> label-permutation control, permutations i0..i1-1 (seed-0 folds)
python rescore.py bag <name> <n>             -> bag-size control: every patient subsampled to min(n_tiles, n)

Patient tables are rebuilt from the tile embeddings for every foundation-model config
    fm_<model>_<res>_<pool>[_<adj>]_lr   pool: mean | meanq | tumoursel[<thr>] ; adj: sitestd | combat
plus fixed tables: Track A, ImageNet ResNet mean, zero-shot PLIP, tissue composition, texture.
Nothing fitted (scaler, PCA, C, LR) ever sees the evaluation patients; site standardisation / ComBat use images
only (no labels) and are applied to all patients incl. test (transductive, label-free).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

B = Path(os.environ.get("MSI_HACK", "/scratch/heinzlmeier/msi_hack"))
EMB = B / "emb"
INP = C.COMP / "inputs"
TR, TE = C.load_meta()
META = pd.concat([TR, TE], ignore_index=True)
PID = META.patient_id.values
SITES = META.hospital_site.values
GATE = np.load(B / "tissue_frac.npy") > 0.6
PATS = C.patients()
NCT = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
FM_MODELS = ["midnight", "phikon", "phikon2", "plip"]


# ----------------------------------------------------------------------------- config registry
def all_configs():
    out = []
    for m in FM_MODELS:
        for r in ("1x", "2x"):
            out += [f"fm_{m}_{r}_mean_lr", f"fm_{m}_{r}_meanq_lr"]
            if m == "plip":
                continue
            out += [f"fm_{m}_{r}_mean_sitestd_lr", f"fm_{m}_{r}_mean_combat_lr", f"fm_{m}_{r}_tumoursel_lr",
                    f"fm_{m}_{r}_tumoursel_sitestd_lr", f"fm_{m}_{r}_tumoursel_combat_lr"]
    out += ["trackA_bio_enet", "trackA_bio_lr", "trackA_compact_lr", "resnet_mean", "zeroshot_plip_1x_lr",
            "tissue_comp_midnight_lr", "texture_lr", "baseline_starter"]
    # overnight improvements (priority 3); only listed if their embeddings exist
    for extra in sorted(EMB.glob("*_1x.npy")):
        m = extra.name[:-7]
        if m in FM_MODELS or m.endswith("sitestd"):
            continue
        out += [f"fm_{m}_1x_mean_lr", f"fm_{m}_1x_tumoursel_lr", f"fm_{m}_1x_tumoursel_combat_lr"]
        if (EMB / f"{m}_2x.npy").exists():
            out += [f"fm_{m}_2x_mean_lr", f"fm_{m}_2x_tumoursel_lr", f"fm_{m}_2x_tumoursel_combat_lr"]
    for thr in ("0.3", "0.7"):
        out.append(f"fm_midnight_1x_tumoursel{thr}_lr")
    if (EMB / "midnight_1x.npy").exists():
        out.append("fm_midnight_ms_tumoursel_lr")  # 1x + 2x multi-scale concat
    return out


# ----------------------------------------------------------------------------- table builders
_cache = {}


def _emb(model, res):
    k = (model, res)
    if k not in _cache:
        z = np.load(EMB / f"{model}_{res}.npy").astype(np.float32)
        _cache[k] = z
    return _cache[k]


def _tum_1x(model, thr=0.5):
    base = model if (C.COMP / f"tissue_{model}_tileprobs.npy").exists() else "midnight"
    p = np.load(C.COMP / f"tissue_{base}_tileprobs.npy").astype(np.float32)
    return p[:, NCT.index("TUM")] > thr


def _tum_2x(model):
    f = EMB / f"{model}_tumcrops.npy"
    return np.load(f) if f.exists() else np.load(EMB / "midnight_tumcrops.npy")


def _pool(z, sel_fn, how="mean"):
    rows = {}
    for p, idx in pd.Series(np.arange(len(PID))).groupby(PID).groups.items():
        idx = np.asarray(idx)
        x = sel_fn(idx)
        if how == "mean":
            rows[p] = x.mean(0)
        else:
            rows[p] = np.concatenate([x.mean(0), x.std(0), *np.percentile(x, [10, 50, 90], axis=0)])
    return pd.DataFrame.from_dict(rows, orient="index").loc[PATS.patient_id]


def fm_table(name, keep=None):
    from fm_eval import combat, site_standardise
    parts = name[3:-3].split("_")  # model, res, pool, [adj]
    model, res, pool = parts[0], parts[1], parts[2]
    adj = parts[3] if len(parts) > 3 else None
    gate = GATE if keep is None else GATE & keep
    allt = np.ones_like(GATE) if keep is None else keep
    thr = 0.5
    if pool.startswith("tumoursel") and len(pool) > 9:
        thr = float(pool[9:])
        pool = "tumoursel"

    def fallback(idx):
        g = idx[gate[idx]]
        return g if len(g) else idx[allt[idx]] if allt[idx].any() else idx

    if res == "ms":  # multi-scale: 1x and 2x tumour-selected tables side by side
        a = fm_table(f"fm_{model}_1x_tumoursel_lr", keep)
        b = fm_table(f"fm_{model}_2x_tumoursel_lr", keep)
        return pd.concat([a, b], axis=1, ignore_index=True)
    z = _emb(model, res)
    crops = z.ndim == 3
    if pool in ("mean", "meanq"):
        zz = z.mean(1) if crops else z
        if adj == "sitestd":
            zz = site_standardise(zz, SITES)
        t = _pool(zz, lambda idx: zz[fallback(idx)], how=pool)
    else:  # tumour selection
        if crops:
            tum = _tum_2x(model)
            zz = z
            if adj == "sitestd":
                n, k, d = z.shape
                zz = site_standardise(z.reshape(n * k, d), np.repeat(SITES, k)).reshape(n, k, d)

            def sel(idx):
                m = tum[idx] & gate[idx, None]
                if m.sum() >= 4:
                    return zz[idx][m]
                return zz[fallback(idx)].reshape(-1, zz.shape[-1])
        else:
            tum = _tum_1x(model, thr)
            zz = site_standardise(z, SITES) if adj == "sitestd" else z

            def sel(idx):
                m = idx[tum[idx] & gate[idx]]
                return zz[m] if len(m) >= 3 else zz[fallback(idx)]
        t = _pool(zz, sel)
    if adj == "combat":
        t = pd.DataFrame(combat(t.values, PATS.set_index("patient_id").loc[t.index, "site"].values), index=t.index)
    return t


def table(name, keep=None):
    """Return (patient table indexed by patient_id, fit kind)."""
    if name.startswith("fm_"):
        return fm_table(name, keep), ("pca64" if "_meanq_" in name else "lr")
    if name.startswith("trackA"):
        pf = pd.read_csv(INP / "patient_features.csv").set_index("patient_id")
        non = ["split", "hospital_site", "label", "n_tiles", "n_tumour_tiles", "stain_H_mean", "stain_E_mean"]
        bio = [c for c in pf.columns if c not in non]
        compact = ["pool_lymph_per_epi_mm2", "pool_lymph_per_tissue_mm2", "frac_tumour_lymphrich",
                   "tum_lymph_clustered_mean", "comp_lymph_region_frac", "comp_mucin_frac", "frac_mucinous",
                   "frac_tumour_solid", "tum_n_lumen_mean", "tum_oth_area_cv_mean", "tum_oth_large_frac_mean",
                   "tum_debris_frac_mean", "het_tiletype_entropy"]
        cols = compact if "compact" in name else bio
        return pf[cols], ("enet" if name.endswith("enet") else "lr")
    if name == "resnet_mean":
        z = np.load(INP / "resnet_f16.npy").astype(np.float32)
        gate = GATE if keep is None else GATE & keep
        allt = np.ones_like(GATE) if keep is None else keep
        return _pool(z, lambda idx: z[idx[gate[idx]]] if gate[idx].any() else z[idx[allt[idx]]]), "pca32"
    if name == "zeroshot_plip_1x_lr":
        return pd.read_csv(C.COMP / "zs_plip_1x_patient.csv", index_col=0), "lr"
    if name == "tissue_comp_midnight_lr":
        return pd.read_csv(C.COMP / "tissue_midnight_composition.csv", index_col=0), "lr"
    if name == "texture_lr":
        return pd.read_csv(C.COMP / "texture_patient.csv", index_col=0), "lr"
    raise ValueError(name)


# ----------------------------------------------------------------------------- fitting
def fitter(kind):
    if kind == "enet":
        return lambda X, y, g, s: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.1, penalty="elasticnet", l1_ratio=0.5, solver="saga", class_weight="balanced",
                               max_iter=20000)).fit(X, y)
    pca = {"lr": None, "pca32": 32, "pca64": 64}[kind]
    return lambda X, y, g, s: C.fit_lr_inner(X, y, g, pca=pca and min(pca, len(X) - 2), seed=s)[0]


class StarterRF:
    """Starter-kit logic: RF on tile features (first 15 tiles/patient, >=5 nuclei), patient = p75."""
    cols = ["n_nuclei", "mean_area", "sd_area", "mean_eccentricity", "eosin_signal", "stain_ratio", "nn_dist_mean"]
    d = None

    @classmethod
    def data(cls):
        if cls.d is None:
            f = pd.read_csv(INP / "starter_tile_feats.csv")
            d = META.merge(f, on="image_id")
            d["rank_in_pat"] = d.groupby("patient_id").cumcount()
            cls.d = d
        return cls.d

    def fit(self, pids, y_map):
        from sklearn.ensemble import RandomForestClassifier
        d = self.data()
        t = d[d.patient_id.isin(pids) & (d.rank_in_pat < 15) & (d.n_nuclei >= 5)]
        self.rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        self.rf.fit(t[self.cols], t.patient_id.map(y_map).astype(int))
        return self

    def predict(self, pids):
        d = self.data()
        t = d[d.patient_id.isin(pids) & (d.n_nuclei >= 5)].copy()
        t["p"] = self.rf.predict_proba(t[self.cols])[:, 1]
        return t.groupby("patient_id").p.quantile(0.75).reindex(pids).fillna(0.25).values


def cv(name, y=None, seeds=C.SEEDS, inner=True, keep=None):
    """Outer CV (+ inner CV on every outer-train set). Returns oof, inner, test, fitted table."""
    sp = C.get_splits()
    ids = sp.patient_id.values
    yv = sp.y.values.astype(int) if y is None else y
    g = sp.group.values
    te_ids = PATS.patient_id[PATS.split == "test"].values
    starter = name == "baseline_starter"
    if not starter:
        tab, kind = table(name, keep)
        fit = fitter(kind)
        X = tab.loc[ids].to_numpy(float)
        Xte = tab.loc[te_ids].to_numpy(float)

    def fitpred(tr, ev, s, Xev=None):
        if starter:
            m = StarterRF().fit(ids[tr], dict(zip(ids[tr], yv[tr])))
            return m.predict(ids[ev] if Xev is None else te_ids)
        m = fit(X[tr], yv[tr], g[tr], s)
        return m.predict_proba(X[ev] if Xev is None else Xev)[:, 1]

    oof, inn = [], []
    for s in seeds:
        fold = sp[f"fold_seed{s}"].values
        prob = np.zeros(len(sp))
        for k in range(C.N_FOLDS):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
            prob[te] = fitpred(tr, te, s)
            if inner:
                isk = StratifiedGroupKFold(4, shuffle=True, random_state=500 + 10 * s + k)
                ip = np.full(len(tr), np.nan)
                for a, b in isk.split(tr, yv[tr], g[tr]):
                    ip[b] = fitpred(tr[a], tr[b], s)
                inn.append(pd.DataFrame({"seed": s, "fold": k, "patient_id": ids[tr], "prob": ip}))
        oof.append(pd.DataFrame({"patient_id": ids, "seed": s, "prob": prob}))
    oof = pd.concat(oof, ignore_index=True)
    inn = pd.concat(inn, ignore_index=True) if inn else None
    return oof, inn


def cmd_full(name):
    t0 = time.time()
    oof, inn = cv(name, inner=name != "baseline_starter")
    sp = C.get_splits()
    ids = sp.patient_id.values
    y = sp.y.values.astype(int)
    te_ids = PATS.patient_id[PATS.split == "test"].values
    if name == "baseline_starter":
        tp = StarterRF().fit(ids, dict(zip(ids, y))).predict(te_ids)
        tab = StarterRF.data().groupby("patient_id")[StarterRF.cols].mean()
    else:
        tab, kind = table(name)
        m = fitter(kind)(tab.loc[ids].to_numpy(float), y, sp.group.values, 0)
        tp = m.predict_proba(tab.loc[te_ids].to_numpy(float))[:, 1]
    # label-free leakage of the patient representation (site code and institution)
    leak_site = C.site_leakage(tab, target="site")[0]
    leak_inst = C.site_leakage(tab, target="institution")[0]
    if inn is not None:
        inn.to_csv(C.odir("inner") / f"{name}.csv.gz", index=False, float_format="%.6g")
    old = C.COMP / "meta" / f"{name}.json"
    meta = json.loads(old.read_text()) if old.exists() else {}
    meta.pop("eval_runtime_min", None)
    meta.update(nested_inner=inn is not None, cv_grouping=C.GROUP, leak_site=leak_site, leak_inst=leak_inst)
    C.save_preds(name, oof, pd.DataFrame({"patient_id": te_ids, "prob_msi": tp}),
                 runtime_min=(time.time() - t0) / 60, meta=meta)


def cmd_perm(name, i0, i1):
    sp = C.get_splits()
    y = sp.y.values.astype(int)
    out = []
    for i in range(int(i0), int(i1)):
        yp = np.random.default_rng(10_000 + i).permutation(y)
        oof, _ = cv(name, y=yp, seeds=[0], inner=False)
        out.append(dict(name=name, perm=i, auroc=roc_auc_score(yp, oof.prob.values)))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(C.odir("perm") / f"{name}__{i0}_{i1}.csv", index=False)


def cmd_bag(name, n):
    n = int(n)
    rng = np.random.default_rng(7)
    keep = np.zeros(len(PID), bool)
    for p, idx in pd.Series(np.arange(len(PID))).groupby(PID).groups.items():
        idx = np.asarray(idx)
        keep[rng.choice(idx, min(n, len(idx)), replace=False)] = True
    oof, _ = cv(name, inner=False, keep=keep)
    oof.to_csv(C.odir("bag") / f"{name}__bag{n}.csv", index=False)
    a = C.seed_aurocs(oof)
    print(f"[{name} bag{n}] {a.mean():.3f} ± {a.std():.3f}")


def cmd_sibling(name):
    """Site-code classifier on the patient representation (sites with >=7 patients, 5-fold patient CV).
    Are its errors concentrated on sibling codes of the same institution (e.g. AA<->AG)?"""
    tab, _ = table(name) if name != "baseline_starter" else (None, None)
    s_true, s_pred = C.site_leakage(tab, target="site", return_pred=True, min_pat=4)
    inst = PATS.drop_duplicates("site").set_index("site").institution
    cm = pd.crosstab(pd.Series(s_true, name="true"), pd.Series(s_pred, name="pred"))
    cm.to_csv(C.odir("sibling") / f"{name}__confusion.csv")
    err = s_true != s_pred
    sib = np.array([inst[a] == inst[b] for a, b in zip(s_true, s_pred)])
    # chance level: fraction of errors expected on a sibling if wrong predictions were spread like the
    # predicted-label distribution (excluding the true class)
    pp = pd.Series(s_pred).value_counts(normalize=True)
    exp = []
    for a in s_true[err]:
        q = pp.drop(a, errors="ignore")
        q = q / q.sum()
        exp.append(sum(v for b, v in q.items() if inst[b] == inst[a]))
    out = dict(name=name, n=len(s_true), n_err=int(err.sum()), frac_err_sibling=float(sib[err].mean()),
               expected_frac_sibling=float(np.mean(exp)) if exp else np.nan,
               sites_with_sibling=sorted({a for a in s_true if (inst == inst[a]).sum() > 1}))
    (C.odir("sibling") / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        print("\n".join(all_configs()))
    else:
        globals()["cmd_" + cmd](*sys.argv[2:])
