"""Priority 5: MIL without early stopping. Fixed number of epochs (12, the median best epoch of the earlier
site-grouped runs - chosen before seeing institution-grouped results), 5 model seeds averaged per fold,
bags = tissue-gated tiles classified as tumour (Midnight NCT probe, p(TUM) > 0.5; all gated tiles if < 3).

python mil_fixed.py <model> <kind: abmil|topk> [epochs] [n_ens]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import mil as M  # noqa: E402

B = M.B


def bags_tumour(z, pids, order):
    gate = np.load(B / "tissue_frac.npy") > 0.6
    tum = np.load(C.COMP / "tissue_midnight_tileprobs.npy").astype(np.float32)[:, -1] > 0.5  # TUM is last
    out = []
    for p in order:
        idx = np.where(pids == p)[0]
        sel = idx[gate[idx] & tum[idx]]
        if len(sel) < 3:
            sel = idx[gate[idx]] if gate[idx].any() else idx
        out.append(torch.from_numpy(z[sel]))
    n = max(len(b) for b in out)
    X = torch.zeros(len(out), n, z.shape[1])
    Mk = torch.zeros(len(out), n, dtype=torch.bool)
    for i, b in enumerate(out):
        X[i, :len(b)] = b
        Mk[i, :len(b)] = True
    return X, Mk


def main():
    model, kind = sys.argv[1], sys.argv[2]
    ep = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    n_ens = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    t0 = time.time()
    z = np.load(B / "emb" / f"{model}_1x.npy").astype(np.float32)
    tr_m, te_m = C.load_meta()
    pids = np.concatenate([tr_m.patient_id.values, te_m.patient_id.values])
    sp = C.get_splits()
    te_ids = C.patients().query("split=='test'").patient_id.values
    X, Mk = bags_tumour(z, pids, list(sp.patient_id) + list(te_ids))
    ntr = len(sp)
    y = sp.y.values.astype(int)
    dummy_site = np.zeros(ntr, int)
    rows = []
    for s in C.SEEDS:
        fold = sp[f"fold_seed{s}"].values
        prob = np.zeros(ntr)
        for k in range(C.N_FOLDS):
            trn = np.where(fold != k)[0]
            te = np.where(fold == k)[0]
            ps = []
            for e in range(n_ens):
                net, _ = M.train(kind, X[:ntr], Mk[:ntr], y, dummy_site, trn, [], seed=1000 * s + 10 * k + e,
                                 fixed_epochs=ep)
                ps.append(M.predict(net, X[te].to(M.DEV), Mk[te].to(M.DEV)))
            prob[te] = np.mean(ps, 0)
        rows.append(pd.DataFrame({"patient_id": sp.patient_id, "seed": s, "prob": prob}))
        print(s, flush=True)
    tp = []
    for e in range(n_ens):
        net, _ = M.train(kind, X[:ntr], Mk[:ntr], y, dummy_site, np.arange(ntr), [], seed=777 + e, fixed_epochs=ep)
        tp.append(M.predict(net, X[ntr:].to(M.DEV), Mk[ntr:].to(M.DEV)))
    gpu = torch.cuda.get_device_name(0) if M.DEV == "cuda" else "CPU"
    C.save_preds(f"mil_{kind}_fixed{ep}_ens{n_ens}_{model}_1x_tum", pd.concat(rows),
                 pd.DataFrame({"patient_id": te_ids, "prob_msi": np.mean(tp, 0)}),
                 runtime_min=(time.time() - t0) / 60,
                 meta=dict(hardware=f"GPU ({gpu})", family="MIL", interpretable="partly (attention)",
                           cv_grouping=C.GROUP, epochs=ep, n_ens=n_ens, leak_site=np.nan))


if __name__ == "__main__":
    main()
