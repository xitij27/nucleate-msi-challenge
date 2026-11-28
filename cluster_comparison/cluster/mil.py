"""Multiple-instance learning on frozen tile embeddings (GPU or CPU), shared folds.

python mil.py <model> <res> <kind> [--sitestd]
kind: abmil  = gated-attention MIL (Ilse et al. 2018), small (D->128), dropout, AdamW, weight decay
      topk   = instance linear scorer, bag logit = mean of top-k (k=5) instance logits
      dann   = abmil + domain-adversarial site head (gradient reversal) on the bag embedding
Early stopping: inner split of the training fold, held-out SITES (StratifiedGroupKFold, 1 of 4), patient AUROC.
The final test model = ensemble of the 5 per-fold models of seed 0 + one refit on all train (epochs = median
best epoch), averaged.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

B = Path(os.environ.get("MSI_HACK", "/scratch/heinzlmeier/msi_hack"))
EMB = B / "emb"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class ABMIL(nn.Module):
    def __init__(self, d, h=128, n_sites=0, drop=0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(drop))
        self.a = nn.Linear(h, 64)
        self.b = nn.Linear(h, 64)
        self.w = nn.Linear(64, 1)
        self.cls = nn.Linear(h, 1)
        self.site = nn.Sequential(nn.Linear(h, 64), nn.GELU(), nn.Linear(64, n_sites)) if n_sites else None

    def forward(self, x, mask, lam=0.0):
        h = self.proj(x)  # (b,n,h)
        s = self.w(torch.tanh(self.a(h)) * torch.sigmoid(self.b(h))).squeeze(-1)
        s = s.masked_fill(~mask, -1e4)
        att = torch.softmax(s, 1)
        bag = (att.unsqueeze(-1) * h).sum(1)
        out = self.cls(bag).squeeze(-1)
        dom = self.site(GradRev.apply(bag, lam)) if self.site is not None else None
        return out, dom


class TopK(nn.Module):
    def __init__(self, d, h=128, k=5):
        super().__init__()
        self.k = k
        self.f = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(0.25), nn.Linear(h, 1))

    def forward(self, x, mask, lam=0.0):
        s = self.f(x).squeeze(-1).masked_fill(~mask, -1e4)
        k = min(self.k, x.shape[1])
        top = s.topk(k, dim=1).values
        n = mask.sum(1, keepdim=True).clamp(max=k)
        valid = torch.arange(k, device=x.device)[None] < n
        return (top * valid).sum(1) / n.squeeze(1), None


def build_bags(z, pids, order):
    gate = np.load(B / "tissue_frac.npy") > 0.6
    bags = []
    for p in order:
        sel = (pids == p) & gate
        if sel.sum() == 0:
            sel = pids == p
        bags.append(torch.from_numpy(z[sel].astype(np.float32)))
    n = max(len(b) for b in bags)
    X = torch.zeros(len(bags), n, z.shape[1])
    M = torch.zeros(len(bags), n, dtype=torch.bool)
    for i, b in enumerate(bags):
        X[i, :len(b)] = b
        M[i, :len(b)] = True
    return X, M


def train(kind, X, M, y, site_idx, tr, va, seed, epochs=60, fixed_epochs=None, n_sites=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = X.shape[-1]
    net = (TopK(d) if kind == "topk" else ABMIL(d, n_sites=n_sites if kind == "dann" else 0)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-2)
    pos_w = torch.tensor((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1), device=DEV, dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xd, Md = X.to(DEV), M.to(DEV)
    yd = torch.tensor(y, dtype=torch.float32, device=DEV)
    sd = torch.tensor(site_idx, device=DEV)
    best, best_state, best_ep, bad = -1, None, 0, 0
    n_ep = fixed_epochs or epochs
    for ep in range(n_ep):
        net.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]
            x, m = Xd[b], Md[b].clone()
            m &= torch.rand(m.shape, device=DEV) > 0.2  # instance dropout augmentation
            m[:, 0] |= ~m.any(1)
            lam = min(1.0, ep / 20) * 0.3
            out, dom = net(x, m, lam)
            loss = lossf(out, yd[b])
            if dom is not None:
                loss = loss + nn.functional.cross_entropy(dom, sd[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if fixed_epochs is None and len(va):
            p = predict(net, Xd[va], Md[va])
            auc = roc_auc_score(y[va], p) if len(np.unique(y[va])) == 2 else 0.5
            if auc > best + 1e-4:
                best, best_ep, bad = auc, ep + 1, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 15 and ep >= 20:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best_ep or n_ep


@torch.no_grad()
def predict(net, x, m):
    net.eval()
    out = []
    for i in range(0, len(x), 32):
        out.append(torch.sigmoid(net(x[i:i + 32], m[i:i + 32])[0]).cpu().numpy())
    return np.concatenate(out)


def main():
    model, res, kind = sys.argv[1:4]
    sitestd = "--sitestd" in sys.argv
    t0 = time.time()
    z = np.load(EMB / f"{model}_{res}{'_sitestd' if sitestd else ''}.npy").astype(np.float32)
    if z.ndim == 3:
        z = z.mean(1)
    tr_m, te_m = C.load_meta()
    pids = np.concatenate([tr_m.patient_id.values, te_m.patient_id.values])
    sp = C.get_splits()
    te_ids = C.patients().query("split=='test'").patient_id.values
    order = list(sp.patient_id) + list(te_ids)
    X, M = build_bags(z, pids, order)
    ntr = len(sp)
    y = sp.y.values.astype(int)
    sites = sp.site.values
    s_codes = {s: i for i, s in enumerate(np.unique(sites))}
    site_idx = np.array([s_codes[s] for s in sites])
    rows, test_preds, best_eps = [], [], []
    for s in C.SEEDS:
        fold = sp[f"fold_seed{s}"].values
        prob = np.zeros(ntr)
        for k in range(C.N_FOLDS):
            trn = np.where(fold != k)[0]
            inner = StratifiedGroupKFold(4, shuffle=True, random_state=1000 + s)
            a, b = next(inner.split(trn, y[trn], sites[trn]))
            net, be = train(kind, X[:ntr], M[:ntr], y, site_idx, trn[a], trn[b], seed=s * 10 + k,
                            n_sites=len(s_codes))
            best_eps.append(be)
            te = np.where(fold == k)[0]
            prob[te] = predict(net, X[te].to(DEV), M[te].to(DEV))
            if s == 0:
                test_preds.append(predict(net, X[ntr:].to(DEV), M[ntr:].to(DEV)))
        rows.append(pd.DataFrame({"patient_id": sp.patient_id, "seed": s, "prob": prob}))
        print(s, roc_auc_score(y, prob), flush=True)
    ep = int(np.median(best_eps))
    for r in range(3):
        net, _ = train(kind, X[:ntr], M[:ntr], y, site_idx, np.arange(ntr), [], seed=999 + r, fixed_epochs=ep,
                       n_sites=len(s_codes))
        test_preds.append(predict(net, X[ntr:].to(DEV), M[ntr:].to(DEV)))
    test = pd.DataFrame({"patient_id": te_ids, "prob_msi": np.mean(test_preds, 0)})
    name = f"mil_{kind}_{model}_{res}{'_sitestd' if sitestd else ''}"
    st = C.STATUS(model) if hasattr(C, "STATUS") else {}
    gpu = torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU"
    C.save_preds(name, pd.concat(rows), test, runtime_min=(time.time() - t0) / 60,
                 meta=dict(hardware=f"GPU ({gpu}) embed + MIL", interpretable="partly (attention maps)" if
                           kind != "topk" else "partly (top tiles)", family="MIL", fm=model, res=res,
                           rep=f"fm_{model}_{res}{'_sitestd' if sitestd else ''}_mean_lr" if not sitestd
                           else f"fm_{model}_{res}_sitestd", median_best_epoch=ep))


if __name__ == "__main__":
    main()
