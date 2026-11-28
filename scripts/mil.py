#!/usr/bin/env python
"""Patient-level aggregation beyond the mean (docs/APPROACHES.md E3 and E4; docs/WORKPLAN.md WP5).

Both models are harness fit_predicts. Their settings were fixed before any run (BOUNDARIES.md B6, B16):
  phenotypes  E3: k-means with k = 8 on the training fold's tiles; each patient becomes the fractions of its tiles
              in each cluster; then the L2 logistic regression of harness.tuned_logreg on those fractions.
  abmil       E4: gated attention-MIL (Ilse et al. 2018) on standardised tile embeddings: a 64-unit head, dropout
              0.25, weight decay 1e-4, class-balanced loss, the mean logit of 5 initialisations. The epoch count
              comes from early stopping on an inner institution-grouped split of the training fold, never from
              the validation patients (B5). The 5 networks train side by side as one module with an init axis:
              independent weights and dropout, the same minibatches.
              Learning rate 1e-4 and at most 30 epochs replaced 1e-3 and 50 after a timing run, before any outer-fold
              score existed: on the inner split of one training fold, 1e-3 peaked at epoch 2 and then decayed
              (overfitting within about 20 steps), while 1e-4 rose by epoch 5 and stayed flat to epoch 50.
frozen_phenotypes and frozen_abmil freeze what each model tunes (C; the epoch count) at the values chosen on all
the patients they get, for harness.evaluate(frozen=...). Clusters and network weights are fitted, not tuned, so
they are refitted in every draw.

Run as a script, it checks that ABMIL ignores padding and tile order (B10) and finds a planted signal:

  .venv/bin/python -I scripts/mil.py
"""
from __future__ import annotations

import functools
import os
import sys

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I leaves the script folder off sys.path
import harness  # noqa: E402

K = 8
H, DROPOUT, WD, LR, BATCH, MAX_EPOCHS, INITS = 64, 0.25, 1e-4, 1e-4, 16, 30, 5


def kmeans(bags):
    return KMeans(K, n_init=3, random_state=0).fit(np.concatenate(list(bags)))


def onehot(km, bags):
    """Each tile as a one-hot cluster row, so harness.pool_mean gives each patient's cluster fractions."""
    out = np.empty(len(bags), dtype=object)
    for i, b in enumerate(bags):
        out[i] = np.eye(K)[km.predict(b)]
    return out


def phenotypes(bags_tr, y_tr, bags_va, groups_tr=None, C=None):
    km = kmeans(bags_tr)
    X, X_va = harness.pool_mean(onehot(km, bags_tr)), harness.pool_mean(onehot(km, bags_va))
    C = harness.choose_C(X, y_tr, groups_tr) if C is None else C
    return harness.logreg(C).fit(X, y_tr).decision_function(X_va)


def frozen_phenotypes(bags, y, groups):
    return functools.partial(phenotypes, C=harness.choose_C(harness.pool_mean(onehot(kmeans(bags), bags)), y, groups))


class ABMIL(nn.Module):
    """INITS gated-attention networks side by side (axis i). The softmax runs over each bag's real tiles only, so the
    pooled vector is a weighted mean whatever the bag size (B10). forward gives logits and attention, bags x INITS."""

    def __init__(self, d):
        super().__init__()

        def p(*shape, fan_in):  # nn.Linear's default initialisation
            return nn.Parameter(torch.empty(INITS, *shape).uniform_(-fan_in ** -0.5, fan_in ** -0.5))

        self.W, self.b = p(d, H, fan_in=d), p(H, fan_in=d)
        self.V, self.bv, self.U, self.bu = p(H, H, fan_in=H), p(H, fan_in=H), p(H, H, fan_in=H), p(H, fan_in=H)
        self.w, self.bw, self.c, self.bc = p(H, fan_in=H), p(fan_in=H), p(H, fan_in=H), p(fan_in=H)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, mask):
        h = self.drop(torch.relu(torch.einsum("bld,idh->blih", x, self.W) + self.b))
        g = torch.tanh(torch.einsum("blih,ihk->blik", h, self.V) + self.bv) * \
            torch.sigmoid(torch.einsum("blih,ihk->blik", h, self.U) + self.bu)
        a = torch.softmax((torch.einsum("blik,ik->bli", g, self.w) + self.bw).masked_fill(~mask[..., None], -torch.inf), 1)
        return torch.einsum("bih,ih->bi", torch.einsum("bli,blih->bih", a, h), self.c) + self.bc, a


def pad(bags, mu, sd):
    """Standardised bags as one zero-padded tensor (bags x max tiles x d) and a mask of the real tiles."""
    n = max(map(len, bags))
    x, mask = np.zeros((len(bags), n, bags[0].shape[1]), np.float32), np.zeros((len(bags), n), bool)
    for i, b in enumerate(bags):
        x[i, :len(b)], mask[i, :len(b)] = (b - mu) / sd, True
    return torch.from_numpy(x), torch.from_numpy(mask)


def tensors(bags_tr, bags_va):
    T = np.concatenate(list(bags_tr))
    mu, sd = T.mean(0), T.std(0) + 1e-6
    return pad(bags_tr, mu, sd), pad(bags_va, mu, sd)


def train(x, mask, y, epochs, val=None):
    """The INITS networks. With val = (x, mask), also returns their mean validation logit after every epoch."""
    torch.manual_seed(0)
    net, yt = ABMIL(x.shape[2]), torch.tensor(y, dtype=torch.float32)[:, None].expand(-1, INITS)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    # summed over networks, so each one's gradient is what it would get alone
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y == 0).sum() / y.sum()), reduction="sum")
    curve = []
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad()
            (loss(net(x[idx], mask[idx])[0], yt[idx]) / len(idx)).backward()
            opt.step()
        if val is not None:
            curve.append(predict(net, *val))
    return net, curve


def predict(net, x, mask):
    """The mean logit of the INITS networks."""
    net.eval()
    with torch.inference_mode():
        return net(x, mask)[0].mean(1).numpy()


def choose_epochs(bags, y, groups):
    """Early stopping on the first of harness.choose_C's 4 institution-grouped inner folds: the epoch at which the
    mean logit of the INITS networks ranks the inner validation patients best (the first, on ties)."""
    tr, va = next(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(bags, y, groups))
    (x, m), val = tensors(bags[tr], bags[va])
    return int(np.argmax([roc_auc_score(y[va], s) for s in train(x, m, y[tr], MAX_EPOCHS, val)[1]])) + 1


def abmil(bags_tr, y_tr, bags_va, groups_tr=None, epochs=None):
    epochs = choose_epochs(bags_tr, y_tr, groups_tr) if epochs is None else epochs
    (x, m), (xv, mv) = tensors(bags_tr, bags_va)
    return predict(train(x, m, y_tr, epochs)[0], xv, mv)


def frozen_abmil(bags, y, groups):
    return functools.partial(abmil, epochs=choose_epochs(bags, y, groups))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    b = [rng.normal(size=(n, 8)) for n in (5, 50, 20)]
    net = ABMIL(8)
    alone = predict(net, *pad(b[:1], 0, 1))
    assert np.allclose(alone, predict(net, *pad(b, 0, 1))[0]), "padding changes the score"
    assert np.allclose(alone, predict(net, *pad([b[0][::-1]], 0, 1))), "tile order changes the score"

    # a planted signal: positive bags hold a few tiles shifted along one dimension
    y, bags = np.tile([0, 0, 1], 40), np.empty(120, dtype=object)
    for i, lab in enumerate(y):
        bags[i] = rng.normal(size=(rng.integers(10, 51), 8))
        bags[i][:3, 0] += 3 * lab
    groups = np.arange(120) // 3 % 6  # every group holds both classes
    tr = groups < 4
    LR = 1e-3  # 80 toy bags give too few steps at 1e-4; this checks the training loop, not the setting
    s = abmil(bags[tr], y[tr], bags[~tr], groups[tr])
    assert roc_auc_score(y[~tr], s) > 0.9, f"ABMIL misses a planted signal: AUROC {roc_auc_score(y[~tr], s):.2f}"
    print("self-check passed")
