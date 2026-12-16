"""MLP with piecewise-linear encoding (PLE) of numeric features: stratified K-fold CV -> oof_mlp.csv, test_mlp.csv.

    python src/train_mlp.py                           # full run (Kaggle GPU kernel)
    python src/train_mlp.py --max_rows 20000 --device cpu --rounds 3
    python src/train_mlp.py --presets base e12 e12_lr1e-3       # compare settings, one subfolder each
    python src/train_mlp.py --rounds 12 --early_stop 12 --grid n_bins=64,128 d_num=24,32,48 dropout=0.2,0.3,0.4

Inputs (all preprocessing is fitted on the training fold only):
  numeric features  -> PLE: each feature gets its own bin edges from its training-fold quantiles, plus a separate
                       narrow bin for every value holding >= 1/n_bins of the rows (e.g. years_since_promotion = 0),
                       so such a pile gets its own weights. A value x in bin t encodes as
                       [1, ..., 1, (x - left_t) / width_t, 0, ..., 0]; each feature then has its own linear layer
                       (PLE -> d_num dims) followed by ReLU.
  low-cardinality integers (job_level, stock_option_level, performance_rating, num_prior_companies) and all
  categorical / bool features -> learned embeddings (dim grows with the number of values).
  -> concatenated -> MLP blocks (Linear, BatchNorm, SiLU, Dropout) -> 1 logit.
Training: AdamW + one-cycle LR, BCE loss, early stopping on valid AUC (patience = --early_stop epochs);
--rounds is the maximum number of epochs. --seeds N averages N independently initialised networks per fold.
"""
import argparse
import copy
import itertools
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score

from common import base_args, run_cv, variants  # >>> local only
# >>> inline common

# Tuning presets (--presets): overrides of the defaults below. "e12" = a 12-epoch one-cycle schedule run to the end
# (the 30-epoch default peaked at epochs 4-8, while the learning rate was still high).
PRESETS = {
    "base": {},
    "e12": dict(rounds=12, early_stop=12),
    "e12_lr1e-3": dict(rounds=12, early_stop=12, lr=1e-3),
    "e12_do0.3": dict(rounds=12, early_stop=12, dropout=0.3),
    "e12_wd1e-2": dict(rounds=12, early_stop=12, weight_decay=1e-2),
    "e12_bs4096": dict(rounds=12, early_stop=12, batch_size=4096),
    "e12_bins16": dict(rounds=12, early_stop=12, n_bins=16),
    "e12_bins64": dict(rounds=12, early_stop=12, n_bins=64, d_num=24),
}
SHORT = {"n_bins": "bins", "d_num": "d", "dropout": "do", "weight_decay": "wd", "batch_size": "bs", "lr": "lr"}
INT_AS_CAT = ["job_level", "stock_option_level", "performance_rating", "num_prior_companies"]


def ple_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin edges from quantiles; a value holding >= 1/n_bins of the rows gets its own narrow bin."""
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    vals, cnt = np.unique(x, return_counts=True)
    heavy = vals[cnt >= len(x) / n_bins]
    eps = 1e-4 * max(np.ptp(x), 1.0)
    edges = np.unique(np.concatenate([edges, heavy - eps, heavy + eps]))
    return edges if len(edges) >= 2 else np.array([x.min() - eps, x.max() + eps])


class Net(nn.Module):
    def __init__(self, left, width, cards, d_num, hidden, dropout):
        super().__init__()
        self.register_buffer("left", left)    # (F, T): bin left edges, padded bins have left = +inf -> encode 0
        self.register_buffer("width", width)  # (F, T)
        F, T = left.shape
        self.num_w = nn.Parameter(torch.randn(F, T, d_num) * T ** -0.5)  # one linear layer per numeric feature
        self.num_b = nn.Parameter(torch.zeros(F, d_num))
        self.embs = nn.ModuleList(nn.Embedding(c, min(16, max(2, round(1.6 * c ** 0.56)))) for c in cards)
        d_in = F * d_num + sum(e.embedding_dim for e in self.embs)
        layers = []
        for h in hidden:
            layers += [nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
            d_in = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d_in, 1))

    def forward(self, xn, xc):
        enc = ((xn.unsqueeze(-1) - self.left) / self.width).clamp(0, 1)          # (B, F, T)
        num = torch.relu(torch.einsum("bft,ftd->bfd", enc, self.num_w) + self.num_b).flatten(1)
        cat = [e(xc[:, i]) for i, e in enumerate(self.embs)]
        return self.mlp(torch.cat([num] + cat, dim=1)).squeeze(1)


def train_one(a):
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    params = dict(lr=a.lr, weight_decay=a.weight_decay, batch_size=a.batch_size, max_epochs=a.rounds,
                  patience=a.early_stop, n_bins=a.n_bins, d_num=a.d_num, hidden=a.hidden, dropout=a.dropout,
                  seeds=a.seeds, int_as_cat=INT_AS_CAT, device=str(dev))

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, cat_cols):
        cats = list(cat_cols) + [c for c in INT_AS_CAT if c in X_tr.columns]
        nums = [c for c in X_tr.columns if c not in cats]

        # ---- preprocessing fitted on the training fold
        edges = [ple_edges(X_tr[c].to_numpy(float), a.n_bins) for c in nums]
        T = max(len(e) - 1 for e in edges)
        left = np.full((len(nums), T), np.inf, dtype=np.float32)
        width = np.ones((len(nums), T), dtype=np.float32)
        for i, e in enumerate(edges):
            left[i, :len(e) - 1] = e[:-1]
            width[i, :len(e) - 1] = np.maximum(np.diff(e), 1e-6)
        code_maps = []
        for c in cats:  # categories -> 0..K-1 (unseen values -> 0); same mapping for every split
            levels = pd.Index(pd.unique(pd.concat([X_tr[c], X_va[c], X_te[c]]).astype(str)))
            code_maps.append(levels)
        cards = [len(m) for m in code_maps]

        def tensors(X):
            xn = torch.tensor(X[nums].to_numpy(np.float32), device=dev)
            xc = torch.tensor(np.stack([m.get_indexer(X[c].astype(str)) for c, m in zip(cats, code_maps)], 1)
                              .clip(0), dtype=torch.long, device=dev)
            return xn, xc

        tr_n, tr_c = tensors(X_tr)
        va_n, va_c = tensors(X_va)
        te_n, te_c = tensors(X_te)
        ytr = torch.tensor(np.asarray(y_tr), dtype=torch.float32, device=dev)

        @torch.no_grad()
        def predict(net, xn, xc):
            net.eval()
            return torch.cat([torch.sigmoid(net(xn[i:i + 65536], xc[i:i + 65536]))
                              for i in range(0, len(xn), 65536)]).cpu().numpy()

        p_va = np.zeros(len(X_va))
        p_te = np.zeros(len(X_te))
        best_epochs, curves = [], None
        steps = (len(ytr) + a.batch_size - 1) // a.batch_size
        for s in range(a.seeds):
            torch.manual_seed(a.seed + s)
            net = Net(torch.tensor(left, device=dev), torch.tensor(width, device=dev), cards,
                      a.d_num, a.hidden, a.dropout).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.rounds * steps,
                                                        pct_start=0.1)
            lossf = nn.BCEWithLogitsLoss()
            best, best_state, best_ep, bad = -1.0, None, 0, 0
            hist = {"step": [], "train_logloss": [], "valid_logloss": [], "valid_auc": []}
            for ep in range(1, a.rounds + 1):
                net.train()
                t = time.time()
                perm = torch.randperm(len(ytr), device=dev)
                tot = 0.0
                for i in range(0, len(perm), a.batch_size):
                    idx = perm[i:i + a.batch_size]
                    loss = lossf(net(tr_n[idx], tr_c[idx]), ytr[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                    tot += loss.item() * len(idx)
                pv = predict(net, va_n, va_c)
                auc, ll = roc_auc_score(y_va, pv), log_loss(y_va, pv)
                hist["step"].append(ep)
                hist["train_logloss"].append(tot / len(ytr))
                hist["valid_logloss"].append(ll)
                hist["valid_auc"].append(auc)
                print(f"    seed {s} epoch {ep:2d}: train loss {tot / len(ytr):.5f}  valid AUC {auc:.5f}  "
                      f"logloss {ll:.5f}  {time.time() - t:.1f}s", flush=True)
                if auc > best:
                    best, best_ep, bad = auc, ep, 0
                    best_state = copy.deepcopy(net.state_dict())
                else:
                    bad += 1
                    if bad >= a.early_stop:
                        break
            net.load_state_dict(best_state)
            p_va += predict(net, va_n, va_c) / a.seeds
            p_te += predict(net, te_n, te_c) / a.seeds
            best_epochs.append(best_ep)
            curves = curves or hist  # learning curve of the first seed
        return p_va, p_te, int(np.mean(best_epochs)), None, curves

    return run_cv("mlp", fit_predict, a, params)


def main():
    ap = argparse.ArgumentParser()
    base_args(ap, "mlp")
    # --rounds = max epochs, --early_stop = patience in epochs, --lr = peak learning rate
    ap.set_defaults(lr=2e-3, rounds=30, early_stop=5)
    ap.add_argument("--device", default="cuda", help="cuda (Kaggle GPU) or cpu")
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--n_bins", type=int, default=32, help="PLE bins per numeric feature (quantile based)")
    ap.add_argument("--d_num", type=int, default=16, help="embedding size of each numeric feature")
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 256, 128])
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--seeds", type=int, default=1, help="networks averaged per fold")
    ap.add_argument("--presets", nargs="+", choices=list(PRESETS),
                    help="run each named setting (see PRESETS) into its own output subfolder")
    ap.add_argument("--grid", nargs="+", metavar="ARG=V1,V2",
                    help="grid sweep: every combination, one subfolder each, e.g. n_bins=64,128 d_num=24,32 dropout=0.2,0.3")
    a = ap.parse_args()
    print(f"torch {torch.__version__}, cuda available {torch.cuda.is_available()}", flush=True)
    if a.grid:
        axes = []
        for g in a.grid:
            k, vals = g.split("=")
            typ = type(getattr(a, k))
            axes.append([(k, typ(v)) for v in vals.split(",")])
        combos = list(itertools.product(*axes))
        for i, combo in enumerate(combos):
            b = copy.copy(a)
            for k, v in combo:
                setattr(b, k, v)
            name = "_".join(f"{SHORT.get(k, k)}{v:g}" for k, v in combo)
            b.fe_set, b.fe_name, b.fe_sub = set(), name, name
            print(f"===== grid {i + 1}/{len(combos)}: {name}", flush=True)
            train_one(b)
        return
    if a.presets:
        for name in a.presets:
            b = copy.copy(a)
            for k, v in PRESETS[name].items():
                setattr(b, k, v)
            b.fe_set, b.fe_name, b.fe_sub = set(), name, name
            print(f"===== preset {name}: {PRESETS[name]}", flush=True)
            train_one(b)
        return
    for b in variants(a):
        train_one(b)


if __name__ == "__main__":
    main()
