"""Target-first generative field-token transformer (GPU): stratified K-fold CV -> oof_gentf.csv, test_gentf.csv.

The competition rows were written by a GPT-2 style text generator (GReaT), one field after another. This model
imitates that: a row is the sequence [attrition, field_1, ..., field_27], every field value is one token, and a
small causal transformer learns p(field_k | attrition, fields before k). A row is scored by which label explains
its fields better:
    score = log p(fields | attrition = 1) - log p(fields | attrition = 0)
    p(Yes) = sigmoid(log prior odds + score)          (Bayes' rule under the model)

    python src/train_gentf.py                                   # full run (Kaggle GPU kernel), orders csv + rev
    python src/train_gentf.py --orders csv rev rand0 rand1      # one network per field order, scores averaged
    python src/train_gentf.py --max_rows 20000 --device cpu --rounds 2 --d_model 32 --layers 1

Tokens (fitted without labels): a value seen fewer than --min_count times in the training fold maps to that
field's "rare" token, so values that only occur in valid/test never get an untrained embedding.
Field order is fixed inside one network (csv = column order of train.csv, rev = reversed, randK = a fixed random
permutation with seed K); public experiments found fixed-order models carry signal the random-order average lacks.
Training: AdamW + one-cycle LR, mean cross-entropy over the 27 field predictions (teacher forcing), fp16 autocast
on GPU, early stopping on valid AUC of the score (patience = --early_stop epochs, --rounds = max epochs).
"""
import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from common import base_args, run_cv, variants  # >>> local only
# >>> inline common


def field_order(name: str, n: int) -> list:
    if name == "csv":
        return list(range(n))
    if name == "rev":
        return list(range(n))[::-1]
    if name.startswith("rand"):
        return list(np.random.default_rng(int(name[4:])).permutation(n))
    raise ValueError(f"unknown order {name!r} (csv, rev, rand<seed>)")


class GenTF(nn.Module):
    """Causal transformer over [label, field_o1, ..., field_o(F-1)]; position k predicts field o(k+1)."""

    def __init__(self, sizes, order, d_model, layers, heads, dropout):
        super().__init__()
        self.order = order
        F = len(sizes)
        off = np.concatenate([[0], np.cumsum(sizes)])
        self.register_buffer("offset", torch.tensor(off[:-1], dtype=torch.long))  # global id = offset[c] + local id
        self.slices = [(int(off[c]), int(off[c + 1])) for c in range(F)]
        V = int(off[-1])
        self.label = nn.Embedding(2, d_model)
        self.tok = nn.Embedding(V, d_model)
        self.pos = nn.Parameter(torch.zeros(F, d_model))
        block = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.out_w = nn.Parameter(torch.randn(V, d_model) * d_model ** -0.5)  # output embedding per value
        self.out_b = nn.Parameter(torch.zeros(V))
        self.register_buffer("mask", torch.triu(torch.full((F, F), float("-inf")), 1))
        nn.init.normal_(self.pos, std=0.02)

    def field_logp(self, x, y):
        """x: (B, F) local token ids in csv column order, y: (B,) labels -> (B, F) log p of every observed field."""
        g = x + self.offset                                     # global ids, csv order
        seq = g[:, self.order]                                  # fields in this network's order
        h = torch.cat([self.label(y)[:, None], self.tok(seq[:, :-1])], 1) + self.pos
        h = self.norm(self.body(h, mask=self.mask, is_causal=True))
        out = []
        for k, c in enumerate(self.order):                     # position k predicts field order[k]
            a, b = self.slices[c]
            logits = (h[:, k] @ self.out_w[a:b].T + self.out_b[a:b]).float()
            out.append(logits.log_softmax(-1).gather(1, (seq[:, k] - a)[:, None])[:, 0])
        return torch.stack(out, 1)


def tokenize(X_tr, X_va, X_te, min_count):
    """Per field: values seen >= min_count times in the training fold get their own id (1..), the rest id 0."""
    toks, sizes = ([], [], []), []
    for c in X_tr.columns:
        s_tr = X_tr[c].astype(str)
        vc = s_tr.value_counts()
        keep = vc.index[vc >= min_count]
        ids = pd.Series(np.arange(1, len(keep) + 1), index=keep)
        for i, s in enumerate((s_tr, X_va[c].astype(str), X_te[c].astype(str))):
            toks[i].append(s.map(ids).fillna(0).to_numpy(np.int64))
        sizes.append(len(keep) + 1)
    return [np.stack(t, 1) for t in toks], sizes


def train_one(a):
    dev = torch.device(a.device if a.device == "cpu" or torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    params = dict(lr=a.lr, weight_decay=a.weight_decay, batch_size=a.batch_size, max_epochs=a.rounds,
                  patience=a.early_stop, d_model=a.d_model, layers=a.layers, heads=a.heads, dropout=a.dropout,
                  orders=a.orders, min_count=a.min_count, device=str(dev))

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, cat_cols):
        (t_tr, t_va, t_te), sizes = tokenize(X_tr, X_va, X_te, a.min_count)
        rare = [float((t_va[:, j] == 0).mean()) for j in range(t_va.shape[1])]
        print(f"    vocab {sum(sizes)} tokens (largest field {max(sizes)}), valid rare share max {max(rare):.4f}",
              flush=True)
        T = lambda z: torch.tensor(z, device=dev)
        tr_x, va_x, te_x = T(t_tr), T(t_va), T(t_te)
        ytr = torch.tensor(np.asarray(y_tr), dtype=torch.long, device=dev)
        prior = float(np.log(np.mean(y_tr) / (1 - np.mean(y_tr))))

        @torch.no_grad()
        def score(net, x):
            """log p(fields | y=1) - log p(fields | y=0) per row."""
            net.eval()
            res = []
            for i in range(0, len(x), 8192):
                xb = x[i:i + 8192]
                with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                    l1 = net.field_logp(xb, torch.ones(len(xb), dtype=torch.long, device=dev)).sum(1)
                    l0 = net.field_logp(xb, torch.zeros(len(xb), dtype=torch.long, device=dev)).sum(1)
                res.append((l1 - l0).float())
            return torch.cat(res).cpu().numpy()

        s_va, s_te = np.zeros(len(X_va)), np.zeros(len(X_te))
        best_epochs, curves = [], None
        steps = (len(ytr) + a.batch_size - 1) // a.batch_size
        for oi, oname in enumerate(a.orders):
            torch.manual_seed(a.seed + oi)
            net = GenTF(sizes, field_order(oname, len(sizes)), a.d_model, a.layers, a.heads, a.dropout).to(dev)
            if oi == 0:
                print(f"    parameters per network: {sum(p.numel() for p in net.parameters()):,}", flush=True)
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.rounds * steps, pct_start=0.1)
            scaler = torch.amp.GradScaler(enabled=amp)
            best, best_state, best_ep, bad = -1.0, None, 0, 0
            hist = {"step": [], "train_logloss": [], "valid_logloss": [], "valid_auc": []}
            for ep in range(1, a.rounds + 1):
                net.train()
                t = time.time()
                perm = torch.randperm(len(ytr), device=dev)
                tot = 0.0
                for i in range(0, len(perm), a.batch_size):
                    idx = perm[i:i + a.batch_size]
                    with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                        loss = -net.field_logp(tr_x[idx], ytr[idx]).mean()   # mean NLL per field token
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    tot += loss.item() * len(idx)
                sv = score(net, va_x)
                pv = 1 / (1 + np.exp(-(prior + sv)))
                auc = roc_auc_score(y_va, sv)
                ll = float(-np.mean(np.asarray(y_va) * np.log(np.clip(pv, 1e-7, 1)) +
                                    (1 - np.asarray(y_va)) * np.log(np.clip(1 - pv, 1e-7, 1))))
                hist["step"].append(ep)
                hist["train_logloss"].append(tot / len(ytr))   # field-token NLL (not the label logloss)
                hist["valid_logloss"].append(ll)
                hist["valid_auc"].append(auc)
                print(f"    order {oname} epoch {ep:2d}: field NLL {tot / len(ytr):.4f}  valid AUC {auc:.5f}  "
                      f"logloss {ll:.5f}  {time.time() - t:.1f}s", flush=True)
                if auc > best:
                    best, best_ep, bad = auc, ep, 0
                    best_state = copy.deepcopy(net.state_dict())
                else:
                    bad += 1
                    if bad >= a.early_stop:
                        break
            net.load_state_dict(best_state)
            s_va += score(net, va_x) / len(a.orders)
            s_te += score(net, te_x) / len(a.orders)
            best_epochs.append(best_ep)
            curves = curves or hist
            print(f"    order {oname}: best epoch {best_ep}, valid AUC {best:.5f}; "
                  f"bag of {oi + 1}: {roc_auc_score(y_va, s_va):.5f}", flush=True)
        sig = lambda s: 1 / (1 + np.exp(-(prior + s)))
        return sig(s_va), sig(s_te), int(np.mean(best_epochs)), None, curves

    return run_cv("gentf", fit_predict, a, params)


def main():
    ap = argparse.ArgumentParser()
    base_args(ap, "gentf")
    # --rounds = max epochs, --early_stop = patience in epochs, --lr = peak learning rate
    ap.set_defaults(lr=1e-3, rounds=15, early_stop=3)
    ap.add_argument("--device", default="cuda", help="cuda (Kaggle GPU) or cpu")
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--d_model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--min_count", type=int, default=3, help="rarer values in the training fold share one token")
    ap.add_argument("--orders", nargs="+", default=["csv", "rev"], help="field orders, one network each")
    a = ap.parse_args()
    print(f"torch {torch.__version__}, cuda available {torch.cuda.is_available()}", flush=True)
    for b in variants(a):
        train_one(b)


if __name__ == "__main__":
    main()
