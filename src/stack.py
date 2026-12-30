"""Nested logistic stack of public OOF predictions + our own members, with leak checks (Kaggle CPU kernel).

    python src/stack.py                 # Kaggle: OOF Super-Bank dataset + our training kernels attached
    python src/stack.py --mix           # Kaggle: finished strict stack + a larger GPT-2 share (see mix)
    python src/stack.py --no_bank       # our members only (quick check; the only mode that runs locally)

Public predictions: Dariush Afshar, "S6E12 OOF Super-Bank" (dariushafshar/s6e12-oof-super-bank, CC BY 4.0) and the
original authors listed in its members.csv; GPT-2 by vedant26s (vedant26s/s6e12-gpt2-fixed-order-oof, CC BY 4.0);
GPT-2 and GenTF by Takehiro Yasuda (next2060/s6e12-oof-judge, Apache 2.0). All members are out-of-fold on StratifiedKFold(5, shuffle, seed 42),
the split of common.run_cv (checked below). No public leaderboard score is used anywhere.

Stack: L2 logistic regression on standardized logits. For every outer fold k, C is chosen on the other 4 folds
(fit on 3, score the 4th) and the final weights are fitted on those 4 folds, so fold k is never used for either.
Variants (v1 of this kernel also ran bank only and bank + ours with everything in, both CV 0.83788):
  no_atar   bank + ours without amanatar's members: two other participants report that they raise the nested CV
            but lower the public score
  plus_gpt2 no_atar + the GPT-2 and GenTF members above
  strict    plus_gpt2 without members trained on 10 folds, which inflate the CV of a 5-fold stack; the submission
Leak checks (a leaked OOF looks better on train than the same model is on test):
  - member: (1 - corr with v7 on OOF) / (1 - corr with v7 on test); outliers of the log ratio are flagged
  - stack : AUC the stack expects from its own probabilities, on OOF rows and on test rows, each relative to "ours";
            a gain that exists on OOF rows only is not real
  - author: AUC change when all members of one author are removed (quadratic approximation of the loss)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import ID, LOCAL_ROOT, ON_KAGGLE, TARGET, data_dir, out_dir  # >>> local only
# >>> inline common

V7 = {"lgb": 0.18, "xgb": 0.18, "cat": 0.18, "mlp": 0.18, "glm": 0.08}  # + GenTF 0.2 (mean log-odds of a and b)
OURS = {"lgb": ("lgb", "lgb"), "xgb": ("xgb", "xgb"), "cat": ("cat", "cat"), "mlp": ("mlp", "mlp"),
        "glm": ("glm", "glm"), "gentf_a": ("gentf-a", "gentf"), "gentf_b": ("gentf-b", "gentf")}  # run, file name
T0 = time.time()


def log(*x):
    print(f"[{time.time() - T0:6.0f}s]", *x, flush=True)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def rank(x):
    return rankdata(x) / len(x)


def auc(y, s):
    r = rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def self_auc(z):
    """AUC expected when the labels are drawn from the model's own probabilities."""
    p = np.sort(sigmoid(z))
    q = 1 - p
    return float((p * (np.cumsum(q) - q / 2)).sum() / (p.sum() * q.sum()))


def own_file(run: str, fname: str) -> Path:
    if not ON_KAGGLE:
        sub = run if run.startswith("gentf") else f"v6/{run}"
        return LOCAL_ROOT / "outputs" / sub / fname
    hits = [p for p in Path("/kaggle/input").rglob(fname) if f"s6e12-{run}" in p.parts]
    assert len(hits) == 1, f"{fname} of s6e12-{run}: {hits}"
    return hits[0]


def load_ours(train_id, y, test_id):
    O, T, fold = {}, {}, None
    for name, (run, f) in OURS.items():
        o = pd.read_csv(own_file(run, f"oof_{f}.csv")).set_index(ID).loc[train_id]
        t = pd.read_csv(own_file(run, f"test_{f}.csv")).set_index(ID).loc[test_id]
        assert (o[TARGET].to_numpy() == y).all(), name
        assert fold is None or (o["fold"].to_numpy() == fold).all(), name
        fold = o["fold"].to_numpy()
        O[name], T[name] = logit(o["pred"]), logit(t["pred"])
    return O, T, fold


def load_bank(y, fold, n_test):
    root = next(p for p in Path("/kaggle/input").rglob("members.csv") if "s6e12-oof-super-bank" in str(p)).parent
    bf = np.load(root / "folds_skf5_seed42.npy").ravel()
    assert (bf == fold).all(), "the bank's folds differ from ours"
    m = pd.read_csv(root / "members.csv")
    m = m[(m["group"] == "shared") & (m["in_stack"].astype(str) == "True")].reset_index(drop=True)
    O = np.empty((len(m), len(y)), np.float32)
    T = np.empty((len(m), n_test), np.float32)
    for i, name in enumerate(m["name"]):
        o, t = np.load(root / "oof" / f"{name}.npy").ravel(), np.load(root / "test" / f"{name}.npy").ravel()
        assert np.isfinite(o).all() and np.isfinite(t).all() and o.std() > 0, name
        O[i], T[i] = o, t
    log(f"bank: {len(m)} members, {m['original_author'].nunique()} authors, folds identical to ours")
    return O, T, m


def load_extra(fold, n_test):
    """GPT-2 / GenTF members made on the same folds, fixed epochs, test = mean of the five fold models."""
    def one(name, reader):
        return reader(next(p for p in Path("/kaggle/input").rglob(name)))
    v, vt = one("gpt2_oof.parquet", pd.read_parquet), one("gpt2_test.parquet", pd.read_parquet)
    b, bt = one("base_oof.csv", pd.read_csv), one("base_test.csv", pd.read_csv)
    g, gt = one("gpt2_own_oof.csv", pd.read_csv), one("gpt2_own_test.csv", pd.read_csv)
    for d in (v, b, g):
        assert (d["fold"].to_numpy() == fold).all(), "folds differ from ours"
    for d in (vt, bt, gt):
        assert len(d) == n_test

    def llr(o, t):  # log-likelihood ratios of separately trained fold models: standardize inside each fold
        o, t = o.to_numpy(np.float64), t.to_numpy(np.float64)
        ms = np.array([(o[fold == k].mean(), o[fold == k].std()) for k in range(5)])
        return (o - ms[fold, 0]) / ms[fold, 1], (t - ms[:, 0].mean()) / ms[:, 1].mean()

    out = {"vedant26s_gpt2": llr(v["gpt2_llr"], vt["gpt2_llr"]), "next2060_gpt2_own": llr(g["gpt2_llr"], gt["gpt2_llr"])}
    for c in ("gpt2", "gentf_random", "gentf_fixed_bag4"):
        out[f"next2060_{c}"] = logit(b[c]), logit(bt[c])
    return list(out), np.array([o for o, _ in out.values()], np.float32), np.array([t for _, t in out.values()], np.float32)


def grad_hess(X, y, w, lam, rows):
    """X (members, rows) float32; w has the intercept last."""
    k = len(w)
    g, H = lam * w, np.diag(lam)
    for i in range(0, len(rows), 60_000):
        r = rows[i:i + 60_000]
        B = np.empty((k, len(r)))
        B[:-1], B[-1] = X[:, r], 1.0
        p = sigmoid(w @ B)
        g = g + B @ (p - y[r])
        B *= np.sqrt(p * (1 - p))
        H += B @ B.T
    return g, H


def fit(X, y, C, rows, w=None, iters=15):
    lam = np.full(X.shape[0] + 1, 1 / C)
    lam[-1] = 0
    if w is None:
        w = np.zeros(X.shape[0] + 1)
        w[-1] = logit(y[rows].mean())
    H = None
    for _ in range(iters):
        g, H = grad_hess(X, y, w, lam, rows)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.abs(step).max() < 1e-5:
            break
    return w, H


def predict(X, w, rows=None):
    return w[:-1] @ (X if rows is None else X[:, rows]) + w[-1]


def nested(X, T, y, fold, Cs):
    """-> OOF logits, test logits (weights refitted on all rows), info incl. per-fold weights and Hessians."""
    K = 5
    rows = {k: np.where(fold == k)[0] for k in range(K)}
    inner = np.full((len(Cs), K, K), np.nan)  # [C, scored fold j, other excluded fold k]
    for a in range(K):
        for b in range(a + 1, K):
            tr, w = np.where((fold != a) & (fold != b))[0], None
            for c, C in enumerate(Cs):  # increasing C, warm start
                w, _ = fit(X, y, C, tr, w)
                for j, k in ((a, b), (b, a)):
                    inner[c, j, k] = auc(y[rows[j]], predict(X, w, rows[j]))
    oof, W, H, chosen = np.empty(len(y)), [], [], []
    for k in range(K):
        s = [np.mean([inner[c, j, k] for j in range(K) if j != k]) for c in range(len(Cs))]
        chosen.append(Cs[int(np.argmax(s))])
        w, h = fit(X, y, chosen[-1], np.where(fold != k)[0])
        oof[rows[k]] = predict(X, w, rows[k])
        W.append(w)
        H.append(h)
    C = sorted(chosen)[K // 2]
    w, _ = fit(X, y, C, np.arange(len(y)))
    mean_inner = np.nanmean(inner, axis=(1, 2))
    return oof, predict(T, w), {"C_per_fold": chosen, "C_final": C, "W": W, "H": H, "w": w,
                                "inner_auc": dict(zip(map(str, Cs), mean_inner.round(6).tolist()))}


def mix():
    """Finished strict stack + g * direction, the share g picked on 4 folds and scored on the 5th.

    Idea from dennis6886's public notebook (s6e12-attrition-oof-ensemble-lab): the L2 penalty of the big stack shrinks
    its few GPT-2 members too much. Main variant, fixed before any result: gpt2. Submission = main variant.
      gpt2          mean of the two fixed-order GPT-2 scores
      realmlp       our RealMLP (not a member of the stack)
      gpt2+realmlp  both, each with its own share
    """
    o = pd.read_csv(own_file("stack", "oof_stack.csv"))
    t = pd.read_csv(own_file("stack", "test_stack.csv"))
    y, fold = o[TARGET].to_numpy(), o["fold"].to_numpy()
    folds = [fold == k for k in range(5)]
    r, rt = (pd.read_csv(own_file("realmlp", f"{k}_realmlp.csv")).set_index(ID).loc[d[ID]] for k, d in (("oof", o), ("test", t)))
    assert (r["fold"].to_numpy() == fold).all()
    names, Oe, Te = load_extra(fold, len(t))
    g = [names.index("vedant26s_gpt2"), names.index("next2060_gpt2_own")]
    S, St = o["strict"].to_numpy(), t["strict"].to_numpy()

    def scaled(a, b):  # to the stack's mean and sd on the OOF rows
        m, s = a.mean(), a.std()
        return (a - m) / s * S.std() + S.mean(), (b - m) / s * S.std() + S.mean()

    D = {"gpt2": scaled(Oe[g].astype(np.float64).mean(0), Te[g].astype(np.float64).mean(0)),
         "realmlp": scaled(logit(r["pred"]), logit(rt["pred"]))}
    base = np.array([auc(y[f], S[f]) for f in folds])
    log(f"strict stack {auc(y, S):.5f}; " + "  ".join(f"{k} {auc(y, d[0]):.5f}" for k, d in D.items()))
    steps = np.round(np.arange(0, 0.41, 0.04), 2)
    grids = {"gpt2": [(a, 0.0) for a in steps], "realmlp": [(0.0, b) for b in steps],
             "gpt2+realmlp": [(a, b) for a in steps[:9] for b in steps[:6]]}
    rep, main_v = {"base": base.tolist()}, "gpt2"

    def blend(w, i):
        return (1 - w[0] - w[1]) * (S, St)[i] + w[0] * D["gpt2"][i] + w[1] * D["realmlp"][i]

    for v, grid in grids.items():
        A = np.array([[auc(y[f], z[f]) for f in folds] for z in (blend(w, 0) for w in grid)])
        pick = [int(np.argmax(np.delete(A, k, 1).mean(1))) for k in range(5)]
        held = np.array([A[pick[k], k] for k in range(5)]) - base
        w = grid[int(np.argmax(A.mean(1)))]
        z, zt = blend(w, 0), blend(w, 1)
        rep[v] = {"grid": [list(map(float, x)) for x in grid], "gain": (A.mean(1) - base.mean()).tolist(),
                  "held_out": held.tolist(), "picks": [list(map(float, grid[i])) for i in pick], "w": list(map(float, w)),
                  "auc": auc(y, z), "self_auc_change_oof": self_auc(z) - self_auc(S),
                  "self_auc_change_test": self_auc(zt) - self_auc(St)}
        log(f"[{v}] held-out vs stack " + " ".join(f"{x:+.6f}" for x in held) + f" (mean {held.mean():+.6f})  picks "
            f"{[tuple(map(float, grid[i])) for i in pick]}  all-fold best {tuple(map(float, w))}: OOF AUC {auc(y, z):.5f}")
        if len(grid) == len(steps):
            log("   gain by share: " + "  ".join(f"{s:.2f} {x:+.6f}" for s, x in zip(steps, A.mean(1) - base.mean())))
        log(f"   spearman with the stack: OOF {np.corrcoef(rank(z), rank(S))[0, 1]:.5f}, "
            f"test {np.corrcoef(rank(zt), rank(St))[0, 1]:.5f}")
    w = rep[main_v]["w"]
    d = out_dir("stack-mix")
    pd.DataFrame({ID: o[ID], TARGET: y, "fold": fold, "strict": S, "mix": blend(w, 0)}).to_csv(d / "oof_mix.csv", index=False)
    pd.DataFrame({ID: t[ID], TARGET: sigmoid(blend(w, 1))}).to_csv(d / "submission.csv", index=False)
    (d / "mix_report.json").write_text(json.dumps(rep, indent=2))
    log(f"submission.csv = {main_v} {w}; saved -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", action="store_true", help="only add a GPT-2 share to the finished strict stack")
    ap.add_argument("--no_bank", action="store_true")
    ap.add_argument("--Cs", nargs="+", type=float, default=[3e-3, 1e-2])
    ap.add_argument("--flag_z", type=float, default=4.0, help="robust z of the member check above which it is dropped")
    ap.add_argument("--variants", nargs="+", help="member sets to fit (default: all); strict is the one submitted")
    a = ap.parse_args()
    if a.mix:
        return mix()

    tr = pd.read_csv(data_dir() / "train.csv", usecols=[ID, TARGET])
    te_id = pd.read_csv(data_dir() / "test.csv", usecols=[ID])[ID].to_numpy()
    y = (tr[TARGET] == "Yes").astype(int).to_numpy()
    Oo, To, fold = load_ours(tr[ID].to_numpy(), y, te_id)
    folds = [fold == k for k in range(5)]

    def v7(d):
        return sum(w * rank(d[m]) for m, w in V7.items()) + 0.2 * rank(d["gentf_a"] + d["gentf_b"])

    ref_o, ref_t = v7(Oo), v7(To)
    base = [auc(y[m], ref_o[m]) for m in folds]
    log(f"v7 blend OOF AUC {auc(y, ref_o):.5f}")

    names = [f"own_{n}" for n in OURS]  # never matches the exclusion patterns
    authors = ["own"] * len(names)
    X, T = np.array(list(Oo.values()), np.float32), np.array(list(To.values()), np.float32)
    if not a.no_bank:
        Ob, Tb, info = load_bank(y, fold, len(te_id))
        X, T = np.concatenate([X, Ob]), np.concatenate([T, Tb])
        names += info["name"].tolist()
        authors += info["original_author"].astype(str).tolist()
        ne, Oe, Te = load_extra(fold, len(te_id))
        X, T = np.concatenate([X, Oe]), np.concatenate([T, Te])
        names += ne
        authors += ["extra_" + n.split("_")[0] for n in ne]
        del Ob, Tb, Oe, Te
    authors = np.array(authors)

    # member check, then standardize with the OOF mean/sd
    ro, rt = rank(ref_o), rank(ref_t)
    rows = []
    for i, n in enumerate(names):
        co, ct = np.corrcoef(rank(X[i]), ro)[0, 1], np.corrcoef(rank(T[i]), rt)[0, 1]
        rows.append({"name": n, "author": authors[i], "auc": auc(y, X[i]), "corr_oof": co, "corr_test": ct,
                     "log_ratio": np.log((1 - co) / (1 - ct))})
    mem = pd.DataFrame(rows)
    med = mem["log_ratio"].median()
    mem["z"] = (mem["log_ratio"] - med) / (1.4826 * (mem["log_ratio"] - med).abs().median())
    mem["flag"] = (mem["z"] > a.flag_z) & (authors != "own")
    log(f"member check: median log ratio {med:+.3f}, flagged {mem['flag'].sum()} of {len(mem)}")
    show = mem.sort_values("z", ascending=False)
    print(show.head(20).round(5).to_string(index=False))
    mu, sd = X.mean(1, keepdims=True, dtype=np.float64), X.std(1, keepdims=True, dtype=np.float64)
    X = ((X - mu) / sd).astype(np.float32)
    T = ((T - mu) / sd).astype(np.float32)

    own = authors == "own"
    variants = {"ours": own}
    if not a.no_bank:
        s = pd.Series(names)
        atar = s.str.startswith("amanatar").to_numpy() | (authors == "amanatar")
        extra = np.char.startswith(authors, "extra_")
        ten = s.str.contains(r"fo10|_10f").to_numpy()
        log(f"dropped: {atar.sum()} amanatar, {ten.sum()} ten-fold {s[ten].tolist()}; extra: {s[extra].tolist()}")
        variants |= {"no_atar": ~atar & ~extra, "plus_gpt2": ~atar, "strict": ~atar & ~ten}
        if a.variants:
            variants = {v: variants[v] for v in dict.fromkeys(["ours", *a.variants])}
    rep, P, Q, keep = {"v7": {"auc": auc(y, ref_o), "folds": base}}, {}, {}, {}
    for v, m in variants.items():
        P[v], Q[v], d = nested(X[m], T[m], y, fold, a.Cs)
        f = [auc(y[k], P[v][k]) for k in folds]
        diff = np.array(f) - base
        rep[v] = {"members": int(m.sum()), "auc": auc(y, P[v]), "folds": f, "vs_v7": diff.tolist(),
                  "C_per_fold": d["C_per_fold"], "C_final": d["C_final"], "inner_auc": d["inner_auc"],
                  "self_auc_oof": self_auc(P[v]), "self_auc_test": self_auc(Q[v]),
                  "spearman_v7_oof": float(np.corrcoef(rank(P[v]), ro)[0, 1]),
                  "spearman_v7_test": float(np.corrcoef(rank(Q[v]), rt)[0, 1])}
        keep[v] = (m, d)
        r = rep[v]
        log(f"[{v}] {r['members']} members: nested OOF AUC {r['auc']:.5f}  vs v7 "
            + " ".join(f"{x:+.5f}" for x in diff) + f" (mean {diff.mean():+.5f})  C {d['C_per_fold']}")
        log(f"   expected AUC from own probabilities: OOF {r['self_auc_oof']:.5f} "
            f"({r['self_auc_oof'] - rep['ours']['self_auc_oof']:+.5f} vs ours), test {r['self_auc_test']:.5f} "
            f"({r['self_auc_test'] - rep['ours']['self_auc_test']:+.5f} vs ours); "
            f"spearman with v7: OOF {r['spearman_v7_oof']:.4f}, test {r['spearman_v7_test']:.4f}")

    # save the predictions before the checks below, so a failing check cannot lose them
    main_v, o = next(v for v in ("strict", "ours") if v in P), out_dir("stack")
    mem.sort_values("auc", ascending=False).to_csv(o / "members_check.csv", index=False)
    pd.DataFrame({ID: tr[ID], TARGET: y, "fold": fold, "v7": ref_o, **P}).to_csv(o / "oof_stack.csv", index=False)
    pd.DataFrame({ID: te_id, "v7": ref_t, **Q}).to_csv(o / "test_stack.csv", index=False)
    pd.DataFrame({ID: te_id, TARGET: sigmoid(Q[main_v])}).to_csv(o / "submission.csv", index=False)
    (o / "stack_report.json").write_text(json.dumps(rep, indent=2))
    log(f"submission.csv = {main_v} stack; saved -> {o}")

    if "strict" in keep:  # author check on the submitted stack
        m, d = keep["strict"]
        Xm, out, au = X[m], [], authors[m]
        full = [auc(y[f], P["strict"][f]) for f in folds]
        for name in sorted(set(au)):
            s = np.append(au != name, True)
            ds = []
            for k, f in enumerate(folds):
                w, H = d["W"][k], d["H"][k]
                w2 = np.zeros_like(w)
                w2[s] = np.linalg.solve(H[np.ix_(s, s)], (H @ w)[s])
                ds.append(auc(y[f], predict(Xm, w2, np.where(f)[0])) - full[k])
            out.append({"author": name, "members": int((au == name).sum()), "drop_change": np.mean(ds),
                        "folds_worse": int((np.array(ds) < 0).sum())})
        out = pd.DataFrame(out).sort_values("drop_change")
        rep["drop_author"] = out.to_dict("records")
        log("AUC change of the strict stack without one author:")
        print(out.to_string(index=False, float_format=lambda x: f"{x:+.6f}"))

    # rank average of v7 and the submitted stack; weight picked on 4 folds, scored on the 5th
    rs, grid = rank(P[main_v]), np.round(np.arange(0, 1.01, 0.1), 1)
    A = np.array([[auc(y[f], ((1 - w) * ro + w * rs)[f]) for f in folds] for w in grid])
    held = [(float(grid[np.argmax(np.delete(A, k, 1).mean(1))]), A[np.argmax(np.delete(A, k, 1).mean(1)), k] - base[k])
            for k in range(5)]
    rep["mix"] = {"stack": main_v, "grid": grid.tolist(), "fold_mean": A.mean(1).tolist(), "held_out": held}
    log(f"v7 + {main_v} stack, weight of the stack -> mean fold AUC: "
        + "  ".join(f"{w:.1f} {x:.5f}" for w, x in zip(grid, A.mean(1))))
    log("held-out: " + "  ".join(f"w {w:.1f} {x:+.5f}" for w, x in held) + f"  mean {np.mean([x for _, x in held]):+.5f}")

    (o / "stack_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
