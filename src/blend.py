"""Find ensemble weights on OOF predictions, apply them to the test predictions.

    python src/blend.py                          # models lgb xgb cat mlp
    python src/blend.py --models lgb cat
    python src/blend.py --equal                  # plain rank average, no weight search
    python src/blend.py --models lgb xgb cat mlp glm --weights glm=0.1   # fixed weight for glm, rest share 0.9 equally
    python src/blend.py --models lgb xgb cat mlp glm gentf --weights glm=0.08 gentf=0.2 --bag gentf=gentf-a,gentf-b   # v7
    # v8 = 0.6 * v7 + 0.4 * RealMLP:
    python src/blend.py --models lgb xgb cat mlp glm gentf realmlp --weights glm=0.048 gentf=0.12 realmlp=0.4 --bag gentf=gentf-a,gentf-b
Inputs: oof_<m>.csv / test_<m>.csv for each model
    Kaggle: anywhere under /kaggle/input (outputs of the training kernels, via kernel_sources)
    local : C:\\kaggle\\<comp>\\outputs\\<m>\\
Weights are searched on the simplex (non-negative, sum 1): coarse grid, then a finer grid around the best.
Both probability averaging and rank averaging are tried; the higher OOF AUC wins.
A held-out check (weights fit on 4 folds' OOF, scored on the 5th) shows whether the weights overfit.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ID, LOCAL_ROOT, ON_KAGGLE, TARGET, out_dir  # >>> local only
# >>> inline common


def find(fname: str, model: str, source: str = "") -> Path:
    """source: read the file of one specific run (kernel s6e12-<source>, locally outputs/<source>)."""
    if ON_KAGGLE and source:
        hits = [p for p in Path("/kaggle/input").rglob(fname) if f"s6e12-{source}" in p.parts]
        assert len(hits) == 1, f"{fname} of s6e12-{source}: expected 1 file, found {hits}"
        return hits[0]
    if source:
        return LOCAL_ROOT / "outputs" / source / fname
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").rglob(fname), key=lambda p: len(str(p)))
        if not hits:
            raise FileNotFoundError(f"{fname} not found under /kaggle/input (is the {model} kernel attached?)")
        return hits[0]
    return LOCAL_ROOT / "outputs" / model / fname


def load(kind: str, model: str, sources: list[str]) -> pd.DataFrame:
    """oof_/test_ file of a model; with several sources, their predictions averaged in log-odds."""
    paths = [find(f"{kind}_{model}.csv", model, s) for s in sources or [""]]
    d = pd.read_csv(paths[0])
    if len(paths) > 1:
        z = 0.0
        for p in paths:
            e = pd.read_csv(p)
            assert e[ID].equals(d[ID]) and ("fold" not in d or e["fold"].equals(d["fold"])), f"{p}: rows or folds differ"
            q = e["pred"].clip(1e-7, 1 - 1e-7)
            z = z + np.log(q / (1 - q)) / len(paths)
        d["pred"] = 1 / (1 + np.exp(-z))
    print(f"  {model} {kind}: {len(d)} rows from {[str(p) for p in paths]}")
    return d.rename(columns={"pred": model})


def simplex(n: int, steps: int):
    """All weight vectors with n non-negative entries that are multiples of 1/steps and sum to 1."""
    for c in itertools.product(range(steps + 1), repeat=n - 1):
        if sum(c) <= steps:
            yield np.array(c + (steps - sum(c),)) / steps


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC via one argsort (~3x faster than roc_auc_score; ties are not averaged,
    which only matters for exactly equal scores). Used inside the weight search only."""
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def search(P: np.ndarray, y: np.ndarray):
    """P: (rows, models). Coarse 0.05 grid, then 0.01 grid within ±0.05 of the coarse best."""
    def score(w):
        return fast_auc(y, P @ w)

    best_w, best = None, -1.0
    for w in simplex(P.shape[1], 20):
        s = score(w)
        if s > best:
            best_w, best = w, s
    coarse = best_w
    for w in simplex(P.shape[1], 100):
        if np.all(np.abs(w - coarse) <= 0.05 + 1e-9):
            s = score(w)
            if s > best:
                best_w, best = w, s
    return best_w, best


def to_rank(p: np.ndarray) -> np.ndarray:
    return rankdata(p) / len(p)  # percentile in (0, 1]: same scale for every model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lgb", "xgb", "cat", "mlp"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="blend")
    ap.add_argument("--equal", action="store_true",
                    help="equal-weight rank average instead of the weight search (fast; best when members are "
                         "about equally strong)")
    ap.add_argument("--weights", nargs="+", metavar="MODEL=W", default=[],
                    help="fixed rank-average weights for these models; the other models share the rest equally")
    ap.add_argument("--bag", nargs="+", metavar="MODEL=RUN,RUN", default=[],
                    help="average these runs of a model (log-odds) into one member, e.g. gentf=gentf-a,gentf-b")
    a = ap.parse_args()
    bag = {k: v.split(",") for k, v in (x.split("=") for x in a.bag)}
    assert set(bag) <= set(a.models), bag

    oof, test = None, None
    for m in a.models:
        o, t = load("oof", m, bag.get(m, [])), load("test", m, bag.get(m, []))
        if oof is None:
            oof, test = o, t
            continue
        assert len(o) == len(oof) and len(t) == len(test), f"{m}: row count differs (was it a --max_rows run?)"
        keep = [ID, m] + (["fold"] if "fold" in o else [])
        oof = oof.merge(o[keep], on=ID, how="inner", validate="1:1", suffixes=("", f"_{m}"))
        test = test.merge(t, on=ID, how="inner", validate="1:1")
        assert len(oof) == len(o) and len(test) == len(t), f"{m}: ids differ from the other models"
        if f"fold_{m}" in oof:
            assert (oof["fold"] == oof.pop(f"fold_{m}")).all(), f"{m}: CV folds differ from the other models"
    y = oof[TARGET].to_numpy()
    print(f"OOF {oof.shape}, test {test.shape}, models {a.models}", flush=True)

    res = {"single": {}, "methods": {}}
    for m in a.models:
        res["single"][m] = roc_auc_score(y, oof[m])
        print(f"  {m:4s} OOF AUC {res['single'][m]:.5f}")
    print("OOF correlation:\n" + oof[a.models].corr(method="spearman").round(4).to_string())

    P_raw, T_raw = oof[a.models].to_numpy(), test[a.models].to_numpy()
    P_rank = np.column_stack([to_rank(P_raw[:, i]) for i in range(len(a.models))])
    T_rank = np.column_stack([to_rank(T_raw[:, i]) for i in range(len(a.models))])
    eq = np.full(len(a.models), 1 / len(a.models))
    if a.weights:  # fixed weights replace the equal ones (rank average, no search)
        fixed = {k: float(v) for k, v in (x.split("=") for x in a.weights)}
        assert set(fixed) <= set(a.models) and sum(fixed.values()) < 1, fixed
        rest = (1 - sum(fixed.values())) / (len(a.models) - len(fixed))
        eq = np.array([fixed.get(m, rest) for m in a.models])
        a.equal = True
        print(f"fixed weights {dict(zip(a.models, eq.round(4).tolist()))}")

    if a.equal:
        res["methods"]["rank"] = {"weights": dict(zip(a.models, eq.round(4).tolist())), "oof_auc": roc_auc_score(y, P_rank @ eq),
                                  "equal_weight_auc": roc_auc_score(y, P_rank @ eq)}
        print(f"[rank] fixed/equal weights: OOF AUC {res['methods']['rank']['oof_auc']:.5f}", flush=True)
    for method, P in () if a.equal else (("prob", P_raw), ("rank", P_rank)):
        w, s = search(P, y)
        res["methods"][method] = {"weights": dict(zip(a.models, w.round(2).tolist())), "oof_auc": s,
                                  "equal_weight_auc": roc_auc_score(y, P @ eq)}
        print(f"[{method}] equal {res['methods'][method]['equal_weight_auc']:.5f}  "
              f"best {s:.5f}  weights {res['methods'][method]['weights']}", flush=True)

    method = max(res["methods"], key=lambda k: res["methods"][k]["oof_auc"])
    P, T = (P_raw, T_raw) if method == "prob" else (P_rank, T_rank)
    w = np.array([res["methods"][method]["weights"][m] for m in a.models])

    # held-out check: fit weights on 4 folds of OOF, score the 5th (different split from training folds is fine)
    held = []
    for tr, va in StratifiedKFold(a.folds, shuffle=True, random_state=a.seed + 1).split(P, y):
        wk = eq if a.equal else search(P[tr], y[tr])[0]
        held.append({"weights": wk.round(2).tolist(), "auc": roc_auc_score(y[va], P[va] @ wk),
                     "equal_auc": roc_auc_score(y[va], P[va] @ eq),
                     "best_single_auc": max(roc_auc_score(y[va], P[va, i]) for i in range(len(a.models)))})
        print(f"  held-out fold: weights {held[-1]['weights']}  blend {held[-1]['auc']:.5f}  "
              f"equal {held[-1]['equal_auc']:.5f}  best single {held[-1]['best_single_auc']:.5f}", flush=True)
    res["held_out"] = held
    res["chosen"] = {"method": method, "weights": dict(zip(a.models, w.tolist())),
                     "oof_auc": res["methods"][method]["oof_auc"]}
    print(f"chosen: {method} average, weights {res['chosen']['weights']}, OOF AUC {res['chosen']['oof_auc']:.5f}")

    # valid metrics of every model and the blend on the training CV folds (for the wandb comparison).
    # logloss needs probabilities, so it is reported for the blend only when it is a probability average.
    preds = {m: oof[m].to_numpy() for m in a.models}
    preds["blend"] = P @ w
    fold = oof["fold"].to_numpy() if "fold" in oof else np.zeros(len(oof), dtype=int)
    rows = []
    for k in [*sorted(set(fold.tolist())), "all"]:
        idx = np.ones(len(y), bool) if k == "all" else fold == k
        for name, p in preds.items():
            r = {"fold": k, "model": name, "valid_auc": roc_auc_score(y[idx], p[idx])}
            if name != "blend" or method == "prob":
                r["valid_logloss"] = log_loss(y[idx], np.clip(p[idx], 1e-7, 1 - 1e-7))
            rows.append(r)
    res["per_fold"] = rows
    print(pd.DataFrame([r for r in rows if r["fold"] == "all"]).to_string(index=False))

    o = out_dir(a.out)
    pd.DataFrame({ID: oof[ID], "pred": P @ w, TARGET: y}).to_csv(o / "oof_blend.csv", index=False)
    pd.DataFrame({ID: test[ID], TARGET: T @ w}).to_csv(o / "submission.csv", index=False)
    (o / "blend_results.json").write_text(json.dumps(res, indent=2))
    print(f"saved -> {o}")


if __name__ == "__main__":
    main()
