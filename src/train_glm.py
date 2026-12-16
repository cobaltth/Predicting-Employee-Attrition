"""Logistic regression on one-hot encoded exact values (CPU): stratified K-fold CV -> oof_glm.csv, test_glm.csv.

The label is close to a sum of per-value effects in log-odds, which is exactly the model this fits; its errors
differ from the trees', so it is meant as a blend member.

    python src/train_glm.py --sets val val+digit val+digit+pair --Cs 0.03 0.1 0.3     # sweep (one subfolder each)
    python src/train_glm.py --sets val+digit+pair --Cs 0.1                              # single run, root outputs
Sets ("+"-join):
    val    one-hot of every column's exact value, plus the numeric columns standardized (a linear trend)
    digit  one-hot of the digit keys of common.digit_cols (integer part / first decimal / last digits ...)
    pair   one-hot of the value pairs of COMBO_TOP (10 pairs of the top-5 features)
"""
import argparse
import copy
import itertools

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from common import COMBO_TOP, base_args, digit_cols, group_codes, run_cv  # >>> local only
# >>> inline common


def main():
    ap = argparse.ArgumentParser()
    base_args(ap, "glm")
    ap.add_argument("--sets", nargs="+", default=["val+digit"], help='"+"-join of val, digit, pair')
    ap.add_argument("--Cs", type=float, nargs="+", default=[0.1], help="inverse L2 strength (sklearn C)")
    ap.add_argument("--max_iter", type=int, default=5000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--min_freq", type=int, default=0,
                    help="values seen fewer times in the training fold share one 'rare' column (0 = keep all)")
    a = ap.parse_args()
    print(f"scikit-learn {sklearn.__version__}", flush=True)
    runs = [(s, C) for s in a.sets for C in a.Cs]
    for s, C in runs:
        b = copy.copy(a)
        b.parts, b.C = set(s.split("+")), C
        b.fe_name = f"{s}_C{C:g}"
        b.fe_sub = b.fe_name if len(runs) > 1 else ""
        train_one(b)


def design(X_tr, X_va, X_te, parts, min_freq):
    """Sparse design matrices (train, valid, test): one-hot blocks + standardized numeric columns."""
    both = pd.concat([X_tr, X_va, X_te], ignore_index=True)
    feats = list(both.columns)
    keys = {}
    if "val" in parts:
        keys.update({c: group_codes(both, [c]) for c in feats})
    if "digit" in parts:
        keys.update(digit_cols(both, feats))
    if "pair" in parts:
        keys.update({f"{x}__{y}": group_codes(both, [x, y]) for x, y in itertools.combinations(COMBO_TOP, 2)})
    K = pd.DataFrame(keys)
    n1, n2 = len(X_tr), len(X_tr) + len(X_va)
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq or None, dtype=np.float32)
    blocks = [enc.fit(K.iloc[:n1]).transform(K)]
    if "val" in parts:
        num = [c for c in feats if pd.api.types.is_numeric_dtype(both[c]) and both[c].nunique() > 2]
        Z = both[num].to_numpy(dtype=float)
        Z = (Z - Z[:n1].mean(0)) / Z[:n1].std(0)
        blocks.append(sp.csr_matrix(Z.astype(np.float32)))
    M = sp.hstack(blocks, format="csr")
    return M[:n1], M[n1:n2], M[n2:]


def train_one(a):
    params = dict(C=a.C, solver="lbfgs", max_iter=a.max_iter, tol=a.tol, sets=sorted(a.parts), min_freq=a.min_freq)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, cat_cols):
        M_tr, M_va, M_te = design(X_tr, X_va, X_te, a.parts, a.min_freq)
        m = LogisticRegression(C=a.C, solver="lbfgs", max_iter=a.max_iter, tol=a.tol)
        m.fit(M_tr, y_tr)
        it = int(np.max(m.n_iter_))
        print(f"  design {M_tr.shape[1]} columns, {M_tr.nnz / M_tr.shape[0]:.0f} non-zeros/row, lbfgs {it} iterations",
              flush=True)
        return m.predict_proba(M_va)[:, 1], m.predict_proba(M_te)[:, 1], it, None, {}

    return run_cv("glm", fit_predict, a, params)


if __name__ == "__main__":
    main()
