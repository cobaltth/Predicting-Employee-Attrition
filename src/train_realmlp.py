"""RealMLP (pytabkit) with number-splitting encodings: stratified K-fold CV -> oof_realmlp.csv, test_realmlp.csv.

    python src/train_realmlp.py --feat all                       # full run (Kaggle GPU kernel with internet)
    python src/train_realmlp.py --feat recipe all --only_fold 0  # compare the inputs on one fold

Model settings and the "recipe" inputs follow yekenot's public notebook "PS|S6|E12: RealMLP - PyTabKit" (Apache 2.0);
the extra tokens of "all" follow dailyline's write-up (discussion 773780) and next2060's first-decimal keys.
Inputs on top of the 27 raw columns:
  recipe  category tokens: integer part of every numeric column, monthly_income in 350 quantile bins, digits of
          manager_support_score; work-life-balance residual of the original generator's formula;
          target encoding of every exact value and of the integer parts
  all     recipe + first-decimal tokens of every 1-decimal column, monthly_income chunks (hundreds, last 3 digits),
          target encoding of all digit keys (common.digit_cols)
Target encodings come from common.run_cv (out-of-fold inside the training fold); tokens use no labels.
Training: 8 networks inside one model, 3 epochs. --seeds N averages N such models per fold.
"""
import argparse
import copy
import importlib.util
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from common import base_args, digit_cols, out_dir, run_cv  # >>> local only
# >>> inline common

if importlib.util.find_spec("pytabkit") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytabkit"], check=True)
import torch  # noqa: E402
from pytabkit import RealMLP_TD_Classifier  # noqa: E402

PARAMS = dict(
    verbosity=2, val_metric_name="1-auc_ovr", n_ens=8, n_epochs=3, batch_size=288, use_early_stopping=False,
    lr=0.073, wd=0.038, sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15", first_layer_lr_factor=0.25,
    embedding_size=5, max_one_hot_cat_size=16, hidden_sizes=[512, 256, 128], act="silu", p_drop=0.05, p_drop_sched="pow5",
    plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=0.1151, plr_sigma=0.75,
    ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False, bias_init_mode="neg-uniform-dynamic-2",
    tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"])
FE = {"recipe": {"teall", "digit"}, "all": {"teall", "digit"}}  # recipe drops the TEs it does not use (see tokens)


def tokens(X: pd.DataFrame, raw, cat_cols, feat: str, income_edges):
    """Raw columns + tokens; every category becomes an integer code with the pandas category dtype."""
    out = X.copy()
    dig = digit_cols(X[raw], raw)
    num = [c for c in raw if c not in cat_cols]
    cats = {f"{c}_floor": np.floor(X[c].to_numpy(float)).astype(np.int64) for c in num if X[c].max() > 1}
    cats["income_bin"] = np.searchsorted(income_edges, X["monthly_income"].to_numpy(float), side="right")
    for k in ("manager_support_score__int", "manager_support_score__dec"):
        cats[k] = dig[k]
    if feat == "all":
        cats.update({k: v for k, v in dig.items() if k.endswith("__dec")})
        inc = X["monthly_income"].to_numpy(np.int64)
        cats["income_hundreds"], cats["income_last3"] = inc // 100, inc % 1000
    else:  # the published recipe has no TE of first decimals (except manager support) or income digits
        out = out.drop(columns=[c for c in out.columns if c.startswith("te_") and "__" in c and not c.endswith("__int")])
    out["wlb_residual"] = (X["work_life_balance_score"] - (8.4 - 0.14 * X["overtime_hours_per_week"]
                           - 0.22 * X["burnout_score"] - 0.014 * X["commute_minutes"])).astype(np.float32)
    for c in cat_cols:
        out[c] = X[c].cat.codes.to_numpy()
    out = pd.concat([out.reset_index(drop=True), pd.DataFrame(cats)], axis=1)
    return out, list(cat_cols) + list(cats)


def train_one(a):
    params = dict(PARAMS, n_epochs=a.rounds, lr=a.lr, n_ens=a.n_ens, device=a.device)

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, cat_cols):
        raw = [c for c in X_tr.columns if not c.startswith("te_")]
        edges = np.unique(np.quantile(X_tr["monthly_income"], np.linspace(0, 1, 351)))[1:-1]
        sets = [tokens(d, raw, cat_cols, a.feat_name, edges) for d in (X_tr, X_va, X_te)]
        cats = sets[0][1]
        D = [s[0] for s in sets]
        for c in cats:  # shared category levels
            lv = np.unique(np.concatenate([d[c].to_numpy() for d in D]))
            for d in D:
                d[c] = pd.Categorical(d[c].to_numpy(), categories=lv)
        print(f"  inputs: {D[0].shape[1]} columns ({len(cats)} categorical)", flush=True)
        p_va, p_te, t = np.zeros(len(D[1])), np.zeros(len(D[2])), time.time()
        for s in range(a.seeds):
            m = RealMLP_TD_Classifier(**params, random_state=a.seed + s)
            m.fit(D[0], y_tr, D[1], y_va)
            q = m.predict_proba(D[1])[:, 1]
            p_va += q / a.seeds
            p_te += m.predict_proba(D[2])[:, 1] / a.seeds
            print(f"  seed {s}: valid AUC {roc_auc_score(y_va, q):.5f}; mean of {s + 1}: "
                  f"{roc_auc_score(y_va, p_va):.5f}  {time.time() - t:.0f}s", flush=True)
            del m
            torch.cuda.empty_cache()
        if a.only_fold >= 0:  # run_cv saves no predictions for single-fold runs
            np.save(out_dir(a.out) / f"valid_fold{a.only_fold}_{a.feat_name}.npy", p_va)
        curve = {"step": [a.rounds], "train_logloss": [0.0], "valid_logloss": [log_loss(y_va, p_va)],
                 "valid_auc": [roc_auc_score(y_va, p_va)]}
        return p_va, p_te, a.rounds, None, curve

    return run_cv("realmlp", fit_predict, a, params)


def main():
    ap = argparse.ArgumentParser()
    base_args(ap, "realmlp")
    ap.set_defaults(lr=PARAMS["lr"], rounds=3, te_smooth=100.0)  # --rounds = epochs
    ap.add_argument("--feat", nargs="+", choices=list(FE), default=["all"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_ens", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=1, help="models averaged per fold")
    a = ap.parse_args()
    print(f"torch {torch.__version__}, cuda {torch.cuda.is_available()}", flush=True)
    for f in a.feat:
        b = copy.copy(a)
        b.feat_name, b.fe_set, b.fe_name, b.fe_sub = f, FE[f], f, f if len(a.feat) > 1 else ""
        print(f"===== {f}", flush=True)
        train_one(b)


if __name__ == "__main__":
    main()
