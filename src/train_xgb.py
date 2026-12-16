"""XGBoost (GPU): stratified K-fold CV -> oof_xgb.csv, test_xgb.csv, submission.csv.

    python src/train_xgb.py                      # full run (Kaggle GPU kernel)
    python src/train_xgb.py --max_rows 20000 --device cpu
    python src/train_xgb.py --only_fold 0 --lrs 0.01 0.05 0.1 --out lr-sweep   # learning-rate sweep
    python src/train_xgb.py --depths 2 3 --fe teall+count+nbsum ...           # shallow trees + exact-value TE
    python src/train_xgb.py ... --runs base te_smooth=5 reg_lambda=100        # one-at-a-time parameter sweep
Categorical columns go in as pandas `category` (enable_categorical=True), no one-hot needed.
"""
import argparse

import numpy as np
import xgboost as xgb

from common import base_args, expand_runs, run_cv  # >>> local only
# >>> inline common


def main():
    ap = argparse.ArgumentParser()
    base_args(ap, "xgb")
    ap.add_argument("--device", default="cuda", help="cuda (Kaggle GPU) or cpu")
    ap.add_argument("--max_depth", type=int, default=6)
    ap.add_argument("--min_child_weight", type=float, default=5.0)
    ap.add_argument("--colsample", type=float, default=0.8, help="colsample_bytree")
    ap.add_argument("--subsample", type=float, default=0.8)
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--max_bin", type=int, default=256)
    a = ap.parse_args()
    print(f"xgboost {xgb.__version__}, device {a.device}", flush=True)
    for b in expand_runs(a):
        train_one(b)


def train_one(a):
    params = dict(
        n_estimators=a.rounds, learning_rate=a.lr, max_depth=a.max_depth, min_child_weight=a.min_child_weight,
        subsample=a.subsample, colsample_bytree=a.colsample, reg_alpha=a.reg_alpha, reg_lambda=a.reg_lambda,
        max_bin=a.max_bin, max_cat_to_onehot=8,
        tree_method="hist", device=a.device, enable_categorical=True,
        # early stopping uses the LAST metric on the LAST eval set -> valid AUC
        eval_metric=["logloss", "auc"], early_stopping_rounds=a.early_stop, random_state=a.seed,
    )

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, cat_cols):
        m = xgb.XGBClassifier(**params)
        m.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=500)
        # with early stopping, predict_proba uses the best iteration automatically
        gain = m.get_booster().get_score(importance_type="gain")
        imp = np.array([gain.get(f, 0.0) for f in X_tr.columns])
        ev = m.evals_result()
        tr_ev, va_ev = ev["validation_0"], ev["validation_1"]
        curves = {"step": list(range(1, len(va_ev["auc"]) + 1)),
                  "train_logloss": tr_ev["logloss"], "valid_logloss": va_ev["logloss"],
                  "train_auc": tr_ev["auc"], "valid_auc": va_ev["auc"]}
        # best_iteration is 0-based; report it 1-based like LightGBM so the curves line up
        return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1], m.best_iteration + 1, imp, curves

    return run_cv("xgb", fit_predict, a, params)


if __name__ == "__main__":
    main()
