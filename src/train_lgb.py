"""LightGBM (CPU): stratified K-fold CV -> oof_lgb.csv, test_lgb.csv, submission.csv.

    python src/train_lgb.py                      # full run
    python src/train_lgb.py --max_rows 20000     # quick test
    python src/train_lgb.py --only_fold 0 --lrs 0.01 0.05 0.1 --out lr-sweep   # learning-rate sweep
    # shallow trees (2-way interactions at most) + exact-value target encoding of every column
    python src/train_lgb.py --lr 0.03 --max_depth 2 --num_leaves 4 --min_child_samples 500 --max_bin 1023         --colsample 0.35 --reg_alpha 1 --reg_lambda 30 --cat_smooth 30 --cat_l2 20 --rounds 15000         --fe teall+count+nbsum
"""
import argparse

import lightgbm as lgb

from common import base_args, run_cv, variants  # >>> local only
# >>> inline common


def train_one(a):
    params = dict(
        # early stopping on AUC only (first metric); logloss is recorded for the learning curves
        objective="binary", metric=["auc", "binary_logloss"], first_metric_only=True, learning_rate=a.lr,
        num_leaves=a.num_leaves, max_depth=a.max_depth, min_child_samples=a.min_child_samples, max_bin=a.max_bin,
        feature_fraction=a.colsample, bagging_fraction=a.subsample, bagging_freq=1,
        lambda_l1=a.reg_alpha, lambda_l2=a.reg_lambda, cat_smooth=a.cat_smooth, cat_l2=a.cat_l2, max_cat_to_onehot=8,
        n_jobs=-1, seed=a.seed, verbose=-1,
    )

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, cat_cols):
        dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cat_cols)
        dva = lgb.Dataset(X_va, y_va, categorical_feature=cat_cols, reference=dtr)
        ev = {}
        # the train set is evaluated too (for the curves); early stopping ignores it
        m = lgb.train(params, dtr, a.rounds, valid_sets=[dtr, dva], valid_names=["train", "valid"],
                      callbacks=[lgb.early_stopping(a.early_stop, first_metric_only=True, verbose=False),
                                 lgb.log_evaluation(500), lgb.record_evaluation(ev)])
        it = m.best_iteration
        curves = {"step": list(range(1, len(ev["valid"]["auc"]) + 1)),
                  "train_logloss": ev["train"]["binary_logloss"], "valid_logloss": ev["valid"]["binary_logloss"],
                  "train_auc": ev["train"]["auc"], "valid_auc": ev["valid"]["auc"]}
        return (m.predict(X_va, num_iteration=it), m.predict(X_te, num_iteration=it), it,
                m.feature_importance("gain"), curves)

    return run_cv("lgb", fit_predict, a, params)


def main():
    ap = argparse.ArgumentParser()
    base_args(ap, "lgb")
    ap.add_argument("--num_leaves", type=int, default=63)
    ap.add_argument("--min_child_samples", type=int, default=100)
    ap.add_argument("--max_depth", type=int, default=-1)
    ap.add_argument("--max_bin", type=int, default=255)
    ap.add_argument("--colsample", type=float, default=0.8, help="feature_fraction")
    ap.add_argument("--subsample", type=float, default=0.8, help="bagging_fraction")
    ap.add_argument("--reg_alpha", type=float, default=0.0)
    ap.add_argument("--reg_lambda", type=float, default=1.0)
    ap.add_argument("--cat_smooth", type=float, default=10.0)
    ap.add_argument("--cat_l2", type=float, default=10.0)
    a = ap.parse_args()
    for b in variants(a):
        train_one(b)


if __name__ == "__main__":
    main()
