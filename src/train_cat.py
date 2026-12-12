"""CatBoost (GPU): stratified K-fold CV -> oof_cat.csv, test_cat.csv, submission.csv.

    python src/train_cat.py                      # full run (Kaggle GPU kernel)
    python src/train_cat.py --max_rows 20000 --device CPU
    python src/train_cat.py --only_fold 0 --lrs 0.01 0.05 0.1 --out lr-sweep   # learning-rate sweep
    python src/train_cat.py --depths 3 4 --fe teall+count+nbsum ...           # shallow trees + exact-value TE
Categorical columns are passed as cat_features (CatBoost's own target statistics + combinations).
"""
import argparse

import catboost
from catboost import CatBoostClassifier, Pool

from common import base_args, run_cv, variants  # >>> local only
# >>> inline common


def main():
    ap = argparse.ArgumentParser()
    base_args(ap, "cat")
    ap.add_argument("--device", default="GPU", help="GPU (Kaggle) or CPU")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--l2", type=float, default=3.0)
    ap.add_argument("--border_count", type=int, default=254, help="bins per numeric feature (CatBoost max_bin)")
    ap.add_argument("--rsm", type=float, default=1.0, help="feature fraction per split (CPU only)")
    a = ap.parse_args()
    print(f"catboost {catboost.__version__}, device {a.device}", flush=True)
    for b in variants(a):
        train_one(b)


def train_one(a):
    params = dict(
        iterations=a.rounds, learning_rate=a.lr, depth=a.depth, l2_leaf_reg=a.l2, border_count=a.border_count,
        **({"rsm": a.rsm} if a.rsm < 1 else {}),
        # AUC has no GPU implementation, so it is computed on CPU; metric_period=1 gives one point per iteration
        loss_function="Logloss", eval_metric="AUC", custom_metric=["Logloss"], metric_period=1,
        od_type="Iter", od_wait=a.early_stop,
        use_best_model=True, random_seed=a.seed, task_type=a.device, verbose=500,
    )

    def fit_predict(X_tr, y_tr, X_va, y_va, X_te, cat_cols):
        m = CatBoostClassifier(**params)
        m.fit(Pool(X_tr, y_tr, cat_features=cat_cols), eval_set=Pool(X_va, y_va, cat_features=cat_cols))
        te = Pool(X_te, cat_features=cat_cols)
        ev = m.get_evals_result()
        n = min(len(ev["learn"]["Logloss"]), len(ev["validation"]["Logloss"]), len(ev["validation"]["AUC"]))
        # train AUC is not recorded: on GPU it would be a CPU pass over 560k rows every iteration
        curves = {"step": list(range(1, n + 1)), "train_logloss": ev["learn"]["Logloss"][:n],
                  "valid_logloss": ev["validation"]["Logloss"][:n], "valid_auc": ev["validation"]["AUC"][:n]}
        # get_best_iteration is 0-based; report it 1-based like LightGBM
        return (m.predict_proba(X_va)[:, 1], m.predict_proba(te)[:, 1], m.get_best_iteration() + 1,
                m.get_feature_importance(), curves)

    return run_cv("cat", fit_predict, a, params)


if __name__ == "__main__":
    main()
