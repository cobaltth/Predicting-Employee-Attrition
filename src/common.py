"""Shared paths, preprocessing and the CV loop (inlined into Kaggle kernels by tools/build_kaggle.py)."""
import copy
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

COMP = "playground-series-s6e12"
TARGET = "attrition"
ID = "id"
ON_KAGGLE = Path("/kaggle/input").exists()
LOCAL_ROOT = Path(os.environ.get("KAGGLE_ROOT", r"C:\kaggle")) / COMP


def find_kaggle_data() -> Path:
    # mount path differs between Kaggle versions; locate the folder holding train.csv
    hits = sorted(Path("/kaggle/input").rglob("train.csv"), key=lambda p: (COMP not in str(p), len(str(p))))
    if not hits:
        raise FileNotFoundError("train.csv not found under /kaggle/input")
    return hits[0].parent


def data_dir() -> Path:
    return find_kaggle_data() if ON_KAGGLE else LOCAL_ROOT / "data"


def out_dir(name: str) -> Path:
    d = Path("/kaggle/working") if ON_KAGGLE else LOCAL_ROOT / "outputs" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load(max_rows: int = 0, seed: int = 42):
    """Return train, test with string columns as `category` (same categories in both) and y as 0/1."""
    d = data_dir()
    train = pd.read_csv(d / "train.csv")
    test = pd.read_csv(d / "test.csv")
    if max_rows:  # quick test runs: random subset of train, head of test
        train = train.sample(n=min(max_rows, len(train)), random_state=seed).reset_index(drop=True)
        test = test.head(max_rows).reset_index(drop=True)
    y = (train.pop(TARGET) == "Yes").astype(int).to_numpy()

    cat_cols = [c for c in test.columns if c != ID and not pd.api.types.is_numeric_dtype(test[c])
                and not pd.api.types.is_bool_dtype(test[c])]
    for c in cat_cols:
        cats = sorted(set(train[c]) | set(test[c]))
        train[c] = pd.Categorical(train[c], categories=cats)
        test[c] = pd.Categorical(test[c], categories=cats)
    for df in (train, test):
        for c in df.columns:
            if pd.api.types.is_bool_dtype(df[c]):
                df[c] = df[c].astype(int)
    features = [c for c in test.columns if c != ID]
    return train, test, y, features, cat_cols


# ---------------------------------------------------------------- feature engineering
# Experiment sets (--fe): "base", or any "+"-join of
#   te     target encoding of every feature with <= 1000 distinct values (numbers treated as categories)
#   teall  target encoding of every feature's exact value, however many distinct values it has
#   nbsum  naive-Bayes style sums of the single-column encodings' log-odds (all of them, and the top 8);
#          needs te or teall
#   digit  target encoding of digit keys of every numeric column with > 12 values: integer part and first decimal
#          of 1-decimal columns, tens and last digit of integer columns, plus hundreds/thousands/last two digits of
#          monthly_income (see digit_cols). Shared effects across values, e.g. all x.0 values or all incomes 6xxx.
#   combo  target encoding of the pairs of the top-5 features (burnout x engagement, ...)
#   count  how often each feature value occurs in train+test (no target)
#   orig   append the original dataset (5,000 rows the competition data was generated from) to every training
#          fold; origx5 appends it 5 times (more weight). Validation/OOF stays competition rows only.
#   flag   is_original column (1 = original row, 0 = competition train/test row)
#   origte attrition rate of each feature value in the original dataset (smoothed; no competition labels used)
# Target encodings are computed inside each CV fold: training rows get out-of-fold values from an inner
# 5-fold split, validation/test rows get values fitted on the whole training fold -> no label leakage.
TE_MAX_UNIQUE = 1000
NB_TOP8 = ["burnout_score", "engagement_score", "manager_support_score", "work_life_balance_score",
           "overtime_hours_per_week", "salary_hike_pct", "years_since_promotion", "perceived_ai_job_risk"]
COMBO_TOP = ["burnout_score", "engagement_score", "manager_support_score", "salary_hike_pct",
             "years_since_promotion"]


def group_codes(both: pd.DataFrame, cols) -> np.ndarray:
    """Integer id of each row's value (or value combination) of cols."""
    return both.groupby(list(cols), observed=True, sort=False).ngroup().to_numpy()


def add_counts(X: pd.DataFrame, Xt: pd.DataFrame, features):
    both = pd.concat([X[features], Xt[features]], ignore_index=True)
    cnt = {}
    for c in features:
        g = group_codes(both, [c])
        cnt[f"cnt_{c}"] = np.bincount(g)[g].astype(float)
    cnt = pd.DataFrame(cnt)
    n = len(X)
    return (pd.concat([X.reset_index(drop=True), cnt.iloc[:n].reset_index(drop=True)], axis=1),
            pd.concat([Xt.reset_index(drop=True), cnt.iloc[n:].reset_index(drop=True)], axis=1))


def digit_cols(both: pd.DataFrame, features) -> dict:
    """{"<col>__<part>": int array} digit keys of the numeric columns with more than 12 distinct values."""
    out = {}
    for c in features:
        s = both[c]
        if not pd.api.types.is_numeric_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype) or s.nunique() <= 12:
            continue
        v = np.round(s.to_numpy(dtype=float) * 10).astype(np.int64)  # tenths (all values have <= 1 decimal)
        if (v % 10 != 0).any():
            out[f"{c}__int"], out[f"{c}__dec"] = v // 10, v % 10
        else:
            x = v // 10
            out[f"{c}__tens"], out[f"{c}__last"] = x // 10, x % 10
            if x.max() >= 1000:
                out[f"{c}__hund"], out[f"{c}__thou"], out[f"{c}__last2"] = x // 100, x // 1000, x % 100
    return out


def te_keys(X: pd.DataFrame, Xt: pd.DataFrame, features, fe: set) -> dict:
    """{new column: (codes of train rows, codes of test rows)} for every target-encoded column/pair."""
    both = pd.concat([X[features], Xt[features]], ignore_index=True)
    keys = {}
    if "digit" in fe:  # "__" in the name keeps them out of nb_sums (they repeat the exact-value encodings)
        dig = digit_cols(both, features)
        both = both.assign(**dig)
        keys.update({f"te_{k}": [k] for k in dig})
    if "teall" in fe:
        keys.update({f"te_{c}": [c] for c in features})
    elif "te" in fe:
        keys.update({f"te_{c}": [c] for c in features if both[c].nunique() <= TE_MAX_UNIQUE})
    if "combo" in fe:
        keys.update({f"te_{a}__{b}": [a, b] for a, b in itertools.combinations(COMBO_TOP, 2)})
    n = len(X)
    out = {}
    for name, cols in keys.items():
        g = group_codes(both, cols)
        out[name] = (g[:n], g[n:])
    return out


def nb_sums(enc: dict, prior: float) -> dict:
    """Sum over single-column encodings of logit(rate) - logit(prior): all columns, and the top-8 columns."""
    def lo(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))
    single = [c for c in enc if "__" not in c]
    top = [f"te_{c}" for c in NB_TOP8 if f"te_{c}" in enc]
    return {"te_nb_sum": sum(lo(enc[c]) for c in single) - len(single) * lo(prior),
            "te_top8_sum": sum(lo(enc[c]) for c in top) - len(top) * lo(prior)}


def te_fold(codes_tr, codes_te, y, tr, va, inner_splits, m):
    """Smoothed target mean (n*mean + m*prior) / (n + m): out-of-fold for training rows, full fold for va/test."""
    K = max(codes_tr.max(), codes_te.max()) + 1

    def fit(idx):
        s = np.bincount(codes_tr[idx], weights=y[idx], minlength=K)
        n = np.bincount(codes_tr[idx], minlength=K)
        return (s + m * y[idx].mean()) / (n + m)

    full = fit(tr)
    enc_tr = np.empty(len(tr))
    for itr, iva in inner_splits:
        enc_tr[iva] = fit(tr[itr])[codes_tr[tr[iva]]]
    return enc_tr, full[codes_tr[va]], full[codes_te]


ORIG_DATASET = "uditjain13/employee-attrition-and-hr-analytics-2026"
ORIG_FILE = "employee_attrition_hr_2026.csv"


def load_original(train: pd.DataFrame, features, cat_cols):
    """Original dataset with the competition's column dtypes/categories -> (X_orig, y_orig)."""
    if ON_KAGGLE:
        hits = sorted(Path("/kaggle/input").rglob(ORIG_FILE))
        if not hits:
            raise FileNotFoundError(f"{ORIG_FILE} not found: attach dataset {ORIG_DATASET} to the kernel")
        path = hits[0]
    else:
        path = LOCAL_ROOT / "data" / "original" / ORIG_FILE
    og = pd.read_csv(path)
    y = (og[TARGET] == "Yes").astype(int).to_numpy()
    for c in cat_cols:
        og[c] = pd.Categorical(og[c], categories=train[c].cat.categories)
        if og[c].isna().any():
            raise ValueError(f"original {c} has values missing from the competition data")
    for c in features:
        if pd.api.types.is_bool_dtype(og[c]):
            og[c] = og[c].astype(int)
    return og[features].reset_index(drop=True), y


def orig_rates(X_orig, y_orig, X: pd.DataFrame, features, m: float) -> pd.DataFrame:
    """origte_<c>: smoothed attrition rate of X's value of c in the original dataset (prior if unseen)."""
    prior = y_orig.mean()
    out = {}
    for c in features:
        if X[c].nunique() > TE_MAX_UNIQUE:
            continue
        g = pd.DataFrame({"v": X_orig[c].astype(object), "y": y_orig}).groupby("v").y.agg(["sum", "count"])
        rate = (g["sum"] + m * prior) / (g["count"] + m)
        out[f"origte_{c}"] = X[c].astype(object).map(rate).astype(float).fillna(prior).to_numpy()
    return pd.DataFrame(out)


def variants(a):
    """One args copy per (feature set, tree depth, learning rate). Each (feature set, depth) gets its own
    output subfolder when several are run. --depths sets both max_depth (lgb/xgb) and depth (cat)."""
    depths = a.depths or [None]
    for fe in a.fe:
        for d in depths:
            for lr in a.lrs or [a.lr]:
                b = copy.copy(a)
                b.lr, b.fe_name = lr, fe
                b.fe_set = set() if fe == "base" else set(fe.split("+"))
                if d is not None:
                    b.max_depth = b.depth = d
                    b.fe_name = f"{fe}_d{d}"
                b.fe_sub = b.fe_name if len(a.fe) * len(depths) > 1 else ""
                yield b


def expand_runs(a):
    """--runs: one run per spec on top of the other args, each into its own subfolder. A spec is "base" or
    comma-joined overrides, e.g. --runs base te_smooth=5 reg_lambda=10,min_child_weight=5. Without --runs: variants(a)."""
    if not getattr(a, "runs", None):
        yield from variants(a)
        return
    for spec in a.runs:
        b = copy.copy(a)
        if spec != "base":
            for kv in spec.split(","):
                k, v = kv.split("=")
                if not hasattr(a, k):
                    raise ValueError(f"--runs: unknown argument {k}")
                setattr(b, k, type(getattr(a, k))(v))
        for c in variants(b):
            c.fe_name = c.fe_sub = spec.replace("=", "").replace(",", "_")
            yield c


def run_cv(name: str, fit_predict, args, params: dict):
    """Stratified K-fold CV shared by every model, so all OOF files use the same folds.

    fit_predict(X_tr, y_tr, X_va, y_va, X_test, cat_cols)
        -> (pred_va, pred_test, best_iter, importance|None, curves)
    curves: per-iteration metrics, {"step": [...], "train_logloss": [...], "valid_logloss": [...], "valid_auc": [...],
            optionally "train_auc": [...]} (all lists the same length as "step").
    Writes oof_<name>.csv (id, pred, attrition, fold), test_<name>.csv (id, pred), submission.csv,
    importance.csv, curves_<name>.json and results.json to out_dir(args.out).
    """
    t0 = time.time()
    train, test, y, features, cat_cols = load(args.max_rows, args.seed)
    print(f"[{name}] train {train.shape}, test {test.shape}, features {len(features)} (cat {len(cat_cols)}), "
          f"pos rate {y.mean():.4f}, load {time.time() - t0:.1f}s", flush=True)

    X, Xt = train[features], test[features]
    fe = getattr(args, "fe_set", set())
    if "count" in fe:
        X, Xt = add_counts(X, Xt, features)
    reps = 5 if "origx5" in fe else 1 if "orig" in fe else 0
    if reps or "origte" in fe:
        Xo, yo = load_original(train, features, cat_cols)
        print(f"[{name}] original dataset: {len(Xo)} rows, pos rate {yo.mean():.4f}, appended x{reps}", flush=True)
        if "origte" in fe:
            X, Xt, Xo = (pd.concat([d.reset_index(drop=True), orig_rates(Xo, yo, d, features, args.te_smooth)], axis=1)
                         for d in (X, Xt, Xo))
        if "flag" in fe:
            X, Xt, Xo = (d.assign(is_original=v) for d, v in ((X, 0), (Xt, 0), (Xo, 1)))
    te = te_keys(X, Xt, features, fe)
    if te and reps:
        raise ValueError("te/combo with orig is not supported (original rows would lack the fold encodings)")
    if "nbsum" in fe and not te:
        raise ValueError("nbsum needs te or teall")
    features = list(X.columns) + list(te) + (["te_nb_sum", "te_top8_sum"] if "nbsum" in fe else [])
    print(f"[{name}] feature set {getattr(args, 'fe_name', 'base')}: {len(features)} features "
          f"({len(te)} target-encoded)", flush=True)
    oof = np.zeros(len(train))
    pred = np.zeros(len(test))
    imp = np.zeros(len(features))
    fold_id = np.full(len(train), -1)
    folds, curves = [], {}
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for k, (tr, va) in enumerate(skf.split(X, y)):
        if args.only_fold >= 0 and k != args.only_fold:
            continue
        t = time.time()
        X_tr, X_va, X_te = X.iloc[tr], X.iloc[va], Xt
        if te:
            inner = list(StratifiedKFold(5, shuffle=True, random_state=args.seed + k).split(np.zeros(len(tr)), y[tr]))
            enc = {col: te_fold(c_tr, c_te, y, tr, va, inner, args.te_smooth) for col, (c_tr, c_te) in te.items()}
            if "nbsum" in fe:
                sums = [nb_sums({c: e[i] for c, e in enc.items()}, y[tr].mean()) for i in range(3)]
                enc.update({c: tuple(s[c] for s in sums) for c in sums[0]})
            X_tr, X_va, X_te = (pd.concat([d.reset_index(drop=True), pd.DataFrame({c: e[i] for c, e in enc.items()})], axis=1)
                                for i, d in enumerate((X_tr, X_va, X_te)))
        y_tr = y[tr]
        if reps:  # original rows join the training fold only; early stopping and OOF use competition rows
            X_tr = pd.concat([X_tr.reset_index(drop=True)] + [Xo] * reps, ignore_index=True)
            y_tr = np.concatenate([y_tr] + [yo] * reps)
        p_va, p_te, best, fimp, curve = fit_predict(X_tr, y_tr, X_va, y[va], X_te, cat_cols)
        curves[k] = {m: [float(v) for v in vals] for m, vals in curve.items()}
        oof[va] = p_va
        fold_id[va] = k
        pred += p_te / args.folds
        if fimp is not None:
            imp += np.asarray(fimp, dtype=float)
        auc = roc_auc_score(y[va], p_va)
        ll = log_loss(y[va], p_va)
        folds.append({"fold": k, "auc": auc, "logloss": ll, "best_iter": int(best), "sec": round(time.time() - t, 1)})
        print(f"[{name}] fold {k}: AUC {auc:.5f}  logloss {ll:.5f}  best_iter {best}  {time.time() - t:.1f}s",
              flush=True)

    o = out_dir(args.out)
    if getattr(args, "fe_sub", ""):
        o = o / args.fe_sub
        o.mkdir(parents=True, exist_ok=True)
    if args.only_fold >= 0:  # single-fold run (learning-rate sweep): curves + metrics only, no OOF/submission
        tag = f"{name}_lr{args.lr:g}"
        (o / f"curves_{tag}.json").write_text(json.dumps(curves))
        (o / f"results_{tag}.json").write_text(json.dumps(
            {"model": name, "lr": args.lr, **folds[0], "total_sec": round(time.time() - t0, 1), "params": params,
             "args": vars(args), "n_train": len(train)}, indent=2, default=str))
        print(f"saved -> {o / f'curves_{tag}.json'}")
        return folds[0]["auc"]

    cv = roc_auc_score(y, oof)
    total = time.time() - t0
    aucs = [f["auc"] for f in folds]
    print(f"[{name}] CV AUC {cv:.5f}  (folds {np.mean(aucs):.5f} ± {np.std(aucs):.5f})  total {total:.1f}s",
          flush=True)

    pd.DataFrame({ID: train[ID], "pred": oof, TARGET: y, "fold": fold_id}).to_csv(o / f"oof_{name}.csv", index=False)
    (o / f"curves_{name}.json").write_text(json.dumps(curves))
    pd.DataFrame({ID: test[ID], "pred": pred}).to_csv(o / f"test_{name}.csv", index=False)
    pd.DataFrame({ID: test[ID], TARGET: pred}).to_csv(o / "submission.csv", index=False)
    imp_df = pd.DataFrame({"feature": features, "gain": imp / args.folds}).sort_values("gain", ascending=False)
    imp_df.to_csv(o / "importance.csv", index=False)
    (o / "results.json").write_text(json.dumps(
        {"model": name, "fe": getattr(args, "fe_name", "base"), "n_features": len(features), "cv_auc": cv, "cv_logloss": log_loss(y, oof), "folds": folds, "total_sec": round(total, 1), "params": params,
         "args": vars(args), "n_train": len(train)}, indent=2, default=str))
    print("top features:\n" + imp_df.head(10).to_string(index=False))
    print(f"saved -> {o}")
    return cv


def base_args(ap, out: str):
    """CLI args every training script shares."""
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--lrs", type=float, nargs="+", help="learning-rate sweep: train once per value (use with --only_fold)")
    ap.add_argument("--only_fold", type=int, default=-1, help="train/validate on this CV fold only (-1 = all folds)")
    ap.add_argument("--rounds", type=int, default=10000)
    ap.add_argument("--early_stop", type=int, default=200)
    ap.add_argument("--max_rows", type=int, default=0, help="subsample train for quick tests (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=out)
    ap.add_argument("--fe", nargs="+", default=["base"],
                    help='feature sets to run, each "base" or a "+"-join of te, teall, nbsum, digit, combo, count, orig, flag, origte')
    ap.add_argument("--depths", type=int, nargs="+", help="tree-depth sweep: one run (and subfolder) per depth")
    ap.add_argument("--te_smooth", type=float, default=20.0, help="target-encoding smoothing strength m")
    ap.add_argument("--runs", nargs="+", metavar="SPEC",
                    help='one-at-a-time sweep: "base" or comma-joined ARG=VALUE overrides, one subfolder each')
