"""Log the Kaggle training/blend outputs to Weights & Biases (runs locally, no training).

    # API key: one line in C:\\kaggle\\wandb_api_key.txt (outside OneDrive/git), or WANDB_API_KEY, or `wandb login`
    python tools/log_wandb.py --exp v2            # reads C:\\kaggle\\<comp>\\outputs\\{lgb,xgb,cat,blend}

Runs created (project s6e12-attrition):
  <exp>-<model>-f<k>   one run per model x CV fold; per-iteration train/valid logloss and AUC.
                       group "<exp>-<model>" -> the workspace draws one line per model with a band over folds.
  <exp>-blend-f<k>     the optimal ensemble's valid logloss/AUC on fold k, drawn as a flat line on the same
                       step axis (an ensemble has no boosting iterations), group "<exp>-blend".
  <exp>-summary        table + bar charts: valid logloss / AUC of each model and the blend, per fold and overall.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

COMP = "playground-series-s6e12"
BASE = Path(os.environ.get("KAGGLE_ROOT", r"C:\kaggle")) / COMP
ROOT = BASE / "outputs"

# On Korean Windows the default text encoding is cp949; wandb then fails to decode UTF-8 paths/output
# ("'cp949' codec can't decode byte 0x80 ..."). Re-run this script in Python's UTF-8 mode.
if os.name == "nt" and not sys.flags.utf8_mode:
    import subprocess
    sys.exit(subprocess.run([sys.executable, "-X", "utf8", *sys.argv]).returncode)

# wandb's backend (wandb-core) hangs at "starting backend" when TEMP or the run directory has non-ASCII
# characters (e.g. a Korean Windows user name). Point both at ASCII paths before importing wandb.
for var in ("TMP", "TEMP"):
    if not os.environ.get(var, "").isascii():
        (BASE / "tmp").mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(BASE / "tmp")
os.environ.setdefault("WANDB_DIR", str(BASE))  # runs go to C:\kaggle\<comp>\wandb\, not the OneDrive folder
import wandb  # noqa: E402
METRICS = {"train_logloss": "train/logloss", "valid_logloss": "valid/logloss",
           "train_auc": "train/auc", "valid_auc": "valid/auc"}


def check_login(key_file: Path):
    if os.environ.get("WANDB_MODE") in ("offline", "disabled"):  # dry run: nothing is uploaded
        return
    # key file (kept outside OneDrive/git) takes the place of `wandb login`; the key is never printed
    if not os.environ.get("WANDB_API_KEY") and key_file.exists():
        key = key_file.read_text(encoding="utf-8-sig").strip()
        if key:
            os.environ["WANDB_API_KEY"] = key
            print(f"using API key from {key_file}")
    try:
        print(f"wandb user: {wandb.Api().viewer.username}")
    except Exception as e:
        sys.exit(f"wandb authentication failed ({type(e).__name__}: {e}).\n"
                 f"Put your API key in {key_file} (one line) or run `wandb login`.")


def log_model(project, exp, model):
    d = ROOT / model
    curves = json.loads((d / f"curves_{model}.json").read_text())
    res = json.loads((d / "results.json").read_text())
    max_step = 0
    for k, c in sorted(curves.items(), key=lambda kv: int(kv[0])):
        fold = res["folds"][int(k)]
        run = wandb.init(project=project, group=f"{exp}-{model}", job_type=model, name=f"{exp}-{model}-f{k}",
                         tags=[exp, model], reinit="finish_previous",
                         config={"model": model, "fold": int(k), **res["params"], "args": res["args"]})
        for i, step in enumerate(c["step"]):
            run.log({METRICS[m]: c[m][i] for m in METRICS if m in c}, step=int(step))
        run.summary.update({"best_iter": fold["best_iter"], "fold_valid_auc": fold["auc"],
                            "fold_valid_logloss": fold.get("logloss"), "train_sec": fold["sec"],
                            "cv_auc": res["cv_auc"], "cv_logloss": res.get("cv_logloss")})
        run.finish()
        max_step = max(max_step, int(c["step"][-1]))
        print(f"  {model} fold {k}: {len(c['step'])} steps")
    return max_step


def log_blend(project, exp, max_step):
    res = json.loads((ROOT / "blend" / "blend_results.json").read_text())
    rows = pd.DataFrame(res["per_fold"])
    chosen = res["chosen"]
    blend = rows[rows.model == "blend"]
    stride = max(1, max_step // 500)  # a flat line needs few points
    for _, r in blend[blend.fold != "all"].iterrows():
        run = wandb.init(project=project, group=f"{exp}-blend", job_type="blend", name=f"{exp}-blend-f{r.fold}",
                         tags=[exp, "blend"], reinit="finish_previous",
                         config={"model": "blend", "fold": int(r.fold), **chosen})
        vals = {"valid/auc": r.valid_auc}
        if pd.notna(r.get("valid_logloss")):
            vals["valid/logloss"] = r.valid_logloss
        for step in range(1, max_step + 1, stride):
            run.log(vals, step=step)
        run.summary.update({"fold_valid_auc": r.valid_auc, "fold_valid_logloss": r.get("valid_logloss")})
        run.finish()

    run = wandb.init(project=project, group=f"{exp}-summary", job_type="summary", name=f"{exp}-summary",
                     tags=[exp, "summary"], reinit="finish_previous", config=chosen)
    rows["fold"] = rows["fold"].astype(str)
    run.log({"per_fold": wandb.Table(dataframe=rows)})
    overall = rows[rows.fold == "all"]
    for col in ("valid_logloss", "valid_auc"):
        t = wandb.Table(dataframe=overall[["model", col]].dropna())
        run.log({f"overall_{col}": wandb.plot.bar(t, "model", col, title=f"OOF {col} (all folds)")})
    run.summary.update({f"{m}_{c}": v for m, c, v in
                        ((r.model, c, r[c]) for _, r in overall.iterrows() for c in ("valid_auc", "valid_logloss"))
                        if pd.notna(v)})
    run.summary.update({"weights": chosen["weights"], "method": chosen["method"], "oof_auc": chosen["oof_auc"]})
    print(f"  summary: {run.url}")
    run.finish()


def log_sweep(project, exp, sweep_dir: Path):
    """Learning-rate sweep (one CV fold per run): one run per (model, lr), plus a summary run with
    best valid AUC / logloss vs learning rate, one line per model."""
    files = sorted(sweep_dir.rglob("results_*_lr*.json"))
    if not files:
        sys.exit(f"no results_*_lr*.json under {sweep_dir}")
    rows = []
    for f in files:
        res = json.loads(f.read_text())
        model, lr = res["model"], float(res["lr"])
        curve = json.loads((f.parent / f.name.replace("results_", "curves_")).read_text())
        c = next(iter(curve.values()))  # the single fold
        run = wandb.init(project=project, group=model, job_type=model, name=f"{model} lr={lr:g}",
                         tags=[exp, model, f"lr={lr:g}"], reinit="finish_previous",
                         config={"model": model, "lr": lr, "fold": res["fold"], **res["params"]})
        for i, step in enumerate(c["step"]):
            run.log({METRICS[m]: c[m][i] for m in METRICS if m in c}, step=int(step))
        row = {"model": model, "lr": lr, "valid_auc": res["auc"], "valid_logloss": res["logloss"],
               "best_iter": res["best_iter"], "train_sec": res["sec"]}
        run.summary.update(row)
        run.finish()
        rows.append(row)
        print(f"  {model} lr={lr:g}: AUC {res['auc']:.5f}  logloss {res['logloss']:.5f}  "
              f"best_iter {res['best_iter']}  {res['sec']}s")

    df = pd.DataFrame(rows).sort_values(["model", "lr"])
    run = wandb.init(project=project, group="summary", job_type="summary", name=f"{exp} summary",
                     tags=[exp, "summary"], reinit="finish_previous")
    run.log({"results": wandb.Table(dataframe=df)})
    models = sorted(df.model.unique())
    for col, title in (("valid_auc", "best valid AUC vs learning rate"),
                       ("valid_logloss", "valid logloss (at best iter) vs learning rate"),
                       ("best_iter", "best iteration vs learning rate"),
                       ("train_sec", "training time (s) vs learning rate")):
        run.log({f"lr_vs_{col}": wandb.plot.line_series(
            xs=[df[df.model == m].lr.tolist() for m in models],
            ys=[df[df.model == m][col].tolist() for m in models],
            keys=models, title=title, xname="learning rate")})
    print(f"  summary: {run.url}")
    run.finish()
    print(df.to_string(index=False))


def log_fe(project, exp, fe_dir: Path, ref: str = "base"):
    """Feature-engineering experiment (full 5-fold CV per feature set, one subfolder each).
    One run per feature set with fold-averaged learning curves, plus a summary run comparing CV AUC,
    the change vs "base" and in how many folds each set beat base."""
    res = {}
    for f in sorted(fe_dir.glob("*/results.json")):
        res[f.parent.name] = (json.loads(f.read_text()), json.loads(next(f.parent.glob("curves_*.json")).read_text()))
    if ref not in res:
        sys.exit(f"no {ref}/results.json under {fe_dir}")
    base_folds = [x["auc"] for x in res[ref][0]["folds"]]
    try:  # a rerun after a network failure skips the runs that already reached the server
        api = wandb.Api()
        done = {r.name for r in api.runs(f"{api.default_entity}/{project}") if r.state == "finished"}
    except Exception:
        done = set()
    rows = []
    for fe, (r, curves) in res.items():
        folds = [x["auc"] for x in r["folds"]]
        diffs = [a - b for a, b in zip(folds, base_folds)]
        row = {"fe": fe, "model": r["model"], "n_features": r.get("n_features"), "cv_auc": r["cv_auc"],
               "cv_logloss": r["cv_logloss"], "delta_vs_base": r["cv_auc"] - res[ref][0]["cv_auc"],
               "folds_better": sum(d > 0 for d in diffs), "fold_std": float(pd.Series(folds).std(ddof=0)),
               "mean_best_iter": float(pd.Series([x["best_iter"] for x in r["folds"]]).mean()),
               "train_sec": r["total_sec"], **{f"auc_f{i}": a for i, a in enumerate(folds)}}
        rows.append(row)
        if f"{r['model']} {fe}" in done:
            print(f"  {r['model']} {fe}: already logged, skipped")
            continue
        run = wandb.init(project=project, group=r["model"], job_type=r["model"], name=f"{r['model']} {fe}",
                         tags=[exp, r["model"], fe], reinit="finish_previous",
                         config={"model": r["model"], "fe": fe, **r["params"]},
                         settings=wandb.Settings(init_timeout=300))
        # fold-averaged curves up to the shortest fold (each fold stops early at a different iteration)
        n = min(len(c["step"]) for c in curves.values())
        mean = pd.DataFrame({METRICS[m]: pd.DataFrame({k: c[m][:n] for k, c in curves.items()}).mean(axis=1)
                             for m in METRICS if all(m in c for c in curves.values())})
        for i, vals in enumerate(mean.to_dict("records")):
            run.log(vals, step=i + 1)
        run.summary.update(row)
        run.finish()

    df = pd.DataFrame(rows).sort_values("cv_auc", ascending=False)
    run = wandb.init(project=project, group="summary", job_type="summary", name=f"{exp} summary",
                     tags=[exp, "summary"], reinit="finish_previous")
    run.log({"results": wandb.Table(dataframe=df)})
    for col, title in (("cv_auc", "CV AUC by feature set"), ("delta_vs_base", f"CV AUC change vs {ref}"),
                       ("folds_better", f"folds (of 5) better than {ref}")):
        run.log({col: wandb.plot.bar(wandb.Table(dataframe=df[["fe", col]]), "fe", col, title=title)})
    print(f"  summary: {run.url}")
    run.finish()
    print(df[["fe", "n_features", "cv_auc", "delta_vs_base", "folds_better", "cv_logloss", "mean_best_iter",
              "train_sec"]].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="experiment name used in run names/groups, e.g. v2")
    ap.add_argument("--sweep", type=Path, help="folder with a learning-rate sweep's results_*_lr*.json "
                                               "(e.g. C:\\kaggle\\<comp>\\outputs\\lr-sweep)")
    ap.add_argument("--fe_dir", type=Path, help="folder with one subfolder per feature set (base, te, ...), "
                                                "each holding results.json + curves_<m>.json")
    ap.add_argument("--ref", default="base", help="--fe_dir: subfolder the others are compared with")
    ap.add_argument("--project", default=None,
                    help="default: s6e12-attrition, s6e12-lr-sweep with --sweep, s6e12-fe with --fe_dir")
    ap.add_argument("--models", nargs="+", default=["lgb", "xgb", "cat"])
    ap.add_argument("--key_file", type=Path, default=Path(os.environ.get("KAGGLE_ROOT", r"C:\kaggle")) / "wandb_api_key.txt",
                    help="text file holding the wandb API key (used when WANDB_API_KEY is not set)")
    a = ap.parse_args()
    check_login(a.key_file)
    if a.sweep:
        log_sweep(a.project or "s6e12-lr-sweep", a.exp, a.sweep)
        return
    if a.fe_dir:
        log_fe(a.project or "s6e12-fe", a.exp, a.fe_dir, a.ref)
        return
    a.project = a.project or "s6e12-attrition"
    max_step = 0
    for m in a.models:
        max_step = max(max_step, log_model(a.project, a.exp, m))
    log_blend(a.project, a.exp, max_step)


if __name__ == "__main__":
    main()
