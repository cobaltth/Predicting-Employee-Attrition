"""Build a single-file Kaggle script kernel from src/ and (optionally) push it.

kernel push uploads exactly one code file, so src/common.py is inlined into the job script.

    python tools/build_kaggle.py lgb                                   # build kaggle_job/lgb/
    python tools/build_kaggle.py lgb --args "--max_rows 20000" --tag smoke --push
    python tools/build_kaggle.py lgb --push
    python tools/build_kaggle.py xgb --push        # GPU
    python tools/build_kaggle.py cat --push        # GPU
    python tools/build_kaggle.py glm --push        # CPU, one-hot logistic regression
    python tools/build_kaggle.py gentf --push      # GPU, target-first generative field-token transformer
    python tools/build_kaggle.py realmlp --push    # GPU + internet (pytabkit), RealMLP with digit/integer-part tokens
    python tools/build_kaggle.py blend --push      # mounts the training kernels' outputs (lgb xgb cat mlp glm gentf-a gentf-b realmlp)
    python tools/build_kaggle.py stack --push      # CPU, nested stack of public OOFs (Super-Bank dataset) + our members
    python tools/build_kaggle.py mix --push --args=--mix   # CPU, finished stack + a larger GPT-2 share (experiment)
"""
import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP = "playground-series-s6e12"

# LightGBM gains nothing from Kaggle's GPU, so it runs on a CPU kernel (no GPU quota used)
JOBS = {
    "lgb": {"src": "src/train_lgb.py", "slug": "s6e12-lgb{tag}", "gpu": False, "internet": False},
    "xgb": {"src": "src/train_xgb.py", "slug": "s6e12-xgb{tag}", "gpu": True, "internet": False},
    "cat": {"src": "src/train_cat.py", "slug": "s6e12-cat{tag}", "gpu": True, "internet": False},
    "mlp": {"src": "src/train_mlp.py", "slug": "s6e12-mlp{tag}", "gpu": True, "internet": False},
    "glm": {"src": "src/train_glm.py", "slug": "s6e12-glm{tag}", "gpu": False, "internet": False},
    # internet: pip install pytabkit
    "realmlp": {"src": "src/train_realmlp.py", "slug": "s6e12-realmlp{tag}", "gpu": True, "internet": True},
    "gentf": {"src": "src/train_gentf.py", "slug": "s6e12-gentf{tag}", "gpu": True, "internet": False},
    # reads oof_/test_ files of the full training runs (not the -smoke ones)
    "blend": {"src": "src/blend.py", "slug": "s6e12-blend{tag}", "gpu": False, "internet": False,
              "kernels": ["s6e12-lgb", "s6e12-xgb", "s6e12-cat", "s6e12-mlp", "s6e12-glm",
                          "s6e12-gentf-a", "s6e12-gentf-b", "s6e12-realmlp"], "datasets": []},
    # nested logistic stack of public OOF predictions + our members
    "stack": {"src": "src/stack.py", "slug": "s6e12-stack{tag}", "gpu": False, "internet": False,
              "kernels": ["s6e12-lgb", "s6e12-xgb", "s6e12-cat", "s6e12-mlp", "s6e12-glm",
                          "s6e12-gentf-a", "s6e12-gentf-b"],
              "datasets": ["dariushafshar/s6e12-oof-super-bank", "vedant26s/s6e12-gpt2-fixed-order-oof",
                           "next2060/s6e12-oof-judge"]},
    # finished stack + a larger GPT-2 share: run with --args=--mix
    "mix": {"src": "src/stack.py", "slug": "s6e12-stack-mix{tag}", "gpu": False, "internet": False,
            "kernels": ["s6e12-stack", "s6e12-realmlp"],
            "datasets": ["vedant26s/s6e12-gpt2-fixed-order-oof", "next2060/s6e12-oof-judge"]},
}


def kaggle_username() -> str:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.get_config_value("username")


def build(job: str, extra_args: str, tag: str = "", cpu: bool = False) -> Path:
    spec = dict(JOBS[job])
    if cpu:  # e.g. quick code-path checks of the GPU scripts without waiting in the GPU queue
        spec["gpu"] = False
    slug = spec["slug"].format(tag=f"-{tag}" if tag else "")
    common = (ROOT / "src/common.py").read_text(encoding="utf-8")
    lines = []
    if extra_args:
        lines += ["import sys", f"sys.argv += {shlex.split(extra_args)!r}  # baked in by build_kaggle.py", ""]
    for line in (ROOT / spec["src"]).read_text(encoding="utf-8").splitlines():
        if "# >>> local only" in line:
            continue
        if "# >>> inline common" in line:
            lines += ["# ===== inlined src/common.py =====", common, "# ===== end common.py ====="]
            continue
        lines.append(line)

    out_dir = ROOT / "kaggle_job" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    code_file = Path(spec["src"]).name
    (out_dir / code_file).write_text("\n".join(lines) + "\n", encoding="utf-8")

    user = kaggle_username()
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": spec["gpu"],
        "enable_internet": spec["internet"],
        "competition_sources": [COMP],
        "kernel_sources": [f"{user}/{k}" for k in spec.get("kernels", [])],
        # the original dataset (used by --fe orig/origte); attached to every training kernel, read only on demand
        "dataset_sources": spec.get("datasets", ["uditjain13/employee-attrition-and-hr-analytics-2026"]),
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    compile((out_dir / code_file).read_text(encoding="utf-8"), code_file, "exec")  # syntax check
    print(f"built {out_dir / code_file}  (id {meta['id']}, gpu={spec['gpu']}, internet={spec['internet']})")
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=JOBS)
    ap.add_argument("--args", default="", help="extra CLI args baked into the kernel, e.g. \"--max_rows 20000\"")
    ap.add_argument("--tag", default="", help="slug suffix to keep test runs apart, e.g. smoke")
    ap.add_argument("--cpu", action="store_true", help="run on a CPU kernel (pass --device cpu/CPU in --args too)")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    out_dir = build(a.job, a.args, a.tag, a.cpu)
    if a.push:
        exe = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
        exe = str(exe) if exe.exists() else shutil.which("kaggle")
        subprocess.run([exe, "kernels", "push", "-p", str(out_dir)], check=True)


if __name__ == "__main__":
    main()
