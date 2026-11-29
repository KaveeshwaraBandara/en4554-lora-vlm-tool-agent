"""Build the self-contained Part 1 submission notebook from the tested modules.

The notebook must run on its own (the submission is a zip with the report and the
notebooks, without this repo), so the module code is inlined cell by cell. Relative
imports are dropped (everything lives in one namespace) and each module's `main` is
renamed (`train_main`, `spectral_main`, `report_main`).

    python part1_vlm_lora/tools/build_submission_notebook.py
"""

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "part1_vlm_lora" / "part1_pissa_smolvlm.ipynb"
REPO = "KaveeshwaraBandara/en4554-lora-vlm-tool-agent"

MODULES = [  # (path, main-rename, heading, one-line description)
    ("common/seed.py", None, "Reproducibility", "Seeds Python, NumPy and PyTorch; the seed is logged with every run."),
    ("common/env.py", None, "Environment and output folders",
     "Colab detection, Google Drive output folder (logs survive disconnects), fp16-only guard."),
    ("common/logging_utils.py", None, "Logging", "JSONL logs flushed every step."),
    ("part1_vlm_lora/src/metrics.py", None, "Metrics", "Official VQA accuracy (10 annotators, answer normalisation) and ANLS."),
    ("part1_vlm_lora/src/model_utils.py", None, "Model and adapter placement",
     "Loads SmolVLM-256M; regexes that select the LM / vision / connector matrices for the adapters."),
    ("part1_vlm_lora/src/data.py", None, "Data",
     "TextVQA validation split, streamed with a fixed seed (images kept compressed), split into train/eval by image."),
    ("part1_vlm_lora/src/vqa.py", None, "Prompting and generation", "Shared prompt, image resolution, batched greedy decoding."),
    ("part1_vlm_lora/src/adapters.py", None, "Adapters: LoRA, PiSSA and SVD-initialised variants",
     "All methods act on identical target matrices; the custom SVD init reproduces PEFT's PiSSA exactly."),
    ("part1_vlm_lora/src/train.py", "train_main", "Training loop",
     "fp32 weights + fp16 autocast, answer-only loss, paired data order per seed; logs loss, gradient norm, "
     "held-out loss and accuracy at fixed step budgets."),
    ("part1_vlm_lora/src/analysis.py", None, "Log loading", "Reads the run folders into DataFrames."),
    ("part1_vlm_lora/src/spectral.py", "spectral_main", "Spectral analysis (vision-specific part)",
     "Singular-value statistics of every matrix PiSSA initialises from, and the PiSSA/LoRA update-scale proxy."),
    ("part1_vlm_lora/src/report_figures.py", "report_main", "Report figures, tables and paired statistics",
     "Builds every figure and number in the report from the run logs (paired bootstrap over questions)."),
]

IMPORT_RE = re.compile(r"^\s*from (\.[\w.]*|common[\w.]*) import [^(]+$")


def transform(src: str, rename: str | None) -> str:
    out, skip_main_block = [], False
    for line in src.splitlines():
        if line.startswith("from __future__ import"):
            continue
        if IMPORT_RE.match(line):
            continue
        if line.startswith('if __name__ == "__main__":'):
            skip_main_block = True
            continue
        if skip_main_block:
            if line.startswith("    ") or not line.strip():
                continue
            skip_main_block = False
        if rename and line.startswith("def main("):
            line = line.replace("def main(", f"def {rename}(", 1)
        line = line.replace("REPO_ROOT = Path(__file__).resolve().parent.parent", "REPO_ROOT = Path.cwd()")
        line = line.replace('RESULTS = Path(__file__).resolve().parents[1] / "results"', 'RESULTS = Path("report_outputs")')
        if "__file__" in line:
            raise ValueError(f"unhandled __file__ use: {line}")
        out.append(line)
    code = "\n".join(out).strip() + "\n"
    ast.parse(code)
    return code


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s, tags=()):
    meta = {"tags": list(tags)} if tags else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


INTRO = f"""
# Part 1 · Does PiSSA's faster convergence transfer to a small vision–language model?

**EN4554 Deep Learning for Vision — Assignment 1, Part 1** · Imanchana Kaveeshwara Bandara (220059J)
Code repository: https://github.com/{REPO}

**Paper.** PiSSA (Meng, Wang & Zhang, NeurIPS 2024) initialises LoRA's $A, B$ from the top-$r$ singular triplets of $W$ and freezes the residual. It claims faster convergence and better performance than LoRA at equal trainable parameters.

**Our test.** SmolVLM-256M-Instruct (SigLIP vision encoder + SmolLM2-135M) on TextVQA (2,000 train / 500 eval questions from the validation split, disjoint by image). Adapters on all 210 language-model projections, r = 16, α = r, 300 steps, batch 8, fp16 autocast on a Colab T4.

| (mean of seeds 42, 43) | acc @50 | acc @300 | held-out loss | steps to loss ≤ 1 |
|---|---|---|---|---|
| zero-shot | 49.6 | | 8.06 | |
| LoRA, lr 2e-5 (paper lr) | 48.2 | 51.3 | 0.948 | 200 / 150 |
| **PiSSA, lr 2e-5 (paper lr)** | **51.9** | **54.6** | **0.717** | **25 / 25** |
| LoRA, lr 2e-4 | 51.8 | 55.7 | 0.687 | 25 / 25 |
| PiSSA, lr 2e-4 | 52.2 | 56.1 | 0.688 | 25 / 10 |

**Findings.**
- At the paper's learning rate, PiSSA converges much faster and is +3.3 points ahead after 300 steps, with paired 95% CI [+0.5, +6.2].
- With a 10× larger learning rate, LoRA matches PiSSA.
- The weight spectra explain the gap. PiSSA's initial adapter makes each update ≈10.5× larger in the language model, but only ≈4.3× in the flatter-spectrum SigLIP vision tower.

**How to run (Colab).** Runtime → Change runtime type → **T4 GPU**, then Run all.
- `RUN_REPRODUCE` (default): zero-shot + LoRA vs PiSSA at lr 2e-5, seed 42, ≈45 min.
- `RUN_FULL_GRID`: all 8 runs in the report, ≈2.7 h; finished runs are skipped on restart.

Section 3 rebuilds every figure, table and paired statistic of the report from the logs. The report's own logs are downloaded from the repository; this session's runs are compared against them.
"""

CONFIG = f"""
import os, sys

RUN_REPRODUCE = True    # zero-shot + LoRA vs PiSSA at lr 2e-5, seed 42 (~45 min on a T4)
RUN_FULL_GRID = False   # all 8 runs of the report: 2 lrs x 2 seeds x {{LoRA, PiSSA}} (~2.7 h)
RUN_SPECTRAL = True     # recompute the spectral statistics (CPU SVD of 283 matrices, ~3 min)
USE_DRIVE = True        # on Colab, keep logs on Google Drive so a disconnect loses nothing
REPO = "{REPO}"

IN_COLAB = "google.colab" in sys.modules
if not (IN_COLAB and USE_DRIVE):
    os.environ.setdefault("EN4554_OUT", os.path.abspath("en4554_outputs"))
"""

INSTALL = """
# pinned versions used for the report (torch comes with Colab)
if IN_COLAB:
    !pip install -q transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 datasets==5.2.0 num2words==0.5.14
"""

EXPERIMENTS = """
import torch
print(gpu_summary())
if not torch.cuda.is_available():
    print("No GPU: training skipped. Select Runtime -> Change runtime type -> T4 GPU to run it.")
else:
    if RUN_REPRODUCE or RUN_FULL_GRID:
        train_main(["--method", "none", "--max-steps", "0"])            # zero-shot on the eval split
    if RUN_FULL_GRID:
        for seed in ("42", "43"):
            for lr in ("2e-4", "2e-5"):
                for method in ("lora", "pissa"):
                    train_main(["--method", method, "--placement", "lm", "--lr", lr, "--seed", seed])
    elif RUN_REPRODUCE:
        for method in ("lora", "pissa"):
            train_main(["--method", method, "--placement", "lm", "--lr", "2e-5", "--seed", "42"])
"""

FETCH = """
# Logs behind the report (all 9 runs, spectral statistics, headroom check) from the repository.
import io, shutil, subprocess, tempfile, urllib.request, zipfile
from pathlib import Path

REPORT_LOGS = Path(os.environ.get("EN4554_PRECOMPUTED", "report_results"))

def fetch_report_logs(dest: Path):
    try:  # GitHub "Download ZIP"
        raw = urllib.request.urlopen(f"https://codeload.github.com/{REPO}/zip/refs/heads/main", timeout=60).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            prefix = z.namelist()[0].split("/")[0] + "/part1_vlm_lora/results/"
            for n in z.namelist():
                if n.startswith(prefix) and not n.endswith("/"):
                    out = dest / n[len(prefix):]
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(n))
    except Exception as e:  # fall back to git
        print(f"zip download failed ({type(e).__name__}); cloning with git instead")
        tmp = Path(tempfile.mkdtemp())
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{REPO}.git", str(tmp / "repo")], check=True)
        shutil.copytree(tmp / "repo" / "part1_vlm_lora" / "results", dest, dirs_exist_ok=True)

if not (REPORT_LOGS / "runs").exists():
    fetch_report_logs(REPORT_LOGS)
print("report logs:", sorted(p.name for p in (REPORT_LOGS / "runs").iterdir()))
"""

HEADROOM = """
import pandas as pd
pd.set_option("display.width", 200)
pd.read_csv(REPORT_LOGS / "headroom_summary.csv")
"""

SPECTRAL = """
SPEC = REPORT_LOGS / "spectral" / "spectral_r16.csv"
if RUN_SPECTRAL and not os.environ.get("EN4554_PRECOMPUTED"):
    spectral_main(["--rank", "16"])
    SPEC = get_out_dir("part1", "spectral") / "spectral_r16.csv"
spec = pd.read_csv(SPEC)
spec.groupby("component")[["top_r_energy", "eff_rank_frac", "sigma1", "update_scale"]].mean().round(3)
"""

REPORT = """
from IPython.display import Image, display
report_main(["--runs", str(REPORT_LOGS / "runs"), "--spectral", str(SPEC), "--out", "report_outputs"])
display(Image("report_outputs/figures/fig_convergence.png"))
display(Image("report_outputs/figures/fig_vision.png"))
"""

TABLES = """
main_tab = pd.read_csv("report_outputs/tables/main_table.csv")
main_tab["lr"] = main_tab["lr"].map(lambda x: f"{x:.0e}")
display(main_tab.round(3))
pd.read_csv("report_outputs/tables/paired.csv").round(3)
"""

CHECK = """
# Reproduction check: this session's runs vs the report's logs (same seed, data and code).
session = load_runs(get_out_dir("part1", "runs", mount=False)) if os.path.isdir(get_out_dir("part1", "runs", mount=False)) else {}
report = load_runs(REPORT_LOGS / "runs")
rows = []
for name, r in session.items():
    if name in report and r["done"]:
        for src, rr in (("this session", r), ("report", report[name])):
            ev = rr["eval"]
            acc = ev.dropna(subset=["accuracy"]).set_index("step")["accuracy"] if "accuracy" in ev else {}
            loss = ev.dropna(subset=["eval_loss"]).set_index("step")["eval_loss"]
            rows.append({"run": name, "source": src, "acc@300": acc.get(300, acc.get(0)),
                         "held-out loss (last)": round(float(loss.iloc[-1]), 4)})
pd.DataFrame(rows) if rows else print("No finished runs in this session yet (run Section 2 on a GPU).")
"""


def build():
    cells = [md(INTRO), md("## 0 · Configuration"), code(CONFIG, ["setup"]), code(INSTALL, ["setup"]),
             md("## 1 · Code\nEach cell below is one module of the repository, inlined so that this notebook runs on its own.")]
    for path, rename, title, desc in MODULES:
        cells.append(md(f"### {title}\n{desc}  \n*Source: `{path}`*"))
        cells.append(code(transform((ROOT / path).read_text(), rename)))
    cells += [
        md("## 2 · Experiments\nThe runs behind the report were executed on a Colab T4 with exactly this code. Their "
           "outputs are not stored here; their logs are loaded in Section 3. Checkpoints and logs of this session go to "
           "`MyDrive/en4554-a1/part1/runs/` (or `./en4554_outputs`)."),
        code(EXPERIMENTS, ["train"]),
        md("## 3 · Results\n### 3.1 Logs behind the report"), code(FETCH),
        md("### 3.2 Dataset choice: zero-shot headroom (200 validation questions each)\nTextVQA at 1024 px: "
           "same accuracy as 2048 px at 2.7× shorter sequences, and the task depends on reading fine visual detail."),
        code(HEADROOM),
        md("### 3.3 Spectral statistics (vision tower vs language model)"), code(SPECTRAL),
        md("### 3.4 Figures, tables and paired statistics of the report"), code(REPORT), code(TABLES),
        md("### 3.5 Reproduction check"), code(CHECK),
        md("""
## 4 · Conclusions
- **H1 holds at the paper's settings.** At lr 2e-5, PiSSA reaches held-out loss ≤ 1 by step 25 (LoRA: 150–200). Its gradient norms are ≈3× larger, and it is +3.3 points more accurate after 300 steps (paired 95% CI [+0.5, +6.2]).
- **H1′ fails.** With a 10× larger learning rate, LoRA matches PiSSA's held-out loss and accuracy. PiSSA at lr 2e-5 and LoRA at lr 2e-4 have nearly identical curves.
- **The spectrum sets the effective step.** PiSSA's initial adapter scales each update by ≈10.5× in SmolLM2. In SigLIP the factor is ≈4.3×, because the spectra are flatter and the singular values smaller. The vision-specific prediction is therefore a weaker PiSSA effect when the vision tower is adapted.
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
          "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    names = {}
    for c in cells:
        if c["cell_type"] == "code" and "train" not in c["metadata"].get("tags", []) and "setup" not in c["metadata"].get("tags", []):
            src = "".join(c["source"])
            if src.lstrip().startswith(("!", "%")):
                continue
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    if node.name in names:
                        raise ValueError(f"duplicate top-level name {node.name}")
                    names[node.name] = True
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"wrote {OUT} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
