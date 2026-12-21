"""Writes the four project notebooks as .ipynb files (plain JSON, no nbformat needed)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks"
OUT.mkdir(exist_ok=True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def save(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                      "language": "python"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (OUT / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", name, len(cells), "cells")


CLONE = '''
# 0. Get the code and data from GitHub (set your repository URL here)
import os, subprocess
REPO_URL = "https://github.com/YOUR_USER/YOUR_REPO.git"   # <- replace with your public repo
if os.path.exists("src/pipeline.py"):           # already inside the repo
    pass
elif os.path.exists("DL_v3/src/pipeline.py"):  # cloned earlier
    os.chdir("DL_v3")
else:
    subprocess.run(["git", "clone", REPO_URL, "DL_v3"], check=True)
    os.chdir("DL_v3")
print(os.getcwd())
'''

# ---------------------------------------------------------------- 00 project
save("00_project.ipynb", [
    md("""
# Kazakh / Russian complaint understanding: few-shot vs LoRA vs QLoRA

**Question.** Can a small instruction-tuned model (Qwen2.5-0.5B-Instruct) read a customer complaint written in
Kazakh, Russian or both, and return four labels (product, problem type, customer request, language) plus a short
polite reply? Which adaptation method works best for this amount of data: few-shot prompting, LoRA or QLoRA?

**Main metric.** Mean exact match over the four labels. Invalid JSON scores 0.

**Data.** Real complaints from Kaspi.kz, 2GIS, Wildberries and KazSAnDRA, plus 200 synthetic training rows.
The full description is in `docs/DATASET.md`.

## Steps

| # | Notebook | Where to run | What it does |
|---|---|---|---|
| 0 | this notebook | any | Project overview and the order of the other notebooks |
| 1 | `01_data_and_baselines.ipynb` | CPU, about 2 minutes | Checks the data, runs the audit, trains the classical baselines |
| 2 | `02_llm_kaggle.ipynb` | Kaggle, GPU (T4 or P100), Internet on | Few-shot, LoRA and QLoRA: smoke run, rank selection on val, final run on test |
| 3 | `03_analysis.ipynb` | any, after step 2 | Reads the saved results and prints the comparison tables and plots |
| 4 | `report/REPORT.md` | - | Written after step 3, with the final numbers |

## Rules that keep the numbers honest

- The test set (`data/test_set.csv`) is frozen. Its checksum is in `data/MANIFEST.sha256`. It is read once, in the
  `final` stage, after the rank is chosen.
- The LoRA rank is chosen on the validation set only.
- The main comparison uses 3 seeds. The reported numbers are whatever the runs produce, with bootstrap confidence intervals.
- No prompt, label or hyperparameter is changed after looking at test results. If something is changed, it is recorded
  in the report and the runs are repeated.

## Status

- Classical baselines: run (see `results/baselines.md`).
- LLM runs: code is ready, **not yet run** (the working environment has no GPU).
"""),
    md("## Repository layout"),
    md("""
```
DL_v3/
  data/            train.csv, val.csv, test_set.csv (frozen), MANIFEST.sha256, sources/ (raw pools and hand labels)
  docs/            DATASET.md (data description), LABELING.md (label rules), DATA_SOURCES.md (licences, origin)
  scripts/         audit_data.py, build_final.py, clean_kz_candidates.py, label_kz2.py, fetch_open_reviews.py
  src/             metrics.py (scoring), baselines.py (no-LLM models), pipeline.py (LLM experiments)
  tests/           test_metrics.py (scoring unit tests)
  notebooks/       00-03 (this set)
  results/         baselines.md; LLM results are written here by the pipeline
  report/          REPORT.md (to be written after the runs)
```
"""),
])

# ---------------------------------------------------------------- 01 data
save("01_data_and_baselines.ipynb", [
    md("""
# 1. Data checks and classical baselines

Runs on CPU. Nothing here uses the test set for any decision. The test set is only used to report the baseline numbers.
"""),
    code('''
import csv, collections
'''),
    code(CLONE),
    code('''
import csv, collections
rows = {n: list(csv.DictReader(open(f"data/{n}", encoding="utf-8")))
        for n in ["train.csv", "val.csv", "test_set.csv"]}
for name, r in rows.items():
    print(f"== {name}: {len(r)} rows")
    for col in ["language", "problem_type", "customer_request", "product"]:
        print(f"   {col:17s}", dict(collections.Counter(x[col] for x in r).most_common()))
'''),
    md("## Audit (schema, duplicates, near-duplicates, label shift vs test)"),
    code("!python scripts/audit_data.py --train data/train.csv --val data/val.csv --test data/test_set.csv"),
    md("## Checksum of the frozen test set"),
    code("!sha256sum -c data/MANIFEST.sha256"),
    md("## Unit tests for the scoring code"),
    code("!python -m pytest -q tests"),
    md("## Classical baselines (train on train, score on test)"),
    code("!python src/baselines.py --train data/train.csv --test data/test_set.csv --out results/baselines.md\n!cat results/baselines.md"),
    md("""
**Reading the baseline.** The majority-label model is the floor. TF-IDF + logistic regression shows how much
a model without an LLM can reach on the same split. The LLM runs must beat this to be useful.
"""),
])

# ---------------------------------------------------------------- 02 LLM on Kaggle
save("02_llm_kaggle.ipynb", [
    md("""
# 2. LLM experiments on Kaggle (few-shot, LoRA, QLoRA)

**Before you run:**
1. Kaggle: *Settings → Accelerator → GPU T4 x1* (or P100). *Settings → Internet → On* (needed to download the model and code).
2. *Add-ons → Secrets* is **not** needed. The model `Qwen/Qwen2.5-0.5B-Instruct` is public.
3. Replace `REPO_URL` in cell 0 with your public GitHub repository (the one with the tests committed before training).

**Run order:** cells 1-3 once; then cell 4 (smoke, about 10 minutes); then cell 5 (the full run; time to be measured);
then cell 6 (the report tables). Results are written to `results/` and `logs/`.

If a cell fails, read the message in `logs/experiments.csv` (column `error`). The script keeps going after a failed run.
"""),
    code(CLONE),
    md("## 1. Check the GPU and install the packages"),
    code('''
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q -r requirements.txt
'''),
    md("""
## 2. Settings

The pipeline reads the data paths from environment variables. The defaults already point to the final files,
so these lines only make the paths explicit.
"""),
    code('''
import os
os.environ["TRAIN_CSV"] = "data/train.csv"
os.environ["VAL_CSV"] = "data/val.csv"
os.environ["TEST_CSV"] = "data/test_set.csv"
os.environ["MODEL_NAME"] = "Qwen/Qwen2.5-0.5B-Instruct"
print({k: os.environ[k] for k in ["TRAIN_CSV", "VAL_CSV", "TEST_CSV", "MODEL_NAME"]})
'''),
    md("""
## 3. Syntax check of the pipeline (CPU, instant)
"""),
    code("!python -m py_compile src/pipeline.py && echo OK"),
    md("""
## 4. Smoke run (about 10 minutes)

Tiny data slices, one epoch, one seed. The final stage uses a slice of validation data, not the test set.
This checks that the whole chain works before the long run.
"""),
    code("!python src/pipeline.py all --smoke"),
    md("""
## 5. Full run

Stages, in order:
- `select`: few-shot plus LoRA with rank 8 and rank 32, trained on train, scored on **val**. The better rank is saved to `results/selected_rank.json`.
- `final`: few-shot (3 seeds), LoRA (3 seeds, selected rank), QLoRA (1 seed). This is the only stage that reads the **test** set.
- `tokens`: counts tokens per language on the test text (no labels used).
- `report`: builds `results/summary.md`, the tables and the plot.

The run time has not been measured yet. Check `logs/experiments.csv` (column `train_time_s`) after the first LoRA run to estimate the total.
"""),
    code('''
import os
os.makedirs("logs", exist_ok=True)
!python src/pipeline.py all --epochs 3 --qlora-seeds 1 2>&1 | tee logs/full_run.txt
'''),
    md("## 6. Results"),
    code("!cat results/summary.md\n!cat logs/experiments.csv | head -40"),
    md("""
## 7. Save the outputs

Download `results/`, `logs/` and `runs/` (LoRA adapters) from the Output tab, or add them to your GitHub repository.
Adapters are small (a few MB each).
"""),
    code("!ls -la results logs runs | head -60"),
])

# ---------------------------------------------------------------- 03 analysis
save("03_analysis.ipynb", [
    md("""
# 3. Analysis of the LLM runs

Run after `02_llm_kaggle.ipynb`. Everything here reads files that the pipeline wrote; nothing is retrained.

Questions to answer in the report:
1. Does LoRA beat few-shot? The paired bootstrap difference must have a 95% CI above zero to claim it.
2. Is QLoRA close to LoRA? (Quality vs memory and speed.)
3. Where do the errors happen? By language and by field.
4. How often is the JSON invalid, and how often does the model invent a value?
"""),
    code('''
import pandas as pd
from pathlib import Path
import os
if os.path.exists("DL_v3"):
    os.chdir("DL_v3")
print(Path("results/summary.md").read_text(encoding="utf-8") if Path("results/summary.md").exists()
      else "results/summary.md not found: run notebook 02 first")
'''),
    code('''
runs = pd.read_csv("logs/experiments.csv", keep_default_na=False)
print(runs[["stage", "setup", "rank", "seed", "split", "status", "main_acc", "valid_json", "halluc"]].to_string())
'''),
    md("## Errors (LoRA seed 0)"),
    code('''
err = pd.read_csv("results/errors_lora_seed0.csv", keep_default_na=False)
print(len(err), "wrong complaints")
err.head(20)
'''),
    md("""
## Notes for the report

Write the answers to the questions above in `report/REPORT.md`, with the numbers from `results/summary.md`.
Do not change the selection rules after looking at the test results.
"""),
])
