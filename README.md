# Kazakh / Russian complaints: few-shot vs LoRA vs QLoRA (v3)

Four labels (product, problem_type, customer_request, language) and a short polite reply for complaints
written in Kazakh, Russian or both. Model: Qwen2.5-0.5B-Instruct.

Start with `notebooks/00_project.ipynb`. It lists the other notebooks in order.

## What is where
- `docs/DATASET.md`: what the data is, where it came from, what each file contains, known problems
- `docs/LABELING.md`: label rules (the test set was labelled with these)
- `docs/DATA_SOURCES.md`: source licences and origin
- `data/`: `train.csv` (327), `val.csv` (200), `test_set.csv` (150, frozen), `sources/` (raw pools)
- `src/`: `metrics.py`, `baselines.py`, `pipeline.py`
- `results/`: baselines (`baselines.md`) and, after the runs, LLM results
- `report/REPORT.md`: report template, filled after the runs

## Run locally (CPU, no GPU)
```
pip install -r requirements.txt
python scripts/audit_data.py --train data/train.csv --val data/val.csv --test data/test_set.csv
python -m pytest -q tests
python src/baselines.py --train data/train.csv --test data/test_set.csv --out results/baselines.md
```

## Run the LLM experiments (GPU, Kaggle)
See `notebooks/02_llm_kaggle.ipynb`. Short version:
```
python src/pipeline.py all --smoke     # 10-minute check
python src/pipeline.py all             # full run: select rank on val, final on test, report
```

## Rules
- The test set is read once, in the `final` stage. Checksum: `sha256sum -c data/MANIFEST.sha256`.
- The LoRA rank is chosen on val only. Main comparison: 3 seeds, paired bootstrap.
- Results are reported as they come out. No tuning against the test set.
