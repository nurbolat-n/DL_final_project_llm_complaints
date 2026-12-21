# Kazakh / Russian complaints: few-shot vs LoRA vs QLoRA

Four labels (product, problem_type, customer_request, language) and a short polite reply for complaints
written in Kazakh, Russian or both. Model: Qwen2.5-0.5B-Instruct. Research question and hypotheses: `HYPOTHESIS.md`.

## Notebooks (run in this order)
1. `notebooks/01_project_and_data.ipynb`: data audit, checksum of the frozen test set, unit tests, classical baselines (CPU).
2. `notebooks/02_llm_experiments.ipynb`: smoke run, rank selection on validation, final run on test (Kaggle, Tesla T4). Saved with outputs.
   Do not re-run the `final` stage: it reads the test set.
3. `notebooks/03_analysis.ipynb`: reads saved results, trains nothing.

## What is where
- `docs/DATASET.md`: data, sources, known problems. `docs/LABELING.md`: labelling rules. `docs/DATA_SOURCES.md`: licences.
- `data/`: `train.csv` (327), `val.csv` (200), `test_set.csv` (150, frozen), `MANIFEST.sha256`, `sources/` (raw pools).
- `src/`: `pipeline.py` (all LLM stages), `metrics.py` (scoring, bootstrap, hallucination rule), `baselines.py`.
- `results/`: `baselines.md` (classical baselines); `results/run_kaggle/` (main table, errors, selected rank).
- `logs/`: `experiments.csv` (one row per run, incl. failed), `final_run.txt`, `select_run.txt`, `env.txt` (library versions).
- `predictions/`: test predictions for every number in the report (`fewshot_seed*.csv`, `lora_seed*.csv`, `qlora_seed0.csv`).
- `experiments_1p5b_rejected/`: Qwen2.5-1.5B validation run (rank 32 ran out of memory on the T4).
- `report/REPORT.md`: report text.

## Run
```
pip install -r requirements.txt
python scripts/audit_data.py --train data/train.csv --val data/val.csv --test data/test_set.csv
python -m pytest -q tests
python src/baselines.py --train data/train.csv --test data/test_set.csv --out results/baselines.md
python src/pipeline.py all --smoke      # short check, about 10 minutes on a T4
python src/pipeline.py select           # rank choice on validation (rank 8 vs 32)
python src/pipeline.py final            # test set, read once
python src/pipeline.py report           # builds results/summary.md from saved predictions
```

## Demo (one command)
Adapter weights (LoRA rank 32, seed 0): https://drive.google.com/drive/folders/1jI9zxe3HFUHgAv9eY8WS579cmjcu3SZN?usp=drive_link (Google Drive folder). Put the folder in `runs/lora_r32_seed0/`, then:
```
python src/pipeline.py demo --adapter runs/lora_r32_seed0 --text "Заказ не пришёл"
```

## Rules
- The test set is read once, in the `final` stage. Check: `sha256sum -c data/MANIFEST.sha256`.
- The LoRA rank is chosen on validation only.
- Results are reported as they come out.
