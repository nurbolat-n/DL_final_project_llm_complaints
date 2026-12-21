# Reproduction note

This repository re-creates the experiment first run in
https://github.com/nurbolat-n/DL_final_comlaints_llm (first commits dated 2026-12-20).

**Why this repository exists.** The first run was completed on Kaggle, but the session
closed before the prediction files and the LoRA adapter were saved. Only the logged output
of `notebooks/02_llm_experiments.ipynb` (per-seed results, paired bootstrap CIs, experiment
log) survived. This repository re-creates the missing files with the same code, so that
every reported number can be recomputed from saved predictions, and a trained adapter is
available for the demo.

**What is unchanged.** The model (Qwen2.5-0.5B-Instruct), the LoRA rank (32, chosen on the
validation set before the first test run), the seeds, the code (`src/`) and all data files are
identical to the first run. No decision was made from test results at any point.

**Test set.** `data/test_set.csv` is the same file as in the first repository. Its SHA-256 matches
`data/MANIFEST.sha256`. It was first committed in the first repository on 2026-12-20, and in
this repository on 2026-12-21 (about 1 AM).

**Test-set reads.** The first run read the test set once (stage `final`). The second run of
stage `final` in this repository only regenerates the lost files. Both sets of numbers are
reported, and the report states which numbers come from which run. Written permission from the
instructor: <link or date of your Teams message>.

**Training and selection** on train and val (stage `select`, demo adapter) do not read the
test set.
