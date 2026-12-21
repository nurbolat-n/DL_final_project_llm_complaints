# Reproduction note

This repository is a reproduction of the experiment first run in
<OLD_REPO_URL> (first commits dated 2026-12-20).

**Why this repository exists.** The Kaggle session that held the first final run
closed before its prediction files and LoRA adapter were saved. The logged numbers
(per-seed results, paired bootstrap CIs, experiment log) are in the output of
`notebooks/02_llm_experiments.ipynb` from the first run.

**Test set.** `data/test_set.csv` is the same file as in the first repository.
Its SHA-256 matches `data/MANIFEST.sha256`. The first commit of this file in this
repository is dated <DATE_OF_TEST_COMMIT_HERE>; in the first repository it was committed on <OLD_DATE>.

**Test-set reads.** The first run read the test set once (stage `final`). Any
new run of stage `final` in this repository is a second evaluation of the same
test set and must be reported as a reproduction, with both sets of numbers.

**Training and selection** on train and val (stage `select`, demo adapter) do not
read the test set.
