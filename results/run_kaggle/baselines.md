# Classical baselines (no LLM)

Trained on: data/train.csv (n=327). Scored on: data/test_set.csv (n=150).

Majority labels from train: {'product': 'other', 'problem_type': 'defect', 'customer_request': 'other', 'language': 'ru'}

| model | main metric | 95% CI (bootstrap) | hallucination | product | problem_type | customer_request | language |
|---|---|---|---|---|---|---|---|
| majority (train) | 0.563 | [0.528, 0.598] | 0.000 | 0.327 | 0.413 | 0.893 | 0.620 |
| TF-IDF + logistic regression | 0.688 | [0.655, 0.722] | 0.013 | 0.360 | 0.587 | 0.893 | 0.913 |
