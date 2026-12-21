"""Classical reference models that need no GPU.

They answer one question: how far does a model without an LLM get on the same splits?

    python src/baselines.py --train data/train.csv --test data/test_set.csv --out results/baselines.md

Models:
  - majority: most frequent train label for each field;
  - tfidf_lr: char 2-5 + word 1-2 TF-IDF with one logistic regression per field.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import ALLOWED, FIELDS, bootstrap_mean, score_predictions  # noqa: E402


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def majority_predict(train, test):
    maj = {k: max(ALLOWED[k], key=lambda v: sum(r[k] == v for r in train)) for k in FIELDS}
    return [dict(maj) for _ in test], maj


def tfidf_predict(train, test, seed=0):
    vec = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
    )
    X_tr = vec.fit_transform([r["text"] for r in train])
    X_te = vec.transform([r["text"] for r in test])
    cols = {}
    for k in FIELDS:
        y = [r[k] for r in train]
        if len(set(y)) == 1:
            cols[k] = [y[0]] * len(test)
            continue
        clf = LogisticRegression(max_iter=2000, C=5.0, random_state=seed).fit(X_tr, y)
        cols[k] = list(clf.predict(X_te))
    return [{k: cols[k][i] for k in FIELDS} for i in range(len(test))]


def report_line(name, s):
    m, lo, hi = bootstrap_mean(s["example_scores"])
    return (f"| {name} | {m:.3f} | [{lo:.3f}, {hi:.3f}] | {s['halluc']:.3f} | "
            + " | ".join(f"{s['per_field'][k]:.3f}" for k in FIELDS) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="results/baselines.md")
    args = ap.parse_args()

    train, test = read(args.train), read(args.test)
    golds = [{k: r[k] for k in FIELDS} for r in test]

    maj_preds, maj = majority_predict(train, test)
    tfidf_preds = tfidf_predict(train, test)
    rows = [
        report_line("majority (train)", score_predictions(maj_preds, golds)),
        report_line("TF-IDF + logistic regression", score_predictions(tfidf_preds, golds)),
    ]
    header = ("| model | main metric | 95% CI (bootstrap) | hallucination | product | problem_type "
              "| customer_request | language |\n|---|---|---|---|---|---|---|---|")
    text = (f"# Classical baselines (no LLM)\n\nTrained on: {args.train} (n={len(train)}). "
            f"Scored on: {args.test} (n={len(test)}).\n\n"
            f"Majority labels from train: {maj}\n\n" + header + "\n" + "\n".join(rows) + "\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
