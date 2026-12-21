"""Scoring rules shared by the LLM pipeline, the classical baseline and the tests.

No torch import here, so the rules can be checked on any machine.
"""
import json
import re

import numpy as np

FIELDS = ["product", "problem_type", "customer_request", "language"]
ALLOWED = {
    "product": ["electronics", "clothing", "shoes", "home_appliances", "food",
                "cosmetics", "furniture", "other"],
    "problem_type": ["defect", "wrong_item", "late", "general_complaint"],
    "customer_request": ["refund", "replacement", "compensation", "status_info", "other"],
    "language": ["kk", "ru", "mixed"],
}


def parse_output(text):
    """Return a dict with the four fields, or None if the JSON is invalid.

    The first JSON object in the text is used. Values are lower-cased and stripped
    so that 'Refund' and 'refund' count the same way.
    """
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict) or any(k not in obj for k in FIELDS):
        return None
    return {k: str(obj[k]).strip().lower() for k in FIELDS}


def field_scores(pred, gold):
    """Exact-match per field. An invalid JSON scores 0 on all four fields."""
    if pred is None:
        return [0, 0, 0, 0]
    return [int(pred[k] == gold[k]) for k in FIELDS]


def example_score(pred, gold):
    """Main metric for one complaint: mean of the four field matches."""
    return sum(field_scores(pred, gold)) / len(FIELDS)


def is_hallucination(pred, gold):
    """Rubric from the project brief.

    A valid answer counts as a hallucination if it
    (a) uses a value outside the allowed list, or
    (b) names a product although the gold product is 'other', or
    (c) invents a customer request although the gold request is 'other'.
    Invalid JSON is not counted here; it is reported through valid_json.
    """
    if pred is None:
        return False
    if any(pred[k] not in ALLOWED[k] for k in FIELDS):
        return True
    if pred["product"] != "other" and gold["product"] == "other":
        return True
    if pred["customer_request"] != "other" and gold["customer_request"] == "other":
        return True
    return False


def paired_bootstrap(a, b, n=10000, seed=0):
    """Mean difference a - b with a 95% CI. The same examples are resampled for both."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float((a - b).mean()), float(lo), float(hi)


def bootstrap_mean(a, n=10000, seed=0):
    """Mean with a 95% bootstrap CI."""
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    m = a[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(a.mean()), float(lo), float(hi)


def score_predictions(preds, golds):
    """preds, golds: lists of dicts (preds may contain None for invalid JSON).

    Returns per-example main scores plus the aggregate numbers used in the report.
    """
    ex = [example_score(p, g) for p, g in zip(preds, golds)]
    halluc = [int(is_hallucination(p, g)) for p, g in zip(preds, golds)]
    valid = [int(p is not None) for p in preds]
    per_field = {
        k: float(np.mean([int(p is not None and p[k] == g[k]) for p, g in zip(preds, golds)]))
        for k in FIELDS
    }
    return {
        "main_acc": float(np.mean(ex)),
        "valid_json": float(np.mean(valid)),
        "halluc": float(np.mean(halluc)),
        "per_field": per_field,
        "example_scores": ex,
    }
