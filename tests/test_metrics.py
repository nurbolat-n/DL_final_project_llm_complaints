"""Unit tests for the scoring rules. Run: python -m pytest tests -q   (or: python tests/test_metrics.py)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metrics import (  # noqa: E402
    bootstrap_mean, example_score, is_hallucination, paired_bootstrap, parse_output,
    score_predictions,
)

GOLD = {"product": "other", "problem_type": "defect", "customer_request": "other", "language": "ru"}


def test_parse_valid_and_case_insensitive():
    txt = '{"product": "Food", "problem_type": "late", "customer_request": "refund", "language": "KK"}\nСпасибо'
    p = parse_output(txt)
    assert p == {"product": "food", "problem_type": "late", "customer_request": "refund", "language": "kk"}


def test_parse_missing_key_is_invalid():
    assert parse_output('{"product": "food"}') is None


def test_parse_no_json_is_invalid():
    assert parse_output("Извините, не могу ответить") is None


def test_invalid_json_scores_zero():
    assert example_score(None, GOLD) == 0.0


def test_perfect_match_scores_one():
    assert example_score(dict(GOLD), GOLD) == 1.0


def test_hallucination_product_named_when_gold_other():
    pred = dict(GOLD, product="food")
    assert is_hallucination(pred, GOLD)


def test_hallucination_request_invented_when_gold_other():
    pred = dict(GOLD, customer_request="refund")
    assert is_hallucination(pred, GOLD)


def test_hallucination_value_outside_allowed_list():
    pred = dict(GOLD, problem_type="broken")
    assert is_hallucination(pred, GOLD)


def test_no_hallucination_when_gold_names_product():
    gold = dict(GOLD, product="food")
    pred = dict(gold)
    assert not is_hallucination(pred, gold)


def test_invalid_json_is_not_a_hallucination():
    assert not is_hallucination(None, GOLD)


def test_score_predictions_aggregates():
    golds = [dict(GOLD), dict(GOLD, product="food")]
    preds = [None, dict(GOLD, product="food")]
    s = score_predictions(preds, golds)
    assert s["valid_json"] == 0.5
    assert s["main_acc"] == 0.5
    assert s["example_scores"] == [0.0, 1.0]


def test_paired_bootstrap_identical_is_zero():
    d, lo, hi = paired_bootstrap([1, 0, 1, 1], [1, 0, 1, 1], n=500)
    assert d == 0.0 and lo == 0.0 and hi == 0.0


def test_bootstrap_mean_contains_mean():
    m, lo, hi = bootstrap_mean([0, 1, 1, 0, 1, 1, 0, 1], n=2000)
    assert lo <= m <= hi


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("all metric tests passed")
