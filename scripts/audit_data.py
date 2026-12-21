"""Checks the data splits before any training run.

Usage (from the repo root):
    python scripts/audit_data.py --train data/train.csv --val data/val.csv --test data/test_set.csv

Checks:
  1. required columns are present and every label is in the allowed list;
  2. no exact duplicate texts inside a split and across splits;
  3. no near-duplicates between train and test, or val and test (char 5-gram Jaccard >= 0.6);
  4. label distribution of train and val compared with test (total variation distance).
Exit code is 1 if a hard check fails. Distribution gaps are reported as warnings.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metrics import ALLOWED, FIELDS  # noqa: E402

REQUIRED = ["id", "text", "language", "product", "problem_type", "customer_request"]
NEAR_DUP_THRESHOLD = 0.6
SHIFT_WARN = 0.10  # total variation distance per field


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def char_grams(text, n=5):
    t = " ".join(text.lower().split())
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def near_duplicates(rows_a, rows_b):
    grams_b = [(char_grams(r["text"]), r["id"]) for r in rows_b]
    hits = []
    for ra in rows_a:
        ga = char_grams(ra["text"])
        for gb, idb in grams_b:
            if jaccard(ga, gb) >= NEAR_DUP_THRESHOLD:
                hits.append((ra["id"], idb))
                break
    return hits


def tvd(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys)


def dist(rows, field):
    c = Counter(r[field] for r in rows)
    n = sum(c.values()) or 1
    return {k: v / n for k, v in c.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    args = ap.parse_args()

    splits = {"train": read(args.train), "val": read(args.val), "test": read(args.test)}
    hard_fail = False

    print("== 1. schema and labels")
    for name, rows in splits.items():
        missing = [c for c in REQUIRED if c not in rows[0]]
        if missing:
            print(f"  FAIL {name}: missing columns {missing}")
            hard_fail = True
            continue
        bad = [(r["id"], f, r[f]) for r in rows for f in FIELDS if r[f] not in ALLOWED[f]]
        empty = [r["id"] for r in rows if not r["text"].strip()]
        status = "ok" if not bad and not empty else "FAIL"
        hard_fail |= status == "FAIL"
        print(f"  {status:4s} {name}: {len(rows)} rows, bad labels {len(bad)}, empty texts {len(empty)}")
        for b in bad[:5]:
            print("       bad label:", b)

    print("== 2. exact duplicates")
    all_text = Counter()
    for name, rows in splits.items():
        c = Counter(" ".join(r["text"].lower().split()) for r in rows)
        d = sum(v - 1 for v in c.values() if v > 1)
        if d:
            print(f"  FAIL {name}: {d} duplicated texts inside the split")
            hard_fail = True
        all_text.update(set(c))
    cross = [t for t, v in all_text.items() if v > 1]
    if cross:
        print(f"  FAIL {len(cross)} texts appear in more than one split")
        hard_fail = True
    else:
        print("  ok   no exact duplicates inside or across splits")

    print("== 3. near duplicates (char 5-gram Jaccard >= 0.6)")
    for a, b in [("train", "test"), ("val", "test")]:
        hits = near_duplicates(splits[a], splits[b])
        status = "FAIL" if hits else "ok"
        hard_fail |= bool(hits)
        print(f"  {status:4s} {a} vs {b}: {len(hits)} near-duplicate pairs")
        for h in hits[:5]:
            print("       ", h)

    print("== 4. label distribution vs test (total variation distance)")
    for name in ("train", "val"):
        for f in FIELDS:
            d = tvd(dist(splits[name], f), dist(splits["test"], f))
            flag = "WARN" if d > SHIFT_WARN else "ok  "
            print(f"  {flag} {name:5s} {f:18s} TVD {d:.3f}")

    print("\nRESULT:", "FAILED" if hard_fail else "passed (see warnings above)")
    sys.exit(1 if hard_fail else 0)


if __name__ == "__main__":
    main()
