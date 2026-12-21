"""Pulls a random sample of negative open reviews into a CSV for labelling.

Two input modes:

1. Hugging Face dataset (run inside a Kaggle notebook with Internet = On):
     python scripts/fetch_open_reviews.py --dataset nyuuzyou/wb-feedbacks --out candidates_wb.csv --n 300

2. A local CSV (for example full.csv from KazSAnDRA, downloaded after accepting its terms):
     python scripts/fetch_open_reviews.py --csv full.csv --domain-col domain --domains Market,Mapping \
         --label-col label --negative-labels 0 --out candidates_kz.csv --n 200

The script does not label anything. It writes the raw text with the source, domain and label, so
the labels can be assigned by docs/LABELING.md.

Negative selection:
- rating field (nyuuzyou/wb-feedbacks, productValuation): keep rows with rating 1 or 2;
- label field (KazSAnDRA): keep rows whose label is in --negative-labels. Before filtering, the
  script prints the label counts and domain counts, so the choice can be checked. KazSAnDRA's card
  does not say whether `label` in full.csv is polarity (0 = negative) or score (0..4 = 1..5 stars).
  If it is the score, use --negative-labels 0,1.

Rows with text shorter than 20 characters, exact duplicates and texts with phone-like numbers are dropped.
Personal data (names, order numbers) is not removed here; remove it before labelling.
"""
import argparse
import csv
import re
from collections import Counter

RATING_FIELDS = ["productValuation", "rating", "stars", "score"]
TEXT_FIELDS = ["text", "review", "comment", "body", "content"]
PHONE = re.compile(r"\+?\d[\d\s()\-]{8,}\d")
KZ_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


def lang_guess(text):
    """Rough guess: 'kk' if a Kazakh-only Cyrillic letter is present, 'mixed' if Cyrillic and Latin
    letters both appear, otherwise 'other'. Heuristic only: labels still come from LABELING.md."""
    if any(ch in KZ_LETTERS for ch in text):
        return "kk"
    has_cyr = any("\u0400" <= ch <= "\u04FF" for ch in text)
    has_lat = any(ch.isascii() and ch.isalpha() for ch in text)
    if has_cyr and has_lat:
        return "mixed"
    return "other"


def pick(row, names):
    for n in names:
        if n in row and row[n] not in (None, ""):
            return row[n]
    return None


def is_negative(row, args):
    """True if the row is a negative review under the chosen mode."""
    if args.label_col:
        return str(row.get(args.label_col, "")).strip() in args.negative_labels
    rating = pick(row, RATING_FIELDS)
    try:
        return rating is not None and float(rating) <= 2
    except (TypeError, ValueError):
        return False


def iter_rows(args):
    if args.csv:
        with open(args.csv, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                yield row
    else:
        from datasets import load_dataset  # available in Kaggle notebooks
        ds = load_dataset(args.dataset, split=args.split, streaming=True, data_files=args.data_files)
        ds = ds.shuffle(seed=args.seed, buffer_size=args.buffer)
        for row in ds:
            yield row


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="Hugging Face dataset id")
    src.add_argument("--csv", help="local CSV file")
    ap.add_argument("--split", default="train")
    ap.add_argument("--data-files", default=None, help="e.g. full.csv for KazSAnDRA")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--buffer", type=int, default=20000)
    ap.add_argument("--label-col", default=None, help="column with polarity or score (KazSAnDRA: label)")
    ap.add_argument("--negative-labels", default="0", help="comma list of label values that count as negative")
    ap.add_argument("--domain-col", default="domain")
    ap.add_argument("--domains", default="", help="comma list of domains to keep; empty = all")
    ap.add_argument("--lang", default="any", choices=["any", "kk_or_mixed"],
                    help="kk_or_mixed keeps only texts with Kazakh letters or mixed Cyrillic/Latin script")
    args = ap.parse_args()
    args.negative_labels = {x.strip() for x in args.negative_labels.split(",") if x.strip()}
    keep_domains = {d.strip().lower() for d in args.domains.split(",") if d.strip()}

    # first pass: counts, so the label and domain choice is visible in the log
    rows_seen = 0
    label_counts, domain_counts, lang_counts = Counter(), Counter(), Counter()
    candidates = []
    seen_text = set()
    for row in iter_rows(args):
        rows_seen += 1
        if args.label_col:
            label_counts[str(row.get(args.label_col, ""))] += 1
        if args.domain_col in row:
            domain_counts[str(row[args.domain_col])] += 1
        if keep_domains and str(row.get(args.domain_col, "")).lower() not in keep_domains:
            continue
        text = pick(row, TEXT_FIELDS)
        if not text:
            continue
        text = " ".join(str(text).split())
        if len(text) < 20 or text in seen_text or PHONE.search(text):
            continue
        if not is_negative(row, args):
            continue
        guess = lang_guess(text)
        if args.lang == "kk_or_mixed" and guess not in ("kk", "mixed"):
            continue
        lang_counts[guess] += 1
        seen_text.add(text)
        candidates.append({"id": f"c{len(candidates):05d}", "text": text,
                           "source": args.dataset or args.csv,
                           "domain": row.get(args.domain_col, ""),
                           "label": row.get(args.label_col, "") if args.label_col else pick(row, RATING_FIELDS) or "",
                           "lang_guess": guess,
                           "language": "", "product": "", "problem_type": "",
                           "customer_request": "", "annotator": "", "notes": ""})
        if len(candidates) >= args.n * 20:  # enough material to sample from
            break

    print(f"rows read: {rows_seen}")
    if label_counts:
        print("label counts:", dict(label_counts.most_common()))
    if domain_counts:
        print("domain counts:", dict(domain_counts.most_common()))
    print(f"negative candidates after filters: {len(candidates)}")
    if lang_counts:
        print("lang_guess counts (kept):", dict(lang_counts))

    import random
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    kept = candidates[:args.n]
    for i, r in enumerate(kept):
        r["id"] = f"c{i:04d}"

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        fields = list(kept[0].keys()) if kept else ["id", "text"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    print(f"wrote {len(kept)} candidate rows to {args.out}")


if __name__ == "__main__":
    main()
