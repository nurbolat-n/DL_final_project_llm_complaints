# Dataset

Task: customer complaints written in Kazakh (kk), Russian (ru) or a mix of both (mixed).
For each complaint the model returns four labels and a short polite reply.

## Label schema

| Field | Allowed values |
|---|---|
| product | electronics, clothing, shoes, home_appliances, food, cosmetics, furniture, other |
| problem_type | defect, wrong_item, late, general_complaint |
| customer_request | refund, replacement, compensation, status_info, other |
| language | kk, ru, mixed |

Priority when several problem types fit: wrong_item > defect > late > general_complaint.
Full rules: `docs/LABELING.md`.

## Files

| File | Rows | What it is | Used for |
|---|---|---|---|
| `data/test_set.csv` | 150 | Real complaints, collected and labelled by the author. Frozen. | Final evaluation only |
| `data/val.csv` | 200 | Real complaints, mixed sources (see below) | Choosing the LoRA rank |
| `data/train.csv` | 327 | 127 real complaints + 200 synthetic complaints | Training |
| `data/sources/real_clean.csv` | 276 | Cleaned real pool: 89 KazSAnDRA + 187 Wildberries | Source for val and train |
| `data/sources/kz2_candidates_after_cleaning.csv` | 216 | KazSAnDRA candidates after cleaning, before labelling | Source for val and train |
| `data/sources/mixed_kaspi_labeled.csv` | 34 | Mixed-language Kaspi.kz reviews, hand-collected and labelled | Source for val and train |
| `data/sources/late_collected.csv` | 12 | Delivery-delay complaints, hand-collected from Kaspi.kz | Source for val and train |
| `data/sources/train_generated.csv` | 200 | Synthetic complaints (written by the assistant, revised 2026-12-20) | Training only |
| `data/MANIFEST.sha256` | - | Checksum of the test file | Checks that the test set did not change |

## Where the real data comes from

1. **Test set (`test_set.csv`)**: 150 complaints copied by hand from public pages.
   Kaspi.kz product reviews 112, 2GIS reviews of shops and restaurants 28, Wildberries product reviews 10.
   Languages: ru 93, kk 48, mixed 9. Only the original text is kept. Personal data is replaced with placeholders.
   The test set is never used for training or selection.

2. **KazSAnDRA** (`issai/kazsandra`, Kazakh-Russian app and market reviews, Yeshpanov & Varol, LREC-COLING 2024).
   The `full/full.csv` file has columns custom_id, text, text_cleaned, label, domain. We used only the `market` domain
   and only negative reviews (label 1 or 2). After cleaning (see below) and hand labelling, the pool gave 89 rows in
   `real_clean.csv` and 212 labelled candidates. Val uses 54 kk + 3 mixed; train uses 45 kk + 2 mixed.
   **Licence check needed before publishing**: the GitHub page and arXiv say CC BY 4.0, the LREC-COLING proceedings say
   CC BY-NC 4.0, and the Hugging Face card describes a gated non-commercial research licence. The user must read the card and
   confirm. The dataset is not redistributed in this repository beyond the rows listed above.

3. **Wildberries reviews** (`nyuuzyou/wb-feedbacks`, listed as CC0 1.0). 187 Russian reviews were taken and labelled by hand.
   Val uses 120, train uses 67. These are all Russian and come from one marketplace.

4. **Kaspi.kz hand-collected** (author's own collection). 34 mixed reviews, labelled. 12 delivery-delay complaints
   (6 kk, 6 mixed). Val has 23 Kaspi rows (17 mixed + 6 kk late) and train has 13 mixed.

5. **Synthetic (200 rows)**. Written by the assistant, not collected from users. Revised on 2026-12-20 to be longer
   (mean 20.5 words, real rows about 15) and more natural. Labels were set when each row was written.
   Languages: ru 148, kk 43, mixed 9. Product `other` is 52 of 200.

## Cleaning steps for KazSAnDRA candidates

Script: `scripts/clean_kz_candidates.py`. Removed: the `mapping` domain (places), texts about places or institutions,
staff/service/language-policy texts, profanity, mostly positive texts, duplicates of the existing pool, and Russian-only texts.
Phone numbers, names and dates were replaced with [ТЕЛЕФОН], [ИМЯ], [ДАТА]. 600 candidates in, 216 kept.
A reviewer's note: in an earlier pass, places were not removed completely. That was fixed.

## Splits (see `scripts/build_final.py`)

| Split | Rows | ru | kk | mixed | problem_type (defect / general / wrong_item / late) |
|---|---|---|---|---|---|
| train | 327 | 215 | 88 | 24 | 146 / 91 / 60 / 30 |
| val | 200 | 120 | 60 | 20 | 76 / 82 / 26 / 16 |
| test | 150 | 93 | 48 | 9 | 62 / 50 / 28 / 10 |

Train = 127 real + 200 synthetic. Val = 200 real. Test = 150 real.

## Known problems (not fixed, must be stated in the report)

- **Product `other` is over-represented in val**: 99 of 200 (50%) against 49 of 150 (33%) in test. Distribution check: TVD 0.25.
  Train is at TVD 0.12.
- **Late complaints are rare in train**: real train has 1 late row; the 30 in train come from synthetic rows.
- **customer_request is mostly `other`** (about 90% in test). Refund, replacement and compensation are rare.
- **Real rows have no reply text.** The replies are polite templates (one per language), added by the assistant.
  The reply is not scored, so this only affects the format the model learns to write.
- **Labels are by one person.** A second annotator has not checked them yet. Recommended: check 30-50 val rows.
- **Synthetic rows are not real complaints.** They are included in train only. Their effect is tested by comparing runs
  with and without them (not yet done).
- **2GIS reviews (28 in test) are about shops and restaurants.** They are in the test set only. No such rows are in train or val.
