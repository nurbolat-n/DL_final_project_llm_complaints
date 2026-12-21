# Labeling rules

These are the rules used for the real test set (`data/test_set.csv`). Every other split
(val, train) must follow the same rules. When a rule is changed, the test set is not
relabeled; the change is recorded here with its date.

## Test set (real complaints)

150 real customer complaints, collected and labeled by hand by the author in December 2026.
Committed to the repository before any model was trained, and never changed afterwards.

| Source | Complaints |
|---|---|
| Kaspi.kz (product reviews) | 112 |
| 2GIS (reviews of shops and restaurants) | 28 |
| Wildberries (product reviews) | 10 |

Languages: Russian 93, Kazakh 48, mixed 9.

How the data was collected:
- Complaints were copied manually from public pages (no scraping), respecting each site's terms of use.
- Only the original text of each complaint is kept. Texts were not rewritten to fit a label.
- Personal data (names, phone numbers, addresses, order numbers) was removed or replaced with placeholders such as [ИМЯ].
- Duplicates were removed.
- The test set contains no synthetic data and nothing from the training sources.

## Labels

Each complaint has four labels. All values are lowercase English labels.

| Field | Allowed values |
|---|---|
| language | kk, ru, mixed |
| problem_type | defect, wrong_item, late, general_complaint |
| product | electronics, clothing, shoes, home_appliances, food, cosmetics, furniture, other |
| customer_request | refund, replacement, compensation, status_info, other |

### problem_type

If several values fit, take the first one in this order: **wrong_item > defect > late > general_complaint**.

- **defect**: the item is broken, does not turn on / connect / charge, stopped working, is torn,
  dirty, used or spoiled, has a foreign object (hair, fly), or has missing or mismatched parts.
  Also used when the text says the item "works incorrectly".
- **wrong_item**: the customer got something different from what was ordered (different product,
  colour, size, model) or different from the photo or description.
- **late**: delivery was late or the item did not arrive.
- **general_complaint**: the customer is unhappy but names no concrete incident: "bad quality",
  "did not like", price, taste, rude staff, weak effect (does not foam, weak sound), general
  remarks about durability.

### language

`mixed` means at least two consecutive words in the second language appear in the text.
Product and store names do not count.

### product

Labeled only from the complaint text. If the text does not say what the product is, the label is `other`.

### customer_request

Labeled only if the request is written in the text. Most real complaints contain no request
(134 of 150 in the test set), so the label is `other`.

## Ambiguous cases

- A concrete failure of this item (stone fell out after second wear) is `defect`; a general
  remark about durability ("breaks easily") is `general_complaint`.
- A customer who only says "I thought it was metal" has made an assumption, not found a mismatch
  with the listing: `general_complaint`.
- A text that says a refund is impossible (not requested) has request `other`.
- Several problems in one complaint: the priority order above decides.
- Not matching the photo or description counts as `wrong_item`.

## Open questions (not yet decided)

- Resolved: the word "отказ" (refusal of the goods or order) counts as a written refund request, so `customer_request = refund`. Decided by the test-set author.
- Size complaints: "маломерит" (runs small) is `general_complaint`; a size different from the listed size is `wrong_item`.

## Process

1. Labels are first drafted, then reviewed and corrected by a second person.
2. Agreement is measured on a shared sample of 50 rows before a split is accepted.
3. A rule change is written here before any split is relabeled.
