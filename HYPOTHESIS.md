# Research hypothesis

**Status and timing.** This file was written *after* the validation runs and *after* the final evaluation on the
test set had already been executed. It is therefore not a pre-registered hypothesis. The validation results shown
below were known when the hypotheses were written. The test set was not changed. The commit times are visible in
`git log`.

## Research question

Which adaptation method gives the best quality per unit of compute for classifying customer complaints written in
Kazakh, Russian or both, and returning the four JSON fields: few-shot prompting, LoRA, or LoRA with 4-bit
quantization (QLoRA)?

Scope: the hypotheses concern the four JSON fields only. The short reply in the output is not scored, so no claim is
made about its quality.

## Setup

- Model: Qwen2.5-0.5B-Instruct (main model). Qwen2.5-1.5B-Instruct was compared on validation only.
- Task output: one JSON line with four fields (product, problem_type, customer_request, language), then a short reply.
- Main metric: exact-match accuracy averaged over the four fields. An invalid JSON output scores 0 on all fields.
- Data: train 327 rows (127 real, 200 synthetic), validation 200 real rows, test 150 real rows (frozen).
- LoRA rank: chosen from {8, 32} on validation only, seed 0.
- Final evaluation protocol: one execution of the `final` stage, which runs few-shot and LoRA with seeds 0, 1, 2 and
  QLoRA with seed 0 only. Each setup is scored on the same 150 test complaints.
- Confidence intervals: paired bootstrap over the test complaints, 10,000 resamples, 95%.

## Validation results (known when the hypotheses were written)

| Setup | Validation main metric |
|---|---|
| Few-shot (4 examples), Qwen2.5-0.5B | 0.296 |
| LoRA rank 8, Qwen2.5-0.5B | 0.720 |
| LoRA rank 32, Qwen2.5-0.5B | 0.768 (selected) |
| Few-shot, Qwen2.5-1.5B | 0.350 |
| LoRA rank 8, Qwen2.5-1.5B | 0.724 |
| LoRA rank 32, Qwen2.5-1.5B | out of memory on a T4, not trained |

Because these numbers were visible, the hypotheses are informed by validation. They are written as expectations,
not as confirmed findings.

## Hypotheses

**H1 (main).** LoRA with the validation-selected rank (32) improves the mean exact match over few-shot prompting by at
least 0.05 on the test set. Comparison: LoRA mean over seeds 0, 1, 2 against few-shot mean over seeds 0, 1, 2. The
lower bound of the 95% paired-bootstrap CI of the difference is above 0.

**H2 (quantization).** QLoRA loses at most 0.03 exact match compared with LoRA on the test set, and uses less peak
GPU memory during training. Comparison: QLoRA seed 0 against LoRA seed 0, on the same 150 complaints, paired
bootstrap. This is the only seed-matched pair. The LoRA mean over three seeds is reported as context.
Training time and inference latency are reported descriptively. They are not part of H2.

**H3 (hallucination).** LoRA has a lower hallucination rate than few-shot prompting on the test set (mean over seeds
0, 1, 2 for both).

No hypothesis concerns the difference between Kazakh, Russian and mixed-language complaints. Those comparisons are
exploratory and will be reported as such.

## Decision rules

- If the H1 CI lower bound is above 0, LoRA is the recommended setup. Otherwise the claim is not supported.
- If H2 holds, QLoRA is the recommended setup when GPU memory is the constraint.
- A hypothesis that is not supported is stated as such in the report, with its CI and the reason as far as it is known.

## Definitions

**Exact match per field.** A field scores 1 if the predicted value equals the gold label, else 0. The main metric is
the mean of the four fields.

**Hallucination (rubric, as implemented in `src/metrics.py`, function `is_hallucination`).** A valid JSON output is a
hallucination if any of these holds:
1. A field contains a value outside its allowed list.
2. The product is named (not `other`) while the gold product is `other`.
3. A customer request is stated (not `other`) while the gold request is `other`.

Invalid JSON is not counted as a hallucination; it is reported separately as the valid-JSON rate.

What the rubric does not catch: under-labelling (the model says `other` when the gold label names a product or
request), wrong values inside the allowed list for the same field, and the quality of the reply. It measures
over-labelling and invalid values only.

**Normalization rules (applied to every setup).**
- Values are compared in lowercase, with surrounding spaces removed.
- product: electronics, clothing, shoes, home_appliances, food, cosmetics, furniture, other.
- problem_type: defect, wrong_item, late, general_complaint.
- customer_request: refund, replacement, compensation, status_info, other.
- language: kk, ru, mixed.
- Priority when several problem types fit: wrong_item > defect > late > general_complaint.

## Limitations that affect the claims

- The test set has 150 complaints. Confidence intervals are wide, and subgroup results are indicative only.
- The comparison is not symmetric. H1 uses 3 seeds per setup. H2 uses 1 seed for QLoRA against 1 seed for LoRA,
  so its CI reflects only one QLoRA run.
- The rank was chosen on one seed (seed 0) on validation.
- Validation and test come from partly different sources (test includes 2GIS reviews; validation does not).
- Labels were made by one annotator. A second-person check has not been done.
- The 200 synthetic training rows were written by the author, not collected from users.
- The reply text is not evaluated.
