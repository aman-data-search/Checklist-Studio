# CSV Contracts

The three pipeline stages communicate only through these CSV schemas. Column
names are exact and case-sensitive.

## Input dataset (Stage 1 upload)

| Column | Required | Notes |
|---|---|---|
| `text` | yes | One sentence/review per row. Empty and duplicate rows are quarantined. |
| `expected_label` | no | `POSITIVE`/`NEGATIVE`; `0/1`, `LABEL_0/LABEL_1`, `pos/neg` are canonicalized. Other labels pass through upper-cased. DIR tests are generated only for POSITIVE/NEGATIVE rows. |

Extra columns are ignored. Encoding must be UTF-8 (BOM accepted).

## `stress_test_suite.csv` (Stage 1 output, 11 columns)

| # | Column | Content |
|---|---|---|
| 1 | `test_id` | `TEST_0001`, `TEST_0002`, … unique within the suite |
| 2 | `orig_text` | Original sentence (for MFT rows, the template sentence) |
| 3 | `mutated_text` | Perturbed sentence (identical to `orig_text` for MFT rows) |
| 4 | `capability` | `noise_robustness` \| `ner_fairness` \| `sentiment_override` \| `negation_handling` \| `temporal_shift` |
| 5 | `test_type` | `INV` \| `DIR` \| `MFT` |
| 6 | `expected_behavior` | `INV: mutated_pred == orig_pred` \| `DIR: target_conf_drop >= 0.25 or label_flip` \| `MFT: mutated_pred == {label}` |
| 7 | `expected_label` | Original label (INV/DIR, may be empty if input was unlabeled); known answer (MFT, always POSITIVE/NEGATIVE) |
| 8 | `orig_pred` | Empty — filled in Stage 2 |
| 9 | `orig_conf` | Empty — filled in Stage 2 |
| 10 | `mutated_pred` | Empty — filled in Stage 2 |
| 11 | `mutated_conf` | Empty — filled in Stage 2 |

Row counts: noise ≤ N, NER ≤ N (only rows containing a PERSON/GPE entity),
override = number of POSITIVE/NEGATIVE-labeled rows, each MFT capability =
40 fixed balanced templates (20 POSITIVE + 20 NEGATIVE).

Capability → test type mapping is fixed: noise/NER = INV, override = DIR,
negation/temporal = MFT.

## `evaluated_suite.csv` (Stage 2 output / Stage 3 input, 12 columns)

The 11 suite columns with prediction slots filled, plus one optional column:

| # | Column | Content |
|---|---|---|
| 8 | `orig_pred` | Predicted label for `orig_text`, canonicalized (`NEGATIVE`/`POSITIVE` for binary) |
| 9 | `orig_conf` | Probability of `orig_pred`, in [0, 1] |
| 10 | `mutated_pred` | Predicted label for `mutated_text` |
| 11 | `mutated_conf` | Probability of `mutated_pred`, in [0, 1] |
| 12 | `mutated_conf_on_orig_pred` | **Optional.** Probability of the *original* predicted label on `mutated_text`. When present, the DIR rule measures the true original-class drop `orig_conf - mutated_conf_on_orig_pred`; when absent, the evaluator falls back to the same-label confidence difference. |

Evaluator validation rules:

- Required columns: everything except `expected_behavior` (optional) and
  `mutated_conf_on_orig_pred` (optional). Extra columns are preserved.
- Confidences must be numeric and within [0, 1]; a completely empty
  confidence column is rejected as an un-evaluated Stage 1 suite.
- `test_type` must be INV, DIR, or MFT (case-insensitive on input).
- Prediction/expected labels are canonicalized (`LABEL_1` ≡ `POSITIVE`, …),
  so mixed conventions never register as flips.
- `expected_label` is required on every MFT row, optional elsewhere.
- Legacy capability ids are normalized: `robustness_noise` →
  `noise_robustness`, `entity_fairness` → `ner_fairness`, `negation` →
  `negation_handling`.
- An optional `model`/`model_name` column lets one file carry several models
  into Tab 2.

## Pass/fail rules (Stage 3)

| Type | Pass condition | Failure mode otherwise |
|---|---|---|
| INV | Same label, and not (orig_conf ≥ 0.80 and mutated_conf < 0.60) | Hard Label Flip / Confidence Collapse |
| DIR | Label flips, or original-class confidence drop ≥ 0.25 | Shortcut / Keyword Anchoring (severe if drop < 0.10) |
| MFT | `mutated_pred == expected_label` | Syntactic / Scope Failure |

## API contracts

`POST /generate-suite` — multipart form: `file` (input CSV),
`selected_tests` (JSON list of capability keys). Returns JSON:
`{suite_csv, clean_count, quarantined_count, test_count, quarantine,
quarantined_rows}` where quarantine items are
`{row_number, reason, raw_data}`.

`POST /evaluate-suite` — multipart form: `file` (evaluated CSV). Returns
JSON: `{kpis, heatmap, failure_breakdown, results}`. Validation failures
return HTTP 400 with a `detail` message.

`GET /health` — `{status: "ok", service, capabilities}`.
