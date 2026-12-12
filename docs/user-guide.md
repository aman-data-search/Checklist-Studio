# User Guide

How to audit your own text classifier with CheckList Studio, end to end.

## 1. Start the app

```bash
git clone https://github.com/aman-data-search/Checklist-Studio.git
cd Checklist-Studio
python run.py
```

First run installs everything into `.venv`; your browser opens at
http://localhost:8501. API documentation lives at http://localhost:8000/docs.

## 2. Generate a stress suite (Tab 1)

1. **Load sentences.** Either drop in your own CSV or click a built-in sample
   dataset (airline, restaurant, or product reviews).
   - Required column: `text`
   - Optional column: `expected_label` (`POSITIVE`/`NEGATIVE`, also accepts
     `0/1`, `LABEL_0/LABEL_1`, `pos/neg`)
   - Empty and duplicate rows are quarantined and reported, not silently
     dropped. Labels matter: the Sentiment Override (DIR) trap only runs on
     rows with a POSITIVE/NEGATIVE label, because it must know which polarity
     to contradict.
2. **Pick language traps.** Select one or more of the five capabilities
   (noise, name/city fairness, contradictory ending, negation, past vs.
   present).
3. **Generate & export.** Preview the original/mutated pairs, check the suite
   mix, then download `stress_test_suite.csv`. The same input always produces
   the same suite (seeded generation).

## 3. Run your model locally (Stage 2)

Your model never leaves your machine.

**Model in your own code?** Use the standalone template
`inference/score_with_your_model.py`. Open it, edit the `predict_proba()`
function so it calls your model (the file header shows scikit-learn, PyTorch
and API examples), then run it on the suite you downloaded from Tab 1:

```bash
python inference/score_with_your_model.py -i stress_test_suite.csv -o evaluated_suite.csv
```

That produces the `evaluated_suite.csv` for Tab 2. The template is
self-contained (only pandas), so you can copy it next to your model code.

**Ready-made backends**, from the repository root:

```bash
# Bundled TF-IDF + Logistic Regression baseline
python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv

# Your own scikit-learn pipeline (must support predict_proba)
python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv --model my_pipe.joblib

# Hugging Face model (pip install transformers torch first)
python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv --backend hf --model distilbert-base-uncased-finetuned-sst-2-english
```

Whichever route you take, the output contract is the same — see
[csv-contracts.md](csv-contracts.md).
`orig_conf`/`mutated_conf` are the probabilities of the predicted labels;
`mutated_conf_on_orig_pred` (probability of the original label on the mutated
text) is optional but makes the DIR rule exact.

## 4. Diagnose failures (Tab 2)

1. Upload one `evaluated_suite.csv` per model (select several files to
   compare up to 12 models), or one file with a `model` column. No file handy?
   Load the **pre-evaluated demo audit** to explore immediately.
2. Read the **leaderboard**: overall pass rate against adjustable targets
   (default 80% overall, 70% per capability), weakest capabilities, verdict.
3. Inspect the **KPI strip** (total tests, pass rate, critical flips, mean
   confidence shift), the **capability × test-type heatmap**, and the
   **failure taxonomy** breakdown.
4. Use the **diff inspector** to filter by capability, status, or failure
   mode and read the exact before/after pairs with confidence bars and a
   diagnostic note per failure.
5. Download the **evaluation report** (HTML, print-to-PDF friendly), the
   model summary CSV, or the filtered diagnostic CSV.

## Interpreting results

- **Hard Label Flips** on noise/NER tests mean brittle or biased behaviour:
  harmless edits should never change a prediction.
- **Confidence Collapse** means the label survived but certainty did not —
  a calibration warning.
- **Shortcut Anchoring** means the model latches onto early keywords and
  ignores a contradicting ending.
- **Syntactic/Scope Failures** on negation/temporal templates mean shallow
  keyword matching instead of compositional understanding.
- Capabilities with very few pairs are indicative only; the report flags
  them. Overall pass rate is a diagnostic, not a deployment guarantee.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Backend is not reachable" in Tab 1 | Start via `python run.py`, or set `CHECKLIST_BACKEND=local` for in-process generation |
| spaCy model error on NER tests | `python -m spacy download en_core_web_sm` (run.py installs it automatically) |
| Tab 2 rejects an evaluated CSV | Check the schema in [csv-contracts.md](csv-contracts.md); prediction/confidence columns must be filled (run Stage 2 first) |
| MFT rows rejected | Every MFT row needs a non-empty `expected_label` |
