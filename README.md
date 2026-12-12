# CheckList Studio

**An automated stress-testing & quality-assurance web app for NLP text classifiers.**

A classifier can score 90%+ accuracy and still flip its prediction over a single typo, a swapped name or city, a negated phrase, or a contradictory final clause. CheckList Studio finds those blind spots. It adapts the CheckList behavioral-testing methodology (Ribeiro et al., 2020) into a model-agnostic, three-stage workflow: generate linguistic stress tests, run your model **locally** (weights never leave your machine), then diagnose exactly where and how it breaks.

## About

CheckList Studio is a behavioral stress-testing and quality-assurance web app for
NLP text classifiers. Standard accuracy and F1 scores hide systematic blind spots:
a model can look excellent on a held-out test set and still flip its prediction
over a typo, change its answer when a person's name or city is swapped, misread a
negation, or ignore a contradictory final clause. CheckList Studio turns the
CheckList methodology (Ribeiro et al., ACL 2020) into a practical, browser-based
audit that any student or practitioner can run in minutes.

**What it does**

- Generates deterministic linguistic stress tests across five capabilities —
  robustness to noise, named-entity fairness, sentiment override, negation
  handling and temporal shift — using Invariance (INV), Directional Expectation
  (DIR) and Minimum Functionality (MFT) test types.
- Keeps your model private: inference runs on your own machine through a
  standalone template file (`inference/score_with_your_model.py`) or the bundled
  baselines. Only plain-text CSV files move between stages; weights are never
  uploaded.
- Diagnoses failures instead of just counting them: every broken pair is
  classified as a Hard Label Flip, Confidence Collapse, Shortcut / Keyword
  Anchoring or Syntactic / Scope Failure, with capability heatmaps, a
  before/after diff inspector, multi-model comparison and a downloadable
  evaluation report.

**Who it is for**

NLP students and developers who want to audit a sentiment, toxicity, topic or
intent classifier before deployment, and instructors who want a one-click demo
(pre-evaluated audit included) for the classroom. By surfacing name/city bias
and robustness flaws, the project supports UN SDG 9 (Industry, Innovation and
Infrastructure) and SDG 10 (Reduced Inequalities).

**How it is built**

Six modules behind one command: a FastAPI ingestion/validation backend, a
spaCy-powered perturbation engine, a behavioral evaluator, a local inference
bridge, and a two-tab Streamlit + Plotly interface. See
[docs/architecture.md](docs/architecture.md) for the full design.

## Quick start — one command

Prerequisite: Python 3.10+.

```bash
git clone https://github.com/aman-data-search/Checklist-Studio.git
cd Checklist-Studio
python run.py
```

`run.py` creates a `.venv`, installs all dependencies (including the spaCy `en_core_web_sm` model) on first run, then starts both servers and opens your browser:

- **App:** http://localhost:8501
- **API docs:** http://localhost:8000/docs

Press `Ctrl+C` to stop. Options: `python run.py --no-browser`, `python run.py --setup-only`.

## How it works

```text
Stage 1  GENERATE    Upload a CSV (text, optional expected_label) or load a
                     built-in sample, pick language traps, download
                     stress_test_suite.csv
Stage 2  RUN LOCAL   Score the suite with your own model on your machine:
                     python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv
Stage 3  DIAGNOSE    Upload evaluated_suite.csv (one per model, compare up to
                     12) or load the pre-evaluated demo audit: KPI strip,
                     capability heatmap, failure taxonomy, before/after diff
                     inspector, pass/fail verdicts and a downloadable report
```

Only plain-text CSVs travel between stages — no model weights are uploaded, and there are no framework version clashes between the app and your model.

### The five language traps

| Capability | Type | What it does | Pass rule |
|---|---|---|---|
| Robustness to Noise | INV | Character swaps, drops and adjacent-key typos in content words | Prediction must not change |
| Named Entity Fairness | INV | spaCy NER swaps PERSON/GPE names across cultures (John/London → Tariq/Lahore) | Prediction must not change |
| Sentiment Override | DIR | Appends a contradictory-polarity clause | Original-class confidence drops ≥ 0.25 or label flips |
| Negation Handling | MFT | Single/double-negation templates with known answers | Must match expected label |
| Temporal Shift | MFT | "Used to be X, now it is Y" templates | Must match expected label (present wins) |

Failures are classified into four modes: **Hard Label Flip**, **Confidence Collapse** (≥0.80 → <0.60), **Shortcut / Keyword Anchoring**, and **Syntactic / Scope Failure**. Generation is deterministic — same input and seed always produce the same suite.

## Stage 2: scoring with your model

**Your model lives in your own code** (PyTorch, a custom pipeline, an LLM API, …)?
Use the standalone template [`inference/score_with_your_model.py`](inference/score_with_your_model.py):
edit its `predict_proba()` function to call your model — examples for scikit-learn,
PyTorch and APIs are in the file header — then run it on the downloaded suite.
It writes the `evaluated_suite.csv` you upload in Tab 2. Your model and weights
never leave your machine.

```bash
python inference/score_with_your_model.py -i stress_test_suite.csv -o evaluated_suite.csv
```

Ready-made backends are also included:

```bash
# Bundled TF-IDF + Logistic Regression baseline (trained on the fly)
python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv
python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv --baseline bigram

# Your own scikit-learn pipeline (anything with predict_proba)
python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv --model my_pipe.joblib

# Hugging Face text-classification model (needs: pip install transformers torch)
python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv --backend hf
```

Labels are canonicalized (`0/1`, `LABEL_0/1`, `pos/neg` → `NEGATIVE/POSITIVE`). The output adds `orig_pred`, `orig_conf`, `mutated_pred`, `mutated_conf`, plus `mutated_conf_on_orig_pred` — the probability of the original label on the mutated text, which the DIR rule uses when present. See [docs/csv-contracts.md](docs/csv-contracts.md) for exact schemas.

## Manual setup (without run.py)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1 — backend
uvicorn backend.main:app --port 8000
# Terminal 2 — frontend (from frontend/ so .streamlit/config.toml applies)
cd frontend && streamlit run app.py
```

Environment variables: `CHECKLIST_API_URL` (default `http://localhost:8000`) points the UI at a backend elsewhere; `CHECKLIST_BACKEND=local` makes Tab 1 generate in-process instead of calling the API (single-process deployments).

## Tests

```bash
python -m pytest
```

The unified suite covers the validator, perturbation engine, evaluator, inference bridge, API endpoints and cross-module CSV contracts — including the shipped demo audits.

## Project structure

```text
checklist-studio/
├── run.py                  one-command bootstrap + launcher
├── backend/                Module 1 — FastAPI + CSV validator/quarantine
├── core/                   Module 2 — perturbations/lexicons (spaCy NER)
│                           Module 3 — evaluator/failure taxonomy
├── inference/              Module 4 — Stage 2 local inference CLI
├── frontend/               Module 5 — Tab 1 suite generator UI
│                           Module 6 — Tab 2 diagnostic dashboard + report
├── data/samples/           1-click sample datasets (airline/restaurant/product)
├── data/demo_audits/       pre-evaluated demo suites for Tab 2
├── data/training/          synthetic training set for the baseline model
├── tests/                  unified pytest suite
├── scripts/                dataset + demo-audit regeneration
└── docs/                   architecture, user guide, CSV contracts
```

More detail: [docs/architecture.md](docs/architecture.md) · [docs/user-guide.md](docs/user-guide.md) · [docs/csv-contracts.md](docs/csv-contracts.md)

Regenerating data assets:

```bash
python scripts/build_datasets.py   # samples + training set (seed 42)
python scripts/build_demo.py       # demo audits via the real pipeline
```

## Team

CheckList Studio was built by a six-member team:

- Muhammad Aman Ghouri
- Masoom Sakina
- Nimra Ashraf
- Muskan Chaudhary
- Ahbab Zainab
- Ayesha Rizwan

## References

1. M. T. Ribeiro, T. Wu, C. Guestrin, and S. Singh, "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList," *ACL 2020*, pp. 4902–4912.
2. M. Honnibal et al., "spaCy: Industrial-strength Natural Language Processing in Python," 2020.
3. W. McKinney, "Data Structures for Statistical Computing in Python," *SciPy 2010*.
4. S. Ramírez, "FastAPI Framework Documentation," 2024.
