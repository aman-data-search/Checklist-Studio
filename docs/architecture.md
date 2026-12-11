# Architecture

CheckList Studio is a model-agnostic behavioral stress-testing platform for
text classifiers, based on the CheckList methodology (Ribeiro et al., 2020).
Its defining design decision is the **decoupled three-stage offline workflow**:
test generation and failure diagnosis are separated from model execution by
CSV contracts, so the platform never hosts, uploads, or executes user model
weights.

## System flow

```text
┌──────────────────────────── Stage 1: Generate ────────────────────────────┐
│ Tab 1 (frontend/tab1_generator.py, Module 5)                              │
│   upload CSV / load sample ──► POST /generate-suite                       │
│ Backend (backend/main.py, Module 1)                                       │
│   validator.py: UTF-8 decode, whitespace collapse, label canonicalization, │
│   empty/duplicate quarantine with line numbers                            │
│ Core (core/perturbations.py + lexicons.py, Module 2)                      │
│   deterministic INV / DIR / MFT generators, spaCy PERSON/GPE NER           │
│   ──► stress_test_suite.csv (11 columns, prediction slots empty)          │
└───────────────────────────────────────────────────────────────────────────┘
┌──────────────────────── Stage 2: Local inference ─────────────────────────┐
│ inference/run_inference.py (Module 4), run on the user's machine          │
│   scikit-learn pipeline (bundled TF-IDF+LR baseline or user's own) or     │
│   Hugging Face text-classification pipeline                               │
│   ──► evaluated_suite.csv (12 columns incl. mutated_conf_on_orig_pred)    │
└───────────────────────────────────────────────────────────────────────────┘
┌────────────────────────── Stage 3: Diagnose ───────────────────────────────┐
│ Tab 2 (frontend/tab2_dashboard.py, Module 6)                              │
│   upload evaluated CSV(s) / load demo audit                               │
│ Core (core/evaluator.py, Module 3)                                        │
│   INV/DIR/MFT predicates, Δp, four-mode failure taxonomy, KPIs, heatmap   │
│ frontend/report.py: pass/fail verdicts, recommendations, HTML/CSV report  │
│   (also exposed as POST /evaluate-suite on the backend)                   │
└───────────────────────────────────────────────────────────────────────────┘
```

`run.py` at the repository root bootstraps a virtual environment, installs
`requirements.txt`, and launches the FastAPI backend (`uvicorn
backend.main:app`, port 8000) and the Streamlit frontend
(`frontend/app.py`, port 8501) together.

## Module map

| Module | Location | Responsibility |
|---|---|---|
| 1 | `backend/` | CSV ingestion, schema validation, quarantine, FastAPI endpoints (`/health`, `/generate-suite`, `/evaluate-suite`) |
| 2 | `core/perturbations.py`, `core/lexicons.py` | Deterministic perturbation engine: noise INV, spaCy NER fairness INV, sentiment-override DIR, negation/temporal MFT |
| 3 | `core/evaluator.py` | Pass/fail predicates, confidence deltas, failure taxonomy, KPI/heatmap aggregation |
| 4 | `inference/`, `data/`, `scripts/` | Stage 2 inference CLI, sample/demo/training datasets, regeneration scripts |
| 5 | `frontend/tab1_generator.py`, `frontend/engine.py` | Tab 1 generator UI and backend adapter (API default, in-process local mode optional) |
| 6 | `frontend/tab2_dashboard.py`, `frontend/report.py`, `frontend/theme.py` | Tab 2 dashboard, evaluation report, visual theme |

There is exactly one copy of each engine: the frontend imports the evaluator
from `core/`, and Tab 1 generation goes through the backend API (Modules
1 + 2) by default. `CHECKLIST_BACKEND=local` switches Tab 1 to in-process
generation for single-process deployments; there is no mock/demo generator.

## Key design decisions

- **Canonical contracts.** One capability vocabulary (`noise_robustness`,
  `ner_fairness`, `sentiment_override`, `negation_handling`,
  `temporal_shift`), `TEST_0001`-style IDs, one `expected_behavior` format,
  and binary labels canonicalized to `NEGATIVE`/`POSITIVE` at every boundary
  (validator, perturbation engine, inference, evaluator). Legacy capability
  ids from older demo files are normalized by alias maps. Exact schemas are
  in [csv-contracts.md](csv-contracts.md).
- **DIR needs the cross-confidence.** "Original-class confidence drops by
  ≥ 0.25" cannot be computed from the mutated prediction's own confidence
  when the label flips, so Stage 2 also emits `mutated_conf_on_orig_pred`
  (probability of the original label on the mutated text). The evaluator
  uses it when present and falls back to the same-label difference otherwise.
- **DIR only for labeled rows.** A contradictory clause requires knowing the
  original polarity, so unlabeled/non-binary rows produce no DIR test rather
  than a random-polarity clause that could reinforce the original sentiment.
- **Noise never touches stopwords.** Sentences with no eligible non-stopword
  token produce no noise test.
- **Determinism.** Seeded RNG (42) threaded through generation, sampling and
  baseline training; same input produces the same suite and the same demo
  audits. `scripts/build_demo.py` regenerates the shipped demo audits through
  the real pipeline (samples → Module 2 → baseline inference).
- **Zero-weight privacy.** The backend only ever sees plain-text CSV rows and
  predicted probabilities.

## Failure taxonomy

| Mode | Rule |
|---|---|
| Hard Label Flip | INV test, `mutated_pred != orig_pred` |
| Confidence Collapse | INV test, same label, `orig_conf >= 0.80` and `mutated_conf < 0.60` |
| Shortcut / Keyword Anchoring | DIR test, same label, original-class confidence drop `< 0.25` (severe if `< 0.10`) |
| Syntactic / Scope Failure | MFT test, `mutated_pred != expected_label` |

## Stack

Python 3.10+, FastAPI + Uvicorn, spaCy (`en_core_web_sm`), Pandas/NumPy,
Streamlit + Plotly, scikit-learn, pytest. Single pinned `requirements.txt`.
