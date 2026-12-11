"""Regenerate the Tab 2 demo audits through the real integrated pipeline.

Pipeline (no stand-ins):
  base sentences   = data/samples/sample_*_reviews.csv (all three domains)
  stress suite     = core.perturbations.generate_stress_suite (Module 2,
                     spaCy NER included), all five capabilities, seed 42
  baselines        = TF-IDF + Logistic Regression (unigram and bigram),
                     trained on data/training/train_sentiment.csv
  scoring          = inference.run_inference.score_suite (Module 4)

Outputs:
  data/demo_audits/evaluated_suite_tfidf_lr.csv
  data/demo_audits/evaluated_suite_tfidf_bigram_lr.csv

Run from the repository root:  python scripts/build_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.evaluator import evaluate_suite  # noqa: E402
from core.perturbations import CAPABILITY_KEYS, generate_stress_suite  # noqa: E402
from inference.run_inference import build_baseline, score_suite, sklearn_predictor  # noqa: E402

SAMPLES = ROOT / "data" / "samples"
TRAIN_CSV = ROOT / "data" / "training" / "train_sentiment.csv"
DEMO_DIR = ROOT / "data" / "demo_audits"


def main() -> int:
    base = pd.concat(
        [pd.read_csv(path) for path in sorted(SAMPLES.glob("sample_*_reviews.csv"))],
        ignore_index=True,
    ).drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"base sentences: {len(base)}")

    suite = generate_stress_suite(base, CAPABILITY_KEYS, seed=42)
    print(f"stress suite:   {len(suite)} test pairs")
    print(suite["capability"].value_counts().to_string())

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    for kind, filename in (
        ("unigram", "evaluated_suite_tfidf_lr.csv"),
        ("bigram", "evaluated_suite_tfidf_bigram_lr.csv"),
    ):
        pipe = build_baseline(TRAIN_CSV, kind)
        evaluated = score_suite(suite, sklearn_predictor(pipe))
        out = DEMO_DIR / filename
        evaluated.to_csv(out, index=False, encoding="utf-8")
        kpis = evaluate_suite(evaluated)["kpis"]
        print(
            f"{filename}: {len(evaluated)} rows, "
            f"pass rate {kpis['overall_pass_rate']}%, "
            f"critical flips {kpis['critical_flips']} -> {out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
