#!/usr/bin/env python3
"""CheckList Studio - Stage 2 Local Inference Bridge (Module 4).

Reads stress_test_suite.csv, scores every orig_text / mutated_text locally and writes
evaluated_suite.csv (the contract consumed by Stage 3 / Module 3 / Tab 2).

Added columns
    orig_pred, orig_conf               label + probability of that label on orig_text
    mutated_pred, mutated_conf         label + probability of that label on mutated_text
    mutated_conf_on_orig_pred          probability the model gives, on mutated_text, to the
                                       label it predicted for orig_text (needed by DIR tests:
                                       "target-class confidence drops by >= 0.25")

Backends
    sklearn  (default) --model path.joblib   a fitted Pipeline with predict_proba, OR
                       (no --model)          trains the bundled baseline on data/training/train_sentiment.csv
    hf       --model <hub-id or local dir>   Hugging Face text-classification model
                                             (default: distilbert-base-uncased-finetuned-sst-2-english)

Examples (from the repository root)
    python -m inference.run_inference -i stress_test_suite.csv -o evaluated_suite.csv
    python -m inference.run_inference -i suite.csv -o out.csv --baseline bigram
    python -m inference.run_inference -i suite.csv -o out.csv --backend sklearn --model my_pipe.joblib
    python -m inference.run_inference -i suite.csv -o out.csv --backend hf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_TRAIN_CSV = REPO_ROOT / "data" / "training" / "train_sentiment.csv"
DEFAULT_HF_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

REQUIRED_INPUT_COLS = ["orig_text", "mutated_text"]
OUTPUT_COLS = ["orig_pred", "orig_conf", "mutated_pred", "mutated_conf", "mutated_conf_on_orig_pred"]

_LABEL_MAP = {
    "0": "NEGATIVE", "0.0": "NEGATIVE", "1": "POSITIVE", "1.0": "POSITIVE",
    "LABEL_0": "NEGATIVE", "LABEL_1": "POSITIVE",
    "NEG": "NEGATIVE", "POS": "POSITIVE", "NEGATIVE": "NEGATIVE", "POSITIVE": "POSITIVE",
}

# Legacy capability ids -> canonical keys (keeps evaluated output canonical
# even when scoring an older suite file).
CAPABILITY_ALIASES = {
    "robustness_noise": "noise_robustness",
    "entity_fairness": "ner_fairness",
    "negation": "negation_handling",
}


class InputSchemaError(ValueError):
    """Raised when the input CSV violates the stress_test_suite.csv contract."""


def normalize_label(label) -> str:
    """Map 0/1, LABEL_0/1, neg/pos ... to canonical NEGATIVE/POSITIVE (same rule as Module 1)."""
    key = str(label).strip().upper()
    return _LABEL_MAP.get(key, key)


# A predictor takes a list of strings and returns (labels, proba[n, k]) with canonical labels.
Predictor = Callable[[Sequence[str]], Tuple[List[str], np.ndarray]]


# ----------------------------------------------------------------------------- backends
def build_baseline(train_csv: Path = DEFAULT_TRAIN_CSV, kind: str = "unigram"):
    """Train the reference TF-IDF + Logistic Regression classifier (deterministic)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    df = pd.read_csv(train_csv).dropna(subset=["text", "expected_label"])
    ngram = (1, 1) if kind == "unigram" else (1, 2)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=ngram, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=42)),
    ])
    pipe.fit(df["text"].astype(str), df["expected_label"].map(normalize_label))
    return pipe


def sklearn_predictor(pipe) -> Predictor:
    if not hasattr(pipe, "predict_proba"):
        raise TypeError("sklearn model must implement predict_proba (e.g. LogisticRegression, calibrated SVM).")
    classes = [normalize_label(c) for c in pipe.classes_]

    def predict(texts):
        proba = np.asarray(pipe.predict_proba(list(texts)))
        return classes, proba
    return predict


def hf_predictor(model_name: str, batch_size: int = 32, device: int = -1) -> Predictor:
    try:
        from transformers import pipeline
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Hugging Face backend needs: pip install transformers torch") from e
    clf = pipeline("text-classification", model=model_name, top_k=None, device=device,
                   truncation=True, max_length=256)

    def predict(texts):
        out = clf(list(texts), batch_size=batch_size)
        rows = [[r] if isinstance(r, dict) else r for r in out]
        labels = sorted({normalize_label(d["label"]) for d in rows[0]})
        proba = np.zeros((len(rows), len(labels)))
        for i, row in enumerate(rows):
            for d in row:
                proba[i, labels.index(normalize_label(d["label"]))] = d["score"]
        return labels, proba
    return predict


# ----------------------------------------------------------------------------- core
def validate_suite(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_INPUT_COLS if c not in df.columns]
    if missing:
        raise InputSchemaError(f"Input CSV is missing required column(s): {missing}. Found: {list(df.columns)}")
    if len(df) == 0:
        raise InputSchemaError("Input CSV has no rows.")


def score_suite(df: pd.DataFrame, predictor: Predictor, batch_size: int = 256) -> pd.DataFrame:
    """Return a copy of df with OUTPUT_COLS filled. Rows with empty/NaN text get NaN predictions
    (Module 3 reports them instead of crashing). Each unique text is scored once."""
    validate_suite(df)
    if batch_size < 1:
        raise InputSchemaError("--batch-size must be a positive integer.")
    out = df.copy()
    if "capability" in out.columns:
        out["capability"] = (
            out["capability"].astype(str).str.strip().str.lower().replace(CAPABILITY_ALIASES)
        )
    texts = pd.concat([out["orig_text"], out["mutated_text"]]).dropna().astype(str)
    uniq = [t for t in dict.fromkeys(texts) if t.strip()]

    labels: List[str] = []
    chunks = []
    for i in range(0, len(uniq), batch_size):
        labels, proba = predictor(uniq[i:i + batch_size])
        chunks.append(proba)
    proba_all = np.vstack(chunks) if chunks else np.zeros((0, len(labels) or 1))
    lookup = {t: proba_all[i] for i, t in enumerate(uniq)}

    def top(text):
        p = lookup.get(text) if isinstance(text, str) else None
        if p is None:
            return np.nan, np.nan
        k = int(np.argmax(p))
        return labels[k], float(p[k])

    o = [top(t) for t in out["orig_text"]]
    m = [top(t) for t in out["mutated_text"]]
    out["orig_pred"], out["orig_conf"] = [x[0] for x in o], [x[1] for x in o]
    out["mutated_pred"], out["mutated_conf"] = [x[0] for x in m], [x[1] for x in m]

    def cross(orig_label, mut_text):
        p = lookup.get(mut_text) if isinstance(mut_text, str) else None
        if p is None or not isinstance(orig_label, str) or orig_label not in labels:
            return np.nan
        return float(p[labels.index(orig_label)])
    out["mutated_conf_on_orig_pred"] = [cross(a, b) for a, b in zip(out["orig_pred"], out["mutated_text"])]
    for c in ("orig_conf", "mutated_conf", "mutated_conf_on_orig_pred"):
        out[c] = out[c].astype(float).clip(0.0, 1.0).round(6)   # guard against 1.0000001 float noise
    for c in ("orig_pred", "mutated_pred"):
        out[c] = out[c].map(lambda v: v.upper() if isinstance(v, str) else v)
    check_output_contract(out)
    return out


def check_output_contract(df: pd.DataFrame) -> None:
    """Stage-2 output contract: *_pred are UPPERCASE class names (or NaN for empty text),
    *_conf are floats in [0.0, 1.0] (or NaN for empty text). Raises ValueError on violation."""
    for c in ("orig_pred", "mutated_pred"):
        vals = df[c].dropna()
        bad = vals[vals.map(lambda v: not isinstance(v, str) or v != v.upper() or not v.strip())]
        if len(bad):
            raise ValueError(f"{c}: labels must be UPPERCASE class names, got e.g. {bad.iloc[0]!r}")
    for c in ("orig_conf", "mutated_conf", "mutated_conf_on_orig_pred"):
        if not pd.api.types.is_float_dtype(df[c]):
            raise ValueError(f"{c}: must be float dtype, got {df[c].dtype}")
        v = df[c].dropna()
        if len(v) and not v.between(0.0, 1.0).all():
            raise ValueError(f"{c}: values must lie in [0.0, 1.0]")


def run(input_csv, output_csv, backend="sklearn", model=None, baseline="unigram",
        train_csv=DEFAULT_TRAIN_CSV, batch_size=256, save_model=None) -> pd.DataFrame:
    df = pd.read_csv(input_csv, encoding="utf-8")
    validate_suite(df)
    if backend == "sklearn":
        if model:
            import joblib
            pipe = joblib.load(model)
        else:
            pipe = build_baseline(Path(train_csv), baseline)
            if save_model:
                import joblib
                Path(save_model).parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(pipe, save_model)
        predictor = sklearn_predictor(pipe)
    elif backend == "hf":
        predictor = hf_predictor(model or DEFAULT_HF_MODEL, batch_size=min(batch_size, 64))
    else:
        raise ValueError(f"unknown backend {backend!r}")
    result = score_suite(df, predictor, batch_size=batch_size)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False, encoding="utf-8")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CheckList Studio Stage 2: score a stress suite locally.")
    ap.add_argument("-i", "--input", required=True, help="stress_test_suite.csv")
    ap.add_argument("-o", "--output", default="evaluated_suite.csv")
    ap.add_argument("--backend", choices=["sklearn", "hf"], default="sklearn")
    ap.add_argument("--model", help="sklearn: .joblib pipeline path | hf: hub id or local directory")
    ap.add_argument("--baseline", choices=["unigram", "bigram"], default="unigram",
                    help="baseline TF-IDF+LR flavour when no --model is given")
    ap.add_argument("--train-csv", default=str(DEFAULT_TRAIN_CSV), help="training CSV (text, expected_label) for baseline")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--save-model", help="save the trained baseline pipeline to this .joblib path")
    a = ap.parse_args(argv)
    try:
        res = run(a.input, a.output, a.backend, a.model, a.baseline, a.train_csv, a.batch_size, a.save_model)
    except (InputSchemaError, FileNotFoundError) as e:
        print(f"[run_inference] ERROR: {e}", file=sys.stderr)
        return 2
    n_bad = int(res["orig_pred"].isna().sum() + res["mutated_pred"].isna().sum())
    print(f"[run_inference] scored {len(res)} rows -> {a.output}" + (f"  ({n_bad} empty-text predictions left NaN)" if n_bad else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
