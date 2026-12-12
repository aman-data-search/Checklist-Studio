#!/usr/bin/env python3
"""CheckList Studio - Stage 2 template: score a stress suite with YOUR model.

This is the file to give a user whose model lives in their own code (a
PyTorch network, a custom pipeline, an LLM API, rule-based logic, ...).
It is standalone: copy it next to your model code if you like. The only
dependency is pandas.

How to use
----------
1. Download stress_test_suite.csv from Tab 1.
2. Edit predict_proba() below so it calls YOUR model. That is the only
   function you need to change.
3. Run:
       python score_with_your_model.py -i stress_test_suite.csv -o evaluated_suite.csv
   (from the repository root: python -m inference.score_with_your_model ...)
4. Upload evaluated_suite.csv in Tab 2 (Diagnostic Audit Dashboard).

Your model never leaves your machine: this script only reads the suite CSV
and writes the evaluated CSV, filling in orig_pred, orig_conf,
mutated_pred, mutated_conf and mutated_conf_on_orig_pred.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# =============================================================================
# EDIT HERE: plug in your model.
#
# predict_proba(texts) receives a list of strings and must return a list of
# dicts, one per text, mapping each class label to its probability:
#     [{"NEGATIVE": 0.2, "POSITIVE": 0.8}, {"NEGATIVE": 0.9, "POSITIVE": 0.1}]
# Labels may be 0/1, LABEL_0/LABEL_1, pos/neg, ... - they are canonicalized
# to NEGATIVE/POSITIVE. Multi-class labels pass through upper-cased.
#
# The default below is a tiny keyword model so the template runs out of the
# box. Replace its body with your model. Examples:
#
#   scikit-learn pipeline already loaded in your code:
#       def predict_proba(texts):
#           proba = my_pipeline.predict_proba(texts)
#           return [dict(zip(my_pipeline.classes_, row)) for row in proba]
#
#   PyTorch model:
#       def predict_proba(texts):
#           with torch.no_grad():
#               logits = my_model(tokenize(texts))
#               probs = torch.softmax(logits, dim=-1).tolist()
#           return [dict(zip(MY_LABELS, row)) for row in probs]
#
#   LLM / REST API:
#       def predict_proba(texts):
#           return [call_my_api(t) for t in texts]   # each -> {"POSITIVE": p, ...}
#
# If your model only returns a label + confidence (no full distribution),
# return {label: confidence, other_label: 1 - confidence} for binary tasks.
# =============================================================================
_POS_WORDS = {"great", "excellent", "amazing", "love", "loved", "good", "best",
              "happy", "smooth", "wonderful", "fantastic", "perfect", "nice"}
_NEG_WORDS = {"awful", "terrible", "bad", "worst", "hate", "hated", "poor",
              "rude", "slow", "broken", "horrible", "disappointing", "delayed"}


def predict_proba(texts: list[str]) -> list[dict[str, float]]:
    """TODO: replace this keyword demo with your own model (see header)."""
    out = []
    for text in texts:
        words = {w.strip(".,!?").lower() for w in str(text).split()}
        pos, neg = len(words & _POS_WORDS), len(words & _NEG_WORDS)
        p_pos = (pos + 1) / (pos + neg + 2)          # Laplace-smoothed share
        out.append({"POSITIVE": p_pos, "NEGATIVE": 1.0 - p_pos})
    return out


# =============================================================================
# Everything below is the CSV plumbing - no need to edit.
# =============================================================================
_LABEL_MAP = {
    "0": "NEGATIVE", "0.0": "NEGATIVE", "1": "POSITIVE", "1.0": "POSITIVE",
    "LABEL_0": "NEGATIVE", "LABEL_1": "POSITIVE",
    "NEG": "NEGATIVE", "POS": "POSITIVE", "NEGATIVE": "NEGATIVE", "POSITIVE": "POSITIVE",
}
OUTPUT_COLS = ["orig_pred", "orig_conf", "mutated_pred", "mutated_conf",
               "mutated_conf_on_orig_pred"]


def _normalize(label) -> str:
    key = str(label).strip().upper()
    return _LABEL_MAP.get(key, key)


def score_suite(df: pd.DataFrame) -> pd.DataFrame:
    """Fill the prediction columns of a stress suite using predict_proba()."""
    missing = [c for c in ("orig_text", "mutated_text") if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required column(s): {missing}. "
                         f"Found: {list(df.columns)}")
    if len(df) == 0:
        raise ValueError("Input CSV has no rows.")

    out = df.copy()
    # Score each unique text once (originals and mutations share the cache).
    texts = pd.concat([out["orig_text"], out["mutated_text"]]).dropna().astype(str)
    uniq = [t for t in dict.fromkeys(texts) if t.strip()]
    distributions = predict_proba(uniq)
    if len(distributions) != len(uniq):
        raise ValueError(f"predict_proba returned {len(distributions)} results "
                         f"for {len(uniq)} texts - it must return one dict per text.")
    lookup: dict[str, dict[str, float]] = {}
    for text, dist in zip(uniq, distributions):
        clean = {_normalize(k): float(v) for k, v in dist.items()}
        total = sum(clean.values())
        if total <= 0:
            raise ValueError(f"predict_proba returned no positive probability for: {text!r}")
        lookup[text] = {k: v / total for k, v in clean.items()}   # renormalize

    def top(text):
        dist = lookup.get(text) if isinstance(text, str) else None
        if not dist:
            return None, None
        label = max(dist, key=dist.get)
        return label, round(dist[label], 6)

    orig = [top(t) for t in out["orig_text"]]
    mut = [top(t) for t in out["mutated_text"]]
    out["orig_pred"], out["orig_conf"] = [x[0] for x in orig], [x[1] for x in orig]
    out["mutated_pred"], out["mutated_conf"] = [x[0] for x in mut], [x[1] for x in mut]
    out["mutated_conf_on_orig_pred"] = [
        round(lookup[t].get(label, 0.0), 6)
        if isinstance(t, str) and t in lookup and label else None
        for label, t in zip(out["orig_pred"], out["mutated_text"])
    ]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Score stress_test_suite.csv with your own model (edit predict_proba first).")
    ap.add_argument("-i", "--input", required=True, help="stress_test_suite.csv from Tab 1")
    ap.add_argument("-o", "--output", default="evaluated_suite.csv",
                    help="evaluated CSV to upload in Tab 2")
    a = ap.parse_args(argv)
    try:
        df = pd.read_csv(a.input, encoding="utf-8")
        result = score_suite(df)
    except (ValueError, FileNotFoundError) as e:
        print(f"[score_with_your_model] ERROR: {e}", file=sys.stderr)
        return 2
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output, index=False, encoding="utf-8")
    print(f"[score_with_your_model] scored {len(result)} rows -> {a.output}")
    print("Next: upload that file in Tab 2 (Diagnostic Audit Dashboard).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
