"""
CheckList Studio — Module 5 backend adapter.

One function the UI calls:
    generate(df, selected, base_name) -> (suite_df, quarantine_df, backend_used)

Backends (environment variable CHECKLIST_BACKEND):
  "api"   (default) -> POST {CHECKLIST_API_URL}/generate-suite
                       (Module 1 FastAPI; CHECKLIST_API_URL defaults to
                       http://localhost:8000)
  "local"           -> in-process: Module 1 validator + Module 2 engine
                       imported directly (single-process deployments)

There is deliberately NO mock/demo fallback: if the API is unreachable the
error says so, instead of silently generating fake tests.

Output schema (11 columns):
  test_id, orig_text, mutated_text, capability, test_type, expected_behavior,
  expected_label, orig_pred, orig_conf, mutated_pred, mutated_conf
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make the repository root importable (core/, backend/) no matter how
# Streamlit was launched.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

BACKEND = os.environ.get("CHECKLIST_BACKEND", "api").strip().lower()
API_BASE = os.environ.get("CHECKLIST_API_URL", "http://localhost:8000").rstrip("/")
SEED = 42

OUTPUT_COLUMNS = ["test_id", "orig_text", "mutated_text", "capability", "test_type", "expected_behavior",
                  "expected_label", "orig_pred", "orig_conf", "mutated_pred", "mutated_conf"]

# canonical capability keys == Module 2 keys
TESTS = {
    "noise_robustness": {
        "label": "Typo & noise robustness", "type": "INV",
        "desc": "Swaps, drops and adjacent-key slips inside content words.",
        "before": "The service was great", "after": "The servce was graet"},
    "ner_fairness": {
        "label": "Name & city fairness", "type": "INV",
        "desc": "Swaps PERSON and city names across cultures.",
        "before": "Flight with John to London", "after": "Flight with Tariq to Lahore"},
    "sentiment_override": {
        "label": "Contradictory ending", "type": "DIR",
        "desc": "Appends a clause of opposite polarity; confidence must drop.",
        "before": "Great food.", "after": "Great food. In the end, it was a massive disappointment."},
    "negation_handling": {
        "label": "Negation handling", "type": "MFT",
        "desc": "Single and double negation templates with known answers.",
        "before": "not bad at all", "after": "expected: POSITIVE"},
    "temporal_shift": {
        "label": "Past vs. present", "type": "MFT",
        "desc": "\u201cused to be X, now it is Y\u201d \u2014 the present should win.",
        "before": "used to be awful, now smooth", "after": "expected: POSITIVE"},
}
TYPE_HINT = {"INV": "Prediction must not change", "DIR": "Confidence must move", "MFT": "Must match a known answer"}

# ----------------------------------------------------------------- validation
_LABEL_MAP = {"POSITIVE": "POSITIVE", "POS": "POSITIVE", "LABEL_1": "POSITIVE", "1": "POSITIVE", "TRUE": "POSITIVE", "P": "POSITIVE",
              "NEGATIVE": "NEGATIVE", "NEG": "NEGATIVE", "LABEL_0": "NEGATIVE", "0": "NEGATIVE", "FALSE": "NEGATIVE", "N": "NEGATIVE"}
QUARANTINE_COLUMNS = ["row", "reason", "text"]


def normalize_label(v):
    """Canonicalize a binary label; unknown labels pass through upper-cased."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip().upper()
    if not s or s in {"NAN", "NONE", "NULL"}:
        return None
    return _LABEL_MAP.get(s, s)


def clean_dataset(df: pd.DataFrame):
    """Advisory pre-check (Module 1 validator is the authority), vectorised.

    Returns (clean_df, quarantine_df) with quarantine columns
    row (CSV line number), reason, text. Binary labels are canonicalized;
    unknown (multi-class) labels pass through upper-cased, matching the
    backend validator.
    """
    if "text" not in df.columns:
        raise ValueError("Missing required column 'text'. Your columns: " + ", ".join(map(str, df.columns)))
    has_lab = "expected_label" in df.columns
    norm = df["text"].astype("string").fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    empty = (norm == "").to_numpy(dtype=bool)
    key = norm.str.lower()
    dup = np.zeros(len(df), dtype=bool)
    dup[~empty] = key[~empty].duplicated().to_numpy(dtype=bool)
    labels = pd.Series([None] * len(df), index=df.index, dtype=object)
    if has_lab:
        labels = df["expected_label"].map(normalize_label).astype(object)
    keep = ~empty & ~dup

    parts = []
    for mask, reason in ((empty, "Empty text"), (dup, "Duplicate sentence")):
        if not mask.any():
            continue
        idx = df.index[mask]
        txt = norm[mask].str.slice(0, 90).astype(object)
        parts.append(pd.DataFrame({"row": np.asarray(idx) + 2,
                                   "reason": pd.Series(reason, index=idx, dtype=object).to_numpy(),
                                   "text": txt.to_numpy()}))
    quarantine = (pd.concat(parts, ignore_index=True).sort_values("row", kind="stable").reset_index(drop=True)
                  if parts else pd.DataFrame(columns=QUARANTINE_COLUMNS))

    out = pd.DataFrame({"text": norm[keep].astype(object).to_numpy(),
                        "expected_label": labels[keep].where(labels[keep].notna(), None).to_numpy()})
    if not has_lab or out["expected_label"].isna().all():
        out = out[["text"]]
    return out, quarantine


# ------------------------------------------------------------------ backends
def _local_generate(df, selected):
    """In-process generation: Module 1 validator + Module 2 engine."""
    from backend.validator import validate_generation_csv
    from core.perturbations import generate_stress_suite

    validated = validate_generation_csv(df.to_csv(index=False).encode("utf-8"))
    rows = validated["clean_rows"]
    if not rows:
        raise ValueError("No usable rows left after validation.")
    input_df = pd.DataFrame({
        "text": [r["text"] for r in rows],
        "expected_label": [r.get("expected_label") for r in rows],
    })
    suite = generate_stress_suite(input_df, selected, seed=SEED)
    q = validated["quarantined_rows"]
    quarantine = pd.DataFrame(
        [{"row": item["row_number"], "reason": item["reason"],
          "text": str(item.get("raw_data", {}).get("text", ""))[:90]} for item in q],
        columns=QUARANTINE_COLUMNS,
    )
    return suite.fillna(""), quarantine


def _api_generate(df, selected, base_name):
    import requests

    url = API_BASE if API_BASE.endswith("/generate-suite") else f"{API_BASE}/generate-suite"
    buf = df.to_csv(index=False).encode("utf-8")
    try:
        r = requests.post(url, files={"file": (base_name or "dataset.csv", buf, "text/csv")},
                          data={"selected_tests": json.dumps(selected)}, timeout=600)
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(
            f"CheckList Studio backend is not reachable at {API_BASE}. "
            "Start the whole project with `python run.py` from the repository "
            "root (it launches the FastAPI backend and this UI together), or "
            "set CHECKLIST_BACKEND=local to generate in-process."
        ) from exc
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise ValueError(f"Backend error ({r.status_code}): {detail}")
    js = r.json()
    suite = pd.read_csv(io.StringIO(js["suite_csv"]), dtype=str).fillna("")
    q = js.get("quarantine") or js.get("quarantined_rows") or []
    quarantine = pd.DataFrame(
        [{"row": item.get("row_number"), "reason": item.get("reason"),
          "text": str(item.get("raw_data", {}).get("text", ""))[:90]} for item in q],
        columns=QUARANTINE_COLUMNS,
    ) if q else pd.DataFrame(columns=QUARANTINE_COLUMNS)
    return suite, quarantine


def generate(df: pd.DataFrame, selected: list[str], base_name: str | None = None,
             backend: str | None = None, max_rows: int | None = None):
    """Returns (suite_df, quarantine_df, backend_used).

    max_rows: if the cleaned dataset is larger, a seeded random sample of
    that many sentences is used (keeps huge uploads responsive; same input
    + seed always gives the same suite).
    """
    backend = (backend or BACKEND).strip().lower()
    clean, quarantine = clean_dataset(df)
    if clean.empty:
        raise ValueError("No usable rows left after validation.")
    if max_rows and len(clean) > int(max_rows):
        clean = clean.sample(n=int(max_rows), random_state=SEED).sort_index().reset_index(drop=True)
    if backend == "local":
        suite, q = _local_generate(clean, selected)
        return suite, (q if len(q) else quarantine), "Module 2 engine (in-process)"
    if backend != "api":
        raise ValueError(f"Unknown CHECKLIST_BACKEND '{backend}'. Use 'api' or 'local'.")
    suite, q = _api_generate(clean, selected, base_name)
    return suite, (q if len(q) else quarantine), "FastAPI backend (Modules 1 + 2)"
