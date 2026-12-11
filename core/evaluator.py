"""
CheckList Studio — Module 3 Behavioral Expectation & Failure Diagnostic Engine
Pure in-memory vectorized evaluator computing probability deltas (delta_p),
evaluating INV, DIR, and MFT predicates, and classifying broken test cases into
four actionable diagnostic failure modes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

INPUT_COLUMNS: list[str] = [
    "test_id",
    "orig_text",
    "mutated_text",
    "capability",
    "test_type",
    "expected_behavior",
    "expected_label",
    "orig_pred",
    "orig_conf",
    "mutated_pred",
    "mutated_conf",
    # Optional 12th column (Module 4): P(original predicted label | mutated
    # text). When present, the DIR rule measures the true original-class
    # confidence drop; when absent, the evaluator falls back to the
    # same-label confidence difference.
    "mutated_conf_on_orig_pred",
]

LABEL_MAP: dict[str, str] = {
    "0": "NEGATIVE", "LABEL_0": "NEGATIVE", "NEG": "NEGATIVE", "NEGATIVE": "NEGATIVE",
    "1": "POSITIVE", "LABEL_1": "POSITIVE", "POS": "POSITIVE", "POSITIVE": "POSITIVE",
}

# Legacy capability ids (older Module 4 demo files) -> canonical keys.
CAPABILITY_ALIASES: dict[str, str] = {
    "robustness_noise": "noise_robustness",
    "entity_fairness": "ner_fairness",
    "negation": "negation_handling",
}

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {
        "test_id",
        "orig_text",
        "mutated_text",
        "capability",
        "test_type",
        "expected_label",
        "orig_pred",
        "orig_conf",
        "mutated_pred",
        "mutated_conf",
    }
)

VALID_TEST_TYPES: frozenset[str] = frozenset({"INV", "DIR", "MFT"})

CAPABILITY_DISPLAY_NAMES: dict[str, str] = {
    "noise_robustness": "Robustness to Noise",
    "ner_fairness": "Named Entity Fairness",
    "sentiment_override": "Sentiment Override",
    "negation_handling": "Negation Handling",
    "temporal_shift": "Temporal Shift",
}

FAILURE_MODES: list[str] = [
    "Hard Label Flip",
    "Confidence Collapse",
    "Shortcut / Keyword Anchoring",
    "Syntactic / Scope Failure",
]


def validate_evaluated_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, probability bounds, and label conventions for evaluated_suite.csv."""
    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns in evaluated_suite.csv: {missing_cols}")

    if df.empty:
        raise ValueError("Uploaded evaluated_suite.csv contains zero rows.")

    clean_df = df.copy()

    if "expected_behavior" not in clean_df.columns:
        clean_df["expected_behavior"] = ""
    else:
        clean_df["expected_behavior"] = (
            clean_df["expected_behavior"].fillna("").astype(str).str.strip()
        )

    for col in ("orig_conf", "mutated_conf"):
        if clean_df[col].isna().all():
            raise ValueError(
                f"Column '{col}' is completely empty. Run Stage 2 local inference "
                "(run_inference.py) on stress_test_suite.csv before uploading."
            )
        clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
        if clean_df[col].isna().any():
            raise ValueError(
                f"Column '{col}' contains missing or non-numeric probability values."
            )
        if ((clean_df[col] < 0.0) | (clean_df[col] > 1.0)).any():
            raise ValueError(
                f"Column '{col}' contains probabilities outside the valid [0.0, 1.0] range."
            )

    for col in ("test_type", "orig_pred", "mutated_pred"):
        if clean_df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values.")
        normalized = clean_df[col].astype(str).str.strip().str.upper()
        if (normalized == "").any() or normalized.isin({"NAN", "NONE", "NULL"}).any():
            raise ValueError(f"Column '{col}' contains empty or null string predictions.")
        clean_df[col] = normalized

    # Canonicalize binary label conventions so LABEL_1 vs POSITIVE etc.
    # never register as a flip/failure. Unknown labels pass through.
    for col in ("orig_pred", "mutated_pred"):
        clean_df[col] = clean_df[col].map(lambda v: LABEL_MAP.get(v, v))

    if "mutated_conf_on_orig_pred" in clean_df.columns:
        cross = pd.to_numeric(clean_df["mutated_conf_on_orig_pred"], errors="coerce")
        present = cross.notna()
        if present.any() and ((cross[present] < 0.0) | (cross[present] > 1.0)).any():
            raise ValueError(
                "Column 'mutated_conf_on_orig_pred' contains probabilities "
                "outside the valid [0.0, 1.0] range."
            )
        clean_df["mutated_conf_on_orig_pred"] = cross

    invalid_types = sorted(set(clean_df["test_type"].unique()) - VALID_TEST_TYPES)
    if invalid_types:
        raise ValueError(f"Unsupported test_type values encountered: {invalid_types}")

    # expected_label is optional (NaN) on INV/DIR rows for 1-column uploads,
    # but strictly required on every MFT row.
    raw_expected = clean_df["expected_label"]
    normalized_expected = raw_expected.fillna("").astype(str).str.strip().str.upper()
    normalized_expected = normalized_expected.replace({"NAN": "", "NONE": "", "NULL": ""})
    clean_df["expected_label"] = normalized_expected.map(lambda v: LABEL_MAP.get(v, v))

    missing_mft_labels = (clean_df["test_type"] == "MFT") & (clean_df["expected_label"] == "")
    if missing_mft_labels.any():
        bad_ids = clean_df.loc[missing_mft_labels, "test_id"].tolist()[:5]
        raise ValueError(
            f"MFT rows must specify a non-empty expected_label (e.g. rows {bad_ids})."
        )

    clean_df["capability"] = (
        clean_df["capability"].astype(str).str.strip().str.lower()
        .replace(CAPABILITY_ALIASES)
    )
    clean_df["capability_label"] = clean_df["capability"].map(
        lambda cap: CAPABILITY_DISPLAY_NAMES.get(cap, cap.replace("_", " ").title())
    )

    return clean_df


def evaluate_suite(df: pd.DataFrame, as_frame: bool = False) -> dict[str, Any]:
    """
    Evaluate behavioral expectations and classify failure modes across an evaluated suite.

    Args:
        df: DataFrame matching evaluated_suite.csv schema with populated predictions
            and confidence probabilities.
        as_frame: if True, 'results' is returned as a DataFrame under 'results_df' instead of a
            list of dicts (much faster and lighter for very large uploads).

    Returns:
        Dictionary containing 'kpis', 'heatmap', 'failure_breakdown', and 'results'
        ready for FastAPI JSON serialization and Streamlit/Plotly rendering.
    """
    result_df = validate_evaluated_df(df)

    test_type = result_df["test_type"]
    orig_pred = result_df["orig_pred"]
    mutated_pred = result_df["mutated_pred"]
    orig_conf = result_df["orig_conf"].astype(float)
    mutated_conf = result_df["mutated_conf"].astype(float)
    expected_label = result_df["expected_label"]

    delta_p = (mutated_conf - orig_conf).round(4)
    conf_drop = (orig_conf - mutated_conf).round(4)
    # Effective original-class confidence drop for the DIR rule. Prefer the
    # optional cross-confidence column (true P(orig label | mutated text));
    # fall back to the same-label difference when it is absent/NaN.
    if "mutated_conf_on_orig_pred" in result_df.columns:
        cross_conf = result_df["mutated_conf_on_orig_pred"].astype(float)
        dir_drop = (orig_conf - cross_conf).round(4).where(cross_conf.notna(), conf_drop)
    else:
        dir_drop = conf_drop
    result_df["delta_p"] = delta_p

    # Vectorized boolean masks for exact behavioral failure conditions
    is_inv = test_type == "INV"
    is_dir = test_type == "DIR"
    is_mft = test_type == "MFT"

    inv_flip = is_inv & (mutated_pred != orig_pred)
    inv_collapse = (
        is_inv
        & (mutated_pred == orig_pred)
        & (orig_conf >= 0.80)
        & (mutated_conf < 0.60)
    )
    dir_anchoring = is_dir & (mutated_pred == orig_pred) & (dir_drop < 0.25)
    mft_scope_fail = is_mft & (mutated_pred != expected_label)

    conditions = [inv_flip, inv_collapse, dir_anchoring, mft_scope_fail]
    result_df["failure_mode"] = np.select(conditions, FAILURE_MODES, default="None")
    result_df["status"] = np.where(result_df["failure_mode"] == "None", "PASS", "FAIL")

    # Human-readable diagnostic explanations for Tab 2 Before/After Diff Inspector
    dir_severe = dir_anchoring & (dir_drop < 0.10)
    dir_moderate = dir_anchoring & (dir_drop >= 0.10)
    dir_flipped = is_dir & (mutated_pred != orig_pred)
    dir_dropped = is_dir & (mutated_pred == orig_pred) & (dir_drop >= 0.25)

    note_conditions = [
        inv_flip,
        inv_collapse,
        dir_severe,
        dir_moderate,
        mft_scope_fail,
        dir_flipped,
        dir_dropped,
        is_mft,
    ]
    note_choices = [
        "Hard Label Flip: predicted class inverted under invariance perturbation.",
        "Confidence Collapse: label stayed invariant, but confidence fell from >= 0.80 to < 0.60.",
        "Severe Shortcut Anchoring: contradictory clause reduced confidence by < 0.10.",
        "Shortcut Anchoring: contradictory clause reduced confidence by < 0.25 threshold.",
        "Syntactic / Scope Failure: mutated prediction did not match expected compositional polarity.",
        "PASS: polarity flipped appropriately after sentiment-override clause.",
        "PASS: original class confidence dropped by >= 0.25 after override clause.",
        "PASS: matched expected MFT compositional polarity.",
    ]
    result_df["diagnostic_note"] = np.select(
        note_conditions,
        note_choices,
        default="PASS: prediction remained invariant under perturbation.",
    )

    # 1. Executive KPI Summary Strip
    total_tests = int(len(result_df))
    passed_tests = int((result_df["status"] == "PASS").sum())
    failed_tests = total_tests - passed_tests
    overall_pass_rate = round((passed_tests / total_tests) * 100.0, 2)
    critical_flips = int((result_df["failure_mode"] == "Hard Label Flip").sum())
    mean_conf_shift = round(float(result_df["delta_p"].mean()), 4)

    # 2. 2D Capability x Test Type Aggregation for Plotly Heatmap
    if "_pass" in result_df.columns:
        result_df = result_df.rename(columns={"_pass": "_pass_input"})
    result_df["_pass"] = result_df["status"] == "PASS"
    heatmap_df = (
        result_df.groupby(["capability", "capability_label", "test_type"], as_index=False)
        .agg(total=("_pass", "size"), passed=("_pass", "sum"))
    )
    heatmap_df["passed"] = heatmap_df["passed"].astype(int)
    heatmap_df["failed"] = heatmap_df["total"] - heatmap_df["passed"]
    heatmap_df["pass_rate"] = ((heatmap_df["passed"] / heatmap_df["total"]) * 100.0).round(2)
    heatmap_df["fail_rate"] = (100.0 - heatmap_df["pass_rate"]).round(2)

    # 3. Failure Taxonomy Breakdown (all 4 failure modes preserved in canonical order)
    failed_only = result_df[result_df["status"] == "FAIL"]
    mode_counts = failed_only["failure_mode"].value_counts().to_dict()
    failure_breakdown: list[dict[str, Any]] = []
    for mode in FAILURE_MODES:
        count = int(mode_counts.get(mode, 0))
        pct = round((count / failed_tests) * 100.0, 2) if failed_tests > 0 else 0.0
        failure_breakdown.append(
            {
                "failure_mode": mode,
                "count": count,
                "percentage": pct,
            }
        )

    result_df = result_df.drop(columns=["_pass"])
    out = {
        "kpis": {
            "total_tests": total_tests,
            "passed_tests": passed_tests,
            "failed_tests": failed_tests,
            "overall_pass_rate": overall_pass_rate,
            "critical_flips": critical_flips,
            "mean_conf_shift": mean_conf_shift,
        },
        "heatmap": heatmap_df.to_dict(orient="records"),
        "failure_breakdown": failure_breakdown,
    }
    if as_frame:
        out["results_df"] = result_df
    else:
        # Replace NaN with None in output records for clean JSON serialization
        out["results"] = result_df.astype(object).where(pd.notna(result_df), None).to_dict(orient="records")
    return out
