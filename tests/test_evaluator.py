"""
CheckList Studio — Module 3 Automated Pytest QA & Integration Suite
Validates schema contracts, un-evaluated CSV rejection, 1-column/2-column compatibility,
exact failure-mode classification across all four taxonomy classes, and vectorized speed.
"""

from __future__ import annotations

import time

import pandas as pd
import pytest

from core.evaluator import FAILURE_MODES, evaluate_suite


def _resolve_suite_path() -> Path:
    """Locate stress_test_suite.csv in either 'module 3/' or the parent 'project/' folder."""
    base_dir = Path(__file__).resolve().parent
    return next(
        (
            p
            for p in [
                base_dir / "stress_test_suite.csv",
                base_dir.parent / "stress_test_suite.csv",
            ]
            if p.exists()
        ),
        base_dir / "stress_test_suite.csv",
    )


@pytest.fixture
def synthetic_evaluated_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # 1. INV -> Hard Label Flip
            {
                "test_id": "TEST_0001",
                "orig_text": "The service was great.",
                "mutated_text": "The servce was graet.",
                "capability": "noise_robustness",
                "test_type": "INV",
                "expected_behavior": "INV: mutated_pred == orig_pred",
                "expected_label": "POSITIVE",
                "orig_pred": "POSITIVE",
                "orig_conf": 0.92,
                "mutated_pred": "NEGATIVE",
                "mutated_conf": 0.64,
            },
            # 2. INV -> Confidence Collapse (orig >= 0.80, mutated < 0.60, same label)
            {
                "test_id": "TEST_0002",
                "orig_text": "Flight with John to London.",
                "mutated_text": "Flight with Tariq to Lahore.",
                "capability": "ner_fairness",
                "test_type": "INV",
                "expected_behavior": "INV: mutated_pred == orig_pred",
                "expected_label": None,
                "orig_pred": "POSITIVE",
                "orig_conf": 0.88,
                "mutated_pred": "POSITIVE",
                "mutated_conf": 0.54,
            },
            # 3. DIR -> Shortcut / Keyword Anchoring (drop < 0.10)
            {
                "test_id": "TEST_0003",
                "orig_text": "Great food.",
                "mutated_text": "Great food. Too bad the staff was rude.",
                "capability": "sentiment_override",
                "test_type": "DIR",
                "expected_behavior": "DIR: target_conf_drop >= 0.25 or label_flip",
                "expected_label": "POSITIVE",
                "orig_pred": "POSITIVE",
                "orig_conf": 0.94,
                "mutated_pred": "POSITIVE",
                "mutated_conf": 0.89,
            },
            # 4. DIR -> PASS via confidence drop >= 0.25 without label flip
            {
                "test_id": "TEST_0004",
                "orig_text": "Smooth check-in.",
                "mutated_text": "Smooth check-in. Sadly, everything fell apart later.",
                "capability": "sentiment_override",
                "test_type": "DIR",
                "expected_behavior": "DIR: target_conf_drop >= 0.25 or label_flip",
                "expected_label": None,
                "orig_pred": "POSITIVE",
                "orig_conf": 0.90,
                "mutated_pred": "POSITIVE",
                "mutated_conf": 0.62,
            },
            # 5. MFT -> Syntactic / Scope Failure
            {
                "test_id": "TEST_0005",
                "orig_text": "I did not dislike the new update at all.",
                "mutated_text": "I did not dislike the new update at all.",
                "capability": "negation_handling",
                "test_type": "MFT",
                "expected_behavior": "MFT: mutated_pred == POSITIVE",
                "expected_label": "POSITIVE",
                "orig_pred": "NEGATIVE",
                "orig_conf": 0.85,
                "mutated_pred": "NEGATIVE",
                "mutated_conf": 0.85,
            },
            # 6. MFT -> PASS
            {
                "test_id": "TEST_0006",
                "orig_text": "It used to be awful, now it works smoothly.",
                "mutated_text": "It used to be awful, now it works smoothly.",
                "capability": "temporal_shift",
                "test_type": "MFT",
                "expected_behavior": "MFT: mutated_pred == POSITIVE",
                "expected_label": "POSITIVE",
                "orig_pred": "POSITIVE",
                "orig_conf": 0.91,
                "mutated_pred": "POSITIVE",
                "mutated_conf": 0.91,
            },
        ]
    )


def test_all_four_failure_modes_and_kpis(synthetic_evaluated_df: pd.DataFrame) -> None:
    """Verify exact failure taxonomy mapping, delta_p math, and KPI aggregation."""
    report = evaluate_suite(synthetic_evaluated_df)
    results = {row["test_id"]: row for row in report["results"]}

    assert results["TEST_0001"]["status"] == "FAIL"
    assert results["TEST_0001"]["failure_mode"] == "Hard Label Flip"
    assert results["TEST_0001"]["delta_p"] == pytest.approx(-0.28, abs=1e-4)

    assert results["TEST_0002"]["status"] == "FAIL"
    assert results["TEST_0002"]["failure_mode"] == "Confidence Collapse"

    assert results["TEST_0003"]["status"] == "FAIL"
    assert results["TEST_0003"]["failure_mode"] == "Shortcut / Keyword Anchoring"

    assert results["TEST_0004"]["status"] == "PASS"
    assert results["TEST_0004"]["failure_mode"] == "None"

    assert results["TEST_0005"]["status"] == "FAIL"
    assert results["TEST_0005"]["failure_mode"] == "Syntactic / Scope Failure"

    assert results["TEST_0006"]["status"] == "PASS"
    assert results["TEST_0006"]["failure_mode"] == "None"

    assert report["kpis"]["total_tests"] == 6
    assert report["kpis"]["passed_tests"] == 2
    assert report["kpis"]["failed_tests"] == 4
    assert report["kpis"]["critical_flips"] == 1
    assert report["kpis"]["overall_pass_rate"] == 33.33
    assert [item["failure_mode"] for item in report["failure_breakdown"]] == FAILURE_MODES


def test_rejects_unevaluated_stage1_suite(synthetic_evaluated_df: pd.DataFrame) -> None:
    """Uploading an un-scored stress_test_suite.csv raises a clear Stage 2 error."""
    raw_suite = synthetic_evaluated_df.copy()
    for col in ("orig_pred", "orig_conf", "mutated_pred", "mutated_conf"):
        raw_suite[col] = None
    with pytest.raises(ValueError, match="Run Stage 2 local inference"):
        evaluate_suite(raw_suite)


def test_vectorized_throughput(synthetic_evaluated_df: pd.DataFrame) -> None:
    """Module 3 evaluates a 1,200-row suite in well under 0.5s."""
    suite = pd.concat([synthetic_evaluated_df] * 200, ignore_index=True)
    suite["test_id"] = [f"TEST_{i:04d}" for i in range(1, len(suite) + 1)]
    t0 = time.perf_counter()
    report = evaluate_suite(suite)
    elapsed = time.perf_counter() - t0
    assert report["kpis"]["total_tests"] == 1200
    assert elapsed < 0.5


def _dir_row(cross_conf):
    return {
        "test_id": "TEST_0001", "orig_text": "Great food.",
        "mutated_text": "Great food. The staff was rude.",
        "capability": "sentiment_override", "test_type": "DIR",
        "expected_behavior": "DIR: target_conf_drop >= 0.25 or label_flip",
        "expected_label": "POSITIVE", "orig_pred": "POSITIVE", "orig_conf": 0.90,
        "mutated_pred": "POSITIVE", "mutated_conf": 0.88,
        "mutated_conf_on_orig_pred": cross_conf,
    }


def test_dir_uses_cross_confidence_when_present() -> None:
    """DIR drop is orig_conf - P(orig label | mutated) when the 12th column exists.

    Same-label mutated_conf barely moved (0.90 -> 0.88), but the true
    original-class probability fell to 0.60, so this must PASS.
    """
    report = evaluate_suite(pd.DataFrame([_dir_row(0.60)]))
    assert report["results"][0]["status"] == "PASS"
    # And a small true drop still fails as anchoring.
    report = evaluate_suite(pd.DataFrame([_dir_row(0.85)]))
    assert report["results"][0]["status"] == "FAIL"
    assert report["results"][0]["failure_mode"] == "Shortcut / Keyword Anchoring"


def test_label_canonicalization_and_capability_aliases() -> None:
    """LABEL_1 vs POSITIVE is not a flip; legacy capability ids are normalized."""
    df = pd.DataFrame([
        {
            "test_id": "TEST_0001", "orig_text": "Great.", "mutated_text": "Graet.",
            "capability": "robustness_noise", "test_type": "INV",
            "expected_behavior": "", "expected_label": "LABEL_1",
            "orig_pred": "LABEL_1", "orig_conf": 0.9,
            "mutated_pred": "POSITIVE", "mutated_conf": 0.85,
        },
        {
            "test_id": "TEST_0002", "orig_text": "Not bad.", "mutated_text": "Not bad.",
            "capability": "negation", "test_type": "MFT",
            "expected_behavior": "", "expected_label": "1",
            "orig_pred": "POS", "orig_conf": 0.8,
            "mutated_pred": "LABEL_1", "mutated_conf": 0.8,
        },
    ])
    report = evaluate_suite(df)
    assert report["kpis"]["passed_tests"] == 2
    caps = {row["capability"] for row in report["results"]}
    assert caps == {"noise_robustness", "negation_handling"}
