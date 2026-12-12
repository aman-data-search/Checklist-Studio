"""Stage 2 template (inference/score_with_your_model.py): a user with a model
in their own code edits predict_proba() and gets a Tab 2-ready CSV."""
import pandas as pd

from core.evaluator import evaluate_suite
from inference import score_with_your_model as template


def _suite():
    return pd.DataFrame([
        {"test_id": "TEST_0001", "orig_text": "The service was great and smooth.",
         "mutated_text": "The servce was graet and smooth.", "capability": "noise_robustness",
         "test_type": "INV", "expected_behavior": "INV: mutated_pred == orig_pred",
         "expected_label": "POSITIVE"},
        {"test_id": "TEST_0002", "orig_text": "The food was awful and the staff rude.",
         "mutated_text": "The food was awful and the staff rude. Their outstanding care was excellent.",
         "capability": "sentiment_override", "test_type": "DIR",
         "expected_behavior": "DIR: target_conf_drop >= 0.25 or label_flip",
         "expected_label": "NEGATIVE"},
        {"test_id": "TEST_0003", "orig_text": "I did not dislike the update at all.",
         "mutated_text": "I did not dislike the update at all.", "capability": "negation_handling",
         "test_type": "MFT", "expected_behavior": "MFT: mutated_pred == POSITIVE",
         "expected_label": "POSITIVE"},
    ])


def test_template_scores_suite_into_tab2_contract():
    out = template.score_suite(_suite())
    for col in template.OUTPUT_COLS:
        assert col in out.columns
    assert set(out["orig_pred"]) <= {"POSITIVE", "NEGATIVE"}
    assert out["orig_conf"].between(0, 1).all()
    assert out["mutated_conf_on_orig_pred"].between(0, 1).all()
    # The evaluator (Tab 2 engine) accepts the template output as-is.
    result = evaluate_suite(out)
    assert result["kpis"]["total_tests"] == 3


def test_template_cli_round_trip(tmp_path):
    src, dst = tmp_path / "stress_test_suite.csv", tmp_path / "evaluated_suite.csv"
    _suite().to_csv(src, index=False)
    assert template.main(["-i", str(src), "-o", str(dst)]) == 0
    out = pd.read_csv(dst)
    assert len(out) == 3 and out["mutated_pred"].notna().all()


def test_template_rejects_bad_predict_proba(monkeypatch):
    monkeypatch.setattr(template, "predict_proba", lambda texts: [])
    try:
        template.score_suite(_suite())
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "one dict per text" in str(e)
