"""FastAPI integration tests: health, generate-suite, evaluate-suite."""

import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

SAMPLE_CSV = (
    "text,expected_label\n"
    "John Miller flew from New York to London and the service was great,POSITIVE\n"
    "Terrible delay in Chicago with zero communication from the crew,NEGATIVE\n"
    "Sarah Jenkins praised the smooth boarding process in London,POSITIVE\n"
    ",POSITIVE\n"
).encode("utf-8")


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "noise_robustness" in body["capabilities"]


def test_generate_suite_round_trip():
    resp = client.post(
        "/generate-suite",
        files={"file": ("data.csv", SAMPLE_CSV, "text/csv")},
        data={"selected_tests": json.dumps(
            ["noise_robustness", "ner_fairness", "sentiment_override",
             "negation_handling", "temporal_shift"])},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["clean_count"] == 3
    assert body["quarantined_count"] == 1
    assert body["test_count"] > 80  # 80 MFT rows + INV/DIR rows

    suite = pd.read_csv(io.StringIO(body["suite_csv"]))
    assert list(suite.columns) == [
        "test_id", "orig_text", "mutated_text", "capability", "test_type",
        "expected_behavior", "expected_label", "orig_pred", "orig_conf",
        "mutated_pred", "mutated_conf",
    ]
    assert set(suite["capability"]) == {
        "noise_robustness", "ner_fairness", "sentiment_override",
        "negation_handling", "temporal_shift",
    }
    assert suite["orig_pred"].isna().all()


def test_generate_suite_rejects_unknown_capability():
    resp = client.post(
        "/generate-suite",
        files={"file": ("data.csv", SAMPLE_CSV, "text/csv")},
        data={"selected_tests": json.dumps(["not_a_capability"])},
    )
    assert resp.status_code == 400
    assert "Unknown capability" in resp.json()["detail"]


def test_generate_suite_rejects_bad_json_and_missing_text_column():
    resp = client.post(
        "/generate-suite",
        files={"file": ("data.csv", SAMPLE_CSV, "text/csv")},
        data={"selected_tests": "not json"},
    )
    assert resp.status_code == 400

    resp = client.post(
        "/generate-suite",
        files={"file": ("data.csv", b"sentence,label\nHello,POSITIVE\n", "text/csv")},
        data={"selected_tests": json.dumps(["noise_robustness"])},
    )
    assert resp.status_code == 400
    assert "text" in resp.json()["detail"]


def _evaluated_csv() -> bytes:
    df = pd.DataFrame([
        {
            "test_id": "TEST_0001", "orig_text": "The service was great.",
            "mutated_text": "The servce was graet.", "capability": "noise_robustness",
            "test_type": "INV", "expected_behavior": "INV: mutated_pred == orig_pred",
            "expected_label": "POSITIVE", "orig_pred": "POSITIVE", "orig_conf": 0.92,
            "mutated_pred": "NEGATIVE", "mutated_conf": 0.64,
            "mutated_conf_on_orig_pred": 0.36,
        },
        {
            "test_id": "TEST_0002", "orig_text": "Not bad at all.",
            "mutated_text": "Not bad at all.", "capability": "negation_handling",
            "test_type": "MFT", "expected_behavior": "MFT: mutated_pred == POSITIVE",
            "expected_label": "POSITIVE", "orig_pred": "POSITIVE", "orig_conf": 0.81,
            "mutated_pred": "POSITIVE", "mutated_conf": 0.81,
            "mutated_conf_on_orig_pred": 0.81,
        },
    ])
    return df.to_csv(index=False).encode("utf-8")


def test_evaluate_suite():
    resp = client.post(
        "/evaluate-suite",
        files={"file": ("evaluated_suite.csv", _evaluated_csv(), "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["kpis"]["total_tests"] == 2
    assert body["kpis"]["passed_tests"] == 1
    assert body["kpis"]["critical_flips"] == 1
    assert len(body["failure_breakdown"]) == 4
    assert body["results"][0]["failure_mode"] == "Hard Label Flip"


def test_evaluate_suite_rejects_unevaluated_and_empty():
    unevaluated = (
        "test_id,orig_text,mutated_text,capability,test_type,expected_behavior,"
        "expected_label,orig_pred,orig_conf,mutated_pred,mutated_conf\n"
        "TEST_0001,Great,Great,noise_robustness,INV,,POSITIVE,,,,\n"
    ).encode("utf-8")
    resp = client.post(
        "/evaluate-suite",
        files={"file": ("suite.csv", unevaluated, "text/csv")},
    )
    assert resp.status_code == 400
    assert "Stage 2" in resp.json()["detail"]

    resp = client.post(
        "/evaluate-suite",
        files={"file": ("suite.csv", b"", "text/csv")},
    )
    assert resp.status_code == 400
