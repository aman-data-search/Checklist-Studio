"""Unit tests for the Stage 2 bridge (run_inference.py)."""
import numpy as np
import pandas as pd
import pytest

from inference import run_inference as ri

LABELS = ["NEGATIVE", "POSITIVE"]


def make_dummy(calls=None):
    """Predictor: texts containing 'good' -> POSITIVE 0.9; 'bad' -> NEGATIVE 0.8; else 0.5/0.5 tie-ish."""
    def predict(texts):
        if calls is not None:
            calls.append(list(texts))
        rows = []
        for t in texts:
            if "good" in t:
                rows.append([0.1, 0.9])
            elif "bad" in t:
                rows.append([0.8, 0.2])
            else:
                rows.append([0.45, 0.55])
        return LABELS, np.array(rows)
    return predict


def suite(rows):
    return pd.DataFrame(rows, columns=["test_id", "capability", "test_type", "orig_text", "mutated_text"])


def test_normalize_label_variants():
    assert ri.normalize_label("LABEL_0") == "NEGATIVE"
    assert ri.normalize_label("LABEL_1") == "POSITIVE"
    assert ri.normalize_label(0) == "NEGATIVE"
    assert ri.normalize_label(1) == "POSITIVE"
    assert ri.normalize_label(" pos ") == "POSITIVE"
    assert ri.normalize_label("Sports") == "SPORTS"          # multi-class labels pass through upper-cased


def test_score_suite_adds_contract_columns_and_values():
    df = suite([["T1", "negation", "MFT", "it is good", "it is bad"]])
    out = ri.score_suite(df, make_dummy())
    for c in ri.OUTPUT_COLS:
        assert c in out.columns
    r = out.iloc[0]
    assert (r.orig_pred, r.orig_conf) == ("POSITIVE", 0.9)
    assert (r.mutated_pred, r.mutated_conf) == ("NEGATIVE", 0.8)
    assert r.mutated_conf_on_orig_pred == pytest.approx(0.2)   # P(POSITIVE | mutated)


def test_score_suite_keeps_original_columns_and_order():
    df = suite([["T1", "a", "INV", "good", "good"], ["T2", "a", "INV", "bad", "bad"]])
    out = ri.score_suite(df, make_dummy())
    assert list(out.test_id) == ["T1", "T2"]
    assert list(out.columns[:5]) == list(df.columns)


def test_unique_texts_scored_once():
    calls = []
    df = suite([["T1", "a", "MFT", "same good", "same good"], ["T2", "a", "MFT", "same good", "same good"]])
    ri.score_suite(df, make_dummy(calls))
    assert sum(len(c) for c in calls) == 1


def test_batching_covers_all_texts():
    calls = []
    df = suite([[f"T{i}", "a", "INV", f"good {i}", f"bad {i}"] for i in range(25)])
    out = ri.score_suite(df, make_dummy(calls), batch_size=7)
    assert len(calls) > 1
    assert out.orig_pred.notna().all() and out.mutated_pred.notna().all()


def test_empty_or_nan_text_gives_nan_not_crash():
    df = suite([["T1", "a", "INV", "good", ""], ["T2", "a", "INV", None, "bad"]])
    out = ri.score_suite(df, make_dummy())
    assert pd.isna(out.loc[0, "mutated_pred"]) and pd.isna(out.loc[0, "mutated_conf_on_orig_pred"])
    assert pd.isna(out.loc[1, "orig_pred"])
    assert out.loc[0, "orig_pred"] == "POSITIVE"


def test_missing_columns_raise_schema_error():
    with pytest.raises(ri.InputSchemaError):
        ri.score_suite(pd.DataFrame({"text": ["x"]}), make_dummy())


def test_empty_suite_raises_schema_error():
    with pytest.raises(ri.InputSchemaError):
        ri.score_suite(pd.DataFrame(columns=["orig_text", "mutated_text"]), make_dummy())


def _write_suite_csv(path, n=6):
    pd.DataFrame({
        "test_id": [f"TEST_{i:04d}" for i in range(1, n + 1)],
        "orig_text": ["The service was excellent."] * n,
        "mutated_text": ["The service was terrible."] * n,
        "capability": ["noise_robustness"] * n,
        "test_type": ["INV"] * n,
        "expected_behavior": ["INV: mutated_pred == orig_pred"] * n,
        "expected_label": ["POSITIVE"] * n,
        "orig_pred": [None] * n, "orig_conf": [None] * n,
        "mutated_pred": [None] * n, "mutated_conf": [None] * n,
    }).to_csv(path, index=False)
    return path


def test_cli_success_and_failure_exit_codes(tmp_path):
    src = _write_suite_csv(tmp_path / "suite.csv")
    out = tmp_path / "ev.csv"
    assert ri.main(["-i", str(src), "-o", str(out)]) == 0
    assert len(pd.read_csv(out)) == 6
    assert ri.main(["-i", str(tmp_path / "nope.csv"), "-o", str(out)]) == 2
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["a"]}).to_csv(bad, index=False)
    assert ri.main(["-i", str(bad), "-o", str(out)]) == 2


def test_cli_is_deterministic(tmp_path):
    src = _write_suite_csv(tmp_path / "suite.csv")
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    ri.main(["-i", str(src), "-o", str(a)])
    ri.main(["-i", str(src), "-o", str(b)])
    assert a.read_bytes() == b.read_bytes()


def test_unicode_roundtrip(tmp_path):
    src = tmp_path / "u.csv"
    pd.DataFrame({"orig_text": ["caf\u00e9 was good"], "mutated_text": ["caf\u00e9 was bad"]}).to_csv(src, index=False, encoding="utf-8")
    out = tmp_path / "o.csv"
    assert ri.main(["-i", str(src), "-o", str(out)]) == 0
    assert "caf\u00e9" in pd.read_csv(out, encoding="utf-8").loc[0, "orig_text"]


def test_baseline_reaches_reasonable_accuracy_on_clean_reviews():
    for kind in ("unigram", "bigram"):
        pipe = ri.build_baseline(kind=kind)
        lab, proba = ri.sklearn_predictor(pipe)(["The food was excellent.", "The service was terrible."])
        assert [lab[int(np.argmax(p))] for p in proba] == ["POSITIVE", "NEGATIVE"]
        acc = 0
        for f in (ri.REPO_ROOT / "data" / "samples").glob("sample_*_reviews.csv"):
            d = pd.read_csv(f)
            pred = pipe.predict(d.text)
            acc += (pd.Series(pred).map(ri.normalize_label).values == d.expected_label.values).mean()
        assert acc / 3 > 0.75


def test_sklearn_model_without_predict_proba_is_rejected():
    class NoProba:
        classes_ = [0, 1]
    with pytest.raises(TypeError):
        ri.sklearn_predictor(NoProba())


def test_output_contract_uppercase_labels_and_float_confidences():
    class Lower:                       # simulates an HF model returning lowercase / LABEL_x names
        def __call__(self, texts):
            return ["negative", "label_1"], np.array([[0.3, 0.7]] * len(texts), dtype=np.float32)
    df = suite([["T1", "a", "INV", "x", "y"]])
    out = ri.score_suite(df, Lower())
    assert out.loc[0, "orig_pred"] == "NEGATIVE" or out.loc[0, "orig_pred"].isupper()
    assert out.loc[0, "orig_pred"].isupper() and out.loc[0, "mutated_pred"].isupper()
    for c in ("orig_conf", "mutated_conf"):
        assert out[c].dtype == float and 0.0 <= out.loc[0, c] <= 1.0


def test_confidence_float_noise_is_clipped_into_unit_interval():
    def noisy(texts):
        return LABELS, np.array([[0.0, 1.0000001]] * len(texts))
    out = ri.score_suite(suite([["T1", "a", "INV", "x", "y"]]), noisy)
    assert out.loc[0, "orig_conf"] == 1.0


def test_check_output_contract_rejects_violations():
    good = ri.score_suite(suite([["T1", "a", "INV", "good", "bad"]]), make_dummy())
    ri.check_output_contract(good)
    bad = good.copy(); bad.loc[0, "orig_pred"] = "Positive"
    with pytest.raises(ValueError):
        ri.check_output_contract(bad)
    bad = good.copy(); bad.loc[0, "orig_conf"] = 1.5
    with pytest.raises(ValueError):
        ri.check_output_contract(bad)
