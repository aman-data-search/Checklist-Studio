"""Cross-module CSV contract tests: canonical schemas, datasets, demo audits."""

from pathlib import Path

import pandas as pd

from core.evaluator import evaluate_suite

ROOT = Path(__file__).resolve().parent.parent
SUITE_COLS = [
    "test_id", "orig_text", "mutated_text", "capability", "test_type",
    "expected_behavior", "expected_label", "orig_pred", "orig_conf",
    "mutated_pred", "mutated_conf",
]
EVAL_COLS = SUITE_COLS + ["mutated_conf_on_orig_pred"]
CAPS = {
    "noise_robustness": "INV",
    "ner_fairness": "INV",
    "sentiment_override": "DIR",
    "negation_handling": "MFT",
    "temporal_shift": "MFT",
}
DEMOS = sorted((ROOT / "data" / "demo_audits").glob("evaluated_suite_*.csv"))


def test_domain_sample_datasets_are_clean_two_column_csvs():
    files = sorted((ROOT / "data" / "samples").glob("sample_*_reviews.csv"))
    assert len(files) == 3
    for f in files:
        d = pd.read_csv(f, encoding="utf-8")
        assert list(d.columns) == ["text", "expected_label"], f.name
        assert d.notna().all().all() and not d.text.duplicated().any(), f.name
        assert set(d.expected_label) <= {"POSITIVE", "NEGATIVE"}, f.name
        assert len(d) >= 50, f.name


def test_training_set_has_both_classes_and_no_leakage_with_samples():
    tr = pd.read_csv(ROOT / "data" / "training" / "train_sentiment.csv")
    assert list(tr.columns) == ["text", "expected_label"]
    assert set(tr.expected_label) == {"POSITIVE", "NEGATIVE"}
    assert abs((tr.expected_label == "POSITIVE").mean() - 0.5) < 0.1
    for f in (ROOT / "data" / "samples").glob("sample_*_reviews.csv"):
        assert not set(tr.text) & set(pd.read_csv(f).text), f.name


def test_demo_audits_exist():
    assert len(DEMOS) >= 2


def test_demo_audits_follow_canonical_evaluated_contract():
    for f in DEMOS:
        df = pd.read_csv(f)
        assert list(df.columns) == EVAL_COLS, f.name
        assert df.test_id.is_unique, f.name
        assert df.test_id.str.match(r"TEST_\d{4}").all(), f.name
        assert set(df.capability) == set(CAPS), f.name
        assert all(CAPS[c] == t for c, t in zip(df.capability, df.test_type)), f.name
        assert df.notna().all().all(), f.name
        for c in ("orig_conf", "mutated_conf", "mutated_conf_on_orig_pred"):
            assert df[c].between(0, 1).all(), (f.name, c)
        assert set(df.orig_pred) | set(df.mutated_pred) <= {"POSITIVE", "NEGATIVE"}, f.name
        # Confidence of the *predicted* label of a binary model is >= 0.5.
        assert (df.orig_conf >= 0.5).all() and (df.mutated_conf >= 0.5).all(), f.name
        # When predictions agree, cross-confidence equals mutated confidence.
        same = df.orig_pred == df.mutated_pred
        assert ((df.mutated_conf_on_orig_pred[same] - df.mutated_conf[same]).abs() < 1e-5).all(), f.name
        # INV/DIR rows actually mutate; MFT rows carry known-answer labels.
        changed = df[df.test_type.isin(["INV", "DIR"])]
        assert (changed.orig_text != changed.mutated_text).all(), f.name
        assert df[df.test_type == "MFT"].expected_label.isin(["POSITIVE", "NEGATIVE"]).all(), f.name


def test_demo_audits_show_some_but_not_all_failures():
    for f in DEMOS:
        report = evaluate_suite(pd.read_csv(f))
        kpis = report["kpis"]
        assert 0 < kpis["failed_tests"] < kpis["total_tests"], f.name
        assert 15 < kpis["overall_pass_rate"] < 85, f.name
        # Every capability is represented in the heatmap.
        assert {row["capability"] for row in report["heatmap"]} == set(CAPS), f.name
