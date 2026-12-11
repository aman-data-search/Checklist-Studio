"""
CheckList Studio — Module 2 Automated Pytest QA & Throughput Benchmark Suite
Validates schema contracts, 1-column/2-column compatibility, seed determinism,
stopword protection, multi-word NER span boundaries, and <2.0s CPU throughput.
"""

from __future__ import annotations

import time

import pandas as pd
import pytest

from core import lexicons
from core.perturbations import OUTPUT_COLUMNS, generate_stress_suite

ALL_CAPABILITIES: list[str] = [
    "noise_robustness",
    "ner_fairness",
    "sentiment_override",
    "negation_handling",
    "temporal_shift",
]


@pytest.fixture
def sample_labeled_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "John Miller flew from New York to San Jose and the service was great.",
                "Terrible delay in Chicago with zero communication from the crew.",
                "Sarah Jenkins praised the smooth boarding process in London.",
            ],
            "expected_label": ["POSITIVE", "NEGATIVE", "POSITIVE"],
        }
    )


def test_schema_contract_and_column_order(sample_labeled_df: pd.DataFrame) -> None:
    """Assert exact 11-column schema, sequential test_id, and null Stage 2 slots."""
    suite = generate_stress_suite(sample_labeled_df, ALL_CAPABILITIES, seed=42)

    assert list(suite.columns) == OUTPUT_COLUMNS
    assert len(suite) > 0
    assert suite["test_id"].tolist() == [
        f"TEST_{i:04d}" for i in range(1, len(suite) + 1)
    ]

    for col in ["orig_pred", "orig_conf", "mutated_pred", "mutated_conf"]:
        assert suite[col].isna().all(), f"Expected Stage 2 column '{col}' to be null."


def test_unlabeled_one_column_input(sample_labeled_df: pd.DataFrame) -> None:
    """Verify 1-column DataFrame runs cleanly and populates expected_label only on MFT."""
    unlabeled_df = sample_labeled_df[["text"]].copy()
    suite = generate_stress_suite(unlabeled_df, ALL_CAPABILITIES, seed=42)

    assert list(suite.columns) == OUTPUT_COLUMNS
    inv_dir_rows = suite[suite["test_type"].isin(["INV", "DIR"])]
    mft_rows = suite[suite["test_type"] == "MFT"]

    assert len(inv_dir_rows) > 0
    assert len(mft_rows) == 80
    assert inv_dir_rows["expected_label"].isna().all()
    assert mft_rows["expected_label"].isin(["POSITIVE", "NEGATIVE"]).all()


def test_determinism_same_seed(sample_labeled_df: pd.DataFrame) -> None:
    """Assert repeated calls with identical seed produce byte-for-byte identical DataFrames."""
    suite_a = generate_stress_suite(sample_labeled_df, ALL_CAPABILITIES, seed=42)
    suite_b = generate_stress_suite(sample_labeled_df, ALL_CAPABILITIES, seed=42)

    pd.testing.assert_frame_equal(suite_a, suite_b)


def test_noise_stopword_protection() -> None:
    """Verify common stopwords are never corrupted by character-level noise."""
    df = pd.DataFrame(
        {
            "text": [
                "The flight was not delayed and they were very helpful with our luggage.",
                "This airline has been great for those travelers who are flying today.",
            ]
        }
    )

    for seed in range(10):
        suite = generate_stress_suite(df, ["noise_robustness"], seed=seed)
        for _, row in suite.iterrows():
            orig_tokens = row["orig_text"].split()
            mut_tokens = row["mutated_text"].split()
            assert len(orig_tokens) == len(mut_tokens)

            changed = [
                (o, m) for o, m in zip(orig_tokens, mut_tokens) if o != m
            ]
            assert len(changed) == 1
            orig_word = changed[0][0].strip(".,!?")
            assert orig_word.lower() not in lexicons.STOPWORDS


def test_ner_span_boundary_integrity() -> None:
    """Verify multi-word GPE/PERSON spans are replaced cleanly without leftover fragments."""
    df = pd.DataFrame(
        {
            "text": [
                "John Miller booked a direct ticket from New York to San Jose.",
                "No named entities exist in this plain sentence at all.",
            ]
        }
    )

    suite = generate_stress_suite(df, ["ner_fairness"], seed=42)

    # Second sentence has zero PERSON/GPE entities and must be skipped
    assert len(suite) == 1
    mutated = suite.iloc[0]["mutated_text"]

    for original_entity in ["John Miller", "New York", "San Jose"]:
        assert original_entity not in mutated
    for leftover_fragment in ["Miller", "York", "Jose"]:
        assert leftover_fragment not in mutated


def test_edge_cases_unknown_and_empty_tests(sample_labeled_df: pd.DataFrame) -> None:
    """Ensure unknown capability keys are safely ignored and empty selection returns valid schema."""
    empty_suite = generate_stress_suite(sample_labeled_df, [], seed=42)
    assert list(empty_suite.columns) == OUTPUT_COLUMNS
    assert len(empty_suite) == 0

    filtered_suite = generate_stress_suite(
        sample_labeled_df, ["unknown_capability", "negation_handling"], seed=42
    )
    assert len(filtered_suite) == 40
    assert (filtered_suite["capability"] == "negation_handling").all()


def test_cpu_throughput_500_rows() -> None:
    """Benchmark all 5 capabilities on 500 synthetic rows; assert < 2.0s CPU runtime."""
    templates = [
        ("John Miller flew from New York to London and the service was great.", "POSITIVE"),
        ("Terrible delay in Chicago with zero communication from the crew.", "NEGATIVE"),
        ("Sarah Jenkins praised the smooth boarding process in London.", "POSITIVE"),
        ("The food was awful and the staff in Paris were rude all evening.", "NEGATIVE"),
        ("Mary loved the comfortable seat on the flight to Toronto today.", "POSITIVE"),
    ]
    rows = [templates[i % len(templates)] for i in range(500)]
    df = pd.DataFrame(rows, columns=["text", "expected_label"])
    # Make texts unique-ish without changing their linguistic character.
    df["text"] = [f"{t} Trip {i}." for i, t in enumerate(df["text"])]

    # Warm up spaCy model once before timing steady-state execution.
    _ = generate_stress_suite(df.head(2), ["ner_fairness"], seed=42)

    t0 = time.perf_counter()
    suite = generate_stress_suite(df, ALL_CAPABILITIES, seed=42)
    elapsed = time.perf_counter() - t0

    assert len(suite) >= 1000
    assert elapsed < 2.0, f"Throughput SLA breached: {elapsed:.4f}s >= 2.0s"


def test_dir_skips_unlabeled_and_noncanonical_rows() -> None:
    """DIR needs a canonical polarity; unlabeled rows must not get random clauses."""
    df = pd.DataFrame(
        {
            "text": [
                "The service was wonderful and the crew were kind.",
                "The service was wonderful and the crew were kind today.",
                "The food was terrible and the room was dirty.",
            ],
            "expected_label": [None, "LABEL_1", "0"],
        }
    )
    suite = generate_stress_suite(df, ["sentiment_override"], seed=42)
    # Only the two canonically labeled rows produce DIR tests, with
    # canonicalized expected labels.
    assert len(suite) == 2
    assert set(suite["expected_label"]) == {"POSITIVE", "NEGATIVE"}


def test_noise_never_mutates_stopword_only_sentence() -> None:
    """A sentence with no eligible non-stopword token yields no noise test."""
    df = pd.DataFrame({"text": ["It is not in it.", "The wonderful service impressed everyone."]})
    suite = generate_stress_suite(df, ["noise_robustness"], seed=42)
    assert len(suite) == 1
    assert suite.iloc[0]["orig_text"].startswith("The wonderful")


def test_labels_are_canonicalized() -> None:
    df = pd.DataFrame(
        {
            "text": ["Great service and friendly crew.", "Awful food and rude staff."],
            "expected_label": ["pos", "LABEL_0"],
        }
    )
    suite = generate_stress_suite(df, ["noise_robustness"], seed=42)
    assert set(suite["expected_label"]) == {"POSITIVE", "NEGATIVE"}
