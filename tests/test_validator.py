"""Module 1 validator tests: ingestion, quarantine, label normalization."""

import pytest

from backend.validator import normalize_label, validate_generation_csv


def test_clean_rows_and_label_normalization():
    raw = (
        "text,expected_label\n"
        "Great service and kind crew,LABEL_1\n"
        "Awful food and rude staff,0\n"
        "  Wonderful   experience overall  ,pos\n"
    ).encode("utf-8")
    result = validate_generation_csv(raw)
    assert result["clean_count"] == 3
    assert result["quarantined_count"] == 0
    labels = [row["expected_label"] for row in result["clean_rows"]]
    assert labels == ["POSITIVE", "NEGATIVE", "POSITIVE"]
    # Whitespace is collapsed.
    assert result["clean_rows"][2]["text"] == "Wonderful experience overall"


def test_quarantines_empty_and_duplicate_rows_with_line_numbers():
    raw = (
        "text,expected_label\n"
        "Great service,POSITIVE\n"
        ",POSITIVE\n"
        "Great service,POSITIVE\n"
        "Terrible service,NEGATIVE\n"
    ).encode("utf-8")
    result = validate_generation_csv(raw)
    assert result["clean_count"] == 2
    assert result["quarantined_count"] == 2
    reasons = {row["row_number"]: row["reason"] for row in result["quarantined_rows"]}
    assert reasons[3] == "Empty or whitespace-only text"
    assert reasons[4] == "Duplicate text row"


def test_one_column_input_without_labels():
    raw = b"text\nThe crew were helpful.\nThe flight was delayed.\n"
    result = validate_generation_csv(raw)
    assert result["clean_count"] == 2
    assert all("expected_label" not in row for row in result["clean_rows"])


def test_unknown_labels_pass_through_upper_cased():
    raw = b"text,expected_label\nA story about markets,finance\n"
    result = validate_generation_csv(raw)
    assert result["clean_rows"][0]["expected_label"] == "FINANCE"


def test_bom_encoded_csv_is_accepted():
    raw = "text,expected_label\nGreat service,POSITIVE\n".encode("utf-8-sig")
    result = validate_generation_csv(raw)
    assert result["clean_count"] == 1


def test_missing_text_column_raises():
    with pytest.raises(ValueError, match="Missing required 'text' column"):
        validate_generation_csv(b"sentence,label\nHello,POSITIVE\n")


def test_empty_upload_raises():
    with pytest.raises(ValueError, match="empty"):
        validate_generation_csv(b"")


def test_invalid_utf8_raises():
    with pytest.raises(ValueError, match="UTF-8"):
        validate_generation_csv(b"text\n\xff\xfe not utf8\n")


def test_normalize_label_variants():
    assert normalize_label("LABEL_0") == "NEGATIVE"
    assert normalize_label("1") == "POSITIVE"
    assert normalize_label(" neg ") == "NEGATIVE"
    assert normalize_label("") is None
    assert normalize_label(None) is None
    assert normalize_label("sports") == "SPORTS"
