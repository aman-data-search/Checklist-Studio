from __future__ import annotations

import io
from typing import Any
import pandas as pd

LABEL_MAP: dict[str, str] = {
    "0": "NEGATIVE",
    "LABEL_0": "NEGATIVE",
    "NEG": "NEGATIVE",
    "NEGATIVE": "NEGATIVE",
    "1": "POSITIVE",
    "LABEL_1": "POSITIVE",
    "POS": "POSITIVE",
    "POSITIVE": "POSITIVE",
}


def decode_csv_bytes(raw_bytes: bytes) -> str:
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File must be valid UTF-8 encoded CSV text.") from exc


def normalize_label(raw_label: Any) -> str | None:
    if raw_label is None or pd.isna(raw_label):
        return None
    cleaned = str(raw_label).strip().upper()
    if not cleaned:
        return None
    return LABEL_MAP.get(cleaned, cleaned)


def validate_generation_csv(raw_bytes: bytes) -> dict[str, Any]:
    text_data = decode_csv_bytes(raw_bytes)
    try:
        df = pd.read_csv(io.StringIO(text_data), dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("Uploaded CSV contains no data rows.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Uploaded file is not a well-formed CSV: {exc}") from exc
    df.columns = [col.strip() for col in df.columns]

    if "text" not in df.columns:
        raise ValueError("Missing required 'text' column in uploaded CSV.")

    has_expected_label = "expected_label" in df.columns
    clean_rows: list[dict[str, Any]] = []
    quarantined_rows: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for idx, row in df.iterrows():
        row_num = int(idx) + 2
        cleaned_text = " ".join(str(row.get("text", "")).split()).strip()

        if not cleaned_text:
            quarantined_rows.append({
                "row_number": row_num,
                "reason": "Empty or whitespace-only text",
                "raw_data": row.to_dict(),
            })
            continue

        if cleaned_text in seen_texts:
            quarantined_rows.append({
                "row_number": row_num,
                "reason": "Duplicate text row",
                "raw_data": row.to_dict(),
            })
            continue

        seen_texts.add(cleaned_text)
        item: dict[str, Any] = {"id": len(clean_rows) + 1, "text": cleaned_text}
        if has_expected_label:
            item["expected_label"] = normalize_label(row.get("expected_label"))
        clean_rows.append(item)

    return {
        "clean_rows": clean_rows,
        "quarantined_rows": quarantined_rows,
        "clean_count": len(clean_rows),
        "quarantined_count": len(quarantined_rows),
    }