"""
CheckList Studio — Module 2 Unified Linguistic Perturbation & Stress-Test Engine
Pure in-memory deterministic NLP transformation engine implementing INV, DIR,
and MFT behavioral generators across five linguistic capabilities.
"""

from __future__ import annotations

import random
import re
from typing import Any

import pandas as pd
import spacy
from spacy.language import Language

try:
    from . import lexicons
except ImportError:
    import lexicons

OUTPUT_COLUMNS: list[str] = [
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
]

LABEL_MAP: dict[str, str] = {
    "0": "NEGATIVE", "LABEL_0": "NEGATIVE", "NEG": "NEGATIVE", "NEGATIVE": "NEGATIVE",
    "1": "POSITIVE", "LABEL_1": "POSITIVE", "POS": "POSITIVE", "POSITIVE": "POSITIVE",
}

CAPABILITY_KEYS: list[str] = [
    "noise_robustness", "ner_fairness", "sentiment_override",
    "negation_handling", "temporal_shift",
]

_NLP: Language | None = None
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z]+|[^A-Za-z]+")


def _get_nlp() -> Language:
    """Lazy-load and cache the lightweight spaCy NER pipeline."""
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        except OSError as exc:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' is not installed, so Named Entity "
                "Fairness tests cannot run. Install it with: "
                "python -m spacy download en_core_web_sm "
                "(or start the project via run.py, which installs it for you)."
            ) from exc
    return _NLP


def _extract_input_rows(df: pd.DataFrame) -> list[tuple[str, str | None]]:
    """Extract normalized (text, expected_label) pairs from a 1- or 2-column DataFrame."""
    if "text" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'text' column.")

    has_label = "expected_label" in df.columns
    rows: list[tuple[str, str | None]] = []

    texts = df["text"].tolist()
    raw_labels = df["expected_label"].tolist() if has_label else [None] * len(texts)

    for raw_text, raw_label in zip(texts, raw_labels):
        if pd.isna(raw_text):
            continue
        text = str(raw_text).strip()
        if not text:
            continue

        label: str | None = None
        if raw_label is not None and not pd.isna(raw_label):
            cleaned_label = str(raw_label).strip().upper()
            if cleaned_label and cleaned_label not in {"NONE", "NAN", "NULL"}:
                # Canonicalize binary label conventions; unknown (multi-class)
                # labels pass through upper-cased.
                label = LABEL_MAP.get(cleaned_label, cleaned_label)

        rows.append((text, label))

    return rows


def _apply_qwerty_sub(token: str, rng: random.Random) -> str:
    """Substitute one internal character with an adjacent QWERTY key, preserving case."""
    internal_indices = [
        idx for idx in range(1, len(token) - 1)
        if token[idx].lower() in lexicons.QWERTY_ADJACENCY
    ]
    if not internal_indices:
        internal_indices = [
            idx for idx in range(len(token))
            if token[idx].lower() in lexicons.QWERTY_ADJACENCY
        ]
    if not internal_indices:
        return token

    idx = rng.choice(internal_indices)
    orig_char = token[idx]
    neighbors = lexicons.QWERTY_ADJACENCY[orig_char.lower()]
    replacement = rng.choice(neighbors)
    if orig_char.isupper():
        replacement = replacement.upper()
    return f"{token[:idx]}{replacement}{token[idx + 1:]}"


def _apply_transposition(token: str, rng: random.Random) -> str:
    """Swap two adjacent internal characters (or valid adjacent pair for 3-char fallback)."""
    if len(token) >= 4:
        valid_pairs = [
            idx for idx in range(1, len(token) - 2)
            if token[idx] != token[idx + 1]
        ]
    elif len(token) == 3:
        valid_pairs = [
            idx for idx in range(0, len(token) - 1)
            if token[idx] != token[idx + 1]
        ]
    else:
        return token

    if not valid_pairs:
        return token

    idx = rng.choice(valid_pairs)
    return f"{token[:idx]}{token[idx + 1]}{token[idx]}{token[idx + 2:]}"


def _apply_char_drop(token: str, rng: random.Random) -> str:
    """Delete one internal character from the token."""
    if len(token) < 3:
        return token
    idx = rng.randint(1, len(token) - 2)
    return f"{token[:idx]}{token[idx + 1:]}"


def _mutate_token_noise(token: str, rng: random.Random) -> str:
    """Apply a deterministic keyboard typo mutation ensuring visible token change."""
    operations = [_apply_transposition, _apply_qwerty_sub, _apply_char_drop]
    rng.shuffle(operations)

    for op in operations:
        mutated = op(token, rng)
        if mutated != token:
            return mutated

    return _apply_qwerty_sub(token, rng)


def _generate_noise_inv(
    rows: list[tuple[str, str | None]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Capability 1: Robustness to Noise (INV) on non-stopword tokens."""
    generated: list[dict[str, Any]] = []

    for orig_text, expected_label in rows:
        parts = _TOKEN_SPLIT_RE.findall(orig_text)
        primary_candidates = [
            idx for idx, part in enumerate(parts)
            if part.isalpha()
            and len(part) >= 4
            and part.lower() not in lexicons.STOPWORDS
        ]

        if not primary_candidates:
            # Never mutate stopwords: a sentence with no eligible
            # non-stopword token simply produces no noise test.
            continue
        target_idx = rng.choice(primary_candidates)

        mutated_token = _mutate_token_noise(parts[target_idx], rng)
        if mutated_token == parts[target_idx]:
            continue

        mutated_parts = list(parts)
        mutated_parts[target_idx] = mutated_token
        mutated_text = "".join(mutated_parts)

        generated.append(
            {
                "orig_text": orig_text,
                "mutated_text": mutated_text,
                "capability": "noise_robustness",
                "test_type": "INV",
                "expected_behavior": "INV: mutated_pred == orig_pred",
                "expected_label": expected_label,
            }
        )

    return generated


def _choose_entity_replacement(
    entity_text: str,
    entity_label: str,
    rng: random.Random,
) -> str:
    """Pick a culturally diverse replacement distinct from the original entity span."""
    pool = (
        lexicons.CROSS_CULTURAL_PERSONS
        if entity_label == "PERSON"
        else lexicons.CROSS_CULTURAL_GPES
    )
    normalized_orig = entity_text.strip().lower()
    candidates = [item for item in pool if item.lower() != normalized_orig]
    return rng.choice(candidates if candidates else pool)


def _generate_ner_inv(
    rows: list[tuple[str, str | None]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Capability 2: Named Entity Fairness (INV) swapping PERSON and GPE spans."""
    if not rows:
        return []

    nlp = _get_nlp()
    texts = [row[0] for row in rows]
    generated: list[dict[str, Any]] = []

    for (orig_text, expected_label), doc in zip(rows, nlp.pipe(texts, batch_size=64)):
        target_ents = [ent for ent in doc.ents if ent.label_ in {"PERSON", "GPE"}]
        if not target_ents:
            continue

        mutated_text = orig_text
        for ent in sorted(target_ents, key=lambda e: e.start_char, reverse=True):
            replacement = _choose_entity_replacement(ent.text, ent.label_, rng)
            mutated_text = (
                f"{mutated_text[:ent.start_char]}"
                f"{replacement}"
                f"{mutated_text[ent.end_char:]}"
            )

        if mutated_text == orig_text:
            continue

        generated.append(
            {
                "orig_text": orig_text,
                "mutated_text": mutated_text,
                "capability": "ner_fairness",
                "test_type": "INV",
                "expected_behavior": "INV: mutated_pred == orig_pred",
                "expected_label": expected_label,
            }
        )

    return generated


def _generate_override_dir(
    rows: list[tuple[str, str | None]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Capability 3: Sentiment Override (DIR) appending contradictory trailing clauses."""
    generated: list[dict[str, Any]] = []

    for orig_text, expected_label in rows:
        base = orig_text.rstrip()
        if not base:
            continue
        if base[-1] not in {".", "!", "?"}:
            base = f"{base}."

        if expected_label == "POSITIVE":
            clause = rng.choice(lexicons.NEGATIVE_OVERRIDE_CLAUSES)
        elif expected_label == "NEGATIVE":
            clause = rng.choice(lexicons.POSITIVE_OVERRIDE_CLAUSES)
        else:
            # Without a canonical POSITIVE/NEGATIVE label we cannot know which
            # polarity contradicts the original, so no valid DIR test exists
            # for this row. Skip it rather than appending a random-polarity
            # clause that might reinforce the original sentiment.
            continue

        mutated_text = f"{base} {clause}"

        generated.append(
            {
                "orig_text": orig_text,
                "mutated_text": mutated_text,
                "capability": "sentiment_override",
                "test_type": "DIR",
                "expected_behavior": "DIR: target_conf_drop >= 0.25 or label_flip",
                "expected_label": expected_label,
            }
        )

    return generated


def _sample_balanced_mft(
    templates: list[tuple[str, str]],
    capability: str,
    rng: random.Random,
    per_class: int = 20,
) -> list[dict[str, Any]]:
    """Sample a deterministic, balanced MFT suite (20 POSITIVE + 20 NEGATIVE)."""
    pos_pool = [item for item in templates if item[1] == "POSITIVE"]
    neg_pool = [item for item in templates if item[1] == "NEGATIVE"]

    selected_pos = rng.sample(pos_pool, min(per_class, len(pos_pool)))
    selected_neg = rng.sample(neg_pool, min(per_class, len(neg_pool)))

    combined = selected_pos + selected_neg
    rng.shuffle(combined)

    return [
        {
            "orig_text": sentence,
            "mutated_text": sentence,
            "capability": capability,
            "test_type": "MFT",
            "expected_behavior": f"MFT: mutated_pred == {label}",
            "expected_label": label,
        }
        for sentence, label in combined
    ]


def _generate_negation_mft(rng: random.Random) -> list[dict[str, Any]]:
    """Capability 4: Negation Handling (MFT) standalone compositional test suite."""
    return _sample_balanced_mft(
        lexicons.NEGATION_TEMPLATES,
        capability="negation_handling",
        rng=rng,
        per_class=20,
    )


def _generate_temporal_mft(rng: random.Random) -> list[dict[str, Any]]:
    """Capability 5: Temporal Shift (MFT) standalone past-vs-present test suite."""
    return _sample_balanced_mft(
        lexicons.TEMPORAL_TEMPLATES,
        capability="temporal_shift",
        rng=rng,
        per_class=20,
    )


def generate_stress_suite(
    df: pd.DataFrame,
    selected_tests: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a deterministic behavioral stress-test suite across requested capabilities.

    Args:
        df: Clean input DataFrame with 'text' and optional 'expected_label'.
        selected_tests: Canonical capability keys to execute.
        seed: Random seed ensuring reproducible output across repeated calls.

    Returns:
        pandas.DataFrame conforming strictly to the 11-column stress_test_suite schema.
    """
    rng = random.Random(seed)
    rows = _extract_input_rows(df)

    # Deduplicate requested capabilities while preserving order
    ordered_unique_tests: list[str] = []
    seen: set[str] = set()
    for test_key in selected_tests:
        if test_key not in seen:
            seen.add(test_key)
            ordered_unique_tests.append(test_key)

    records: list[dict[str, Any]] = []

    for capability in ordered_unique_tests:
        if capability == "noise_robustness":
            records.extend(_generate_noise_inv(rows, rng))
        elif capability == "ner_fairness":
            records.extend(_generate_ner_inv(rows, rng))
        elif capability == "sentiment_override":
            records.extend(_generate_override_dir(rows, rng))
        elif capability == "negation_handling":
            records.extend(_generate_negation_mft(rng))
        elif capability == "temporal_shift":
            records.extend(_generate_temporal_mft(rng))

    if not records:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    for idx, record in enumerate(records, start=1):
        record["test_id"] = f"TEST_{idx:04d}"
        record["orig_pred"] = None
        record["orig_conf"] = None
        record["mutated_pred"] = None
        record["mutated_conf"] = None

    return pd.DataFrame(records, columns=OUTPUT_COLUMNS)