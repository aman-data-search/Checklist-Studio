"""CheckList Studio — Module 1 FastAPI backend.

Wires the three backend modules together:

* ``POST /generate-suite``  Module 1 validator -> Module 2 perturbations
* ``POST /evaluate-suite``  Module 3 evaluator
* ``GET  /health``          liveness probe (used by run.py)

Run from the repository root::

    uvicorn backend.main:app --port 8000
"""

from __future__ import annotations

import io
import json
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.validator import validate_generation_csv
from core.evaluator import evaluate_suite
from core.perturbations import CAPABILITY_KEYS, generate_stress_suite

app = FastAPI(
    title="CheckList Studio API",
    version="1.0.0",
    description=(
        "Model-agnostic behavioral stress-testing for NLP text classifiers "
        "(CheckList INV / DIR / MFT). Stage 1 generates a stress suite, "
        "Stage 2 inference runs locally on the user's model, Stage 3 "
        "evaluates the completed suite."
    ),
)


class QuarantinedItem(BaseModel):
    row_number: int
    reason: str
    raw_data: dict[str, Any] = Field(default_factory=dict)


class GenerateSuiteResponse(BaseModel):
    suite_csv: str
    clean_count: int
    quarantined_count: int
    test_count: int
    quarantine: list[QuarantinedItem] = Field(default_factory=list)
    quarantined_rows: list[QuarantinedItem] = Field(default_factory=list)


class EvaluateSuiteResponse(BaseModel):
    kpis: dict[str, Any]
    heatmap: list[dict[str, Any]]
    failure_breakdown: list[dict[str, Any]]
    results: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "checklist-studio", "capabilities": CAPABILITY_KEYS}


@app.post("/generate-suite", response_model=GenerateSuiteResponse)
async def generate_suite(
    file: UploadFile = File(...),
    selected_tests: str = Form(...),
) -> GenerateSuiteResponse:
    """Stage 1: validate an uploaded CSV and generate a stress-test suite.

    ``selected_tests`` is a JSON list of capability keys, e.g.
    ``["noise_robustness", "negation_handling"]``.
    """
    try:
        selected = json.loads(selected_tests)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="selected_tests must be a JSON list of capability keys.",
        ) from exc
    if not isinstance(selected, list) or not selected:
        raise HTTPException(
            status_code=400,
            detail="selected_tests must be a non-empty JSON list of capability keys.",
        )
    unknown = [key for key in selected if key not in CAPABILITY_KEYS]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown capability keys: {unknown}. Valid keys: {CAPABILITY_KEYS}",
        )

    raw_bytes = await file.read()
    try:
        validated = validate_generation_csv(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    clean_rows = validated["clean_rows"]
    if not clean_rows:
        raise HTTPException(
            status_code=400,
            detail="No usable rows remained after validation/quarantine.",
        )

    input_df = pd.DataFrame(
        {
            "text": [row["text"] for row in clean_rows],
            "expected_label": [row.get("expected_label") for row in clean_rows],
        }
    )
    try:
        suite = generate_stress_suite(input_df, selected, seed=42)
    except RuntimeError as exc:  # e.g. spaCy model missing
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    quarantined = validated["quarantined_rows"]
    return GenerateSuiteResponse(
        suite_csv=suite.to_csv(index=False),
        clean_count=validated["clean_count"],
        quarantined_count=validated["quarantined_count"],
        test_count=int(len(suite)),
        quarantine=quarantined,
        quarantined_rows=quarantined,
    )


@app.post("/evaluate-suite", response_model=EvaluateSuiteResponse)
async def evaluate_suite_endpoint(file: UploadFile = File(...)) -> EvaluateSuiteResponse:
    """Stage 3: score a completed evaluated_suite.csv (Module 3)."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded evaluated CSV is empty.")
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    except Exception as exc:  # pandas parser/encoding errors
        raise HTTPException(
            status_code=400, detail=f"Could not parse uploaded CSV: {exc}"
        ) from exc

    try:
        result = evaluate_suite(df)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return EvaluateSuiteResponse(
        kpis=result["kpis"],
        heatmap=result["heatmap"],
        failure_breakdown=result["failure_breakdown"],
        results=result["results"],
    )
