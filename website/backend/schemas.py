"""Pydantic response schemas for the CADICA demo API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionResult(BaseModel):
    label: str
    confidence: float
    lesion_probability: float | None = None
    probabilities: dict[str, float]
    threshold: float


class PredictionInput(BaseModel):
    filename: str | None = None
    content_type: str | None = None
    width: int
    height: int


class PredictResponse(BaseModel):
    prediction: PredictionResult
    verification: dict[str, Any] = Field(default_factory=dict)
    roi_gate: dict[str, Any] = Field(default_factory=dict)
    model: dict[str, Any]
    input: PredictionInput
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    error: str | None = None
    model: dict[str, Any]
    roi_gate: dict[str, Any] = Field(default_factory=dict)
    catalog: dict[str, Any]


class SampleListResponse(BaseModel):
    dataset: str
    notice: str
    license_note: str
    samples: list[dict[str, Any]]
