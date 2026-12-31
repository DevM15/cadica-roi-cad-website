"""Dataset metadata helpers, including CADICA clinical metadata.xlsx."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


def normalize_patient_id(value: Any) -> str | None:
    """Normalize CADICA patient identifiers (1 -> 'p1', 'p1' -> 'p1')."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    text = text.split(".")[0]
    if text.lower().startswith("p"):
        return text.lower()
    return f"p{text}"


def _to_python_scalar(value: Any) -> Any:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def load_cadica_metadata(xlsx_path: Path | str) -> dict[str, dict[str, Any]]:
    """Read CADICA metadata.xlsx and return {patient_id: {column: value}}."""
    path = Path(xlsx_path)
    if not path.is_file():
        raise FileNotFoundError(f"CADICA metadata file not found: {path}")
    frame = pd.read_excel(path)
    if frame.empty:
        return {}
    id_column = "Patient ID" if "Patient ID" in frame.columns else frame.columns[0]
    metadata: dict[str, dict[str, Any]] = {}
    for _, row in frame.iterrows():
        patient_id = normalize_patient_id(row[id_column])
        if patient_id is None:
            continue
        metadata[patient_id] = {
            str(column): _to_python_scalar(row[column]) for column in frame.columns
        }
    return metadata


def summarize_cadica_metadata(metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize key clinical fields without inventing missing values."""
    if not metadata:
        return {"available": False, "patients": 0, "columns": []}

    columns = sorted({key for record in metadata.values() for key in record})
    sex_counts = Counter(
        record.get("Sex") for record in metadata.values() if record.get("Sex") is not None
    )
    vessels_counts = Counter(
        str(record.get("Number of vessels affected"))
        for record in metadata.values()
        if record.get("Number of vessels affected") is not None
    )
    max_degree_counts = Counter(
        str(record.get("Maximum degree of the coronary artery involvement"))
        for record in metadata.values()
        if record.get("Maximum degree of the coronary artery involvement") is not None
    )
    return {
        "available": True,
        "patients": len(metadata),
        "columns": columns,
        "sex_distribution": dict(sex_counts),
        "number_of_vessels_affected": dict(vessels_counts),
        "maximum_degree_values_raw": dict(max_degree_counts),
        "note": "Maximum degree values are free-text clinical entries and are not normalized per lesion.",
    }
