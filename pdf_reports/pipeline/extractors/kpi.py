"""KPI extractor: a single numeric metric for a column."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Losse KPI.

    Config schema:
        extractor: kpi
        column: <column name>
        label: <display label, optional>
        format: <optional format hint, e.g. "int", "float1">

    Defensief: als de kolom ontbreekt of leeg is, wordt value=None geretourneerd.
    """
    col = config.get("column")
    label = config.get("label", col)
    fmt = config.get("format")

    if col is None or col not in df.columns:
        return {"type": "kpi", "label": label, "value": None, "format": fmt, "trend": None}

    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(series) == 0:
        return {"type": "kpi", "label": label, "value": None, "format": fmt, "trend": None}

    value = float(series.mean())
    if value == int(value):
        value = int(value)
    return {"type": "kpi", "label": label, "value": value, "format": fmt, "trend": None}
