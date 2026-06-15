"""Categorical distribution extractor with optional value labels."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Categorische telling van een enkele kolom.

    Config schema:
        extractor: categorical
        column: <kolom>
        value_labels:               # optioneel — codes naar labels
            1: "0-1 jaar"
            2: "1-3 jaar"
        sort: count|label|preserve  # default count desc
        max_items: 8                # optioneel

    Output:
        {
          "type": "categorical",
          "items": [
            {"label": "0-1 jaar", "value": 12, "percent": 35},
            ...
          ],
          "n": 34
        }
    """
    col = config.get("column")
    value_labels: dict = config.get("value_labels") or {}
    sort_mode = config.get("sort", "count")
    max_items = config.get("max_items")

    if col is None or col not in df.columns:
        return {"type": "categorical", "items": [], "n": 0}

    series = df[col].dropna()
    n = int(len(series))
    if n == 0:
        return {"type": "categorical", "items": [], "n": 0}

    items = []
    if value_labels:
        # Preserve YAML order for "preserve" sort mode.
        for code, label in value_labels.items():
            try:
                code_float = float(code)
                count = int(
                    (pd.to_numeric(series, errors="coerce") == code_float).sum()
                )
            except (TypeError, ValueError):
                count = int((series.astype(str) == str(code)).sum())
            if count > 0:
                items.append(
                    {
                        "label": str(label),
                        "value": count,
                        "percent": int(round((count / n) * 100)),
                    }
                )
    else:
        counts = series.astype(str).value_counts()
        for label, count in counts.items():
            items.append(
                {
                    "label": str(label),
                    "value": int(count),
                    "percent": int(round((int(count) / n) * 100)),
                }
            )

    if sort_mode == "count":
        items.sort(key=lambda it: it["value"], reverse=True)
    elif sort_mode == "label":
        items.sort(key=lambda it: it["label"])
    # "preserve" leaves insertion order (value_labels yaml order or value_counts order)

    if isinstance(max_items, int) and max_items > 0:
        items = items[:max_items]

    return {"type": "categorical", "items": items, "n": n}
