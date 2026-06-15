"""Distribution extractor for ordinal scales (e.g. 0-10 NPS scoreverdeling)."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """0-10 (of generieke) score-verdeling voor een numerieke kolom.

    Geport uit kto_cards.py:plot_aanbeveling_distribution (lines 193-231).
    De extractor bouwt counts per integer waarde tussen scale[0] en scale[1].
    """
    col = config.get("column")
    scale = config.get("scale", [0, 10])
    lo, hi = int(scale[0]), int(scale[1])

    if col is None or col not in df.columns:
        return {
            "type": "distribution",
            "scale": [lo, hi],
            "counts": {str(i): 0 for i in range(lo, hi + 1)},
            "n": 0,
            "mean": None,
        }

    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(series) == 0:
        return {
            "type": "distribution",
            "scale": [lo, hi],
            "counts": {str(i): 0 for i in range(lo, hi + 1)},
            "n": 0,
            "mean": None,
        }

    series_int = series.round().astype(int)
    counts = {str(i): int((series_int == i).sum()) for i in range(lo, hi + 1)}
    return {
        "type": "distribution",
        "scale": [lo, hi],
        "counts": counts,
        "n": int(len(series)),
        "mean": round(float(series.mean()), 2),
    }
