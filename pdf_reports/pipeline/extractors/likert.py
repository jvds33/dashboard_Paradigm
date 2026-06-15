"""Likert (1-5) extractor for satisfaction-style questions."""

from __future__ import annotations

import numpy as np
import pandas as pd


_TXT2CODE = {
    "zeer ontevreden": 1, "very dissatisfied": 1,
    "ontevreden": 2, "dissatisfied": 2,
    "neutraal": 3, "neutral": 3,
    "tevreden": 4, "satisfied": 4,
    "zeer tevreden": 5, "very satisfied": 5,
    "geen mening": np.nan, "nvt": np.nan,
}


def _normalize(series: pd.Series) -> pd.Series:
    sn = pd.to_numeric(series, errors="coerce")
    if sn.notna().any():
        return sn.where(sn.isin([1, 2, 3, 4, 5]), np.nan)
    st = series.astype(str).str.strip().str.lower().map(_TXT2CODE)
    return pd.to_numeric(st, errors="coerce")


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Aggregeer Likert 1-5 antwoorden tot percentages negatief/neutraal/positief.

    Geport uit kto_cards.py:create_aspecten_likert_card (lines 973-1108). De
    React Likert-component visualiseert deze rijen als horizontale stacked
    bars. Hier aggregeren we 1-2 -> negatief, 3 -> neutraal, 4-5 -> positief.
    Optioneel wordt het gewogen gemiddelde (mean) op de 1-5 schaal meegestuurd.

    Config schema:
        extractor: likert
        columns:
            "Aspect A": kolomnaam_a
            "Aspect B": kolomnaam_b
    """
    columns: dict = config.get("columns", {}) or {}
    rows = []
    for label, col in columns.items():
        if col not in df.columns:
            rows.append(
                {
                    "label": label,
                    "negatief": 0,
                    "neutraal": 0,
                    "positief": 0,
                    "n": 0,
                    "mean": None,
                }
            )
            continue
        series = _normalize(df[col]).dropna().astype(int)
        n = int(len(series))
        if n == 0:
            rows.append(
                {
                    "label": label,
                    "negatief": 0,
                    "neutraal": 0,
                    "positief": 0,
                    "n": 0,
                    "mean": None,
                }
            )
            continue
        negatief = int(((series == 1) | (series == 2)).sum())
        neutraal = int((series == 3).sum())
        positief = int(((series == 4) | (series == 5)).sum())

        pct_neg = int(round(negatief / n * 100))
        pct_neu = int(round(neutraal / n * 100))
        pct_pos = 100 - pct_neg - pct_neu  # ensure they sum to 100
        mean = round(float(series.mean()), 2)

        rows.append(
            {
                "label": label,
                "negatief": pct_neg,
                "neutraal": pct_neu,
                "positief": pct_pos,
                "n": n,
                "mean": mean,
            }
        )

    return {"type": "likert", "rows": rows}
