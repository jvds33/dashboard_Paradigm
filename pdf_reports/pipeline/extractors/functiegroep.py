"""Functiegroep / categorical distribution extractor."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Verdeling van een categorische kolom als horizontal-bar-data.

    Geport uit kto_cards.py:create_functiegroep_card (lines 691-774). Het
    origineel had een hard-coded FUNCTIE_MAP {label -> code}. Deze generieke
    versie ondersteunt zowel een rauwe categorische kolom als een optionele
    `value_map` waarmee numerieke codes naar labels worden vertaald.

    Config schema:
        extractor: functiegroep
        column: <column name>
        value_map:                 # optioneel
            "Directie/werkgever": 1
            "HR": 2
    """
    col = config.get("column")
    value_map: dict = config.get("value_map") or {}

    if col is None or col not in df.columns:
        return {"type": "functiegroep", "items": []}

    series = df[col].dropna()
    total = int(len(series))
    if total == 0:
        return {"type": "functiegroep", "items": []}

    items = []
    if value_map:
        for label, code in value_map.items():
            try:
                code_float = float(code)
                count = int((pd.to_numeric(series, errors="coerce") == code_float).sum())
            except (TypeError, ValueError):
                count = int((series.astype(str) == str(code)).sum())
            if count > 0:
                items.append(
                    {
                        "label": label,
                        "value": count,
                        "percent": int(round((count / total) * 100)),
                    }
                )
    else:
        counts = series.astype(str).value_counts()
        for label, count in counts.items():
            items.append(
                {
                    "label": str(label),
                    "value": int(count),
                    "percent": int(round((int(count) / total) * 100)),
                }
            )

    items.sort(key=lambda it: it["value"], reverse=True)
    return {"type": "functiegroep", "items": items}
