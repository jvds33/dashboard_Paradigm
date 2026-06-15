"""Open-answer / themes extractor."""

from __future__ import annotations

import json
from typing import Dict, List

import pandas as pd


_MAX_THEMES = 6
_MAX_QUOTES = 3


def _parse_cell(cell) -> Dict[str, str]:
    if isinstance(cell, dict):
        return {str(k): ("" if v is None else str(v)) for k, v in cell.items()}
    if isinstance(cell, str):
        try:
            obj = json.loads(cell)
            if isinstance(obj, dict):
                return {str(k): ("" if v is None else str(v)) for k, v in obj.items()}
        except Exception:
            return {}
    return {}


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Aggregate themes + representative quotes from a JSON ``THEMES``-style column.

    Geport uit kto_cards.py:create_open_answer_analysis_card (lines 1457-1650).
    De ``THEMES`` kolom bevat per rij een JSON-string die mapt van thema-naam
    naar quote. Per thema:
      - count = aantal unieke rijen waarin het thema voorkomt
      - quotes = max ``_MAX_QUOTES`` langste quotes (langste eerst)
    Themes worden gesorteerd op count desc en geknipt op ``_MAX_THEMES``.

    Config schema:
        extractor: open_answers
        themes_column: THEMES        # default
    """
    column = config.get("themes_column", "THEMES")
    if column not in df.columns:
        return {"type": "open_answers", "themes": []}

    sub = df[df[column].notna()]
    if len(sub) == 0:
        return {"type": "open_answers", "themes": []}

    counts: Dict[str, int] = {}
    quotes: Dict[str, List[str]] = {}

    for _, row in sub.iterrows():
        mapping = _parse_cell(row[column])
        if not mapping:
            continue
        seen_in_row = set()
        for theme, quote in mapping.items():
            theme = str(theme).strip()
            if not theme or theme in seen_in_row:
                continue
            seen_in_row.add(theme)
            counts[theme] = counts.get(theme, 0) + 1
            q = (quote or "").strip()
            if q:
                quotes.setdefault(theme, []).append(q)

    if not counts:
        return {"type": "open_answers", "themes": []}

    sorted_themes = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:_MAX_THEMES]

    out = []
    for name, count in sorted_themes:
        theme_quotes = sorted(quotes.get(name, []), key=len, reverse=True)[:_MAX_QUOTES]
        out.append({"name": name, "count": int(count), "quotes": theme_quotes})

    return {"type": "open_answers", "themes": out}
