"""Respondenten per periode (maand of kwartaal) voor doorlopende onderzoeken."""

from __future__ import annotations

import pandas as pd

_DUTCH_MONTHS_SHORT = [
    "jan", "feb", "mrt", "apr", "mei", "jun",
    "jul", "aug", "sep", "okt", "nov", "dec",
]


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Aantal respondenten per kalenderperiode.

    Bedoeld voor labels waar de vragenlijst doorlopend openstaat in plaats van
    in afgebakende golven. Resolu meet per jaar en gebruikt daarvoor
    ``filter.comparison`` met een trend-delta; Sazyes loopt continu, dus daar
    is de vraag niet "hoeveel beter dan vorig jaar" maar "hoe verdeelt de
    respons zich over de tijd".

    Bewust géén gemiddelde score per periode: bij Sazyes zitten er 4 tot 31
    respondenten in een kwartaal (op NPS 0 tot 20), en een NPS per kwartaal
    zou dan vooral ruis meten.

    Config schema:
        extractor: period_counts
        date_column: sys_updated   # default
        period: quarter|month      # default quarter
        use_full_df: true|false    # default false — true telt iedereen die
                                   # de vragenlijst opende, false alleen de
                                   # analyseset (na require_columns/status)
        _full_df: <DataFrame>      # door pipeline geinjecteerd

    Output:
        {
          "type": "period_counts",
          "items": [{"label": "Q3 2025", "value": 12}, ...],
          "n": 85,
          "period": "quarter"
        }

    Perioden zonder respondenten tussen de eerste en laatste meting krijgen
    value 0 en blijven staan — een gat in een tijdreeks moet zichtbaar zijn,
    niet weggelaten.
    """
    date_column = config.get("date_column", "sys_updated")
    period = config.get("period", "quarter")
    source = df
    if config.get("use_full_df") and config.get("_full_df") is not None:
        source = config["_full_df"]

    if date_column not in getattr(source, "columns", []):
        return {"type": "period_counts", "items": [], "n": 0, "period": period}

    dates = pd.to_datetime(source[date_column], errors="coerce").dropna()
    if dates.empty:
        return {"type": "period_counts", "items": [], "n": 0, "period": period}

    freq = "M" if period == "month" else "Q"
    periods = dates.dt.to_period(freq)
    counts = periods.value_counts()

    # Volledige, aaneengesloten reeks van eerste t/m laatste periode.
    full_range = pd.period_range(periods.min(), periods.max(), freq=freq)

    def _label(p) -> str:
        if period == "month":
            return f"{_DUTCH_MONTHS_SHORT[p.month - 1]} {p.year}"
        return f"Q{p.quarter} {p.year}"

    items = [
        {"label": _label(p), "value": int(counts.get(p, 0))} for p in full_range
    ]

    return {
        "type": "period_counts",
        "items": items,
        "n": int(len(dates)),
        "period": period,
    }
