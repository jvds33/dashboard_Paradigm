"""Stacked Likert distribution extractor (1-N scale)."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Stacked horizontal likert verdeling per vraag.

    Config schema:
        extractor: stacked_likert
        scale_min: 1            # default 1
        scale_max: 5            # default 5
        questions:
          - label: "Praktische toepasbaarheid"
            column: "Blok 5_Bedrijfsarts_page145_Question1"
          - label: "Schriftelijke communicatie"
            column: "Blok 5_Bedrijfsarts_page145_Question7"

    Output:
        {
          "type": "stacked_likert",
          "scale": [1, 5],
          "rows": [
            {
              "label": "Praktische toepasbaarheid",
              "n": 34,
              "mean": 4.1,
              "counts": [0, 1, 4, 18, 11],
              "percents": [0, 3, 12, 53, 32]
            },
            ...
          ]
        }
    """
    scale_min = int(config.get("scale_min", 1))
    scale_max = int(config.get("scale_max", 5))
    if scale_max < scale_min:
        scale_max = scale_min
    scale_values = list(range(scale_min, scale_max + 1))
    scale_len = len(scale_values)

    questions = config.get("questions") or []
    rows = []
    for q in questions:
        label = q.get("label") if isinstance(q, dict) else None
        col = q.get("column") if isinstance(q, dict) else None

        if not col or col not in df.columns:
            rows.append(
                {
                    "label": label,
                    "n": 0,
                    "mean": None,
                    "counts": [0] * scale_len,
                    "percents": [0] * scale_len,
                }
            )
            continue

        series = pd.to_numeric(df[col], errors="coerce").dropna()
        series = series[series.isin(scale_values)]
        n = int(len(series))
        if n == 0:
            rows.append(
                {
                    "label": label,
                    "n": 0,
                    "mean": None,
                    "counts": [0] * scale_len,
                    "percents": [0] * scale_len,
                }
            )
            continue

        counts = [int((series == v).sum()) for v in scale_values]
        percents = [int(round(c / n * 100)) for c in counts]
        mean = round(float(series.mean()), 2)

        rows.append(
            {
                "label": label,
                "n": n,
                "mean": mean,
                "counts": counts,
                "percents": percents,
            }
        )

    out = {
        "type": "stacked_likert",
        "scale": [scale_min, scale_max],
        "rows": rows,
    }
    # Pass through `show_counts` from YAML config so the React component
    # can display absolute counts instead of percentages (used for low-n
    # blocks like the Verzuimcoach professional questions).
    if config.get("show_counts"):
        out["showCounts"] = True
    return out
