"""Professionals card: stacked likert + quote list combined."""

from __future__ import annotations

import pandas as pd

from . import quote_list, stacked_likert


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Combineer stacked likert vragen met een quote-blok in één kaart.

    Config schema:
        extractor: professionals_card
        scale_min: 1                # optioneel, default 1
        scale_max: 5                # optioneel, default 5
        questions:
          - label: "Praktische toepasbaarheid"
            column: "..."
          - label: "Schriftelijke communicatie"
            column: "..."
          - label: "Adviserende rol"
            column: "..."
        quotes_column: "Blok 5_Bedrijfsarts_toelichting_page146_Text"
        max_quotes: 0          # 0 = geen limiet (alle zinvolle citaten)
        min_length: 3         # optioneel

    Output:
        {
          "type": "professionals_card",
          "scale": [1, 5],
          "rows": [...],     # zelfde shape als stacked_likert.rows
          "quotes": [...],
          "n": 34,           # max n over de likert-vragen
          "quotes_n": 18     # aantal zinvolle citaten (zelfde als len(quotes) zonder cap)
        }
    """
    likert_cfg = {
        "scale_min": config.get("scale_min", 1),
        "scale_max": config.get("scale_max", 5),
        "questions": config.get("questions") or [],
    }
    likert_out = stacked_likert.extract(df, likert_cfg)

    quotes_cfg = {
        "column": config.get("quotes_column"),
        "max_quotes": int(config.get("max_quotes", 0)),
        "min_length": int(config.get("min_length", 3)),
    }
    # Forward AI-classification filter (keep_column / keep_value) so the
    # toelichtingen onder een Professional-blok dezelfde curatie krijgen
    # als een losse quote_list. Zonder dit zouden alle quotes (ook
    # "n.v.t."/"geen aanvulling") in de PDF belanden.
    if config.get("keep_column"):
        quotes_cfg["keep_column"] = config["keep_column"]
    if config.get("keep_value") is not None:
        quotes_cfg["keep_value"] = config["keep_value"]
    # Bronvermelding per citaat (bv. organisatienaam) — bij een CX-rapportage
    # is een citaat pas actionable als je weet wie het zei.
    if config.get("attribution_column"):
        quotes_cfg["attribution_column"] = config["attribution_column"]
    quotes_out = quote_list.extract(df, quotes_cfg)

    rows = likert_out.get("rows", []) or []
    n = max((r.get("n", 0) for r in rows), default=0)
    quotes_n = int(quotes_out.get("n", 0))

    return {
        "type": "professionals_card",
        "scale": likert_out.get("scale", [1, 5]),
        "rows": rows,
        "quotes": quotes_out.get("quotes", []),
        "n": int(n),
        "quotes_n": quotes_n,
    }
