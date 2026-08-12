"""Top-N subthemes from a JSON THEMES column.

Geport uit kto_cards.py:create_open_answer_analysis_card (lines 1457-1650)
en create_priority_matrix_card (1250-1455). Anders dan `open_answers`:
deze extractor werkt op **subthema-niveau** ("Hoofdcategorie > Subthema")
en geeft per subthema het aantal genoemd, percentage, parent-hoofdcategorie
en max N representatieve quotes.

De methodologie: we laten de bestaande SpringX tekst-AI per respondent een
JSON object schrijven met `{"Hoofdcategorie > Subthema": "quote", ...}` in de
THEMES kolom. Deze extractor aggregeert die.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import pandas as pd

from .quote_list import _clean_source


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


def _split_theme(key: str) -> Tuple[str, str]:
    """Split 'Main > Sub' into (main, sub). If no '>': (key, key)."""
    key = key.strip()
    if ">" in key:
        main, sub = key.split(">", 1)
        return main.strip(), sub.strip()
    return key, key


_SKIP_SUBTHEMES = {
    "Geen relevante informatie",
    "Geen relevante info",
    "n.v.t.",
    "nvt",
}


def extract(df, config: dict) -> dict:
    """Top-N most-mentioned subthemes with parent + quotes.

    Config:
        extractor: top_themes
        themes_column: THEMES        # default
        nps_column: ...              # optional — als gezet, berekent mean NPS per thema
        max_themes: 3                # default 3
        max_quotes: 3                # default 3
        min_quote_length: 3
        skip_overig: true            # default true — skip 'Overig' main category
        attribution_column: <kolom>  # optioneel — organisatienaam bij elk citaat
        quote_sentiment_threshold: 0  # optioneel; 0 = uit. Boven deze NPS toont
                                      # het thema alleen citaten van promoters,
                                      # eronder (negatief) alleen van detractors.

    Output:
        {
          "type": "top_themes",
          "themes": [
            {
              "rank": 1,
              "subtheme": "Transparantie",
              "main_theme": "Communicatie & Informatievoorziening",
              "count": 8,
              "percent": 31,            # of total non-empty respondents
              "nps_score": 33,          # NPS (%promoters - %detractors), null if geen data
              "n_nps": 7,               # number of respondents with both theme + nps
              "quotes": ["...", "...", "..."]
            },
            ...
          ],
          "n": 26,                       # respondenten met een non-empty THEMES dict
          "n_total": 74                  # totaal in dataframe (na status filter)
        }
    """
    column = config.get("themes_column", "THEMES")
    nps_column = config.get("nps_column")
    max_themes = int(config.get("max_themes", 3))
    max_quotes = int(config.get("max_quotes", 3))
    min_quote_length = int(config.get("min_quote_length", 3))
    skip_overig = bool(config.get("skip_overig", True))
    attribution_column = config.get("attribution_column")
    sentiment_threshold = float(config.get("quote_sentiment_threshold", 0) or 0)

    if column not in df.columns:
        return {"type": "top_themes", "themes": [], "n": 0, "n_total": len(df)}

    counts: Counter = Counter()
    parents: Dict[str, str] = {}
    quotes: Dict[str, List[str]] = defaultdict(list)
    nps_values: Dict[str, List[float]] = defaultdict(list)
    n_with_themes = 0

    # Pre-compute numeric NPS per row (if nps_column set)
    nps_series = None
    if nps_column and nps_column in df.columns:
        nps_series = pd.to_numeric(df[nps_column], errors="coerce")

    for idx, row in df.iterrows():
        mapping = _parse_cell(row[column])
        if not mapping:
            continue
        seen_subs_in_row = set()
        had_real_theme = False
        row_nps = None
        if nps_series is not None:
            v = nps_series.loc[idx]
            if pd.notna(v):
                row_nps = float(v)
        for key, quote in mapping.items():
            main, sub = _split_theme(key)
            if not sub:
                continue
            if sub in _SKIP_SUBTHEMES:
                continue
            if skip_overig and main.lower() == "overig":
                continue
            # uniqueness per respondent
            if sub in seen_subs_in_row:
                continue
            seen_subs_in_row.add(sub)
            counts[sub] += 1
            parents[sub] = main
            had_real_theme = True
            if row_nps is not None:
                nps_values[sub].append(row_nps)
            q = (quote or "").strip()
            if q and len(q) >= min_quote_length:
                # Bron en respondent-NPS meenemen: de bron komt onder het citaat
                # te staan, de NPS bepaalt of het citaat bij het sentiment van
                # het thema past (zie de selectie hieronder).
                source = ""
                if attribution_column and attribution_column in df.columns:
                    source = _clean_source(row[attribution_column])
                quotes[sub].append({"text": q, "source": source, "nps": row_nps})
        if had_real_theme:
            n_with_themes += 1

    if not counts:
        return {"type": "top_themes", "themes": [], "n": 0, "n_total": len(df)}

    # Sort: count desc, then alphabetical for tie-break stability
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_themes]

    out_themes = []
    for rank, (sub, cnt) in enumerate(ranked, start=1):
        nps_list = nps_values.get(sub, [])
        if nps_list:
            n_nps = len(nps_list)
            promoters = sum(1 for v in nps_list if v >= 9)
            detractors = sum(1 for v in nps_list if v <= 6)
            nps_score = int(round((promoters / n_nps) * 100 - (detractors / n_nps) * 100))
            nps_score = max(-100, min(100, nps_score))
        else:
            nps_score = None

        # Dedupe op tekst; dicts zijn niet hashable dus geen set() op de items.
        seen_texts = set()
        candidates = []
        for item in quotes.get(sub, []):
            if item["text"] in seen_texts:
                continue
            seen_texts.add(item["text"])
            candidates.append(item)

        # Citaatselectie op sentiment: staat een thema duidelijk positief, dan
        # leest een klacht als eerste citaat eronder als een tegenspraak. Boven
        # de drempel dus alleen citaten van promoters, ver eronder alleen van
        # detractors. Levert dat niets op, dan houden we alle citaten — een leeg
        # thema is erger dan een gemengd thema.
        if sentiment_threshold and nps_score is not None:
            if nps_score >= sentiment_threshold:
                matching = [c for c in candidates if c["nps"] is not None and c["nps"] >= 9]
            elif nps_score <= -sentiment_threshold:
                matching = [c for c in candidates if c["nps"] is not None and c["nps"] <= 6]
            else:
                matching = candidates
            if matching:
                candidates = matching

        candidates.sort(key=lambda c: len(c["text"]), reverse=True)
        selected = candidates[:max_quotes]
        if attribution_column:
            sub_quotes = [{"text": c["text"], "source": c["source"]} for c in selected]
        else:
            sub_quotes = [c["text"] for c in selected]
        out_themes.append(
            {
                "rank": rank,
                "subtheme": sub,
                "main_theme": parents.get(sub, ""),
                "count": int(cnt),
                "percent": int(round(cnt / n_with_themes * 100)) if n_with_themes else 0,
                "nps_score": nps_score,
                "n_nps": len(nps_list),
                "quotes": sub_quotes,
            }
        )

    return {
        "type": "top_themes",
        "themes": out_themes,
        "n": n_with_themes,
        "n_total": int(len(df)),
    }
