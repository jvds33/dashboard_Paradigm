"""NPS extractor (US/standard)."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Bereken de NPS-score voor een 0-10 kolom.

    Geport uit kto_cards.py:create_nps_gauge (lines 234-325). Data-extractie;
    React NPSGauge doet de visualisatie. Conventie (US standaard):
        - Promoters: score >= 9
        - Passives:  score in {7, 8}
        - Detractors: score <= 6
        - NPS = round(%promoters - %detractors), geclampt op [-100, 100].
    """
    col = config.get("column")

    def _score_for(d):
        """Return (score, n) of NPS in dataframe ``d`` for ``col``.

        Returns ``(None, 0)`` if column missing or no valid responses.
        """
        if d is None or col is None or col not in d.columns:
            return None, 0
        s = pd.to_numeric(d[col], errors="coerce").dropna()
        if s.empty:
            return None, 0
        n_local = int(len(s))
        promoters = int((s >= 9).sum())
        detractors = int((s <= 6).sum())
        score = int(round((promoters / n_local) * 100 - (detractors / n_local) * 100))
        score = max(-100, min(score, 100))
        return score, n_local

    if col is None or col not in df.columns:
        return {
            "type": "nps",
            "score": None,
            "promoters": None,
            "passives": None,
            "detractors": None,
            "n": 0,
        }

    series = pd.to_numeric(df[col], errors="coerce").dropna()
    n = int(len(series))
    if n == 0:
        return {
            "type": "nps",
            "score": None,
            "promoters": None,
            "passives": None,
            "detractors": None,
            "n": 0,
        }

    promoters = int((series >= 9).sum())
    passives = int(((series >= 7) & (series <= 8)).sum())
    detractors = int((series <= 6).sum())

    pct_promoters = round((promoters / n) * 100)
    pct_passives = round((passives / n) * 100)
    pct_detractors = round((detractors / n) * 100)

    score = int(round((promoters / n) * 100 - (detractors / n) * 100))
    score = max(-100, min(100, score))

    out = {
        "type": "nps",
        "score": score,
        "promoters": pct_promoters,
        "passives": pct_passives,
        "detractors": pct_detractors,
        "n": n,
    }

    # Trend-delta vs comparison wave (opt-in via filter.comparison in YAML).
    # We rapporteren puur het verschil in NPS-score (in punten); de
    # promoters/passives/detractors-mix is doorgaans niet wat de klant
    # wil zien als "trend". Andere blokken zien _compare_df niet.
    compare_df = config.get("_compare_df")
    if compare_df is not None:
        compare_score, compare_n = _score_for(compare_df)
        if compare_score is not None:
            out["delta"] = score - compare_score
            out["compare_score"] = compare_score
            out["compare_n"] = compare_n
            compare_label = config.get("_compare_wave_date")
            if compare_label:
                out["delta_label"] = f"vs {compare_label}"

    return out
