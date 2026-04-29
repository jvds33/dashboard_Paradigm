"""Service-flags extractor: count of respondents that ticked each 0/1 flag column."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Aantal respondenten per afgenomen dienst.

    Twee mogelijke noemers, per-label te kiezen:

    * ``use_full_df: true`` (default) — descriptieve noemer: iedereen die
      de diensten-vraag beantwoord heeft (post-test-drop, pre-content-
      filters). Voorkomt dat strenge content-filters zoals
      ``drop_empty_partials`` of een NPS-required gate diensten-aanvinkers
      onterecht uit de % halen. Geschikt voor labels waar de diensten-
      vraag los van de tevredenheidsvragen wordt voorgelegd (Immediator).
    * ``use_full_df: false`` — gebruikt de NPS-/status-gefilterde
      analyseset als noemer, zoals het origineel ``kto_cards.py``-pad
      voor Resolu deed (``plot_afgenomen_diensten_from_flags`` op
      ``df_filtered``).

    Per kolom telt alleen wie écht een 0/1 antwoord gaf (NaN = vraag niet
    voorgelegd / overgeslagen).

    Config schema:
        extractor: service_flags
        use_full_df: true|false   # optioneel, default true
        flag_map:
            "Dienst A": "KolomNaamA"
            "Dienst B": "KolomNaamB"
    """
    flag_map: dict = config.get("flag_map", {}) or {}
    use_full_df = bool(config.get("use_full_df", True))
    source_df = config.get("_full_df") if use_full_df else df
    if source_df is None:
        source_df = df

    items = []
    answered_any = pd.Series(False, index=source_df.index)

    for label, col in flag_map.items():
        if col not in source_df.columns:
            items.append({"label": label, "value": 0, "percent": 0, "n": 0})
            continue
        # Coerce to numeric WITHOUT filling NaN — we want to know who didn't answer
        series = pd.to_numeric(source_df[col], errors="coerce")
        valid = series.notna()
        n_col = int(valid.sum())
        value = int((series == 1).sum())
        percent = int(round((value / n_col) * 100)) if n_col else 0
        items.append({"label": label, "value": value, "percent": percent, "n": n_col})
        answered_any = answered_any | valid

    items.sort(key=lambda it: it["value"], reverse=True)
    # Page-level total = anyone who answered at least one flag in this group
    total = int(answered_any.sum())
    return {"type": "service_flags", "items": items, "total": total}
