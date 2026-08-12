"""Respondent tiles extractor: invited / partial / completed counts."""

from __future__ import annotations

import pandas as pd


def extract(df: pd.DataFrame, config: dict) -> dict:
    """KPI tiles met respons-overzicht.

    Config schema:
        extractor: respondent_tiles
        status_column: sys_respondentStatus  # default
        new_status: 1                          # default — uitgenodigd, niet gestart
        partial_status: 2                      # default
        completed_status: 3                    # default
        required_column: <kolomnaam>           # optioneel — inclusion gate
        show_response_pct: true                # default — zet op false als er
                                               # geen noemer is (anonieme link)
        labels:                                # optioneel — override de labels
          invited: "Deelnemers"                # in de React-component
          completed: "Volledig ingevuld"
          partial: "Gedeeltelijk"
          not_filled: "Niet ingevuld"
        _full_df: <DataFrame>                  # optioneel; door pipeline geinjecteerd

    De pipeline filtert df normaal op status [2,3]. Voor deze extractor willen we
    juist alle statussen meetellen — daarom wordt indien beschikbaar de ongefilterde
    DataFrame uit `config['_full_df']` gebruikt.

    Als `required_column` is gezet, wordt de Resolu-logica toegepast: elke rij
    waar die kolom leeg is wordt geteld als `new_status` (niet ingevuld),
    ongeacht de oorspronkelijke status. Zo tellen "geopend maar niks ingevuld"
    sessies niet meer mee als gedeeltelijke respons. Typisch: de NPS-score
    (`Blok1_NPS_KPI_page6_Text`) als minimaal vereiste.

    Output:
        {
          "type": "respondent_tiles",
          "tiles": [
            {"label": "Uitgenodigd",       "value": 128},
            {"label": "Volledig ingevuld", "value": 35},
            {"label": "Partieel",          "value": 39},
            {"label": "Respons %",         "value": 58, "format": "percent"},
          ],
          "n": 128
        }
    """
    status_col = config.get("status_column", "sys_respondentStatus")
    new_status = config.get("new_status", 1)
    partial_status = config.get("partial_status", 2)
    completed_status = config.get("completed_status", 3)
    required_column = config.get("required_column")

    def _funnel(source_df):
        """Compute (invited, completed, partial, response_pct) for ``source_df``.

        Applies the inclusion gate (NPS-required) before counting so the
        funnel matches the analysis universe convention used elsewhere.
        Returns ``None`` if the source can't be analysed (no status col).
        """
        if source_df is None or status_col not in getattr(source_df, "columns", []):
            return None
        series = pd.to_numeric(source_df[status_col], errors="coerce")
        if required_column and required_column in source_df.columns:
            req = source_df[required_column]
            missing = req.isna()
            if req.dtype == object:
                missing = missing | req.astype(str).str.strip().eq("")
            series = series.where(~missing, float(new_status))
        total = int(len(source_df))
        n_partial = int((series == float(partial_status)).sum())
        n_completed = int((series == float(completed_status)).sum())
        invited = total
        # Respons % = volledig / uitgenodigd (alleen status 3 telt als
        # "response"). Komt overeen met de originele kto_cards.py:133
        # formule en met de % die in de oude PPTX-rapportages stond.
        # Status-2 ("gedeeltelijk") telt niet mee — die respondent heeft
        # de enquête niet voltooid.
        response_pct = (
            int(round(n_completed / invited * 100)) if invited else 0
        )
        return invited, n_completed, n_partial, response_pct

    source = config.get("_full_df")
    if source is None:
        source = df

    primary = _funnel(source)
    if primary is None:
        return {
            "type": "respondent_tiles",
            "tiles": [
                {"label": "Uitgenodigd", "value": 0},
                {"label": "Volledig ingevuld", "value": 0},
                {"label": "Partieel", "value": 0},
                {"label": "Respons %", "value": 0, "format": "percent"},
            ],
            "n": 0,
        }

    invited, n_completed, n_partial, response_pct = primary

    tiles = [
        {"label": "Uitgenodigd", "value": invited},
        {"label": "Volledig ingevuld", "value": n_completed},
        {"label": "Partieel", "value": n_partial},
    ]
    # De respons-tegel vereist een noemer: het aantal verstuurde uitnodigingen.
    # Bij een anonieme deelname-link (QR-code) bestaat die niet — er is pas een
    # rij zodra iemand de vragenlijst opent — dus dan is elk percentage een
    # verzinsel. Zet `show_response_pct: false` om de tegel weg te laten; de
    # React-component laat het middenlabel van de donut dan automatisch vallen.
    if config.get("show_response_pct", True):
        tiles.append(
            {"label": "Respons %", "value": response_pct, "format": "percent"}
        )

    # Trend-delta vs comparison wave (alleen op de "Respons %"-tegel; andere
    # tegels zijn absolute aantallen die per wave verschillen om triviale
    # redenen — uitnodigingenlijst-grootte e.d. — en zijn geen MoM-trend).
    compare_source = config.get("_compare_full_df")
    response_tile = next(
        (t for t in tiles if t.get("label") == "Respons %"), None
    )
    if compare_source is not None and response_tile is not None:
        compare = _funnel(compare_source)
        if compare is not None:
            _, _, _, compare_response_pct = compare
            response_tile["delta"] = response_pct - compare_response_pct
            compare_label = config.get("_compare_wave_date")
            if compare_label:
                response_tile["delta_label"] = f"vs {compare_label}"

    out = {
        "type": "respondent_tiles",
        "tiles": tiles,
        "n": invited,
    }
    labels = config.get("labels")
    if labels:
        out["labels"] = labels
    return out
