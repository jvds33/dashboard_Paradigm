"""Opvolglijst: respondenten met een lage score, met wie het zei en wat ze schreven."""

from __future__ import annotations

import pandas as pd

from .quote_list import _clean_source, _is_meaningful


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Eén regel per respondent met een score op of onder ``score_max``.

    De eenheid is bewust de respondent en niet de organisatie. Meerdere mensen
    van dezelfde organisatie kunnen los van elkaar hebben geantwoord — bij
    Sazyes zijn twaalf van de respondenten van UWV, verspreid over regionale
    bezwaar-en-beroepteams met elk hun eigen ervaring. Die naar één
    organisatiegemiddelde platslaan zou juist de uitschieter wegpoetsen die je
    wilt opvolgen.

    Om diezelfde reden blijft de organisatienaam staan zoals de respondent hem
    intypte ("UWV Bezwaar en Beroep Amsterdam", niet genormaliseerd naar "UWV"):
    de afdeling is precies de informatie die bepaalt wie je belt.

    Config schema:
        extractor: attention_list
        score_column: Blok1_NPS_KPI_page6_Text
        score_min: 0                 # opnemen wanneer score >= deze waarde
        score_max: 6                 # opnemen wanneer score <= deze waarde
        tone: negative|neutral       # kleurtoon; default leidt af uit score_max
        org_column: <kolom>          # vrije-tekst organisatienaam
        max_chars: 0                 # 0 = niet afkappen; anders per veld
        max_rows: 0                  # 0 = geen limiet
        require_content: true        # sla rijen over zonder naam én zonder
                                     # toelichting — daar valt niets op te volgen
        fields:                      # open velden, in weergave-orde
          - label: "Toelichting op de score"
            column: Blok1_NPS_OpenAntwoord_page7_Text
            keep_column: <kolom>     # optioneel, per veld — alleen tonen als
            keep_value: "ja"         # deze kolom == keep_value. Voor velden
                                     # waar een AI-classificatie voor bestaat.

    Output:
        {
          "type": "attention_list",
          "rows": [
            {
              "org": "Bedrijfszorg Rijk/O&P Rijk",
              "score": 5,
              "fields": [{"label": "…", "text": "…", "truncated": false}]
            },
            ...
          ],
          "n": 9,             # respondenten op of onder de grens
          "n_total": 38,      # respondenten met een score
          "score_max": 7
        }

    Rijen worden nooit weggelaten omdat ze niet passen — een respondent die
    stilletjes van een opvolglijst verdwijnt is erger dan een afgekapt citaat.
    Afkappen gebeurt alleen via ``max_chars`` en is dan zichtbaar gemarkeerd.
    """
    score_column = config.get("score_column")
    score_max = float(config.get("score_max", 7))
    score_min_cfg = config.get("score_min")
    score_min = float(score_min_cfg) if score_min_cfg is not None else float("-inf")
    # Detractors lopen t/m 6 op de NPS-schaal; alles daarboven is passive. De
    # toon kleurt de score-pill, zodat de twee groepen op hun eigen pagina's
    # direct te onderscheiden zijn.
    tone = config.get("tone") or ("negative" if score_max <= 6 else "neutral")
    org_column = config.get("org_column")
    max_chars = int(config.get("max_chars", 0))
    max_rows = int(config.get("max_rows", 0))
    require_content = bool(config.get("require_content", False))
    fields_cfg = config.get("fields") or []

    if not score_column or score_column not in df.columns:
        return {
            "type": "attention_list",
            "rows": [],
            "n": 0,
            "n_total": 0,
            "score_max": int(score_max),
            "tone": tone,
        }

    scores = pd.to_numeric(df[score_column], errors="coerce")
    n_total = int(scores.notna().sum())
    in_range = scores.notna() & (scores >= score_min) & (scores <= score_max)
    low = df[in_range].copy()
    low["_score"] = scores[in_range]

    # Laagste score eerst — dat is de leesrichting van een opvolglijst.
    low = low.sort_values("_score", kind="stable")

    rows = []
    skipped = 0
    for _, r in low.iterrows():
        fields = []
        for f in fields_cfg:
            col = f.get("column")
            if not col or col not in low.columns:
                continue
            val = r[col]
            if pd.isna(val):
                continue
            # Per-veld AI-classificatie: "neen" onder "suggesties voor
            # verbetering" is geen suggestie. Bestaat er een ja/nee-kolom voor
            # dit veld, dan geldt die ook hier.
            keep_col = f.get("keep_column")
            if keep_col and keep_col in low.columns:
                keep_want = str(f.get("keep_value", "ja")).strip().lower()
                if str(r[keep_col]).strip().lower() != keep_want:
                    continue
            text = " ".join(str(val).split())
            if len(text) < 3 or not _is_meaningful(text):
                continue
            truncated = False
            if max_chars > 0 and len(text) > max_chars:
                text = text[:max_chars].rstrip() + "…"
                truncated = True
            fields.append(
                {"label": f.get("label") or col, "text": text, "truncated": truncated}
            )

        org = (
            _clean_source(r[org_column])
            if org_column and org_column in low.columns
            else ""
        )
        # Een rij zonder naam én zonder toelichting is een score en niets meer:
        # niemand om te bellen en niets om over te praten. Die hoort niet op een
        # opvolglijst thuis; het aantal komt terug in `n_skipped` zodat het niet
        # stilletjes verdwijnt.
        if require_content and not org and not fields:
            skipped += 1
            continue
        rows.append(
            {
                "org": org,
                "score": int(r["_score"]),
                "fields": fields,
            }
        )

    n = len(rows)
    if max_rows > 0:
        rows = rows[:max_rows]

    return {
        "type": "attention_list",
        "rows": rows,
        "n": n,
        "n_total": n_total,
        "score_max": int(score_max),
        "tone": tone,
        "n_skipped": skipped,
    }
