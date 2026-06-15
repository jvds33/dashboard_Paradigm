"""Extractor registry for the report pipeline."""

from . import (
    categorical,
    distribution,
    functiegroep,
    kpi,
    likert,
    nps,
    open_answers,
    professionals_card,
    quote_list,
    respondent_tiles,
    service_flags,
    stacked_likert,
    top_themes,
)

EXTRACTORS = {
    "kpi": kpi.extract,
    "nps": nps.extract,
    "distribution": distribution.extract,
    "service_flags": service_flags.extract,
    "functiegroep": functiegroep.extract,
    "likert": likert.extract,
    "open_answers": open_answers.extract,
    "respondent_tiles": respondent_tiles.extract,
    "categorical": categorical.extract,
    "stacked_likert": stacked_likert.extract,
    "quote_list": quote_list.extract,
    "professionals_card": professionals_card.extract,
    "top_themes": top_themes.extract,
}


def get(name: str):
    if name not in EXTRACTORS:
        raise ValueError(
            f"Unknown extractor: {name}. Known: {list(EXTRACTORS)}"
        )
    return EXTRACTORS[name]
