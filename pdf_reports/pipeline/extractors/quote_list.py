"""Literal quote list extractor — no theme analysis."""

from __future__ import annotations

import re

import pandas as pd


_VOWELS_RE = re.compile(r"[aeiouAEIOU]")


def _letter_vowel_ratio(text: str) -> float | None:
    letters = re.sub(r"[^a-zA-Z]", "", text)
    if len(letters) < 1:
        return None
    return len(_VOWELS_RE.findall(letters)) / len(letters)


def _interleaved_letter_digit_junk(text: str) -> bool:
    """Mashes like 'rtjue57ike765lk': many letter↔digit switches, only short letter chunks.

    Long letter runs (real words / codes like 'chapter1section2') are excluded.
    """
    if " " in text or len(text) < 11:
        return False
    if not re.fullmatch(r"[a-zA-Z0-9]+", text):
        return False
    if not (re.search(r"\d", text) and re.search(r"[a-zA-Z]", text)):
        return False

    transitions = 0
    prev_kind: str | None = None
    letter_run = 0
    max_letter_run = 0
    for c in text:
        if c.isdigit():
            if letter_run:
                max_letter_run = max(max_letter_run, letter_run)
                letter_run = 0
            kind = "d"
        else:
            letter_run += 1
            kind = "a"
        if prev_kind is not None and kind != prev_kind:
            transitions += 1
        prev_kind = kind
    if letter_run:
        max_letter_run = max(max_letter_run, letter_run)

    return transitions >= 3 and max_letter_run <= 6


def _looks_like_gibberish(text: str) -> bool:
    """Heuristic for keystroke garbage like 'rtjue57ike765lk', 'lm'lm', or
    comma/dot-separated noise without spaces ('rtjftkulk,fyul,fyui', 'ghkfyul,gylu.giuy').
    """
    if _interleaved_letter_digit_junk(text):
        return True

    # No spaces + comma/period separators + consonant-heavy: not normal Dutch prose
    if " " not in text and re.search(r"[a-zA-Z]", text) and re.search(r"[,.]", text):
        letters_only = re.sub(r"[^a-zA-Z]", "", text)
        if len(letters_only) >= 10:
            ratio = _letter_vowel_ratio(text)
            if ratio is not None and ratio < 0.28:
                return True

    if " " in text:
        return False

    if len(text) < 12:
        return True if not _VOWELS_RE.search(text) else False

    if re.search(r"\d", text):
        vowels = len(_VOWELS_RE.findall(text))
        if vowels / max(len(text), 1) < 0.2:
            return True
    return False


def _is_meaningful(text: str) -> bool:
    if text.lower() in {"nan", "none", "nvt", "n.v.t.", "n/a", "na", "test", "x", "-", "."}:
        return False
    if _looks_like_gibberish(text):
        return False
    return True


# Openingswoorden die verraden dat het veld geen naam bevat maar een
# non-antwoord. Respondenten vullen bij "naam organisatie" regelmatig iets in
# als "nvt, betreft een individuele casus" — als bronvermelding onder een
# citaat is dat misleidend, dus dan liever geen bron.
_NON_NAME_OPENERS = ("nvt", "n.v.t", "geen", "nee", "onbekend", "niet ")


def _clean_source(raw) -> str:
    """Maak een bronvermelding van een vrij-tekstveld, of "" als het geen naam is."""
    if pd.isna(raw):
        return ""
    # Regeleindes platslaan: een bron staat op één regel onder het citaat.
    source = " ".join(str(raw).split())
    if not source or not _is_meaningful(source):
        return ""
    if source.lower().startswith(_NON_NAME_OPENERS):
        return ""
    return source


def extract(df: pd.DataFrame, config: dict) -> dict:
    """Letterlijke open-text quotes uit een enkele kolom.

    Config schema:
        extractor: quote_list
        column: <kolom>
        max_quotes: 8           # default 8; 0 = geen limiet (alle quotes)
        min_length: 3           # gestripte lengte, default 3
        keep_column: <kolom>    # optioneel — alleen rijen waar deze kolom
        keep_value: "ja"        #            == keep_value (default "ja")
                                #            blijven over. Gebruikt voor
                                #            handmatig/AI-gemarkeerde
                                #            "wel/geen waarde"-classificaties.
        attribution_column: <kolom>  # optioneel — zet de bron (bv. de
                                #    organisatienaam) bij elk citaat. Bij een
                                #    CX-rapportage is een citaat pas
                                #    actionable als je weet wie het zei.

    Output (zonder attribution_column — ongewijzigd):
        {
          "type": "quote_list",
          "quotes": ["...", "...", "..."],
          "n": 8                # totale n vóór truncate
        }

    Output (mét attribution_column):
        {
          "type": "quote_list",
          "quotes": [{"text": "...", "source": "UWV Alkmaar"}, ...],
          "n": 8
        }

    Filtert automatisch:
      - lege strings, nan, n.v.t. e.d.
      - keystroke-gibberish ("rtjue57ike765lk", "lm'lm")
      - komma/punt-gescheiden ruis zonder spaties en lage klinkeratio
      - veelvuldig afgewisselde letters en cijfers, korte letterblokken (toetsenbordrommel)
      - tokens van enkele letters/cijfers
    """
    col = config.get("column")
    max_quotes = int(config.get("max_quotes", 8))
    min_length = int(config.get("min_length", 3))
    keep_column = config.get("keep_column")
    keep_value = str(config.get("keep_value", "ja")).strip().lower()
    attribution_column = config.get("attribution_column")

    if col is None or col not in df.columns:
        return {"type": "quote_list", "quotes": [], "n": 0}

    work = df
    if keep_column and keep_column in df.columns:
        keep_series = df[keep_column].astype(str).str.strip().str.lower()
        work = df[keep_series == keep_value]

    attribute = bool(attribution_column) and attribution_column in work.columns

    series = work[col].dropna()
    quotes: list = []
    for idx, raw in series.items():
        text = str(raw).strip()
        if len(text) < min_length:
            continue
        if not _is_meaningful(text):
            continue
        if attribute:
            quotes.append({"text": text, "source": _clean_source(work.at[idx, attribution_column])})
        else:
            quotes.append(text)

    n = len(quotes)
    quotes.sort(
        key=lambda q: len(q["text"] if isinstance(q, dict) else q), reverse=True
    )
    if max_quotes > 0:
        quotes = quotes[:max_quotes]

    return {"type": "quote_list", "quotes": quotes, "n": n}
