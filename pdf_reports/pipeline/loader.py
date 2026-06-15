"""Excel loading and label/status filtering helpers for the report pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

import pandas as pd


def read_excel(path: Union[str, Path], sheet: Optional[str] = None) -> pd.DataFrame:
    """Read an Excel file into a DataFrame.

    Raises a clear FileNotFoundError if the file is missing.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Excel file not found: {p}")
    if sheet is None:
        return pd.read_excel(p)
    return pd.read_excel(p, sheet_name=sheet)


def filter_by_label(
    df: pd.DataFrame,
    label_column: str,
    label_value: str,
    status_column: Optional[str] = None,
    status_in: Optional[Iterable] = None,
) -> pd.DataFrame:
    """Filter the DataFrame by label (case-insensitive) and optional respondent status.

    Geport uit kto_cards.py:filter_by_label (lines 95-110). Het origineel
    deed alleen een case-sensitive match op een vast aantal kolomnamen; deze
    versie is generieker (configureerbare label-kolom + case-insensitive +
    optionele status-filter zoals sys_respondentStatus in [2, 3]).
    """
    if label_column not in df.columns:
        # No label column → cannot filter; return empty DF (defensive).
        return df.iloc[0:0].copy()

    label_str = str(label_value).strip().lower()
    mask = df[label_column].astype(str).str.strip().str.lower() == label_str
    out = df[mask].copy()

    if status_column and status_in is not None and status_column in out.columns:
        status_values = list(status_in)
        # Try numeric comparison first, fall back to string comparison.
        try:
            numeric_status = pd.to_numeric(out[status_column], errors="coerce")
            numeric_set = {float(s) for s in status_values}
            out = out[numeric_status.isin(numeric_set)].copy()
        except Exception:
            out = out[out[status_column].astype(str).isin([str(s) for s in status_values])].copy()

    return out


def count_respondents(df: pd.DataFrame) -> int:
    """Return the number of respondents (rows) in the (already filtered) DataFrame."""
    return len(df)
