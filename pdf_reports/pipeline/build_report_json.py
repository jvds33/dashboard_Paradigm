"""CLI entrypoint: build a single report JSON from an Excel file + label config.

Dependencies: pandas, pyyaml. ``openai`` is optional — narrative.py degrades
gracefully when the package or credentials are missing.

Usage:
    python -m pdf_reports.pipeline.build_report_json \\
        --excel data/filtered_arbodienst.xlsx \\
        --label-config pdf_reports/pipeline/labels/immediator.yaml \\
        --tenant-id demo \\
        --tenant-name "Demo Tenant" \\
        --out pdf_reports/app/public/data/demo.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml


# Word-boundary regex: matches the standalone word "test" (case-insensitive),
# so "getest" / "testimonial" / "testdag" do NOT match. Used to drop obvious
# test/spam rows where any open-answer or respondent-identity field contains
# a literal "test".
_TEST_WORD_RE = re.compile(r"\btest\b", re.IGNORECASE)

# Respondent-identity column names that are auto-scanned for the word "test".
# Catches the common case where a tester is seeded into the panel with a name
# like "Test 7" but fills out plausible-looking answers — the open-answer
# heuristic alone then misses the row. Match is case-insensitive on the
# stripped column name.
_IDENTITY_COLUMN_NAMES = {
    "naam",
    "naam klant",
    "voornaam",
    "achternaam",
    "hoofdcontact",
    "hoofdcontact klant",
    "klantnaam",
    "respondent",
    "respondentnaam",
}


_DUTCH_MONTHS = [
    "januari", "februari", "maart", "april", "mei", "juni",
    "juli", "augustus", "september", "oktober", "november", "december",
]


def _compute_wave_date_from_df(df: pd.DataFrame, column: str = "sys_updated") -> str | None:
    """Return the modal year-month of ``column`` formatted as Dutch "Maand JJJJ".

    Used as a fallback when ``--wave-date`` is not provided: the cover slide
    then shows the month in which the overgrote meerderheid van de respondenten
    de vragenlijst heeft ingevuld, in plaats van de eerste/laatste datum.
    """
    if column not in df.columns:
        return None
    series = pd.to_datetime(df[column], errors="coerce").dropna()
    if series.empty:
        return None
    top_period = series.dt.to_period("M").value_counts().idxmax()
    return f"{_DUTCH_MONTHS[top_period.month - 1].capitalize()} {top_period.year}"


def _drop_empty_partials(
    df: pd.DataFrame,
    status_column: str | None,
    partial_status: int = 2,
) -> tuple[pd.DataFrame, list[int]]:
    """Drop status=partial respondents that have no substantive content.

    A "substantive" field is any non-null open-answer column (text columns
    ending in ``_Text`` or containing ``Toelicht`` / ``Suggest`` /
    ``OpenAntwoord``) OR any aspect-rating column (matching ``*_QuestionN``).

    The typical case this catches: someone clicks the NPS slider, leaves it
    on the default (often 0), then closes the survey. They have no quote,
    no theme, no ratings — nothing to report on, but their lone click
    distorts the NPS distribution.
    """
    if not status_column or status_column not in df.columns:
        return df, []

    status_num = pd.to_numeric(df[status_column], errors="coerce")
    is_partial = status_num == partial_status
    if not is_partial.any():
        return df, []

    # A "content column" = any survey response column starting with "Blok"
    # (the questionnaire blocks), EXCEPT the NPS KPI score itself. The NPS
    # click is exactly what we don't want to count, since the whole point
    # of this filter is to drop respondents whose ONLY input is the NPS
    # slider. Everything else (open answers, Likerts, aspect ratings,
    # suggestions, toelichtingen) counts as substantive content.
    nps_kpi_cols = {c for c in df.columns if "NPS_KPI" in c}
    content_cols = [
        c
        for c in df.columns
        if c.startswith("Blok") and c not in nps_kpi_cols
    ]
    if not content_cols:
        return df, []

    # A row "has content" if at least one content column is non-null AND
    # (for object/string columns) non-empty after stripping whitespace.
    def _row_has_content(row) -> bool:
        for col in content_cols:
            val = row.get(col)
            if pd.isna(val):
                continue
            if isinstance(val, str) and not val.strip():
                continue
            return True
        return False

    has_content = df.apply(_row_has_content, axis=1)
    drop_mask = is_partial & ~has_content
    dropped = df.index[drop_mask].tolist()
    return df[~drop_mask].copy(), dropped


def _drop_test_rows(df: pd.DataFrame, columns=None) -> tuple[pd.DataFrame, list[int]]:
    """Drop rows where any of the given text columns contains the word "test".

    If ``columns`` is None, auto-detect by scanning all object-dtype columns
    whose name either
      (a) looks like an open-answer field — ends with ``_Text`` or contains
          ``Toelicht`` / ``Suggest`` / ``OpenAntwoord`` — or
      (b) is a respondent-identity field — ``Naam`` / ``Naam klant`` /
          ``Achternaam`` / ``Hoofdcontact klant`` / etc. (see
          ``_IDENTITY_COLUMN_NAMES``).

    Respondent-identity columns catch the common case where a test panelist
    is seeded with a name like "Test 7" but fills in plausible answers — the
    open-answer heuristic alone would leave those rows in, skewing NPS and
    response counts. Returns (cleaned_df, dropped_row_indices).
    """
    if columns is None:
        columns = [
            c
            for c in df.columns
            if df[c].dtype == object
            and (
                c.endswith("_Text")
                or "oelicht" in c
                or "Suggest" in c
                or "OpenAntwoord" in c
                or str(c).strip().lower() in _IDENTITY_COLUMN_NAMES
            )
        ]
    if not columns:
        return df, []

    mask = pd.Series(False, index=df.index)
    for col in columns:
        if col not in df.columns:
            continue
        col_mask = df[col].astype(str).str.contains(_TEST_WORD_RE, na=False)
        mask = mask | col_mask
    dropped = df.index[mask].tolist()
    return df[~mask].copy(), dropped

# Make sibling imports work whether this is run as a module or as a script.
_PKG_DIR = Path(__file__).resolve().parent
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

import extractors  # noqa: E402
import loader  # noqa: E402
import narrative  # noqa: E402


def _paginate_page(page: dict, paginate_cfg) -> list[dict]:
    """Split één pagina over meerdere pagina's als een blok te veel rijen heeft.

    Bedoeld voor lijstblokken waar afkappen niet acceptabel is. Op de
    opvolgingslijst mag geen respondent wegvallen omdat de pagina volloopt —
    dan hoort de lijst door te lopen op een vervolgpagina.

    YAML:
        - id: opvolging
          paginate:
            rows_key: rows        # default "rows"
            rows_per_page: 5

    Werkt op het eerste blok dat de opgegeven key als lijst heeft. De
    vervolgpagina's krijgen een eigen id (``opvolging_2``), "(vervolg)" achter de
    titel en geen methodology-callout meer — die is op de eerste pagina al
    uitgelegd en herhalen kost alleen ruimte. Geeft ``[page]`` terug als er niets
    te splitsen valt, zodat de aanroeper geen speciaal geval nodig heeft.
    """
    if not paginate_cfg:
        return [page]
    rows_key = paginate_cfg.get("rows_key", "rows")
    per_page = int(paginate_cfg.get("rows_per_page", 0) or 0)
    if per_page <= 0:
        return [page]

    target_idx = next(
        (
            i
            for i, b in enumerate(page.get("blocks") or [])
            if isinstance(b.get(rows_key), list)
        ),
        None,
    )
    if target_idx is None:
        return [page]

    all_rows = page["blocks"][target_idx][rows_key]
    if len(all_rows) <= per_page:
        return [page]

    parts = []
    for start in range(0, len(all_rows), per_page):
        chunk = all_rows[start : start + per_page]
        part = dict(page)
        part["blocks"] = [dict(b) for b in page["blocks"]]
        part["blocks"][target_idx][rows_key] = chunk
        if start:
            part["id"] = f"{page['id']}_{start // per_page + 1}"
            part["title"] = f"{page['title']} (vervolg)"
            part["methodology"] = None
            part["methodology_title"] = None
        parts.append(part)
    return parts


def _slugify(value: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in value.strip().lower()).strip("_")


def _format_template(template: str, **kwargs) -> str:
    if template is None:
        return template
    try:
        return template.format(**kwargs)
    except (KeyError, IndexError):
        return template


def _load_overrides(slug: str, tenant_id: str) -> dict:
    overrides_dir = _PKG_DIR / "overrides"
    candidate = overrides_dir / f"{slug}__{tenant_id}.yaml"
    if not candidate.exists():
        return {}
    try:
        with candidate.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build a report JSON for the React PDF app.")
    parser.add_argument("--excel", required=True, help="Path to the Excel data file.")
    parser.add_argument("--sheet", default=None, help="Optional sheet name (default: first sheet).")
    parser.add_argument("--label-config", required=True, help="Path to the label YAML config.")
    parser.add_argument("--tenant-id", required=True, help="Tenant identifier (used in filenames + overrides).")
    parser.add_argument("--tenant-name", default=None, help="Display name for the tenant (default = tenant-id).")
    parser.add_argument("--wave-date", default=None, help="Optional ISO date for this wave.")
    parser.add_argument("--out", required=True, help="Output JSON path.")
    parser.add_argument("--no-ai", action="store_true", help="Skip Azure OpenAI narrative generation.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    tenant_name = args.tenant_name or args.tenant_id

    label_config_path = Path(args.label_config)
    with label_config_path.open("r", encoding="utf-8") as fh:
        label_config = yaml.safe_load(fh) or {}

    label_value = label_config.get("label")
    slug = label_config.get("slug") or _slugify(label_value or label_config_path.stem)

    filter_cfg = label_config.get("filter", {}) or {}
    label_column = filter_cfg.get("label_column", "Label")
    status_column = filter_cfg.get("status_column")
    status_in = filter_cfg.get("status_in")
    drop_test_rows = bool(filter_cfg.get("drop_test_rows", False))
    drop_test_columns = filter_cfg.get("drop_test_columns")  # optional explicit list
    drop_empty_partials = bool(filter_cfg.get("drop_empty_partials", False))
    require_columns = filter_cfg.get("require_columns") or []
    date_column = filter_cfg.get("date_column")
    date_from = filter_cfg.get("date_from")
    date_to = filter_cfg.get("date_to")
    comparison_cfg = filter_cfg.get("comparison") or {}

    df_full = loader.read_excel(args.excel, sheet=args.sheet)

    # Drop obvious test/spam rows up-front so EVERY extractor sees a clean
    # dataset (NPS, top_themes, quotes, …). Off by default — opt-in per label.
    if drop_test_rows:
        df_full, dropped_idx = _drop_test_rows(df_full, columns=drop_test_columns)
        if dropped_idx:
            print(
                f"Dropped {len(dropped_idx)} test/spam row(s) "
                f"(matched word 'test' in open-answer fields): rows {dropped_idx}"
            )

    # Apply label filter early so ALL downstream operations (df_for_tiles
    # snapshot, empty-partials drop, require_columns, status filter) are
    # scoped to this label. Without this, multi-label Excels (e.g. the
    # combined Paradigma export) would show the funnel for ALL labels on
    # the Resolu/PDG/etc. report. For single-label Excels (Immediator),
    # the missing Label column makes this a no-op.
    if label_value and label_column in df_full.columns:
        label_str = str(label_value).strip().lower()
        df_lab_all = df_full[
            df_full[label_column].astype(str).str.strip().str.lower() == label_str
        ].copy()
    else:
        df_lab_all = df_full.copy()

    def _apply_date_filter(d, frm, to):
        """Slice ``d`` by ``date_column`` ∈ [frm, to]. No-op if disabled."""
        if not date_column or date_column not in d.columns:
            return d
        if not frm and not to:
            return d
        series = pd.to_datetime(d[date_column], errors="coerce")
        mask = pd.Series(True, index=d.index)
        if frm:
            mask &= series >= pd.Timestamp(frm)
        if to:
            mask &= series <= pd.Timestamp(to)
        return d[mask].copy()

    def _build_universe(d_lab, label_for_logs=""):
        """Pas require_columns + drop_empty_partials + status filter toe.

        Geeft een tuple ``(df_for_tiles, df)`` terug — de pre-content-filter
        snapshot voor de funnel en de finale analyse-set.
        """
        d_for_tiles = d_lab.copy()
        d_work = d_lab.copy()
        for col in require_columns:
            if col in d_work.columns:
                before = len(d_work)
                mask = d_work[col].notna()
                if d_work[col].dtype == object:
                    mask = mask & (d_work[col].astype(str).str.strip() != "")
                d_work = d_work[mask].copy()
                dropped = before - len(d_work)
                if dropped:
                    print(
                        f"{label_for_logs}Dropped {dropped} row(s) missing "
                        f"required column '{col}'"
                    )
        if drop_empty_partials:
            d_work, dropped_idx = _drop_empty_partials(d_work, status_column)
            if dropped_idx:
                print(
                    f"{label_for_logs}Dropped {len(dropped_idx)} empty "
                    f"partial respondent(s)"
                )
        if status_column and status_in is not None and status_column in d_work.columns:
            try:
                numeric_status = pd.to_numeric(d_work[status_column], errors="coerce")
                numeric_set = {float(s) for s in status_in}
                d_work = d_work[numeric_status.isin(numeric_set)].copy()
            except Exception:
                d_work = d_work[
                    d_work[status_column].astype(str).isin([str(s) for s in status_in])
                ].copy()
        return d_for_tiles, d_work

    # Primary wave — apply date filter (if any) then the universe pipeline.
    df_lab = _apply_date_filter(df_lab_all, date_from, date_to)
    df_for_tiles, df = _build_universe(df_lab)

    # Optional comparison wave — same chain, separate config. Used by
    # respondent_tiles + nps to render trend deltas without leaking 2025
    # data into other blocks (those still see only the primary df).
    df_compare_for_tiles = None
    df_compare = None
    compare_wave_date = None
    if comparison_cfg:
        cmp_lab = _apply_date_filter(
            df_lab_all,
            comparison_cfg.get("date_from"),
            comparison_cfg.get("date_to"),
        )
        df_compare_for_tiles, df_compare = _build_universe(cmp_lab, label_for_logs="[compare] ")
        # Auto-label the comparison wave: take the modal year from the
        # compare df (any row with a parseable date column will do). For
        # cross-year compare-windows this picks the dominant year, which
        # matches what users see when they call it "vs 2025".
        if date_column and date_column in df_compare_for_tiles.columns:
            yrs = pd.to_datetime(
                df_compare_for_tiles[date_column], errors="coerce"
            ).dt.year.dropna()
            if not yrs.empty:
                compare_wave_date = str(int(yrs.value_counts().idxmax()))

    respondent_count = loader.count_respondents(df)

    wave_date = args.wave_date or _compute_wave_date_from_df(df)

    meta = {
        "label_slug": slug,
        "label_name": label_value,
        "tenant_id": args.tenant_id,
        "tenant_name": tenant_name,
        "wave_date": wave_date,
        "respondent_count": respondent_count,
    }
    if compare_wave_date:
        meta["compare_wave_date"] = compare_wave_date

    fmt_kwargs = {
        "tenant_name": tenant_name,
        "tenant_id": args.tenant_id,
        "label_name": label_value or "",
        "wave_date": wave_date or "",
    }

    pages_out = []
    for page_cfg in label_config.get("pages", []) or []:
        page = {
            "id": page_cfg.get("id"),
            "template": page_cfg.get("template"),
            "title": _format_template(page_cfg.get("title"), **fmt_kwargs),
            "subtitle": _format_template(page_cfg.get("subtitle"), **fmt_kwargs),
            "methodology": page_cfg.get("methodology"),
            "methodology_title": page_cfg.get("methodology_title"),
            "orientation": page_cfg.get("orientation", "landscape"),
            "blocks": [],
        }
        if page_cfg.get("methodology_emphasis"):
            page["methodology_emphasis"] = True
        for block_cfg in page_cfg.get("blocks", []) or []:
            extractor_name = block_cfg.get("extractor")
            try:
                extractor_fn = extractors.get(extractor_name)
                # Inject the unfiltered df for extractors that need it (e.g. respondent_tiles
                # wants to count status 1 = invited, which is filtered out for the rest).
                block_cfg_with_full = dict(block_cfg)
                block_cfg_with_full["_full_df"] = df_for_tiles
                # Comparison wave (optional, opt-in per label via filter.comparison).
                # Only respondent_tiles + nps consume this for trend deltas; other
                # extractors ignore unknown keys.
                if df_compare is not None:
                    block_cfg_with_full["_compare_df"] = df_compare
                    block_cfg_with_full["_compare_full_df"] = df_compare_for_tiles
                    block_cfg_with_full["_compare_wave_date"] = compare_wave_date
                block_data = extractor_fn(df, block_cfg_with_full)
            except Exception as exc:  # defensive — never crash on a single block
                block_data = {
                    "type": extractor_name or "unknown",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            # Carry presentational metadata from YAML through to the block
            # payload (extractors focus on data; they don't need to know
            # about titles / subtitles). Only set when the extractor didn't
            # already populate it.
            for meta_key in ("title", "subtitle", "caption"):
                val = block_cfg.get(meta_key)
                if val and not block_data.get(meta_key):
                    block_data[meta_key] = val
            page["blocks"].append(block_data)

        for part in _paginate_page(page, page_cfg.get("paginate")):
            ai_text = None
            if not args.no_ai:
                ai_text = narrative.generate(part["id"], {"meta": meta, "page": part})
            part["narrative"] = {"ai": ai_text, "override": None}
            pages_out.append(part)

    overrides = _load_overrides(slug, args.tenant_id)
    if overrides:
        for page in pages_out:
            pid = page.get("id")
            if pid in overrides and overrides[pid]:
                page["narrative"]["override"] = overrides[pid]

    report = {"meta": meta, "pages": pages_out}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"Wrote {out_path}")
    print(f"  respondents: {respondent_count}")
    print(f"  pages:       {len(pages_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
