# pdf_reports — nieuwe PDF-pipeline voor Immediator (en later andere labels)

Nieuwe werkwijze voor het genereren van A4 landscape rapportage-PDF's. Staat **naast** de bestaande
matplotlib/Streamlit pipeline (`dashboard.py`, `kto_cards.py`, `arbodienst.py`) — die blijft voor de
oude labels ongewijzigd werken totdat je ze zelf stap voor stap wil migreren.

## Architectuur in één alinea

Een Python script (`pipeline/`) leest een Excel file + een label-YAML config, filtert op label +
respondentstatus, roept per blok een generieke extractor aan, voegt optioneel AI-tekst toe via Azure
OpenAI en merged handmatige overrides. De output is één JSON file in `app/public/data/`. Een React +
Vite + Tailwind + Recharts app (`app/`) leest die JSON via URL params en rendert de pagina's als
A4-divs. `export-pdf.js` gebruikt Playwright om elke pagina te screenshotten en `pdf-lib` om ze tot
één PDF te combineren.

```
pdf_reports/
├── pipeline/                    # Python: Excel → JSON
│   ├── build_report_json.py     # CLI entrypoint
│   ├── loader.py                # read_excel + filter_by_label (geport uit kto_cards.py:95-110)
│   ├── extractors/              # generieke blok-extractors (kpi, nps, distribution, ...)
│   ├── narrative.py             # Azure OpenAI wrapper (graceful degradation)
│   ├── labels/                  # per-label YAML config
│   │   ├── _schema.md
│   │   └── immediator.yaml      # placeholder — wordt ingevuld met de Immediator-markdown
│   └── overrides/               # handmatige narrative overrides per (label, tenant)
└── app/                         # React + Vite + Playwright PDF-generator
    ├── src/
    │   ├── components/          # A4Page + block components (Recharts)
    │   ├── pages/               # CoverPage, SummaryPage, BlockPage, OpenAnswersPage
    │   └── reports/GenericReport.jsx  # data-driven dispatcher
    ├── public/data/             # JSON output van de Python pipeline komt hier
    ├── export-pdf.js            # Playwright + pdf-lib
    └── output/                  # gegenereerde PDF's (gitignored)
```

## Setup (eenmalig)

```
cd pdf_reports/app
npm install
npx playwright install chromium
```

Python: gebruik de bestaande `.venv` in de repo root (`source .venv/bin/activate`). `pandas` en
`pyyaml` zijn al aanwezig. `openai` is optioneel — `narrative.py` faalt netjes zonder.

## Gebruik — de 5 commando's

```
# 1. Genereer JSON vanuit Excel
python -m pdf_reports.pipeline.build_report_json \
  --excel data/immediator.xlsx \
  --label-config pdf_reports/pipeline/labels/immediator.yaml \
  --tenant-id demo \
  --tenant-name "Acme B.V." \
  --out pdf_reports/app/public/data/immediator_demo.json

# 2. Preview in de browser (dev-server)
cd pdf_reports/app && npm run dev
# → http://localhost:5177/?label=immediator&id=demo

# 3. Exporteer naar PDF
npm run export-pdf -- --id demo
# → pdf_reports/app/output/immediator_demo.pdf
```

`--no-ai` op stap 1 slaat de Azure OpenAI-call over (handig voor snelle test-runs of als je geen
credentials hebt). Narrative-overrides komen in
`pdf_reports/pipeline/overrides/{slug}__{tenant_id}.yaml` — keys komen overeen met `page.id` uit de
label YAML en krijgen voorrang op de AI-suggestie.

## Hoe een label toevoegen

1. Maak een nieuwe YAML in `pipeline/labels/{nieuw_label}.yaml`. Zie `labels/_schema.md` voor de
   volledige structuur. Minimaal nodig: `label`, `slug`, `filter`, `pages[]` met per pagina een
   `template`, `title`, en optioneel `blocks[]`.
2. Draai `build_report_json.py` met `--label-config` wijzend naar het nieuwe bestand.
3. Als je een blok-type nodig hebt dat nog niet bestaat: voeg een extractor toe in
   `pipeline/extractors/` + registreer 'm in `extractors/__init__.py`, en voeg een matching React
   component toe aan `app/src/components/` + registreer 'm in `BLOCK_COMPONENTS` in
   `app/src/reports/GenericReport.jsx`.

## Drivers NPS-pagina (priority-plot skill — buiten de deterministische pipeline)

De **Drivers NPS**-pagina (`app/src/pages/NPSDriversPage.jsx` met `PriorityPlot.jsx` +
`DriverCard.jsx`) rendert een block van type `nps_drivers`. Let op: **geen enkele extractor in
`pipeline/extractors/` produceert dit block-type** — `build_report_json.py` genereert deze pagina dus
niet. Het block wordt gemaakt door de losse **`priority-plot`-skill** (`.claude/skills/priority-plot/`)
en moet daarna handmatig in de report-JSON onder de betreffende pagina worden gemerged.

Wat de skill doet (zie `priority-plot/scripts/compute_priority.py`):

1. Werkt op een **voorgeclassificeerde** dataset (kolommen `themes` / `nps` / `antwoord`) — niet op de
   ruwe rapportage-Excel. De thema-classificatie komt uit de survey-classify/discover skills.
2. Berekent per thema `impact` als **diff-of-means** (gem. NPS van wie het thema noemt − gem. van wie
   niet), rankt op contributie en pakt de top-N.
3. `description` per driver = AI-samenvatting van de quotes (`…/summaries/`).
4. Schrijft `nps_drivers_block.json` (zie voorbeeld in `data/.priority-plot-work/`).

⚠️ **Scale-conventie:** zet voor Paradigma-labels altijd `scale_type: "nps_us"` in de skill-config
(detractors 0-6 / passives 7-8 / promoters 9-10), niet `nps_eu`. Een eerder Resolu-artefact is met
`nps_eu` gegenereerd en heeft daardoor afwijkende impact-cijfers.

**Nog te formaliseren:** een block-injectie in `build_report_json.py` (analoog aan de narrative-
overrides, maar voor een volledig blok per `page.id`) zodat de skill-output reproduceerbaar in de
pipeline-output landt zonder de algoritmiek te dupliceren. Tot die tijd is de pagina niet
reproduceerbaar via `build_report_json.py` alleen.

## Hoe de oude labels later te migreren

De waardevolle data-logica uit `kto_cards.py` / `arbodienst.py` is niet weggegooid, maar geport naar
generieke extractors. Elke extractor heeft een docstring die verwijst naar de oorspronkelijke functie
in `kto_cards.py` (met regelnummers). Migreren van een oud label = voor dat label een nieuwe YAML
schrijven die de kolomnamen en blokken overneemt die nu hardcoded in `kto_cards.py` / `arbodienst.py`
staan. Concreet:

| Oud label           | Kolom-bronnen in `kto_cards.py` / `arbodienst.py`                           |
|---------------------|------------------------------------------------------------------------------|
| Resolu              | `kto_cards.py` FLAG_MAP rond 442-478; aspect mappings 1771-1778              |
| PDG Health Services | `kto_cards.py` FLAG_MAP rond 442-478; aspect mappings 1779-1796; omgang_info |
| De Arbodienst       | `arbodienst.py` rond 460-466 e.v.; 10+ specifieke blok-functies              |

Voor Arbodienst bestaan er extractors die nu nog ontbreken (AAG-aspecten, medisch team, coördinator,
verzuimsysteem, gebruik_diensten, betrokken_keuze, contact, nps_per_regio). Die kunnen later worden
toegevoegd aan `pipeline/extractors/` — docstring refereert dan naar de overeenkomstige functie in
`arbodienst.py`.

Pas wanneer je de nieuwe pipeline voldoende hebt gevalideerd mag je `dashboard.py` / `kto_cards.py`
/ `arbodienst.py` verwijderen. Tot die tijd kunnen beide naast elkaar bestaan.

## Verificatie uitgevoerd (smoke-test)

Op `filtered_arbodienst.xlsx` met een tijdelijke YAML die op "De Arbodienst" filtert:

- ✅ Filter werkt (439/440 rijen)
- ✅ `kpi` extractor: NPS-vraagscore gemiddelde 7.11
- ✅ `nps` extractor: score -6, 21% promoters / 51% passives / 27% detractors (21 - 27 = -6)
- ✅ `distribution` extractor: counts 0..10 tellen op tot n=439
- ✅ JSON schema matcht wat `GenericReport.jsx` verwacht
- ✅ `--no-ai` flag werkt (narrative.ai = null zonder crash)
- ✅ Overrides loader faalt gracefully bij ontbrekende file

De React/Playwright kant (stap 2 en 3) vereist eenmalig `npm install` + `npx playwright install
chromium`; die stap is bewust aan jou overgelaten omdat het GB's aan download is.

## Wat nog te doen (out of scope van deze iteratie)

- **`labels/immediator.yaml` vullen** met de echte Immediator-blokken, kolommen en de ~14-slide
  volgorde zodra de Immediator analyse-markdown geleverd is. Dan ook de n=0-skip logica implementeren
  in `build_report_json.py` (waarschijnlijk via een `min_n` veld per block en
  `drop_page_if_all_blocks_empty: true` op page-niveau).
- Migratie van Resolu, PDG, Arbodienst (zie sectie hierboven).
- Streamlit-knop als convenience wrapper rondom het CLI-script.
- Schema-validatie (bv. Pydantic) voor zowel de YAML als de output JSON.
