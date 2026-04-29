# Resolu KTO-rapport in Immediator-stijl — design

**Datum:** 2026-04-29
**Status:** approved (B-variant met lege theme-slides)

## Doel

Het Resolu KTO-rapport produceren via de nieuwe `pdf_reports/`-pipeline, zodat het visueel en architectonisch aansluit op het Immediator-rapport. Tegelijk de drempel om in de toekomst extra labels toe te voegen verlagen tot "schrijf één YAML".

## Context

- De pipeline (`pdf_reports/pipeline/`) is al label-pluggable: `build_report_json.py` leest een Excel + label-YAML en draait per pagina een geregistreerde extractor. Een nieuw label = nieuw YAML-bestand in `pipeline/labels/`.
- Immediator (`pipeline/labels/immediator.yaml`) is het eerste label dat deze pipeline gebruikt.
- Resolu draait nu nog via de oude `kto_cards.py` / `dashboard.py`-pipeline; we laten die ongewijzigd staan totdat de nieuwe output gevalideerd is.

## Bron en filtering

- **Excel:** `Project_KTO_2025_20260429065438 input Resolu.xlsx`, sheet `Data` (gedeelde SharePoint-locatie).
- **Filter:** `Label == "Resolu"` (1468 rijen op een totaal van 5574).
- **NPS-required gate:** rijen zonder waarde in `Blok1_NPS_KPI_page6_Text` worden globaal weggefilterd voordat extractors draaien — exact het gedrag uit `kto_cards.py:1700-1713`. Dit drukt het analyse-universum naar 229 respondenten (alle 162 status-3 + 67 status-2 met NPS).
- **Status-filter:** `sys_respondentStatus ∈ {2, 3}`. `respondent_tiles` blijft via `_full_df` de hele Resolu-funnel zien (1468 uitgenodigd, 162 volledig, 67 partieel, ~1239 niet ingevuld).
- **drop_test_rows / drop_empty_partials:** **uit** voor Resolu (zaten niet in het origineel; de NPS-required gate dekt het "klik-en-weg"-geval al af).
- **THEMES-kolom:** ontbreekt in dit Excel; alle theme-slides staan voor nu out of scope (zie volgende sectie).

## Slide-skeleton

Negen pagina's, gemodelleerd naar Immediator. Drie theme-pagina's (slides 6-8) staan voor nu **niet** in `resolu.yaml` — ze worden later toegevoegd zodra een THEMES-kolom beschikbaar is en de keuze rond AI-samenvatting per thema gemaakt is.

| # | Template | Inhoud | Extractors |
|---|---|---|---|
| 1 | `CoverPage` | Titel + tenant-naam | — |
| 2 | `MultiBlockPage` "Algemeen" | Respondenten, functiegroep, duur samenwerking, 9 diensten | `respondent_tiles`, `categorical`, `categorical`, `service_flags` |
| 3 | `BlockPage` "NPS" | NPS-score + verdeling 0-10 | `nps`, `distribution` |
| 4 | `BlockPage` "Professional" | 5-aspect Likert + toelichting (citaten) | `professionals_card` |
| 5 | `BlockPage` "Vooraf geïnformeerd" | 1-5 stacked Likert (Resolu-eigen vraag) | `stacked_likert` |
| 6 | *(later)* "Hoofdthema-analyse" | — | — |
| 7 | *(later)* "Sterke punten" | — | — |
| 8 | *(later)* "Verbeterpunten" | — | — |
| 9 | `BlockPage` "Tips & suggesties" | letterlijke quotes | `quote_list` |

## Kolom-mapping (geverifieerd in Excel + Data Map)

| Blok | Kolom | n |
|---|---|---|
| NPS | `Blok1_NPS_KPI_page6_Text` | 229 |
| Functiegroep | `Blok4_1_page22_Text` (1=Directie/werkgever, 2=HR, 3=Operations, 4=Finance, 5=Anders) | 204 |
| Duur samenwerking | `Blok7_3 Duur samenwerking_page74_Text` (let op spatie en streep) | 209 |
| Diensten (9 stuks) | `Introductie_Resolu_Diensten_page123_Text_1..9` | 249 |
| Professional Q1-Q5 | `Blok_Resolu_Professional_page124_Question1..5` | 201-207 |
| Toelichting Professional | `Resolu_ToelichtingProfessional_page125_Text` | 205 |
| Vooraf geïnformeerd | `Blok7_VoorafGeinformeerd_Resolu_page128_Text` (1-5, 6 = "Geen mening") | 208 |
| Tips / suggesties | `Blok4_9_page24_Text` | 148 |

### Diensten-mapping (Resolu)

| `_Text_n` | Dienst |
|---|---|
| 1 | Detachering casemanager |
| 2 | Bezwaar en beroep |
| 3 | Schadelastbeheersing |
| 4 | Ziektewet-begeleiding |
| 5 | WGA-begeleiding |
| 6 | WW-begeleiding |
| 7 | Training/workshop |
| 8 | Anders |
| 9 | Inzet artsencapaciteit |

### Professional-aspecten (Resolu)

| Question | Label |
|---|---|
| Q1 | De mondelinge en schriftelijke communicatie |
| Q2 | Ondersteuning bij wettelijke verplichtingen van werkgevers |
| Q3 | De mate waarin de professional als sparringpartner met u meedenkt/optreedt |
| Q4 | De bereikbaarheid en zichtbaarheid |
| Q5 | Kennis en expertise |

## Code-wijzigingen

**Geen** wijzigingen aan extractors of React-componenten.

Eén kleine pijplijn-aanpassing in `build_report_json.py`:

1. **Label-filter wordt eerder toegepast** zodat `df_for_tiles` (en alle daaropvolgende stappen) Resolu-only is. Voor multi-label Excels (zoals het Paradigma-dump) toonde de funnel anders alle 5540 rijen i.p.v. de 1468 Resolu-rijen. Voor single-label Excels (Immediator) is dit een no-op.
2. **Nieuw `filter.require_columns: [...]` veld** in de YAML. Drops elke rij waar één van de genoemde kolommen leeg is, voordat extractors draaien. Voor Resolu: `["Blok1_NPS_KPI_page6_Text"]` reproduceert exact de NPS-required gate uit `kto_cards.py:1700-1713`.

De bestaande extractors blijven onaangetast:
- `stacked_likert` filtert al alles buiten `[scale_min..scale_max]`, dus met `scale_max: 5` wordt de "Geen mening"-categorie (waarde 6) automatisch gedropt.
- `service_flags` accepteert elke flag_map-grootte. Krijgt een nieuwe `use_full_df` config-flag (default `true`, behoud Immediator-gedrag): bij `false` gebruikt de extractor de gefilterde analyseset (NPS-required + status [2,3]) als noemer, zoals origineel Resolu (`kto_cards.py:1753` → `df_filtered`). Resolu zet 'm op `false`; Immediator laat 'm default.
- `professionals_card` werkt al met een variabel aantal vragen.

## Wat blijft buiten scope

- **Theme-slides** (slide 6-8) — wachten op THEMES-kolom in een verrijkt Excel + beslissing over AI-samenvatting per thema.
- **ESG-data** (`Blok99_*` Environment/Social/Governance) — staat in het Excel, maar niet in het bestaande Resolu-deck; expliciet uitgesloten.
- **Migratie van `kto_cards.py`-pad voor Resolu** — oude pipeline blijft staan tot output cijfermatig is gevalideerd tegen het bestaande Resolu-deck.

## Verificatie

1. Genereer JSON:
   ```
   python -m pdf_reports.pipeline.build_report_json \
     --excel "<sharepoint-pad>/Project_KTO_2025_20260429065438 input Resolu.xlsx" \
     --label-config pdf_reports/pipeline/labels/resolu.yaml \
     --tenant-id paradigma \
     --tenant-name "Paradigma" \
     --out pdf_reports/app/public/data/resolu_paradigma.json
   ```
2. Preview in browser: `cd pdf_reports/app && npm run dev` → `http://localhost:5177/?label=resolu&id=paradigma`.
3. PDF export: `npm run export-pdf -- --id paradigma` → `pdf_reports/app/output/resolu_paradigma.pdf`.
4. Cijfer-check tegen `KTO dashboard_ Resolu versie 3.pptx` op:
   - Aantal respondenten + status-funnel
   - NPS-score
   - Verdeling 0-10
   - 5 Professional-aspect μ's
   - Verdeling Vooraf geïnformeerd
   - Diensten-percentages

## Open punten voor later

- THEMES-kolom genereren voor Resolu (zelfde verrijkingsstap als Immediator) zodat slides 6-8 ingevuld kunnen worden.
- Beslissing of we Immediator's bestaande `top_themes` voor de drie theme-slides hergebruiken of een uitgebreide variant met sterke/verbeter-splitsing en AI-samenvatting bouwen (variant A uit de brainstorm).
