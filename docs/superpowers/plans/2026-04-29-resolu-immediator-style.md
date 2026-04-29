# Resolu KTO-rapport in Immediator-stijl — implementatieplan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Het Resolu KTO-rapport draaien via de bestaande `pdf_reports/`-pipeline door één nieuw bestand `pipeline/labels/resolu.yaml` toe te voegen, zonder code-wijzigingen aan extractors of React-componenten.

**Architecture:** De pipeline is al label-pluggable: `build_report_json.py` leest een Excel + label-YAML, draait extractors per blok en produceert één JSON die de React-app rendert tot een PDF. Dit plan voegt enkel een YAML toe en valideert de output cijfermatig tegen het bestaande Resolu-deck.

**Tech Stack:** Python (pandas, pyyaml), bestaande extractors in `pdf_reports/pipeline/extractors/`, React + Vite + Playwright in `pdf_reports/app/`.

**Spec:** `docs/superpowers/specs/2026-04-29-resolu-immediator-style-design.md`

---

## Overview van het werk

Eén YAML-bestand schrijven, één Python-commando draaien om JSON te genereren, JSON-output verifiëren tegen het bestaande Resolu PPTX, daarna de React-preview en PDF-export draaien.

Geen code-wijzigingen. Geen unit-tests om te schrijven (het is config). De "test" is een cijfermatige cross-check van de gegenereerde JSON tegen `KTO dashboard_ Resolu versie 3.pptx`.

## File structure

- **Create:** `pdf_reports/pipeline/labels/resolu.yaml` — de enige nieuwe artefact.
- **Output (gegenereerd, niet gecommit):** `pdf_reports/app/public/data/resolu_paradigma.json` en `pdf_reports/app/output/resolu_paradigma.pdf`.

---

### Task 1: Schrijf `pipeline/labels/resolu.yaml`

**Files:**
- Create: `pdf_reports/pipeline/labels/resolu.yaml`

- [ ] **Step 1: Schrijf de volledige YAML**

Bestand: `pdf_reports/pipeline/labels/resolu.yaml`

```yaml
# Resolu KTO 2026 — slide-config gemodelleerd naar Immediator
# (zie docs/superpowers/specs/2026-04-29-resolu-immediator-style-design.md).
#
# 6 actieve slides — theme-analyse slides (hoofdthema, sterke/verbeterpunten)
# zijn bewust nog niet opgenomen; volgen later wanneer THEMES-kolom beschikbaar is.

label: "Resolu"
slug: resolu

filter:
  label_column: Label
  status_column: sys_respondentStatus
  status_in: [2, 3]
  drop_test_rows: true
  drop_empty_partials: true

pages:
  # ──────────────────────────────────────────────────────────────────
  # 1. Titelslide
  # ──────────────────────────────────────────────────────────────────
  - id: cover
    template: CoverPage
    title: "Klanttevredenheidsonderzoek {tenant_name}"
    subtitle: "Resultaten 2026"

  # ──────────────────────────────────────────────────────────────────
  # 2. Algemeen — respondenten / functiegroep / duur / 9 diensten
  # ──────────────────────────────────────────────────────────────────
  - id: algemeen
    template: MultiBlockPage
    title: "Algemeen"
    subtitle: "Respondenten, functiegroep, samenwerking en afgenomen diensten"
    blocks:
      - extractor: respondent_tiles
        title: "Respons"
        subtitle: "Uitgenodigd, volledig en gedeeltelijk ingevuld"
        status_column: sys_respondentStatus
        new_status: 1
        partial_status: 2
        completed_status: 3
        # Resolu-logica: alleen respondenten met een ingevulde NPS tellen
        # als "gedeeltelijk". Sessies waar zelfs de NPS niet is ingevuld
        # verdwijnen naar "niet ingevuld".
        required_column: Blok1_NPS_KPI_page6_Text

      - extractor: categorical
        title: "Functiegroep"
        subtitle: "Binnen welke van de onderstaande groepen valt uw functie?"
        column: "Blok4_1_page22_Text"
        value_labels:
          1: "Directie/werkgever"
          2: "HR"
          3: "Operations"
          4: "Finance"
          5: "Anders"

      - extractor: categorical
        title: "Duur samenwerking"
        subtitle: "Hoe lang werkt u al samen met Resolu?"
        column: "Blok7_3 Duur samenwerking_page74_Text"
        value_labels:
          1: "0 - 1 jaar"
          2: "1 - 2 jaar"
          3: "2 - 5 jaar"
          4: "Langer dan 5 jaar"

      - extractor: service_flags
        title: "Afgenomen diensten"
        subtitle: "Welke diensten heeft u tot nu toe van Resolu afgenomen?"
        flag_map:
          "Detachering casemanager": "Introductie_Resolu_Diensten_page123_Text_1"
          "Bezwaar en beroep": "Introductie_Resolu_Diensten_page123_Text_2"
          "Schadelastbeheersing": "Introductie_Resolu_Diensten_page123_Text_3"
          "Ziektewet-begeleiding": "Introductie_Resolu_Diensten_page123_Text_4"
          "WGA-begeleiding": "Introductie_Resolu_Diensten_page123_Text_5"
          "WW-begeleiding": "Introductie_Resolu_Diensten_page123_Text_6"
          "Training/workshop": "Introductie_Resolu_Diensten_page123_Text_7"
          "Anders": "Introductie_Resolu_Diensten_page123_Text_8"
          "Inzet artsencapaciteit": "Introductie_Resolu_Diensten_page123_Text_9"

  # ──────────────────────────────────────────────────────────────────
  # 3. NPS + verdeling
  # ──────────────────────────────────────────────────────────────────
  - id: nps
    template: BlockPage
    title: "Net Promoter Score"
    subtitle: "Aanbevelingsbereidheid en verdeling"
    methodology_emphasis: true
    methodology_title: "Hoe lees je de NPS?"
    methodology: |
      De Net Promoter Score (NPS) meet hoe waarschijnlijk respondenten zijn om een organisatie of dienst aan te bevelen. De schaal loopt van 0 (zeer onwaarschijnlijk) tot 10 (zeer waarschijnlijk).

      Voor de berekening worden drie groepen onderscheiden: promoters (score 9 of 10), passives (7 of 8) en detractors (0 t/m 6). NPS = percentage promoters minus percentage detractors. Het resultaat ligt tussen −100 en +100: een positieve score betekent dat er meer aanbevelers zijn dan critici.

      De boogmeter en gekleurde segmenten tonen de NPS en de verdeling over deze groepen. De staafgrafiek geeft per score 0–10 weer hoeveel respondenten dat cijfer hebben gekozen.
    blocks:
      - extractor: nps
        title: "NPS-score"
        subtitle: "Hoe waarschijnlijk is het dat u Resolu aanbeveelt bij collega's en zakenrelaties?"
        column: "Blok1_NPS_KPI_page6_Text"
      - extractor: distribution
        title: "Verdeling aanbeveling (0–10)"
        subtitle: "Aantal respondenten per score"
        column: "Blok1_NPS_KPI_page6_Text"
        scale: [0, 10]

  # ──────────────────────────────────────────────────────────────────
  # 4. Professional — 5 aspecten + toelichting
  # ──────────────────────────────────────────────────────────────────
  - id: professional
    template: BlockPage
    title: "Professional"
    subtitle: "Beoordeling op vijf aspecten + toelichting"
    methodology_title: "Schaal"
    methodology: >-
      Beoordeling op een schaal van 1 (zeer ontevreden) tot 5 (zeer tevreden).
      "Geen mening" wordt niet meegeteld in de balken. De toelichtingen
      onderaan zijn letterlijke citaten van respondenten.
    blocks:
      - extractor: professionals_card
        title: "Professional"
        subtitle: "Hoe tevreden bent u over de volgende aspecten van de professional?"
        scale_min: 1
        scale_max: 5
        questions:
          - label: "Mondelinge en schriftelijke communicatie"
            column: "Blok_Resolu_Professional_page124_Question1"
          - label: "Ondersteuning bij wettelijke verplichtingen"
            column: "Blok_Resolu_Professional_page124_Question2"
          - label: "Sparringpartner / meedenken"
            column: "Blok_Resolu_Professional_page124_Question3"
          - label: "Bereikbaarheid en zichtbaarheid"
            column: "Blok_Resolu_Professional_page124_Question4"
          - label: "Kennis en expertise"
            column: "Blok_Resolu_Professional_page124_Question5"
        quotes_column: "Resolu_ToelichtingProfessional_page125_Text"
        max_quotes: 0

  # ──────────────────────────────────────────────────────────────────
  # 5. Vooraf geïnformeerd (Resolu-eigen vraag)
  # ──────────────────────────────────────────────────────────────────
  - id: vooraf_geinformeerd
    template: BlockPage
    title: "Vooraf geïnformeerd"
    subtitle: "Tevredenheid over de informatievoorziening vooraf"
    methodology_title: "Schaal"
    methodology: >-
      Beoordeling op een schaal van 1 (zeer ontevreden) tot 5 (zeer
      tevreden). "Geen mening / weet ik niet" wordt niet meegeteld in
      de balk.
    blocks:
      - extractor: stacked_likert
        title: "Vooraf geïnformeerd over afgenomen diensten"
        subtitle: "Hoe tevreden bent u over de mate waarin u vooraf bent geïnformeerd over de afgenomen diensten?"
        scale_min: 1
        scale_max: 5
        questions:
          - label: "Tevredenheid"
            column: "Blok7_VoorafGeinformeerd_Resolu_page128_Text"

  # ──────────────────────────────────────────────────────────────────
  # 6. Tips / suggesties — letterlijke citaten, geen samenvatting
  # ──────────────────────────────────────────────────────────────────
  - id: tips
    template: BlockPage
    title: "Tips & suggesties"
    subtitle: "Letterlijke verbetersuggesties van respondenten"
    blocks:
      - extractor: quote_list
        title: "Suggesties"
        subtitle: "Heeft u nog suggesties voor verbetering van onze dienstverlening, ideeën voor nieuwe diensten of andere opmerkingen?"
        column: "Blok4_9_page24_Text"
        max_quotes: 0
```

- [ ] **Step 2: Verifieer YAML-syntaxis**

Run:
```bash
cd /Users/jessevdsluis/Documents/SpringX_Paradigma
source .venv/bin/activate
python -c "import yaml; yaml.safe_load(open('pdf_reports/pipeline/labels/resolu.yaml'))"
```

Expected: geen output (succes). Bij YAML-fouten: error met regelnummer — fix en draai opnieuw.

- [ ] **Step 3: Commit de YAML**

```bash
git add pdf_reports/pipeline/labels/resolu.yaml
git commit -m "feat(pdf-reports): add Resolu label config for Immediator-style pipeline

Six slides matching the existing Resolu PPTX scope (cover, algemeen,
NPS, professional, vooraf geinformeerd, tips). Theme-analysis slides
intentionally omitted until THEMES enrichment is available."
```

---

### Task 2: Genereer de JSON en valideer struct

**Files:**
- Output: `pdf_reports/app/public/data/resolu_paradigma.json` (gegenereerd, niet committen)

- [ ] **Step 1: Draai de pipeline**

Run vanaf de repo-root met geactiveerde `.venv`:

```bash
cd /Users/jessevdsluis/Documents/SpringX_Paradigma
source .venv/bin/activate
python -m pdf_reports.pipeline.build_report_json \
  --excel "/Users/jessevdsluis/Library/CloudStorage/OneDrive-Gedeeldebibliotheken-SpringX/SpringXSharepoint - Documenten/SpringX Analytics/2. Klanten/Paradigma/CX/KTO/2026/Project_KTO_2025_20260429065438 input Resolu.xlsx" \
  --sheet Data \
  --label-config pdf_reports/pipeline/labels/resolu.yaml \
  --tenant-id paradigma \
  --tenant-name "Paradigma" \
  --no-ai \
  --out pdf_reports/app/public/data/resolu_paradigma.json
```

Expected output:
```
Dropped N test/spam row(s) ...    (paar tot enkele tientallen)
Dropped N empty partial respondent(s) ... (klein aantal)
Wrote pdf_reports/app/public/data/resolu_paradigma.json
  respondents: ~335
  pages:       6
```

`--no-ai` slaat de Azure OpenAI narrative-stap over (snelle eerste run; zet 'm aan in de finale run als gewenst).

- [ ] **Step 2: Inspecteer de top-level structuur**

Run:
```bash
python -c "
import json
data = json.load(open('pdf_reports/app/public/data/resolu_paradigma.json'))
print('label:', data['meta']['label_name'])
print('respondents:', data['meta']['respondent_count'])
print('pages:')
for p in data['pages']:
    block_summary = ', '.join(b.get('type', '?') for b in p.get('blocks', []))
    print(f\"  - {p['id']}: {p['template']} [{block_summary}]\")
"
```

Expected:
```
label: Resolu
respondents: ~335
pages:
  - cover: CoverPage []
  - algemeen: MultiBlockPage [respondent_tiles, categorical, categorical, service_flags]
  - nps: BlockPage [nps, distribution]
  - professional: BlockPage [professionals_card]
  - vooraf_geinformeerd: BlockPage [stacked_likert]
  - tips: BlockPage [quote_list]
```

Bij afwijkingen (bv. block met `type: unknown` en een `error` veld): die error logt de extractor — fix de YAML en draai Task 2 Step 1 opnieuw.

- [ ] **Step 3: Inspecteer de cijfers per blok**

Run:
```bash
python -c "
import json
data = json.load(open('pdf_reports/app/public/data/resolu_paradigma.json'))
for p in data['pages']:
    for b in p.get('blocks', []):
        n = b.get('n', b.get('total'))
        print(f\"  {p['id']:<22} {b.get('type','?'):<22} title={b.get('title','')[:35]:<35} n={n}\")
"
```

Verifieer dat:
- `algemeen.respondent_tiles` toont de funnel-totalen (uitgenodigd ~1468, gedeeltelijk + volledig samen ~335)
- `algemeen.categorical` (functiegroep) heeft n ~204
- `algemeen.categorical` (duur) heeft n ~209
- `algemeen.service_flags` heeft `total: ~249` en 9 buckets (één per dienst)
- `nps.nps` heeft n ~229 en een `score` getal tussen -100 en 100
- `nps.distribution` heeft n ~229 verdeeld over 0..10
- `professional.professionals_card` heeft een `rows` array met 5 items, elk met `n` rond 200-207 en `mean` tussen 1 en 5
- `vooraf_geinformeerd.stacked_likert` heeft 1 row met n ~208
- `tips.quote_list` heeft n ~148

Als één van deze waarden 0 is: kolomnaam in YAML klopt niet — vergelijk met de spec en fix.

---

### Task 3: Cijfer-cross-check tegen het oude PPTX

**Doel:** Bevestigen dat de pipeline-output overeenkomt met `KTO dashboard_ Resolu versie 3.pptx`.

- [ ] **Step 1: Verzamel referentiecijfers uit het oude PPTX**

Open `KTO dashboard_ Resolu versie 3.pptx` (slide 1) en noteer:

- NPS-score (een getal tussen -100 en +100)
- Aantal respondenten dat in de funnel staat
- Functiegroep-percentages of -aantallen
- 9 diensten — welke percentages staan op de KPI-tegel
- 5 Professional-aspect μ's (slide 2)

Schrijf deze in een tijdelijk file `/tmp/resolu_reference.txt` of plak ze in een chat-bericht.

- [ ] **Step 2: Vergelijk met de JSON**

Run:
```bash
python -c "
import json
data = json.load(open('pdf_reports/app/public/data/resolu_paradigma.json'))
# NPS
nps_block = next(b for p in data['pages'] for b in p.get('blocks', []) if b.get('type') == 'nps')
print('NPS:', json.dumps(nps_block, indent=2, ensure_ascii=False)[:400])
print()
# Professional
prof = next(b for p in data['pages'] for b in p.get('blocks', []) if b.get('type') == 'professionals_card')
for r in prof.get('rows', []):
    print(f\"  Q: {r['label']:<45} mean={r.get('mean')} n={r.get('n')}\")
"
```

Vergelijk de NPS-score en de 5 Professional μ's met de waarden uit Step 1.

- [ ] **Step 3: Vergelijk dienstpercentages**

Run:
```bash
python -c "
import json
data = json.load(open('pdf_reports/app/public/data/resolu_paradigma.json'))
sv = next(b for p in data['pages'] for b in p.get('blocks', []) if b.get('type') == 'service_flags')
print(json.dumps(sv, indent=2, ensure_ascii=False))
"
```

Vergelijk de top-3 diensten met wat op de oude slide stond.

**Indien afwijkingen:** documenteer ze hieronder in een korte notitie en bespreek met Jesse vóórdat je verder gaat. Cijferverschillen kunnen voortkomen uit:
- Andere wave/dataset (oude pptx is op 2025-data, nieuwe pipeline draait op 2026-export — verschillen verwacht)
- Andere `drop_empty_partials`-logica (oud kto_cards.py-pad telt anders dan de nieuwe pipeline)
- Een verkeerd gemapte kolom

Klein/uitlegbaar verschil = ga door. Groot/onverklaarbaar = stop.

---

### Task 4: Browser-preview

- [ ] **Step 1: Controleer dat de React-app dependencies geïnstalleerd zijn**

Run:
```bash
ls pdf_reports/app/node_modules >/dev/null 2>&1 && echo "ok: node_modules bestaat" || echo "missing: draai npm install"
```

Indien missing:
```bash
cd pdf_reports/app && npm install && npx playwright install chromium
```

- [ ] **Step 2: Start de dev-server in de achtergrond**

Run:
```bash
cd pdf_reports/app && npm run dev
```

Verwacht: server start op `http://localhost:5177`. Kopieer de URL.

- [ ] **Step 3: Open de Resolu-preview in de browser**

Open in browser:
```
http://localhost:5177/?label=resolu&id=paradigma
```

Loop door alle 6 pagina's en check:
- Cover toont "Klanttevredenheidsonderzoek Paradigma"
- Algemeen toont 4 blokken (respons, functiegroep, duur, 9 diensten)
- NPS toont gauge + verdeling 0-10 + methodology callout
- Professional toont 5 horizontale stacked bars + toelichtingen onder
- Vooraf geïnformeerd toont 1 stacked bar
- Tips toont een lijst letterlijke quotes

Indien een blok ontbreekt of leeg is: terug naar Task 2 Step 3 om te zien of n=0 is, en fix de YAML.

- [ ] **Step 4: Stop de dev-server**

Ctrl+C in het terminal-tabblad waar `npm run dev` draait.

---

### Task 5: PDF-export

- [ ] **Step 1: Draai export-pdf**

Run:
```bash
cd pdf_reports/app
npm run export-pdf -- --label resolu --id paradigma
```

(Indien `--label` niet wordt geaccepteerd door het script: gebruik enkel `--id paradigma` — het script leest de `meta.label_slug` uit de JSON.)

Expected: `pdf_reports/app/output/resolu_paradigma.pdf` is aangemaakt.

- [ ] **Step 2: Open de PDF en visuele check**

```bash
open /Users/jessevdsluis/Documents/SpringX_Paradigma/pdf_reports/app/output/resolu_paradigma.pdf
```

Doorloop alle pagina's en bevestig dat het visueel matcht met de Immediator-PDF (`pdf_reports/app/output/immediator_paradigma.pdf`) qua stijl + layout, en dat alle 6 slides aanwezig zijn.

- [ ] **Step 3: Eindrapportage**

Plaats een korte samenvatting in chat:
- Aantal slides: 6
- Eventuele cijferverschillen met het oude PPTX (uit Task 3)
- Open vragen voor de volgende iteratie (theme-slides, narrative AI aan/uit, et cetera)

---

## Out of scope (expliciet niet doen in dit plan)

- Theme-analyse slides (Hoofdthema, Sterke punten, Verbeterpunten) — vereist eerst een THEMES-kolom in het Excel + ontwerpkeuze rond AI-samenvatting per thema (variant A uit de brainstorm).
- ESG-blokken (`Blok99_*` Environment/Social/Governance) — niet aanwezig in het bestaande Resolu-deck, dus niet meenemen.
- Verwijderen van `kto_cards.py`-pad voor Resolu — laat oude pipeline staan tot de nieuwe output is gevalideerd.
- Wijzigen van Immediator's YAML of extractors — pure config-toevoeging.
