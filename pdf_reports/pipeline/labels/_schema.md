# Label config schema

Label-configs zijn YAML-bestanden in `pdf_reports/pipeline/labels/` die de pipeline vertellen
hoe de Excel data gefilterd en per pagina geëxtraheerd moet worden.

## Top-level

```yaml
label: "Immediator"          # waarde in de Label-kolom (case-insensitive match)
slug: immediator             # gebruikt voor filenames + overrides
filter:                      # zie hieronder
pages:                       # lijst van pagina-definities
```

## `filter`

```yaml
filter:
  label_column: Label                 # default "Label"
  status_column: sys_respondentStatus # optioneel
  status_in: [2, 3]                   # alleen rows waarbij status_column ∈ deze set
```

## `pages[]`

Elke page krijgt deze velden:

| veld          | type   | beschrijving |
|---------------|--------|--------------|
| `id`          | string | uniek; gebruikt voor narrative-overrides |
| `template`    | string | `CoverPage` \| `SummaryPage` \| `BlockPage` \| `OpenAnswersPage` |
| `title`       | string | mag `{tenant_name}` placeholder bevatten |
| `subtitle`    | string | optioneel |
| `orientation` | string | `landscape` (default) of `portrait` |
| `blocks`      | list   | optioneel; lijst van block-configs |

## `blocks[]`

Elke block heeft een `extractor`-veld dat verwijst naar een geregistreerde extractor:
`kpi`, `nps`, `distribution`, `service_flags`, `functiegroep`, `likert`, `open_answers`.

### kpi
```yaml
- extractor: kpi
  column: Blok1_NPS_KPI_page6_Text
  label: "Gemiddelde NPS-score"
```

### nps
```yaml
- extractor: nps
  column: Blok1_NPS_KPI_page6_Text
```

### distribution
```yaml
- extractor: distribution
  column: Blok1_NPS_KPI_page6_Text
  scale: [0, 10]
```

### service_flags
```yaml
- extractor: service_flags
  flag_map:
    "Dienst A": KolomNaamA
    "Dienst B": KolomNaamB
```

### functiegroep
```yaml
- extractor: functiegroep
  column: Blok4_1_page22_Text
  value_map:                 # optioneel; voor numerieke codes
    "Directie/werkgever": 1
    "HR": 2
```

### likert
```yaml
- extractor: likert
  columns:
    "Aspect A": kolomnaam_a
    "Aspect B": kolomnaam_b
```

### open_answers
```yaml
- extractor: open_answers
  themes_column: THEMES
```
