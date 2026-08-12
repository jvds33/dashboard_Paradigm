import { PARADIGMA } from '../theme.js';

// Cyclische kleurpalet voor service-flag bars. Zelfde tint-familie als
// de andere brand-palette gebruikt elders, maar gevarieerd per item zodat
// een lange lijst (8+ diensten) visueel onderscheidbaar blijft.
const BAR_COLORS = [
  PARADIGMA.secondary,    // navy
  PARADIGMA.accent,       // green
  PARADIGMA.accentBlue,   // light blue
  PARADIGMA.warn,         // amber
  PARADIGMA.danger,       // coral
  '#6B5B95',              // muted purple (vult palet voor 6e+)
  '#4A90A4',              // teal
  '#C97B5C',              // burnt orange
];

/**
 * Compact horizontal-bar list voor categorical / flag data.
 *
 * Per regel: [label] [bar (groeit naar % breedte)] [value (pct%)]
 * Eén-regel-layout zodat 8+ items zonder overflow in een halve A4-cel passen.
 *
 * Props:
 *   items: [{ label, value, percent }]
 *   total: optioneel — voettekst n=...
 */
export default function HorizontalBars({ items = [], total }) {
  if (!items || items.length === 0) {
    return (
      <div className="text-[11px] text-brand-muted italic">
        Geen gegevens beschikbaar.
      </div>
    );
  }

  const data = [...items].sort((a, b) => (b.value || 0) - (a.value || 0));
  const maxValue = Math.max(...data.map((d) => d.value || 0), 1);

  return (
    <div className="w-full h-full flex flex-col overflow-hidden">
      {/* Rows krijgen flex-1 zodat ze samen de beschikbare hoogte
          opvullen — geen lege ruimte aan de onderkant meer, en de
          bars schalen mee bij weinig items. */}
      <div className="flex-1 min-h-0 flex flex-col justify-around gap-1">
        {data.map((item, idx) => {
          const pct = item.percent != null
            ? Math.round(item.percent)
            : Math.round(((item.value || 0) / (total || maxValue)) * 100);
          const width = Math.max(1.5, Math.min(100, pct));
          const color = BAR_COLORS[idx % BAR_COLORS.length];
          return (
            <div
              key={idx}
              className="grid items-center gap-2 text-[11.5px]"
              style={{ gridTemplateColumns: 'minmax(0, 10.5rem) 1fr auto' }}
            >
              <span
                className="text-brand-ink font-medium truncate leading-tight"
                title={item.label}
              >
                {item.label}
              </span>
              <div
                className="h-3 rounded-full overflow-hidden"
                style={{ background: PARADIGMA.line }}
              >
                <div
                  className="h-full rounded-full"
                  style={{ width: `${width}%`, background: color }}
                />
              </div>
              <span className="text-brand-muted tabular-nums shrink-0">
                <span className="font-semibold text-brand-ink">{item.value}</span>
                <span className="ml-1">({pct}%)</span>
              </span>
            </div>
          );
        })}
      </div>
      {typeof total === 'number' && (
        <div className="text-[9px] uppercase tracking-widest text-brand-muted mt-1 pt-1 border-t border-brand-line shrink-0">
          n = {total}
        </div>
      )}
    </div>
  );
}
