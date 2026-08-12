import { PieChart, Pie, Cell, ResponsiveContainer } from 'recharts';
import { PARADIGMA } from '../theme.js';

/**
 * Respondent overview block — replaces the old plain RespondentTiles.
 *
 * Mimics the original matplotlib `blok_respondent_count.png` from the
 * legacy Streamlit pipeline:
 *   - Top row: 4 large numbers (uitgenodigd / volledig / partieel / niet)
 *     each with a small uppercase label.
 *   - Center: a donut chart showing the response composition with the
 *     overall response % in the middle.
 *   - Right of donut: a small legend.
 *
 * Props:
 *   tiles: [
 *     { label, value, format? },  ← matches the legacy respondent_tiles extractor
 *     ...
 *   ]
 *   labels: { invited?, completed?, partial?, not_filled? }
 *     Optional per-label overrides. Sazyes gebruikt een anonieme QR-link, dus
 *     daar is "Totaal uitgenodigd" feitelijk onjuist — het zijn deelnemers.
 *     Zonder deze prop blijft de tekst zoals die was (Resolu/Immediator).
 *
 * Als de extractor geen "Respons %"-tegel meelevert (show_response_pct: false)
 * blijft het midden van de donut leeg, in plaats van een percentage te tonen
 * waarvoor geen noemer bestaat.
 */
export default function RespondentDonut({ tiles = [], labels = {} }) {
  // Try to find the four canonical numbers by label match.
  const findVal = (substr) => {
    const t = tiles.find((x) => (x.label || '').toLowerCase().includes(substr));
    return t ? t.value : null;
  };

  const invited = findVal('uitgen') ?? null;
  const completed = findVal('volledig') ?? null;
  const partial = findVal('partieel') ?? findVal('parti') ?? null;
  const responsePct = findVal('respons') ?? null;
  // Delta vs comparison wave (zit alleen op de Respons %-tegel — de
  // andere tegels zijn absolute aantallen die per uitnodigingen-batch
  // verschillen om triviale redenen, geen MoM-trend).
  const responseTile = tiles.find((x) =>
    (x.label || '').toLowerCase().includes('respons'),
  );
  const responseDelta = responseTile?.delta;
  const responseDeltaLabel = responseTile?.delta_label;

  // "Niet ingevuld" = invited - completed - partial (compute if possible)
  const notFilled =
    invited != null && completed != null && partial != null
      ? Math.max(0, invited - completed - partial)
      : null;

  // Legenda leest dezelfde labels als de grote getallen erboven — anders
  // benoemen tegel en legenda hetzelfde segment verschillend.
  const data = [
    {
      name: labels.completed || 'Volledig ingevuld',
      key: 'completed',
      value: completed ?? 0,
      color: PARADIGMA.accent,
    },
    {
      name: labels.partial || 'Gedeeltelijk',
      key: 'partial',
      value: partial ?? 0,
      color: PARADIGMA.accentBlue,
    },
    {
      name: labels.not_filled || 'Niet ingevuld',
      key: 'not',
      value: notFilled ?? 0,
      color: '#D8DCE3',
    },
  ].filter((d) => d.value > 0);

  return (
    <div className="flex flex-col h-full w-full">
      {/* Top row: big numbers. Een tegel op 0 zegt niets en kost alleen
          aandacht — bij een anonieme deelname-link is "niet ingevuld"
          per definitie 0, want zonder invullen bestaat de rij niet. */}
      {(() => {
        const bigNumbers = [
          { label: labels.invited || 'Totaal uitgenodigd', value: invited },
          {
            label: labels.completed || 'Volledig ingevuld',
            value: completed,
            accent: PARADIGMA.accent,
          },
          {
            label: labels.partial || 'Gedeeltelijk',
            value: partial,
            accent: PARADIGMA.accentBlue,
          },
          { label: labels.not_filled || 'Niet ingevuld', value: notFilled, muted: true },
        ].filter((b) => b.value !== 0);
        return (
          <div
            className="grid gap-3 shrink-0 mb-3"
            style={{
              gridTemplateColumns: `repeat(${bigNumbers.length}, minmax(0, 1fr))`,
            }}
          >
            {bigNumbers.map((b) => (
              <BigNumber key={b.label} {...b} />
            ))}
          </div>
        );
      })()}

      {/* Donut + legend */}
      <div className="flex-1 min-h-0 grid grid-cols-[1.4fr_1fr] items-center gap-3">
        <div className="relative h-full min-h-0">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={data}
                cx="50%"
                cy="50%"
                innerRadius="60%"
                outerRadius="92%"
                paddingAngle={2}
                dataKey="value"
                stroke="none"
              >
                {data.map((d) => (
                  <Cell key={d.key} fill={d.color} />
                ))}
              </Pie>
            </PieChart>
          </ResponsiveContainer>
          {/* Center label */}
          {responsePct != null && (
            <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none">
              <div
                className="text-[28px] leading-none font-extrabold tabular-nums"
                style={{ color: PARADIGMA.primary }}
              >
                {responsePct}%
              </div>
              <div className="text-[9px] uppercase tracking-widest text-brand-muted mt-1 font-semibold">
                Respons
              </div>
              {responseDelta != null && (() => {
                const up = responseDelta > 0;
                const flat = responseDelta === 0;
                const arrow = flat ? '→' : up ? '↑' : '↓';
                const sign = flat ? '' : up ? '+' : '−';
                const color = flat
                  ? PARADIGMA.muted
                  : up
                    ? PARADIGMA.accent
                    : PARADIGMA.danger;
                return (
                  <div
                    className="mt-1 text-[10px] font-semibold tabular-nums leading-tight"
                    style={{ color }}
                  >
                    {arrow} {sign}{Math.abs(responseDelta)}
                    {responseDeltaLabel && (
                      <span className="ml-1 text-[9px] font-normal text-brand-muted">
                        {responseDeltaLabel}
                      </span>
                    )}
                  </div>
                );
              })()}
            </div>
          )}
        </div>

        {/* Legend column */}
        <div className="flex flex-col gap-2 pl-1">
          {data.map((d) => (
            <div key={d.key} className="flex items-center gap-2">
              <span
                className="w-3 h-3 rounded-sm shrink-0"
                style={{ backgroundColor: d.color }}
              />
              <span className="text-[10px] text-brand-ink leading-tight">
                {d.name}
              </span>
              <span className="text-[10px] text-brand-muted ml-auto tabular-nums">
                {d.value}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function BigNumber({ label, value, accent, muted }) {
  const display = value == null ? '—' : value;
  const color = muted ? PARADIGMA.muted : PARADIGMA.primary;
  return (
    <div className="flex flex-col items-center text-center px-1">
      <div
        className="font-extrabold leading-none tabular-nums"
        style={{ fontSize: 32, color }}
      >
        {display}
      </div>
      <div
        className="text-[8px] uppercase tracking-widest font-semibold mt-1.5 text-brand-muted leading-tight"
        style={{ minHeight: 18 }}
      >
        {label}
      </div>
      {accent && (
        <div
          className="h-[2px] w-6 rounded-full mt-1"
          style={{ backgroundColor: accent }}
        />
      )}
    </div>
  );
}
