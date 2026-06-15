import { PARADIGMA } from '../theme.js';

const COL_LABELS = ['Negatief', 'Neutraal', 'Positief'];
const COL_COLORS = [PARADIGMA.danger, PARADIGMA.accentBlue, PARADIGMA.accent];

function pctToBg(color, pct) {
  const alpha = Math.max(0.12, Math.min(1, pct / 100));
  const hex = color.replace('#', '');
  const r = parseInt(hex.slice(0, 2), 16);
  const g = parseInt(hex.slice(2, 4), 16);
  const b = parseInt(hex.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function rowValues(row) {
  if (Array.isArray(row.values)) return row.values;
  return [row.negatief ?? 0, row.neutraal ?? 0, row.positief ?? 0];
}

export default function LikertHeatmap({ rows = [] }) {
  return (
    <div className="w-full">
      <div className="grid" style={{ gridTemplateColumns: '1fr repeat(3, 100px)' }}>
        <div></div>
        {COL_LABELS.map((label, i) => (
          <div
            key={label}
            className="text-[10px] uppercase font-semibold text-center pb-2 tracking-wide"
            style={{ color: COL_COLORS[i] }}
          >
            {label}
          </div>
        ))}
        {rows.map((row) => (
          <div key={row.label} className="contents">
            <div className="text-[11px] text-brand-ink py-2 pr-3 border-t border-brand-line flex items-center">
              {row.label}
            </div>
            {rowValues(row).map((val, i) => (
              <div
                key={i}
                className="border-t border-brand-line py-2 flex items-center justify-center text-[11px] font-semibold"
                style={{ backgroundColor: pctToBg(COL_COLORS[i], val), color: PARADIGMA.ink }}
              >
                {Math.round(val)}%
              </div>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
