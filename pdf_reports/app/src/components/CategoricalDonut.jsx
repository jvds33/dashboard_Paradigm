import { PieChart, Pie, Cell, ResponsiveContainer } from 'recharts';
import { PARADIGMA } from '../theme.js';

// Categorical palette: deliberately well-differentiated hues that all
// sit in the Paradigma brand family. Order matters — the largest slice
// gets the boldest color (navy), then green, blue, ochre, coral, and a
// soft slate as the sixth fallback. Avoid putting two near-identical
// dark navies (primary + secondary) next to each other.
const PALETTE = [
  PARADIGMA.primary,    // #1A2D47 navy
  PARADIGMA.accent,     // #7FB5A3 sage green
  PARADIGMA.accentBlue, // #9FC5E8 light blue
  PARADIGMA.warn,       // #E0A64A ochre
  PARADIGMA.danger,     // #B85C5C coral
  '#6B7C99',            // soft slate (fallback for 6th+)
];

export default function CategoricalDonut({ items = [], n }) {
  if (!items || items.length === 0) return null;

  const data = items.map((it, idx) => ({
    name: it.label,
    value: it.value,
    percent: it.percent,
    fill: PALETTE[idx % PALETTE.length],
  }));

  return (
    <div className="w-full h-full flex flex-row items-center justify-center gap-4">
      <div
        className="relative shrink-0"
        style={{ width: 'min(55%, 140px)', aspectRatio: '1 / 1' }}
      >
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              cx="50%"
              cy="50%"
              innerRadius="62%"
              outerRadius="92%"
              paddingAngle={1}
              dataKey="value"
              stroke="none"
            >
              {data.map((entry, i) => (
                <Cell key={i} fill={entry.fill} />
              ))}
            </Pie>
          </PieChart>
        </ResponsiveContainer>
        {typeof n === 'number' && (
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <div className="text-center">
              <div className="text-[8px] uppercase text-brand-muted tracking-widest font-medium">
                Totaal
              </div>
              <div className="text-xl font-bold text-brand-primary leading-none">{n}</div>
            </div>
          </div>
        )}
      </div>
      <ul className="flex flex-col gap-1.5 text-[10px] min-w-0 flex-1">
        {data.map((entry, i) => (
          <li key={i} className="flex items-center gap-2 min-w-0">
            <span
              className="inline-block w-2.5 h-2.5 rounded-sm flex-shrink-0"
              style={{ background: entry.fill }}
            />
            <span className="text-brand-ink truncate">{entry.name}</span>
            <span className="text-brand-muted font-semibold ml-auto">
              {Math.round(entry.percent ?? 0)}%
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}
