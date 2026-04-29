import { formatNumber } from '../utils/format.js';
import { PARADIGMA } from '../theme.js';

function DeltaBadge({ delta, label }) {
  if (delta == null) return null;
  const up = delta > 0;
  const flat = delta === 0;
  const color = flat ? PARADIGMA.muted : up ? PARADIGMA.accent : PARADIGMA.danger;
  const arrow = flat ? '→' : up ? '↑' : '↓';
  // Toon absolute waarde met +/-/0 prefix; "puntformaat" want het delta is
  // hier altijd in procentpunten of NPS-punten (geen %-relatieve change).
  const abs = Math.abs(delta);
  const sign = flat ? '' : up ? '+' : '−';
  return (
    <div
      className="mt-1 text-[10px] font-semibold tabular-nums leading-tight"
      style={{ color }}
    >
      {arrow} {sign}{abs}
      {label && (
        <span className="ml-1 text-[9px] font-normal text-brand-muted">
          {label}
        </span>
      )}
    </div>
  );
}

export default function RespondentTiles({ tiles = [] }) {
  if (!tiles || tiles.length === 0) return null;

  return (
    <div className="grid gap-3 w-full" style={{ gridTemplateColumns: `repeat(${tiles.length}, minmax(0, 1fr))` }}>
      {tiles.map((tile, idx) => {
        const display =
          tile.format === 'percent'
            ? `${tile.value}%`
            : typeof tile.value === 'number'
              ? formatNumber(tile.value)
              : tile.value;
        return (
          <div
            key={idx}
            className="bg-brand-bg rounded-xl border border-brand-line p-3 text-center"
          >
            <div className="text-[10px] uppercase tracking-wide text-brand-muted font-semibold mb-1">
              {tile.label}
            </div>
            <div className="text-2xl font-bold text-brand-primary leading-tight">{display}</div>
            <DeltaBadge delta={tile.delta} label={tile.delta_label} />
          </div>
        );
      })}
    </div>
  );
}
