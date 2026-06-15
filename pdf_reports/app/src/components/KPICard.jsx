import { formatNumber, formatPercent, formatTrend } from '../utils/format.js';

export default function KPICard({ label, value, trend, format = 'number' }) {
  let display = value;
  if (format === 'percent') display = formatPercent(value);
  else if (format === 'number') display = formatNumber(value);

  const trendStr = formatTrend(trend);
  const trendColor =
    trend > 0 ? 'text-brand-accent' : trend < 0 ? 'text-brand-danger' : 'text-brand-muted';
  const arrow = trend > 0 ? '↑' : trend < 0 ? '↓' : '→';

  return (
    <div className="bg-brand-bg rounded-xl border border-brand-line p-4 text-center">
      <div className="text-[11px] uppercase tracking-wide text-brand-muted font-semibold mb-1">
        {label}
      </div>
      <div className="text-3xl font-bold text-brand-primary">{display}</div>
      {trendStr !== null && (
        <div className={`mt-1 text-xs font-semibold ${trendColor}`}>
          <span className="mr-1">{arrow}</span>
          {trendStr}
          <span className="text-brand-muted font-normal ml-1">t.o.v. vorige meting</span>
        </div>
      )}
    </div>
  );
}
