import { PieChart, Pie, Cell, ResponsiveContainer } from 'recharts';
import { PARADIGMA } from '../theme.js';

const COLORS = {
  gaugeFill: PARADIGMA.accent,
  gaugeRest: '#DDE0E6',
  promoters: PARADIGMA.accent,
  passives: PARADIGMA.accentBlue,
  detractors: PARADIGMA.danger,
};

export default function NPSGauge({
  score,
  promoters = 0,
  passives = 0,
  detractors = 0,
  delta,
  delta_label: deltaLabel,
}) {
  const p = Math.max(0, Number(promoters) || 0);
  const pa = Math.max(0, Number(passives) || 0);
  const d = Math.max(0, Number(detractors) || 0);
  const total = p + pa + d;

  const pPct = total > 0 ? (p / total) * 100 : 0;
  const paPct = total > 0 ? (pa / total) * 100 : 0;
  const dPct = total > 0 ? (d / total) * 100 : 0;

  const scoreNumber = Number(score);
  const fallbackScore = Math.round(pPct - dPct);
  const resolvedScore = Number.isFinite(scoreNumber) ? scoreNumber : fallbackScore;
  const clamped = Math.max(-100, Math.min(100, resolvedScore));
  const gaugeFillPct = ((clamped + 100) / 200) * 100;

  const gaugeData = [
    { name: 'Score', value: gaugeFillPct, key: 'gaugeFill' },
    { name: 'Overig', value: 100 - gaugeFillPct, key: 'gaugeRest' },
  ];

  return (
    <div className="flex h-full min-h-0 w-full flex-col">
      <div className="relative min-h-0 flex-1 w-full min-w-0 px-0.5">
        <div className="absolute inset-0 min-h-0">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart margin={{ top: 2, right: 2, left: 2, bottom: 2 }}>
              <Pie
                data={gaugeData}
                cx="50%"
                cy="72%"
                startAngle={180}
                endAngle={0}
                innerRadius="72%"
                outerRadius="110%"
                paddingAngle={0}
                dataKey="value"
                stroke="none"
              >
                {gaugeData.map((entry) => (
                  <Cell key={entry.key} fill={COLORS[entry.key]} />
                ))}
              </Pie>
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div
          className="absolute text-[11px] font-semibold text-brand-muted pointer-events-none"
          style={{ left: '17.8%', bottom: '18%' }}
        >
          -100
        </div>
        <div
          className="absolute text-[11px] font-semibold text-brand-muted pointer-events-none"
          style={{ right: '17.8%', bottom: '18%' }}
        >
          +100
        </div>
        <div
          className="absolute left-1/2 -translate-x-1/2 text-center pointer-events-none"
          style={{ top: '63%', transform: 'translate(-50%, -50%)' }}
        >
          <div
            className="text-[clamp(2.85rem,7vmin,4.2rem)] font-bold leading-none tabular-nums"
            style={{ color: COLORS.gaugeFill }}
          >
            {clamped > 0 ? `+${clamped}` : clamped}
          </div>
          {delta != null && (() => {
            const up = delta > 0;
            const flat = delta === 0;
            const arrow = flat ? '→' : up ? '↑' : '↓';
            const sign = flat ? '' : up ? '+' : '−';
            const color = flat
              ? PARADIGMA.muted
              : up
                ? PARADIGMA.accent
                : PARADIGMA.danger;
            return (
              <div
                className="mt-2 text-[15px] font-semibold tabular-nums leading-tight"
                style={{ color }}
              >
                {arrow} {sign}{Math.abs(delta)}
                {deltaLabel && (
                  <span className="ml-1.5 text-[12px] font-normal text-brand-muted">
                    {deltaLabel}
                  </span>
                )}
              </div>
            );
          })()}
        </div>
      </div>
      <div className="shrink-0 pt-2 border-t border-brand-line/40">
        <div className="h-7 w-full overflow-hidden rounded-md border border-brand-line/60 flex">
          <div
            className="h-full flex items-center justify-center text-white text-[12px] font-semibold tabular-nums"
            style={{ width: `${dPct}%`, background: COLORS.detractors }}
          >
            {Math.round(dPct)}%
          </div>
          <div
            className="h-full flex items-center justify-center text-white text-[12px] font-semibold tabular-nums border-l border-r border-white/80"
            style={{ width: `${paPct}%`, background: COLORS.passives }}
          >
            {Math.round(paPct)}%
          </div>
          <div
            className="h-full flex items-center justify-center text-white text-[12px] font-semibold tabular-nums"
            style={{ width: `${pPct}%`, background: COLORS.promoters }}
          >
            {Math.round(pPct)}%
          </div>
        </div>
        <div className="mt-2 grid grid-cols-3 gap-3 text-[11px]">
          <div className="font-semibold" style={{ color: COLORS.detractors }}>
            Detractors
          </div>
          <div className="text-center font-semibold" style={{ color: COLORS.passives }}>
            Passives
          </div>
          <div className="text-right font-semibold" style={{ color: COLORS.promoters }}>
            Promoters
          </div>
        </div>
      </div>
    </div>
  );
}
