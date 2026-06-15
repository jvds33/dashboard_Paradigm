import { PARADIGMA } from '../theme.js';

/**
 * Single driver-of-NPS card. Used 6× on the NPS-drivers page.
 *
 * Props:
 *   rank:          1..6
 *   sign:          'positive' | 'negative'
 *   subtheme:      title (e.g. "Persoonlijk contact accountmanager")
 *   description:   3–5 line body
 *   impact:        signed integer (e.g. +68 / -32) — impact on NPS
 *   mentions_pct:  integer 0..100 — % of respondents who mentioned the driver
 *   mentions_n:    optional — absolute count of mentions
 */
export default function DriverCard({
  rank,
  sign = 'positive',
  subtheme,
  description,
  impact,
  mentions_pct,
  mentions_n,
}) {
  const isPos = sign === 'positive';
  const tint = isPos ? PARADIGMA.accent : PARADIGMA.danger;
  const labelText = isPos ? 'POSITIEVE DRIVER' : 'NEGATIEVE DRIVER';
  const tintBg = isPos
    ? 'rgba(127, 181, 163, 0.07)'
    : 'rgba(184, 92, 92, 0.07)';
  const impactStr =
    typeof impact === 'number'
      ? impact > 0
        ? `+${impact}`
        : `${impact}`
      : impact;

  return (
    <div
      className="flex h-full flex-col rounded-xl border overflow-hidden"
      style={{ borderColor: `${tint}80`, background: tintBg }}
    >
      {/* Header: number badge + label */}
      <div className="flex items-center gap-1.5 px-4 pt-2 shrink-0">
        <div
          className="flex items-center justify-center rounded-full font-semibold tabular-nums"
          style={{
            width: 14,
            height: 14,
            background: tint,
            color: '#FFFFFF',
            fontSize: 8,
          }}
        >
          {rank}
        </div>
        <div
          className="text-[8px] font-bold tracking-[0.16em]"
          style={{ color: tint }}
        >
          {labelText}
        </div>
      </div>

      {/* Title */}
      <h3
        className="px-4 mt-1 text-[12px] font-bold leading-tight shrink-0"
        style={{ color: PARADIGMA.primary }}
      >
        {subtheme}
      </h3>

      {/* Description (absorbs remaining space; clips if too long) */}
      <p
        className="px-4 mt-1 text-[9.5px] leading-snug flex-1 min-h-0 overflow-hidden"
        style={{ color: PARADIGMA.muted }}
      >
        {description}
      </p>

      {/* Footer: impact + mentions, pinned at bottom with subtle separator */}
      <div
        className="px-4 pt-1.5 pb-2 flex items-end justify-between shrink-0 border-t"
        style={{ borderColor: `${tint}25` }}
      >
        <div className="flex flex-col">
          <div
            className="font-bold leading-none tabular-nums"
            style={{ fontSize: 16, color: tint }}
          >
            {impactStr}
          </div>
          <div
            className="mt-0.5 text-[7px] uppercase tracking-widest font-semibold"
            style={{ color: PARADIGMA.muted }}
          >
            Impact NPS
          </div>
        </div>
        <div className="flex flex-col items-end">
          <div
            className="font-bold leading-none tabular-nums"
            style={{ fontSize: 14, color: PARADIGMA.primary }}
          >
            {mentions_pct}%
          </div>
          {mentions_n != null && (
            <div
              className="mt-0.5 text-[7px] uppercase tracking-widest font-semibold"
              style={{ color: PARADIGMA.muted }}
            >
              {mentions_n}× genoemd
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
