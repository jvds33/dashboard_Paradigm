import { PARADIGMA } from '../theme.js';

// Lighten/darken helper — mix hex with white
function mix(hex, pct) {
  const h = hex.replace('#', '');
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  const nr = Math.round(r + (255 - r) * pct);
  const ng = Math.round(g + (255 - g) * pct);
  const nb = Math.round(b + (255 - b) * pct);
  return `rgb(${nr}, ${ng}, ${nb})`;
}

function paletteFor(scaleLen) {
  if (scaleLen === 5) {
    return [
      PARADIGMA.danger,
      mix(PARADIGMA.danger, 0.45),
      PARADIGMA.accentBlue,
      mix(PARADIGMA.accent, 0.4),
      PARADIGMA.accent,
    ];
  }
  if (scaleLen === 6) {
    return [
      PARADIGMA.danger,
      mix(PARADIGMA.danger, 0.45),
      PARADIGMA.accentBlue,
      mix(PARADIGMA.accentBlue, 0.4),
      mix(PARADIGMA.accent, 0.4),
      PARADIGMA.accent,
    ];
  }
  // Fallback: evenly spread across danger→accent
  return Array.from({ length: scaleLen }, (_, i) => {
    const t = i / Math.max(1, scaleLen - 1);
    if (t < 0.5) return mix(PARADIGMA.danger, t * 0.8);
    return mix(PARADIGMA.accent, (1 - t) * 0.8);
  });
}

export function LikertLegend({ scale = [1, 5] }) {
  const scaleLen = scale[1] - scale[0] + 1;
  const colors = paletteFor(scaleLen);
  const scaleLabels = Array.from({ length: scaleLen }, (_, i) => scale[0] + i);
  return (
    <div className="flex items-center justify-center gap-3 text-[10px] text-brand-muted">
      {scaleLabels.map((lbl, i) => (
        <div key={i} className="flex items-center gap-1.5">
          <span
            className="inline-block w-3 h-3 rounded-sm"
            style={{ background: colors[i] }}
          />
          <span>{lbl}</span>
        </div>
      ))}
    </div>
  );
}

export default function StackedLikertBar({
  scale = [1, 5],
  rows = [],
  showCounts = false,
  hideLegend = false,
  barHeightClass = 'h-7',
  valueTextClass = 'text-[11px]',
}) {
  if (!rows || rows.length === 0) return null;

  const scaleLen = scale[1] - scale[0] + 1;
  const colors = paletteFor(scaleLen);
  const scaleLabels = Array.from({ length: scaleLen }, (_, i) => scale[0] + i);

  return (
    <div className="w-full h-full min-h-0 flex flex-col gap-2.5 justify-center">
      {rows.map((row, idx) => {
        const isEmpty = !row || row.n === 0;
        return (
          <div
            key={idx}
            className="grid items-center gap-2"
            style={{ gridTemplateColumns: 'minmax(120px, 1.4fr) 3fr auto' }}
          >
            <div className="text-[11px] text-brand-ink leading-tight pr-1">{row.label}</div>
            {isEmpty ? (
              <div className="text-[10px] italic text-brand-muted opacity-60">Geen data</div>
            ) : (
              <div className={`flex w-full ${barHeightClass} rounded-sm overflow-hidden border border-brand-line`}>
                {(showCounts ? row.counts : row.percents || []).map((val, i) => {
                  const total = showCounts
                    ? (row.counts || []).reduce((a, b) => a + b, 0) || 1
                    : 100;
                  const width = (val / total) * 100;
                  if (!width) return null;
                  return (
                    <div
                      key={i}
                      className={`flex items-center justify-center ${valueTextClass} font-semibold text-white`}
                      style={{ width: `${width}%`, background: colors[i] }}
                      title={`${scaleLabels[i]}: ${val}${showCounts ? '' : '%'}`}
                    >
                      {width >= 10 ? (showCounts ? val : `${Math.round(val)}%`) : ''}
                    </div>
                  );
                })}
              </div>
            )}
            {isEmpty ? (
              <div className="text-[10px] text-brand-muted">n=0</div>
            ) : (
              <div className="text-[11px] text-brand-ink font-semibold whitespace-nowrap">
                {showCounts ? `n=${row.n}` : `Gem. ${Number(row.mean ?? 0).toFixed(1)}`}
              </div>
            )}
          </div>
        );
      })}

      {!hideLegend && <LikertLegend scale={scale} />}
    </div>
  );
}
