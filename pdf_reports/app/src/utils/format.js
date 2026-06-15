export function formatNumber(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  if (typeof n !== 'number') return String(n);
  return new Intl.NumberFormat('nl-NL').format(n);
}

export function formatPercent(n, digits = 0) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  return `${Number(n).toFixed(digits)}%`;
}

export function formatTrend(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return null;
  const sign = n > 0 ? '+' : '';
  return `${sign}${n}`;
}

import { PARADIGMA } from '../theme.js';

export function getScoreColor(score) {
  if (score === null || score === undefined) return PARADIGMA.muted;
  if (score >= 50) return PARADIGMA.accent;       // strong positive
  if (score >= 0) return PARADIGMA.secondary;     // neutral / on-brand
  if (score >= -20) return PARADIGMA.warn;        // warning
  return PARADIGMA.danger;                         // poor
}
