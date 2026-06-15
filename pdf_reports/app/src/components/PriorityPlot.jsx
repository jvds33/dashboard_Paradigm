import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  ResponsiveContainer,
} from 'recharts';
import { PARADIGMA } from '../theme.js';

/**
 * Priority plot for NPS drivers.
 * X-axis: impact on NPS (signed magnitude — drivers are placed on the
 * absolute-impact axis so positive and negative drivers can be compared
 * side-by-side).
 * Y-axis: % of respondents who mentioned the driver.
 *
 * Each driver is rendered as a numbered bubble, coloured green
 * (positive driver) or red (negative driver) according to its `sign`.
 */
export default function PriorityPlot({
  drivers = [],
  xDomain = [20, 90],
  yDomain = [20, 70],
}) {
  const points = drivers.map((d) => ({
    x: Math.abs(Number(d.impact) || 0),
    y: Number(d.mentions_pct) || 0,
    rank: d.rank,
    sign: d.sign,
    fill: d.sign === 'negative' ? PARADIGMA.danger : PARADIGMA.accent,
  }));

  return (
    <div className="flex h-full min-h-0 w-full flex-col">
      <div className="text-[10px] uppercase tracking-widest font-semibold text-brand-muted mb-2">
        Prioriteitenplot
      </div>
      <div className="relative flex-1 min-h-0 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 8, right: 16, left: 4, bottom: 24 }}>
            <CartesianGrid stroke={PARADIGMA.line} strokeDasharray="2 4" />
            <XAxis
              type="number"
              dataKey="x"
              domain={xDomain}
              tick={{ fill: PARADIGMA.muted, fontSize: 10 }}
              stroke={PARADIGMA.line}
              tickLine={false}
              label={{
                value: 'Impact op NPS',
                position: 'insideBottom',
                offset: -12,
                fill: PARADIGMA.muted,
                fontSize: 11,
              }}
            />
            <YAxis
              type="number"
              dataKey="y"
              domain={yDomain}
              tick={{ fill: PARADIGMA.muted, fontSize: 10 }}
              stroke={PARADIGMA.line}
              tickLine={false}
              label={{
                value: 'Aantal vermeldingen (%)',
                angle: -90,
                position: 'insideLeft',
                offset: 14,
                style: { textAnchor: 'middle' },
                fill: PARADIGMA.muted,
                fontSize: 11,
              }}
            />
            <Scatter data={points} shape={<NumberedDot />} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function NumberedDot(props) {
  const { cx, cy, payload } = props;
  if (cx == null || cy == null || !payload) return null;
  return (
    <g style={{ pointerEvents: 'none' }}>
      <circle
        cx={cx}
        cy={cy}
        r={14}
        fill={payload.fill}
        stroke="#FFFFFF"
        strokeWidth={2}
      />
      <text
        x={cx}
        y={cy}
        textAnchor="middle"
        dy="0.35em"
        fill="#FFFFFF"
        fontSize={12}
        fontWeight={700}
      >
        {payload.rank}
      </text>
    </g>
  );
}
