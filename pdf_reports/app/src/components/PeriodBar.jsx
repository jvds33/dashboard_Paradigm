import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  ResponsiveContainer,
  LabelList,
} from 'recharts';
import { PARADIGMA } from '../theme.js';

/**
 * Respondenten per periode — voor doorlopende onderzoeken (period_counts).
 *
 * Eén serie in één kleur: de vraag is "hoe verdeelt de respons zich over de
 * tijd", niet "welke periode is goed of slecht". Daarom geen kleurcodering
 * zoals in DistributionBar, waar de kleur de NPS-groep betekent.
 *
 * Props: items: [{ label, value }], n
 */
export default function PeriodBar({ items = [] }) {
  if (!items.length) return null;

  return (
    <div className="h-full min-h-0 w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={items} margin={{ top: 14, right: 8, left: 0, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={PARADIGMA.line} vertical={false} />
          <XAxis
            dataKey="label"
            tick={{ fontSize: 10, fill: PARADIGMA.muted }}
            axisLine={false}
            tickLine={false}
            interval={0}
          />
          <YAxis
            tick={{ fontSize: 10, fill: PARADIGMA.muted }}
            axisLine={false}
            tickLine={false}
            allowDecimals={false}
          />
          <Bar dataKey="value" radius={[4, 4, 0, 0]} fill={PARADIGMA.accentBlue}>
            {/* Absolute aantallen erbij: bij kleine n is het verschil tussen
                4 en 5 respondenten relevant en uit een as niet af te lezen. */}
            <LabelList
              dataKey="value"
              position="top"
              style={{ fontSize: 10, fill: PARADIGMA.muted, fontWeight: 600 }}
            />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
