import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  ResponsiveContainer,
  Cell,
} from 'recharts';
import { PARADIGMA } from '../theme.js';

export default function DistributionBar({ scale = [0, 10], counts = {} }) {
  const [min, max] = scale;
  const data = [];
  for (let i = min; i <= max; i += 1) {
    data.push({ score: String(i), count: Number(counts[i] ?? counts[String(i)] ?? 0) });
  }

  const colorFor = (score) => {
    const n = Number(score);
    if (n <= 6) return PARADIGMA.danger;     // detractors
    if (n <= 8) return PARADIGMA.accentBlue; // passives
    return PARADIGMA.accent;                 // promoters
  };

  return (
    <div className="h-full min-h-0 w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke={PARADIGMA.line} vertical={false} />
        <XAxis dataKey="score" tick={{ fontSize: 10, fill: PARADIGMA.muted }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fontSize: 10, fill: PARADIGMA.muted }} axisLine={false} tickLine={false} />
        <Bar dataKey="count" radius={[4, 4, 0, 0]}>
          {data.map((d) => (
            <Cell key={d.score} fill={colorFor(d.score)} />
          ))}
        </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
