import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ResponseTimeResults } from "../types";

interface ResponseComparisonChartProps {
  results: ResponseTimeResults;
}

export default function ResponseComparisonChart({ results }: ResponseComparisonChartProps) {
  const data = [
    {
      metric: "Average",
      Baseline: results.system_metrics.current.average_response_time,
      Optimized: results.system_metrics.optimized.average_response_time,
    },
    {
      metric: "Median",
      Baseline: results.system_metrics.current.median_response_time,
      Optimized: results.system_metrics.optimized.median_response_time,
    },
    {
      metric: "90th %",
      Baseline: results.system_metrics.current.p90_response_time,
      Optimized: results.system_metrics.optimized.p90_response_time,
    },
  ];

  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} barGap={4}>
        <CartesianGrid stroke="#e8eef1" vertical={false} />
        <XAxis dataKey="metric" tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
        <YAxis unit="m" tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
        <Tooltip
          formatter={(value) => [`${Number(value ?? 0).toFixed(1)} min`]}
          contentStyle={{ borderRadius: 12, border: "1px solid #e2e8f0", fontSize: 12 }}
        />
        <Bar dataKey="Baseline" fill="#1967d2" radius={[6, 6, 0, 0]} animationDuration={900} />
        <Bar dataKey="Optimized" fill="#087f5b" radius={[6, 6, 0, 0]} animationDuration={1100} />
      </BarChart>
    </ResponsiveContainer>
  );
}
