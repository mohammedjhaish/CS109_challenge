import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ResponseTimeResults } from "../types";

interface ResponseHistogramProps {
  results: ResponseTimeResults;
}

export default function ResponseHistogram({ results }: ResponseHistogramProps) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={results.response_histogram} barGap={2}>
        <CartesianGrid stroke="#e8eef1" vertical={false} />
        <XAxis dataKey="range" tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
        <YAxis tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
        <Tooltip
          formatter={(value) => [`${Number(value ?? 0)}% of calls`]}
          contentStyle={{ borderRadius: 12, border: "1px solid #e2e8f0", fontSize: 12 }}
        />
        <Bar dataKey="current_percent" name="Modeled baseline" fill="#8bb8ea" radius={[4, 4, 0, 0]} animationDuration={900} />
        <Bar dataKey="optimized_percent" name="Optimized" fill="#49a078" radius={[4, 4, 0, 0]} animationDuration={1100} />
      </BarChart>
    </ResponsiveContainer>
  );
}
