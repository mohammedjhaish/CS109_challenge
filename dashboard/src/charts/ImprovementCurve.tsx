import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ResponseTimeResults } from "../types";

interface ImprovementCurveProps {
  results: ResponseTimeResults;
}

const minimumDisplayedAmbulances = 50;

export default function ImprovementCurve({ results }: ImprovementCurveProps) {
  const displayedCurve = results.improvement_curve.filter(
    (point) => point.ambulances >= minimumDisplayedAmbulances,
  );
  const bestResponseTime = Math.min(
    ...results.improvement_curve.map((point) => point.average_response_time),
  );
  const derivedPlateau = results.improvement_curve.find((point, index, curve) =>
    point.average_response_time <= bestResponseTime + 0.00005 &&
    curve.slice(index).every((laterPoint) => laterPoint.average_response_time <= bestResponseTime + 0.00005),
  )?.ambulances;
  const plateauAfterAmbulances =
    results.metadata.response_time_plateau_after_ambulances ?? derivedPlateau;
  const maximumDisplayedAmbulances =
    displayedCurve[displayedCurve.length - 1]?.ambulances ?? minimumDisplayedAmbulances;
  const ticks = [50, 75, 100, 125, 150, 175, 200].filter(
    (ambulances) => ambulances <= maximumDisplayedAmbulances,
  );

  return (
    <div className="flex h-full flex-col">
      <div className="min-h-0 flex-1">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={displayedCurve}>
            <CartesianGrid stroke="#e8eef1" vertical={false} />
            <XAxis
              dataKey="ambulances"
              type="number"
              domain={[minimumDisplayedAmbulances, maximumDisplayedAmbulances]}
              ticks={ticks}
              tick={{ fontSize: 11, fill: "#64748b" }}
              axisLine={false}
              tickLine={false}
            />
            <YAxis unit="m" tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
            {plateauAfterAmbulances && plateauAfterAmbulances >= minimumDisplayedAmbulances ? (
              <ReferenceLine
                x={plateauAfterAmbulances}
                stroke="#f59e0b"
                strokeDasharray="4 4"
                label={{ value: `Plateau ~${plateauAfterAmbulances}`, position: "insideTopRight", fill: "#b45309", fontSize: 11 }}
              />
            ) : null}
            <Tooltip
              formatter={(value) => [`${Number(value ?? 0).toFixed(1)} min`, "Average response"]}
              labelFormatter={(value) => `${value} ambulances placed`}
              contentStyle={{ borderRadius: 12, border: "1px solid #e2e8f0", fontSize: 12 }}
            />
            <Line
              type="monotone"
              dataKey="average_response_time"
              stroke="#087f5b"
              strokeWidth={3}
              dot={{ r: 3, fill: "#087f5b", strokeWidth: 0 }}
              activeDot={{ r: 6 }}
              animationDuration={1300}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="pt-1 text-[10px] font-semibold text-slate-400">
        Display starts at {minimumDisplayedAmbulances} ambulances to focus on practical fleet sizes.
      </p>
      {plateauAfterAmbulances ? (
        <p className="pt-1 text-[10px] font-semibold leading-4 text-amber-700">
          Simulated average response time reaches its floor near {plateauAfterAmbulances} units. Additional requested
          units are still assigned, but mainly add reserve capacity in this model.
        </p>
      ) : null}
    </div>
  );
}
