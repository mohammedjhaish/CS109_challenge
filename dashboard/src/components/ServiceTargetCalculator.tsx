import { useMemo, useState } from "react";
import { CheckCircle2, Goal, TriangleAlert } from "lucide-react";
import type { ImprovementCurvePoint, ResponseTimeResults, ServiceTargetLibrary } from "../types";

interface ServiceTargetCalculatorProps {
  results: ResponseTimeResults;
  serviceTargetLibrary?: ServiceTargetLibrary | null;
  onUseRecommendation?: (recommendation: ImprovementCurvePoint) => void;
}

export default function ServiceTargetCalculator({
  results,
  serviceTargetLibrary,
  onUseRecommendation,
}: ServiceTargetCalculatorProps) {
  const candidateStationsEvaluated =
    serviceTargetLibrary?.metadata.candidate_stations_evaluated ??
    results.metadata.candidate_stations_evaluated ??
    0;
  const [targetAverageMinutes, setTargetAverageMinutes] = useState(4);
  const [minimumWithinEightPercent, setMinimumWithinEightPercent] = useState(90);

  const searchablePlans = useMemo(() => {
    const exportedPlanCandidates: ImprovementCurvePoint[] = [
      {
        ambulances: results.metadata.ambulances,
        average_response_time: results.system_metrics.current.average_response_time,
        p_over_8: results.system_metrics.current.probability_over_8,
        opened_new_stations: 0,
        new_station_units: 0,
      },
      {
        ambulances: results.metadata.ambulances,
        average_response_time: results.system_metrics.optimized.average_response_time,
        p_over_8: results.system_metrics.optimized.probability_over_8,
        opened_new_stations: results.metadata.selected_new_stations ?? 0,
        new_station_units: results.metadata.selected_new_station_units ?? 0,
      },
    ];
    const libraryPlans = serviceTargetLibrary?.plans ?? [];
    return libraryPlans.length > 0
      ? [...libraryPlans, ...exportedPlanCandidates]
      : [...results.improvement_curve, ...exportedPlanCandidates];
  }, [
    results.improvement_curve,
    results.metadata.ambulances,
    results.metadata.selected_new_station_units,
    results.metadata.selected_new_stations,
    results.system_metrics.current.average_response_time,
    results.system_metrics.current.probability_over_8,
    results.system_metrics.optimized.average_response_time,
    results.system_metrics.optimized.probability_over_8,
    serviceTargetLibrary?.plans,
  ]);

  const recommendation = useMemo(() => {
    if (
      targetAverageMinutes <= 0 ||
      minimumWithinEightPercent < 0 ||
      minimumWithinEightPercent > 100
    ) {
      return null;
    }

    return searchablePlans
      .filter(
        (point) =>
          point.average_response_time <= targetAverageMinutes &&
          (1 - point.p_over_8) * 100 >= minimumWithinEightPercent,
      )
      .sort(
        (a, b) =>
          (a.opened_new_stations ?? 0) - (b.opened_new_stations ?? 0) ||
          a.ambulances - b.ambulances ||
          (a.new_station_units ?? 0) - (b.new_station_units ?? 0) ||
          a.average_response_time - b.average_response_time,
      )[0];
  }, [
    minimumWithinEightPercent,
    searchablePlans,
    targetAverageMinutes,
  ]);

  const realisticResponseTimes = searchablePlans
    .map((point) => point.average_response_time)
    .filter((responseTime) => Number.isFinite(responseTime) && responseTime <= 30);
  const maximumAverageResponse = Math.max(
    5,
    Math.ceil(Math.max(...realisticResponseTimes, targetAverageMinutes)),
  );
  const maximumSimulatedFleet = Math.max(
    ...searchablePlans.map((point) => point.ambulances),
  );
  const selectedNewStations = results.metadata.selected_new_stations ?? 0;
  const usingPrecomputedLibrary = Boolean(serviceTargetLibrary?.plans?.length);
  const inputsValid =
    targetAverageMinutes > 0 &&
    minimumWithinEightPercent >= 0 &&
    minimumWithinEightPercent <= 100;

  return (
    <section className="mx-auto mt-4 max-w-[1680px] rounded-[22px] border border-white/80 bg-white/90 p-4 shadow-sm">
      <div className="flex flex-col gap-4 xl:flex-row xl:items-center xl:justify-between">
        <div className="max-w-[620px]">
          <div className="flex items-center gap-2">
            <Goal size={17} className="text-bay" />
            <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-bay">
              Service target calculator
            </p>
          </div>
          <h2 className="mt-1 text-base font-extrabold text-ink">How many ambulances would this target require?</h2>
          <p className="mt-1 text-[11px] font-medium leading-5 text-slate-500">
            Enter the service target only. The program searches the simulated plans, then chooses the qualifying plan
            with the fewest new stations first and the fewest ambulances second.
            {usingPrecomputedLibrary
              ? ` This uses a saved library up to ${maximumSimulatedFleet} ambulances and ${candidateStationsEvaluated} candidate stations.`
              : ""}
          </p>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <label className="flex min-w-[220px] flex-col gap-1">
            <span className="text-[10px] font-extrabold uppercase tracking-[0.14em] text-slate-400">
              Average response at most
            </span>
            <input
              type="range"
              min="1"
              max={maximumAverageResponse}
              step="0.1"
              value={targetAverageMinutes}
              onChange={(event) => setTargetAverageMinutes(Number(event.target.value))}
              className="accent-emerald-600"
              aria-label="Target average response time slider"
            />
            <span className="flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-2 py-1 shadow-sm">
              <input
                type="number"
                min="0.1"
                step="0.1"
                value={targetAverageMinutes}
                onChange={(event) => setTargetAverageMinutes(Number(event.target.value))}
                className="w-20 bg-transparent text-sm font-extrabold text-ink outline-none"
                aria-label="Target average response time in minutes"
              />
              <span className="text-xs font-bold text-slate-400">min</span>
            </span>
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-extrabold uppercase tracking-[0.14em] text-slate-400">
              Calls within 8 min at least
            </span>
            <span className="flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-2 py-1 shadow-sm">
              <input
                type="number"
                min="0"
                max="100"
                step="1"
                value={minimumWithinEightPercent}
                onChange={(event) => setMinimumWithinEightPercent(Number(event.target.value))}
                className="w-20 bg-transparent text-sm font-extrabold text-ink outline-none"
                aria-label="Minimum percentage of calls answered within 8 minutes"
              />
              <span className="text-xs font-bold text-slate-400">%</span>
            </span>
          </label>
        </div>

        <div className="min-w-[300px] rounded-2xl bg-slate-50 px-4 py-3">
          {!inputsValid ? (
            <div className="flex items-start gap-2 text-rose-700">
              <TriangleAlert size={17} className="mt-0.5 shrink-0" />
              <p className="text-xs font-bold">
                Enter a positive response time and a probability from 0% to 100%.
              </p>
            </div>
          ) : recommendation ? (
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2 text-emerald-700">
                  <CheckCircle2 size={17} />
                  <p className="text-[10px] font-extrabold uppercase tracking-[0.14em]">
                    Least-station qualifying plan
                  </p>
                </div>
                <p className="mt-1 text-xl font-extrabold text-ink">
                  {recommendation.ambulances} ambulances · {recommendation.opened_new_stations ?? 0} new stations
                </p>
                <p className="mt-1 text-[11px] font-semibold text-slate-500">
                  {recommendation.average_response_time.toFixed(2)} min average ·{" "}
                  {((1 - recommendation.p_over_8) * 100).toFixed(1)}% within 8 min
                </p>
                <p className="mt-1 text-[10px] font-semibold leading-4 text-slate-400">
                  Uses {recommendation.new_station_units ?? 0} ambulance unit
                  {(recommendation.new_station_units ?? 0) === 1 ? "" : "s"} at new candidate stations.
                  {" "}The station count was chosen by the optimizer, not entered manually. This run evaluated up to{" "}
                  {candidateStationsEvaluated} candidate sites.
                  {recommendation.curve_label ? ` Source: ${recommendation.curve_label}.` : ""}
                </p>
              </div>
              {onUseRecommendation ? (
                <button
                  type="button"
                  onClick={() => onUseRecommendation(recommendation)}
                  className="shrink-0 rounded-xl bg-ink px-3 py-2 text-[10px] font-extrabold uppercase tracking-[0.12em] text-white transition hover:bg-ink/90"
                >
                  Use K
                </button>
              ) : null}
            </div>
          ) : (
            <div className="flex items-start gap-2 text-amber-700">
              <TriangleAlert size={17} className="mt-0.5 shrink-0" />
              <div>
                <p className="text-xs font-extrabold">Target not reached in the current curve.</p>
                <p className="mt-1 text-[11px] font-semibold leading-4 text-slate-500">
                  {usingPrecomputedLibrary
                    ? `The saved target library simulates up to ${maximumSimulatedFleet} ambulances and ${candidateStationsEvaluated} candidate stations.`
                    : `The current export simulates up to ${maximumSimulatedFleet} ambulances.`}{" "}
                  Increase the precomputed range, allow more candidate stations, or relax the target.
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
      {candidateStationsEvaluated > 0 ? (
        <p className="mt-3 rounded-2xl bg-emerald-50 px-3 py-2 text-[11px] font-semibold leading-5 text-emerald-800">
          {usingPrecomputedLibrary
            ? `Saved target library covers up to ${maximumSimulatedFleet} ambulances and ${candidateStationsEvaluated} candidate stations. `
            : `Candidate search considered up to ${candidateStationsEvaluated} possible new stations. `}
          At the exported {results.metadata.ambulances}-ambulance plan, it selected {selectedNewStations}.
        </p>
      ) : null}
    </section>
  );
}
