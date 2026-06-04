import type React from "react";
import { useEffect, useMemo, useState } from "react";
  import { AnimatePresence, motion } from "framer-motion";
  import {
    Activity,
    Ambulance,
    ArrowDownRight,
    BarChart3,
    Clock3,
    Gauge,
    HeartPulse,
    MapPinned,
    Sparkles,
    TrendingDown,
  } from "lucide-react";
  import ImprovementCurve from "./charts/ImprovementCurve";
  import ResponseComparisonChart from "./charts/ResponseComparisonChart";
  import ResponseHistogram from "./charts/ResponseHistogram";
  import ControlPanel from "./components/ControlPanel";
  import DetailPanel from "./components/DetailPanel";
  import MapView from "./components/MapView";
  import ServiceTargetCalculator from "./components/ServiceTargetCalculator";
  import StationAllocationTable from "./components/StationAllocationTable";
  import type {
    Ambulance as AmbulanceData,
    LayerVisibility,
    ResponseTimeResults,
    ImprovementCurvePoint,
    ServiceTargetLibrary,
    Scenario,
    StationAllocationSummary,
    ZoneFeature,
    ZoneFeatureCollection,
  } from "./types";

  interface SummaryCardProps {
    accent: string;
    icon: React.ReactNode;
    label: string;
    value: string;
    subtext: string;
  }

  function SummaryCard({ accent, icon, label, value, subtext }: SummaryCardProps) {
    return (
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        className="rounded-2xl border border-white/80 bg-white/85 p-4 shadow-sm backdrop-blur"
      >
        <div className="flex items-center justify-between">
          <div className={`rounded-xl p-2 ${accent}`}>{icon}</div>
          <ArrowDownRight size={17} className="text-emerald-600" />
        </div>
        <p className="mt-3 text-[10px] font-bold uppercase tracking-[0.17em] text-slate-400">{label}</p>
        <p className="mt-1 text-2xl font-extrabold tracking-tight text-ink">{value}</p>
        <p className="mt-1 text-[11px] font-medium text-slate-500">{subtext}</p>
      </motion.div>
    );
  }

  interface ChartCardProps {
    children: React.ReactNode;
    eyebrow: string;
    title: string;
    icon: React.ReactNode;
  }

  function ChartCard({ children, eyebrow, title, icon }: ChartCardProps) {
    return (
      <section className="min-w-0 rounded-[22px] border border-white/80 bg-white/90 p-4 shadow-sm">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-bay">{eyebrow}</p>
            <h3 className="mt-1 text-sm font-extrabold text-ink">{title}</h3>
          </div>
          <div className="rounded-xl bg-slate-50 p-2 text-slate-400">{icon}</div>
        </div>
        <div className="h-[210px] min-w-0">{children}</div>
      </section>
    );
  }

  function buildRouteLookup(routesPayload: any[]) {
    const routesByKey = new Map<string, [number, number][]>();
    for (const route of routesPayload) {
      if (route?.base_id && route?.allocation && Array.isArray(route?.path)) {
        const key = `${route.allocation}:${route.base_id}`;
        if (!routesByKey.has(key)) {
          routesByKey.set(key, route.path as [number, number][]);
        }
      }
    }
    return routesByKey;
  }

  function buildAmbulanceMarkersFromStations(
    stationPayload: StationAllocationSummary[],
    routesPayload: any[],
  ): AmbulanceData[] {
    const routesByKey = buildRouteLookup(routesPayload);
    const markers: AmbulanceData[] = [];

    for (const station of stationPayload) {
      const currentCount = Number(station.current_ambulances) || 0;
      const optimizedCount = Number(station.optimized_ambulances) || 0;
      const position: [number, number] = [station.lat, station.lon];

      if (currentCount > 0) {
        markers.push({
          id: `current-${station.base_id}`,
          label: station.base_name,
          allocation: "current",
          base_id: station.base_id,
          base_name: station.base_name,
          position,
          route: routesByKey.get(`current:${station.base_id}`) ?? [],
          count: currentCount,
          is_new_station: false,
        });
      }

      if (optimizedCount > 0) {
        markers.push({
          id: `optimized-${station.base_id}`,
          label: station.base_name,
          allocation: "optimized",
          base_id: station.base_id,
          base_name: station.base_name,
          position,
          route: routesByKey.get(`optimized:${station.base_id}`) ?? [],
          count: optimizedCount,
          is_new_station: Boolean(station.is_new_station),
        });
      }
    }

    return markers.sort((a, b) => b.count - a.count);
  }

export default function App() {
  const [layers, setLayers] = useState<LayerVisibility>({
      demandHeatmap: false,
      responseHeatmap: false,
      equityLayer: false,
      zoneGrid: false,
    });
    const [zones, setZones] = useState<ZoneFeatureCollection | null>(null);
    const [ambulances, setAmbulances] = useState<AmbulanceData[]>([]);
  const [stations, setStations] = useState<StationAllocationSummary[]>([]);
  const [results, setResults] = useState<ResponseTimeResults | null>(null);
  const [serviceTargetLibrary, setServiceTargetLibrary] = useState<ServiceTargetLibrary | null>(null);
  const [selectedZone, setSelectedZone] = useState<ZoneFeature | null>(null);
  const [scenario, setScenario] = useState<Scenario>("optimized");
  const [requestedAmbulances, setRequestedAmbulances] = useState<number>(0);
  const [allowNewStations, setAllowNewStations] = useState(false);
  const [newStationCount, setNewStationCount] = useState(12);
  const [refreshRealData, setRefreshRealData] = useState(false);
  const [backendRunning, setBackendRunning] = useState(false);
  const [backendProgress, setBackendProgress] = useState(0);
  const [backendProgressMessage, setBackendProgressMessage] = useState("");
  const [backendError, setBackendError] = useState<string | null>(null);

  useEffect(() => {
    const baseUrl = import.meta.env.BASE_URL ?? "/";
    const cacheBust = Date.now();
    const loadJson = async <T,>(path: string): Promise<T> => {
      const response = await fetch(`${baseUrl}${path}?v=${cacheBust}`, { cache: "no-store" });
        if (!response.ok) {
          throw new Error(`Failed to load ${path}: ${response.status}`);
        }
        return (await response.json()) as T;
      };
      const loadOptionalJson = async <T,>(path: string): Promise<T | null> => {
        const response = await fetch(`${baseUrl}${path}?v=${cacheBust}`, { cache: "no-store" });
        if (!response.ok) return null;
        return (await response.json()) as T;
      };

      let cancelled = false;
      const reloadData = async () => {
        const [
          zonesPayload,
          ,
          ,
          routesPayload,
          resultsPayload,
          stationPayload,
          serviceTargetPayload,
        ] =
          await Promise.all([
            loadJson<ZoneFeatureCollection>("data/zones.json"),
            loadJson<any[]>("data/current_ambulances.json"),
            loadJson<any[]>("data/optimized_ambulances.json"),
            loadJson<any[]>("data/simulation_routes.json"),
            loadJson<ResponseTimeResults>("data/response_time_results.json"),
            loadJson<StationAllocationSummary[]>("data/station_allocation_summary.json"),
            loadOptionalJson<ServiceTargetLibrary>("data/service_target_library.json"),
          ]);
        if (cancelled) return;

        setZones(zonesPayload);
        setAmbulances(buildAmbulanceMarkersFromStations(stationPayload, routesPayload));
        setResults(resultsPayload);
        setServiceTargetLibrary(serviceTargetPayload);
        setStations(stationPayload);
        setSelectedZone(zonesPayload.features[0] ?? null);
        setRequestedAmbulances(Number(resultsPayload.metadata.ambulances) || 0);
        if ((resultsPayload.metadata.candidate_stations_evaluated ?? 0) > 0) {
          setAllowNewStations(true);
          setNewStationCount(Number(resultsPayload.metadata.candidate_stations_evaluated) || 0);
        }
      };

      (async () => {
        await reloadData();
      })().catch((error) => {
        // eslint-disable-next-line no-console
        console.error(error);
      });

      return () => {
        cancelled = true;
      };
    }, []);

    const reduction = useMemo(() => {
      if (!results) return 0;
      return (
        results.system_metrics.current.average_response_time -
        results.system_metrics.optimized.average_response_time
      );
    }, [results]);

    const predictedCallsPerDay = useMemo(() => {
      if (!zones) return null;
      return zones.features.reduce((sum, feature) => sum + (feature.properties.predicted_calls_per_day ?? 0), 0);
    }, [zones]);

    const useServiceTargetRecommendation = (recommendation: ImprovementCurvePoint) => {
      setRequestedAmbulances(recommendation.ambulances);
      if ((recommendation.opened_new_stations ?? 0) > 0) {
        setAllowNewStations(true);
      }
    };

    if (!zones || !results) {
      return (
        <main className="min-h-screen bg-[#edf4f7] px-4 py-10 md:px-6 lg:px-8">
          <div className="mx-auto max-w-[920px] rounded-3xl border border-white/80 bg-white/90 p-6 shadow-panel">
            <p className="text-sm font-extrabold text-ink">Loading dashboard data…</p>
            <p className="mt-2 text-xs text-slate-500">
              Generate the JSON artifacts with <span className="font-mono">python bay_area_backend.py</span> and reload.
            </p>
          </div>
        </main>
      );
    }

    const scenarioMetrics = results.system_metrics[scenario];
    const backendRerunAvailable = import.meta.env.DEV;

    const runBackend = async () => {
      if (!requestedAmbulances || requestedAmbulances < 1) return;
      setBackendRunning(true);
      setBackendProgress(0);
      setBackendProgressMessage("Starting backend rerun");
      setBackendError(null);
      const jobId =
        typeof crypto.randomUUID === "function" ? crypto.randomUUID() : `job-${Date.now()}`;
      let progressPoll: number | undefined;
      const pollProgress = async () => {
        try {
          const progressResponse = await fetch(`/api/progress/${encodeURIComponent(jobId)}`, {
            cache: "no-store",
          });
          if (!progressResponse.ok) return;
          const progress = (await progressResponse.json()) as {
            percent?: number;
            message?: string;
          };
          setBackendProgress(Math.max(0, Math.min(Number(progress.percent) || 0, 100)));
          setBackendProgressMessage(progress.message || "Running backend optimization");
        } catch {
          // The main /api/run request reports connection and backend failures.
        }
      };
      try {
        // Quick health check so proxy/connection failures don't show up as opaque "500" errors.
        try {
          const health = await fetch("/api/health", { cache: "no-store" });
          if (!health.ok) {
            throw new Error(`Health check failed (${health.status}).`);
          }
        } catch {
          throw new Error(
            "Backend API is not reachable. Start it with: `uvicorn backend_server:app --port 8000` (run from the project root).",
          );
        }

        progressPoll = window.setInterval(() => {
          void pollProgress();
        }, 250);
        const response = await fetch("/api/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            job_id: jobId,
            refresh_real_data: refreshRealData,
            refresh_download_sanjose: false,
            refresh_station_roster: refreshRealData,
            ambulances: requestedAmbulances,
            max_ambulances_per_base: 10,
            allow_new_stations: allowNewStations,
            new_station_count: newStationCount,
            reverse_geocode_stations: true,
            zones: "real_ems_data/processed/zones_for_bay_backend.csv",
            bases: "real_bay_area_processed/official_station_roster.csv",
            optimization_replications: 1,
            evaluation_replications: 3,
          }),
        });
        await pollProgress();
        if (!response.ok) {
          const contentType = response.headers.get("content-type") ?? "";
          if (contentType.includes("application/json")) {
            const parsed = (await response.json().catch(() => null)) as any;
            if (parsed?.detail) {
              throw new Error(String(parsed.detail));
            }
            if (parsed?.message) {
              throw new Error(String(parsed.message));
            }
          }

          const raw = await response.text().catch(() => "");
          const message = raw?.trim();
          if (!message) {
            throw new Error(
              `Backend failed (${response.status}). Check the backend_server terminal for the Python traceback.`,
            );
          }
          throw new Error(message);
        }
        await response.json();

        // Reload the regenerated JSON artifacts.
        const baseUrl = import.meta.env.BASE_URL ?? "/";
        const loadJson = async <T,>(path: string): Promise<T> => {
          // Avoid stale dashboard state after a backend re-run (some dev servers/browsers cache JSON).
          const cacheBust = Date.now();
          const res = await fetch(`${baseUrl}${path}?v=${cacheBust}`, { cache: "no-store" });
          if (!res.ok) throw new Error(`Failed to reload ${path}: ${res.status}`);
          return (await res.json()) as T;
        };
        const loadOptionalJson = async <T,>(path: string): Promise<T | null> => {
          const cacheBust = Date.now();
          const res = await fetch(`${baseUrl}${path}?v=${cacheBust}`, { cache: "no-store" });
          if (!res.ok) return null;
          return (await res.json()) as T;
        };

        const [
          zonesPayload,
          ,
          ,
          routesPayload,
          resultsPayload,
          stationPayload,
          serviceTargetPayload,
        ] =
          await Promise.all([
            loadJson<ZoneFeatureCollection>("data/zones.json"),
            loadJson<any[]>("data/current_ambulances.json"),
            loadJson<any[]>("data/optimized_ambulances.json"),
            loadJson<any[]>("data/simulation_routes.json"),
            loadJson<ResponseTimeResults>("data/response_time_results.json"),
            loadJson<StationAllocationSummary[]>("data/station_allocation_summary.json"),
            loadOptionalJson<ServiceTargetLibrary>("data/service_target_library.json"),
          ]);

        setZones(zonesPayload);
        setAmbulances(buildAmbulanceMarkersFromStations(stationPayload, routesPayload));
        setResults(resultsPayload);
        setServiceTargetLibrary(serviceTargetPayload);
        setStations(stationPayload);
        setSelectedZone(zonesPayload.features[0] ?? null);
        setRequestedAmbulances(Number(resultsPayload.metadata.ambulances) || 0);
        if ((resultsPayload.metadata.candidate_stations_evaluated ?? 0) > 0) {
          setAllowNewStations(true);
          setNewStationCount(Number(resultsPayload.metadata.candidate_stations_evaluated) || 0);
        }
        setBackendProgress(100);
        setBackendProgressMessage("Dashboard data refreshed");
      } catch (error) {
        setBackendError(error instanceof Error ? error.message : String(error));
      } finally {
        if (progressPoll !== undefined) {
          window.clearInterval(progressPoll);
        }
        setBackendRunning(false);
      }
    };

    return (
      <main className="min-h-screen bg-[#edf4f7] px-4 py-4 md:px-6 lg:px-8">
        <header className="mx-auto flex max-w-[1680px] flex-col gap-4 pb-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-ink text-white shadow-lg">
              <HeartPulse size={25} strokeWidth={2.4} />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {backendRerunAvailable && (
              <div className={`relative flex flex-wrap items-center gap-2 overflow-hidden rounded-2xl border border-white/80 bg-white/80 px-3 py-2 shadow-sm backdrop-blur ${backendRunning ? "pb-3" : ""}`}>
                <label className="flex items-center gap-2">
                  <span className="text-[10px] font-extrabold uppercase tracking-[0.16em] text-slate-400">
                    Ambulances (K)
                  </span>
                  <input
                    value={requestedAmbulances || ""}
                    onChange={(event) => setRequestedAmbulances(Number(event.target.value))}
                    inputMode="numeric"
                    className="w-20 rounded-xl border border-slate-200 bg-white px-2 py-1 text-xs font-extrabold text-ink shadow-sm"
                  />
                </label>
                <label className="flex items-center gap-1.5 text-[10px] font-extrabold uppercase tracking-[0.12em] text-slate-500">
                  <input
                    type="checkbox"
                    checked={allowNewStations}
                    onChange={(event) => setAllowNewStations(event.target.checked)}
                    className="h-3.5 w-3.5 accent-emerald-600"
                  />
                  Allow new stations
                </label>
                <label className="flex items-center gap-1.5 text-[10px] font-extrabold uppercase tracking-[0.12em] text-slate-500">
                  <input
                    type="checkbox"
                    checked={refreshRealData}
                    onChange={(event) => setRefreshRealData(event.target.checked)}
                    className="h-3.5 w-3.5 accent-ink"
                  />
                  Refresh real data
                </label>
                {allowNewStations && (
                  <label className="flex items-center gap-1.5">
                    <span className="text-[10px] font-extrabold uppercase tracking-[0.12em] text-slate-400">
                      Max candidates
                    </span>
                    <input
                      type="number"
                      min="0"
                      value={newStationCount}
                      onChange={(event) => setNewStationCount(Number(event.target.value))}
                      className="w-16 rounded-xl border border-slate-200 bg-white px-2 py-1 text-xs font-extrabold text-ink shadow-sm"
                    />
                  </label>
                )}
                <button
                  type="button"
                  onClick={runBackend}
                  disabled={backendRunning}
                  className={`rounded-xl px-3 py-1.5 text-xs font-extrabold text-white transition ${
                    backendRunning ? "bg-slate-400" : "bg-ink hover:bg-ink/90"
                  }`}
                  title="Requires backend_server.py running locally"
                >
                  {backendRunning ? `Running ${backendProgress}%` : "Re-run"}
                </button>
                <AnimatePresence>
                  {backendRunning && (
                    <>
                      <motion.div
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                        className="flex basis-full items-center justify-between gap-3 pt-1 text-[10px] font-bold text-slate-500"
                      >
                        <span>{backendProgressMessage}</span>
                        <span className="font-extrabold text-ink">{backendProgress}%</span>
                      </motion.div>
                      <motion.div
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                        role="progressbar"
                        aria-label="Backend optimization is running"
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={backendProgress}
                        aria-valuetext={`${backendProgress}%: ${backendProgressMessage}`}
                        className="absolute inset-x-0 bottom-0 h-1 overflow-hidden bg-slate-200"
                      >
                        <motion.div
                          animate={{ width: `${backendProgress}%` }}
                          transition={{ duration: 0.25, ease: "easeOut" }}
                          className="h-full rounded-full bg-gradient-to-r from-blue-500 via-emerald-500 to-blue-500"
                        />
                      </motion.div>
                    </>
                  )}
                </AnimatePresence>
              </div>
            )}
            <div className="flex rounded-2xl border border-white/80 bg-white/80 p-1 shadow-sm backdrop-blur">
              {(["current", "optimized"] as Scenario[]).map((option) => (
                <button
                  key={option}
                  type="button"
                  onClick={() => setScenario(option)}
                  className={`relative rounded-xl px-4 py-2 text-xs font-extrabold capitalize transition ${
                    scenario === option ? "text-white" : "text-slate-500 hover:text-ink"
                  }`}
                >
                  {scenario === option && (
                    <motion.span
                      layoutId="scenario"
                      className="absolute inset-0 rounded-xl bg-ink"
                      transition={{ type: "spring", stiffness: 400, damping: 30 }}
                    />
                  )}
                  <span className="relative">{option === "current" ? "Modeled baseline" : "Optimized plan"}</span>
                </button>
              ))}
            </div>
          </div>
        </header>
        {backendError && (
          <div className="mx-auto mb-3 max-w-[1680px] rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-semibold text-rose-900">
            Backend run failed: {backendError}
          </div>
        )}

        <section className="mx-auto grid max-w-[1680px] gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <SummaryCard
            accent="bg-blue-50 text-blue-600"
            icon={<Clock3 size={18} />}
            label="Average response"
            value={`${scenarioMetrics.average_response_time.toFixed(1)} min`}
            subtext={scenario === "optimized" ? `${reduction.toFixed(1)} minutes faster after optimization` : "Modeled baseline dispatch simulation"}
          />
          <SummaryCard
            accent="bg-emerald-50 text-emerald-700"
            icon={<TrendingDown size={18} />}
            label="Calls over 8 min"
            value={`${(scenarioMetrics.probability_over_8 * 100).toFixed(0)}%`}
            subtext={scenario === "optimized" ? "Lower tail-risk for residents" : "Baseline probability threshold"}
          />
          <SummaryCard
            accent="bg-amber-50 text-amber-700"
            icon={<Gauge size={18} />}
            label="90th percentile"
            value={`${scenarioMetrics.p90_response_time.toFixed(1)} min`}
            subtext="Longest waits remain visible"
          />
          <SummaryCard
            accent="bg-rose-50 text-rose-700"
            icon={<Activity size={18} />}
            label="Demand forecast"
            value={predictedCallsPerDay == null ? "N/A" : `${predictedCallsPerDay.toFixed(0)} calls/day`}
            subtext={`${results.metadata.ambulances} ambulances · Monte Carlo dispatch simulation`}
          />
        </section>

        <ServiceTargetCalculator
          results={results}
          serviceTargetLibrary={serviceTargetLibrary}
          onUseRecommendation={backendRerunAvailable ? useServiceTargetRecommendation : undefined}
        />

        <section className="mx-auto mt-4 max-w-[1680px]">
          <div className="mb-2 flex items-center justify-between px-1">
            <div className="flex items-center gap-2">
              <MapPinned size={17} className="text-bay" />
              <h2 className="text-sm font-extrabold text-ink">Interactive service-area map</h2>
            </div>
            <p className="hidden text-[11px] font-medium text-slate-400 sm:block">
              OpenStreetMap tiles · representative simulated routes · toggle Zone grid to inspect resident impact
            </p>
          </div>
          <div className="relative h-[680px]">
            <MapView
              zones={zones}
              ambulances={ambulances}
              layers={layers}
              scenario={scenario}
              selectedZoneId={selectedZone?.properties.zone_id}
              onZoneSelect={setSelectedZone}
            />
            <ControlPanel layers={layers} onChange={setLayers} scenario={scenario} />
            <DetailPanel
              zone={layers.zoneGrid ? selectedZone : null}
              onClose={() => setSelectedZone(null)}
            />
          </div>
        </section>

        <section className="mx-auto mt-4 grid max-w-[1680px] gap-4 pb-6 lg:grid-cols-3">
          <ChartCard eyebrow="Before / after" title="Response-time comparison" icon={<BarChart3 size={17} />}>
            <ResponseComparisonChart results={results} />
          </ChartCard>
          <ChartCard eyebrow="Monte Carlo simulation" title="Response-time distribution" icon={<Activity size={17} />}>
            <ResponseHistogram results={results} />
          </ChartCard>
          <ChartCard eyebrow="Greedy optimization" title="Improvement as units are added" icon={<Sparkles size={17} />}>
            <ImprovementCurve results={results} />
          </ChartCard>
        </section>

        <section className="mx-auto max-w-[1680px] pb-10">
          <StationAllocationTable
            stations={stations}
            maxAmbulancesPerBase={results.metadata.max_ambulances_per_base}
          />
        </section>

        <AnimatePresence mode="wait">
          <motion.div
            key={scenario}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            className="fixed bottom-5 left-1/2 z-[900] hidden -translate-x-1/2 items-center gap-2 rounded-full border border-white/80 bg-ink/90 px-4 py-2 text-[11px] font-bold text-white shadow-panel backdrop-blur lg:flex"
          >
            <Ambulance size={14} />
            {scenario === "optimized"
              ? "Optimized plan: prioritizing reliable access and equity-risk reduction"
              : "Modeled baseline: official station addresses with simulated unit counts and service experience"}
          </motion.div>
        </AnimatePresence>
      </main>
    );
  }
