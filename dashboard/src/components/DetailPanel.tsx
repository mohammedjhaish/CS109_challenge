import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowDownRight,
  Building2,
  Clock3,
  HeartHandshake,
  Info,
  MapPin,
  ShieldAlert,
  UsersRound,
  X,
} from "lucide-react";
import type { ZoneFeature } from "../types";

interface DetailPanelProps {
  zone: ZoneFeature | null;
  onClose: () => void;
}

interface MetricProps {
  label: string;
  value: string;
  accent?: "green" | "orange" | "default";
}

function Metric({ label, value, accent = "default" }: MetricProps) {
  const color =
    accent === "green"
      ? "text-emerald-700"
      : accent === "orange"
        ? "text-orange-600"
        : "text-ink";

  return (
    <div className="rounded-xl border border-slate-100 bg-slate-50/80 p-3">
      <p className="text-[10px] font-bold uppercase tracking-[0.14em] text-slate-400">
        {label}
      </p>
      <p className={`mt-1 text-lg font-extrabold ${color}`}>{value}</p>
    </div>
  );
}

function safeNumber(value: number | null | undefined) {
  if (value == null || Number.isNaN(value)) return "N/A";
  return value.toLocaleString();
}

function safeFixed(value: number | null | undefined, digits = 1, suffix = "") {
  if (value == null || Number.isNaN(value)) return "N/A";
  return `${value.toFixed(digits)}${suffix}`;
}

function safePercent(value: number | null | undefined) {
  if (value == null || Number.isNaN(value)) return "N/A";
  return `${(value * 100).toFixed(0)}%`;
}

function safeDifference(
  current: number | null | undefined,
  optimized: number | null | undefined,
) {
  if (current == null || optimized == null) return "N/A";
  return `${(current - optimized).toFixed(1)} min`;
}

export default function DetailPanel({ zone, onClose }: DetailPanelProps) {
  return (
    <AnimatePresence>
      {zone && (
        <motion.aside
          key={zone.properties.zone_id}
          initial={{ opacity: 0, x: 36 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: 36 }}
          transition={{ type: "spring", stiffness: 290, damping: 28 }}
          className="scrollbar-soft absolute bottom-5 right-5 top-5 z-[750] w-[340px] overflow-y-auto rounded-[24px] border border-white/80 bg-white/95 p-4 shadow-panel backdrop-blur"
        >
          <div className="flex items-start justify-between gap-3">
            <div>
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-[0.18em] text-bay">
                <MapPin size={13} />
                Resident impact view
              </div>

              <h2 className="mt-2 text-xl font-extrabold tracking-tight text-ink">
                {zone.properties.name ?? "Unknown zone"}
              </h2>

              <p className="mt-0.5 text-xs font-medium text-slate-500">
                Nearest base: {zone.properties.nearest_base_id ?? "Unknown"}
              </p>
            </div>

            <button
              type="button"
              aria-label="Close zone details"
              onClick={onClose}
              className="rounded-full bg-slate-100 p-2 text-slate-500 transition hover:bg-slate-200 hover:text-ink"
            >
              <X size={16} />
            </button>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2">
            <Metric
              label="Population"
              value={safeNumber(zone.properties.population)}
            />

            <Metric
              label="Calls / day"
              value={safeFixed(zone.properties.predicted_calls_per_day, 1)}
            />

            <Metric
              label="Modeled baseline avg."
              value={safeFixed(zone.properties.response_time_before, 1, " min")}
              accent="orange"
            />

            <Metric
              label="Optimized avg."
              value={safeFixed(zone.properties.response_time_after, 1, " min")}
              accent="green"
            />
          </div>

          <motion.div
            initial={{ scale: 0.96, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            transition={{ delay: 0.14 }}
            className="mt-3 flex items-center justify-between rounded-xl bg-emerald-50 px-3.5 py-3"
          >
            <div className="flex items-center gap-2 text-emerald-700">
              <ArrowDownRight size={18} />
              <span className="text-xs font-bold uppercase tracking-[0.12em]">
                Wait reduction
              </span>
            </div>

            <span className="text-xl font-extrabold text-emerald-700">
              {safeDifference(
                zone.properties.response_time_before,
                zone.properties.response_time_after,
              )}
            </span>
          </motion.div>

          <div className="mt-4 space-y-3 border-y border-slate-100 py-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-600">
                <ShieldAlert size={15} className="text-coral" />
                Chance response exceeds 8 min (simulated)
              </div>
              <div className="flex items-center gap-2 text-[11px] font-bold text-slate-500">
                <span className="rounded-full bg-blue-50 px-2 py-1 text-blue-700">
                  Baseline {safePercent(zone.properties.p_over_8_before)}
                </span>
                <span className="rounded-full bg-emerald-50 px-2 py-1 text-emerald-700">
                  Optimized {safePercent(zone.properties.p_over_8_after)}
                </span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-600">
                  <HeartHandshake size={15} className="text-rose-600" />
                  Equity / risk score
                </div>

                <span className="text-sm font-extrabold text-ink">
                  {zone.properties.equity_score != null
                    ? `${zone.properties.equity_score}/100`
                    : "N/A"}
                </span>
              </div>

              <div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{
                    width:
                      zone.properties.equity_score != null
                        ? `${zone.properties.equity_score}%`
                        : "0%",
                  }}
                  transition={{ delay: 0.2, duration: 0.65 }}
                  className="h-full rounded-full bg-gradient-to-r from-amber to-rose-600"
                />
              </div>
            </div>
          </div>

          <div className="mt-4 rounded-2xl bg-[#f3f8fa] p-3.5">
            <div className="flex items-center gap-2 text-xs font-extrabold uppercase tracking-[0.13em] text-bay">
              <Info size={15} />
              Why this plan?
            </div>

            <p className="mt-2 text-xs leading-5 text-slate-600">
              {zone.properties.explanation ?? "No explanation available."}
            </p>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-2">
            <div className="flex items-center gap-2 rounded-xl border border-slate-100 p-3">
              <Building2 size={16} className="text-blue-600" />
              <div>
                <p className="text-[10px] font-bold uppercase text-slate-400">
                  Baseline units
                </p>
                <p className="text-sm font-extrabold text-ink">
                  {safeNumber(zone.properties.current_nearby_ambulances)}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 rounded-xl border border-slate-100 p-3">
              <UsersRound size={16} className="text-emerald-600" />
              <div>
                <p className="text-[10px] font-bold uppercase text-slate-400">
                  Optimized units
                </p>
                <p className="text-sm font-extrabold text-ink">
                  {safeNumber(zone.properties.optimized_nearby_ambulances)}
                </p>
              </div>
            </div>
          </div>

          <p className="mt-4 flex items-center gap-1.5 text-[10px] leading-4 text-slate-400">
            <Clock3 size={12} />
            Simulation output, not live ambulance movement. Use for research and planning only.
          </p>
        </motion.aside>
      )}
    </AnimatePresence>
  );
}
