import { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { Building2, Minus, Plus } from "lucide-react";
import type { StationAllocationSummary } from "../types";

interface StationAllocationTableProps {
  stations: StationAllocationSummary[];
  maxAmbulancesPerBase?: number;
}

function deltaBadge(delta: number) {
  if (delta > 0) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-1 text-[10px] font-extrabold text-emerald-700">
        <Plus size={12} />
        {delta}
      </span>
    );
  }
  if (delta < 0) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2 py-1 text-[10px] font-extrabold text-rose-700">
        <Minus size={12} />
        {Math.abs(delta)}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-full bg-slate-100 px-2 py-1 text-[10px] font-extrabold text-slate-500">
      0
    </span>
  );
}

function stationKind(station: StationAllocationSummary) {
  if (station.is_new_station && station.optimized_ambulances > 0) {
    return "Opened candidate station";
  }
  if (station.is_new_station) {
    return "Evaluated candidate, not opened";
  }
  if (station.current_ambulances === 0 && station.optimized_ambulances > 0) {
    return "Recommended official station";
  }
  if (station.current_ambulances > 0 && station.optimized_ambulances === 0) {
    return "Baseline station not retained";
  }
  if (station.current_ambulances > 0 && station.optimized_ambulances > 0) {
    return station.difference === 0 ? "Baseline station kept" : "Baseline station adjusted";
  }
  return "Official station not used";
}

function rowClassName(station: StationAllocationSummary) {
  const baseClass = "border-b border-slate-50 last:border-b-0";
  if (station.is_new_station && station.optimized_ambulances > 0) {
    return `${baseClass} bg-violet-50/45`;
  }
  if (station.difference > 0) {
    return `${baseClass} bg-emerald-50/35`;
  }
  if (station.difference < 0) {
    return `${baseClass} bg-rose-50/20`;
  }
  return baseClass;
}

export default function StationAllocationTable({
  stations,
  maxAmbulancesPerBase = 10,
}: StationAllocationTableProps) {
  const [showUnusedCandidates, setShowUnusedCandidates] = useState(false);
  const candidateStations = useMemo(
    () => stations.filter((station) => Boolean(station.is_new_station)),
    [stations],
  );
  const openedCandidateStations = useMemo(
    () => candidateStations.filter((station) => station.optimized_ambulances > 0),
    [candidateStations],
  );
  const openedCandidateUnits = openedCandidateStations.reduce(
    (total, station) => total + station.optimized_ambulances,
    0,
  );
  const hiddenUnusedCandidates = candidateStations.length - openedCandidateStations.length;
  const rows = useMemo(
    () =>
      stations
        .filter(
          (station) =>
            showUnusedCandidates ||
            !station.is_new_station ||
            station.optimized_ambulances > 0 ||
            station.current_ambulances > 0,
        )
        .sort((a, b) => {
          if (a.is_new_station !== b.is_new_station) {
            if (a.optimized_ambulances > 0 && b.optimized_ambulances === 0) return -1;
            if (b.optimized_ambulances > 0 && a.optimized_ambulances === 0) return 1;
          }
          const delta = Math.abs(b.difference) - Math.abs(a.difference);
          if (delta !== 0) return delta;
          if (Boolean(b.is_new_station) !== Boolean(a.is_new_station)) {
            return Number(Boolean(b.is_new_station)) - Number(Boolean(a.is_new_station));
          }
          return a.base_name.localeCompare(b.base_name);
        }),
    [showUnusedCandidates, stations],
  );

  return (
    <motion.section
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="min-w-0 rounded-[22px] border border-white/80 bg-white/90 p-4 shadow-sm"
    >
      <div className="mb-3 flex items-center justify-between">
        <div>
          <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-bay">Stations</p>
          <h3 className="mt-1 text-sm font-extrabold text-ink">Station allocation: baseline vs recommendation</h3>
        </div>
        <div className="rounded-xl bg-slate-50 p-2 text-slate-400">
          <Building2 size={17} />
        </div>
      </div>

      <div className="mb-3 grid gap-2 text-xs sm:grid-cols-3">
        <div className="rounded-2xl border border-slate-100 bg-slate-50 px-3 py-2">
          <p className="text-[9px] font-extrabold uppercase tracking-[0.16em] text-slate-400">Candidates evaluated</p>
          <p className="mt-1 text-lg font-extrabold text-ink">{candidateStations.length}</p>
        </div>
        <div className="rounded-2xl border border-violet-100 bg-violet-50 px-3 py-2">
          <p className="text-[9px] font-extrabold uppercase tracking-[0.16em] text-violet-500">Opened candidates</p>
          <p className="mt-1 text-lg font-extrabold text-violet-700">{openedCandidateStations.length}</p>
        </div>
        <div className="rounded-2xl border border-emerald-100 bg-emerald-50 px-3 py-2">
          <p className="text-[9px] font-extrabold uppercase tracking-[0.16em] text-emerald-600">Units at candidates</p>
          <p className="mt-1 text-lg font-extrabold text-emerald-700">{openedCandidateUnits}</p>
        </div>
      </div>

      {hiddenUnusedCandidates > 0 && (
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-100 bg-white/80 px-3 py-2">
          <p className="text-[11px] font-semibold text-slate-500">
            {showUnusedCandidates ? "Showing" : "Hiding"} {hiddenUnusedCandidates} evaluated candidate site
            {hiddenUnusedCandidates === 1 ? "" : "s"} that the final recommendation did not open.
          </p>
          <button
            type="button"
            onClick={() => setShowUnusedCandidates((value) => !value)}
            className="rounded-xl bg-ink px-3 py-1.5 text-[10px] font-extrabold uppercase tracking-[0.12em] text-white shadow-sm"
          >
            {showUnusedCandidates ? "Hide unused" : "Show unused"}
          </button>
        </div>
      )}

      <div className="max-h-[320px] overflow-auto rounded-xl border border-slate-100">
        <table className="min-w-[1260px] w-full text-left text-xs">
          <thead className="sticky top-0 bg-white">
            <tr className="border-b border-slate-100 text-[10px] font-extrabold uppercase tracking-[0.14em] text-slate-400">
              <th className="px-3 py-2">Base</th>
              <th className="px-3 py-2">Latitude, longitude</th>
              <th className="px-3 py-2">Nearest OSM address</th>
              <th className="px-3 py-2">Modeled baseline</th>
              <th className="px-3 py-2">Recommended</th>
              <th className="px-3 py-2">Modeled capacity</th>
              <th className="px-3 py-2">Modeled staff</th>
              <th className="px-3 py-2">Delta</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((station) => (
              <tr key={station.base_id} className={rowClassName(station)}>
                <td className="px-3 py-2">
                  <p className="font-bold text-ink">{station.base_name}</p>
                  <p className="text-[11px] text-slate-500">{station.base_id}</p>
                  <p
                    className={`mt-0.5 text-[10px] font-semibold ${
                      station.is_new_station && station.optimized_ambulances > 0
                        ? "text-violet-700"
                        : "text-bay"
                    }`}
                  >
                    {stationKind(station)}
                  </p>
                </td>
                <td className="px-3 py-2 font-mono text-[11px] text-slate-600">
                  {station.lat.toFixed(6)}, {station.lon.toFixed(6)}
                </td>
                <td className="max-w-[360px] px-3 py-2 text-[11px] leading-4 text-slate-600">
                  {station.nearest_address || "Address unavailable; use coordinates"}
                </td>
                <td className="px-3 py-2 font-extrabold text-slate-600">
                  {station.current_ambulances}
                </td>
                <td className="px-3 py-2 font-extrabold text-slate-600">
                  {station.optimized_ambulances}
                </td>
                <td className="px-3 py-2 font-extrabold text-slate-600">
                  {station.unit_capacity ?? maxAmbulancesPerBase}
                </td>
                <td className="px-3 py-2 font-extrabold text-slate-600">
                  {station.staff_on_duty_estimate ?? "N/A"}
                </td>
                <td className="px-3 py-2">{deltaBadge(station.difference)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <p className="mt-3 text-[11px] font-medium text-slate-500">
        Baseline addresses come from official city fire-department directories when available. Unit counts, staffing,
        and capacities remain modeled planning estimates rather than verified operational data. A recommended count may
        be limited by a station-specific modeled capacity and the global ceiling of {maxAmbulancesPerBase}.{" "}
        Addresses are nearest suitable mapped objects from{" "}
        <a
          href="https://www.openstreetmap.org/copyright"
          target="_blank"
          rel="noreferrer"
          className="font-bold text-bay underline decoration-bay/30 underline-offset-2"
        >
          OpenStreetMap
        </a>
        {" "}reverse geocoding and may not identify an exact parcel. Coordinates remain the authoritative simulated site locations.
      </p>
    </motion.section>
  );
}
