import { motion } from "framer-motion";
import {
  Activity,
  CircleDot,
  HeartHandshake,
  LayoutGrid,
  Layers3,
} from "lucide-react";
import type { LayerVisibility, Scenario } from "../types";

interface ControlPanelProps {
  layers: LayerVisibility;
  onChange: (layers: LayerVisibility) => void;
  scenario: Scenario;
}

interface ToggleRowProps {
  checked: boolean;
  color: string;
  icon: React.ReactNode;
  label: string;
  onToggle: () => void;
}

function ToggleRow({ checked, color, icon, label, onToggle }: ToggleRowProps) {
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-pressed={checked}
      className="flex w-full items-center justify-between gap-3 rounded-xl px-2.5 py-2 text-left transition hover:bg-slate-50"
    >
      <span className="flex items-center gap-2.5 text-xs font-semibold text-slate-600">
        <span className="text-slate-400">{icon}</span>
        {label}
      </span>
      <span
        className={`relative h-5 w-9 rounded-full transition ${checked ? color : "bg-slate-200"}`}
      >
        <motion.span
          animate={{ x: checked ? 17 : 3 }}
          transition={{ type: "spring", stiffness: 480, damping: 28 }}
          className="absolute top-[3px] h-3.5 w-3.5 rounded-full bg-white shadow"
        />
      </span>
    </button>
  );
}

export default function ControlPanel({ layers, onChange, scenario }: ControlPanelProps) {
  const toggle = (key: keyof LayerVisibility) => {
    onChange({ ...layers, [key]: !layers[key] });
  };

  return (
    <div className="absolute left-5 top-5 z-[700] w-[250px] rounded-2xl border border-white/80 bg-white/95 p-3 shadow-panel backdrop-blur">
      <div className="flex items-center gap-2 px-2 pb-2">
        <Layers3 size={16} className="text-bay" />
        <h2 className="text-xs font-bold uppercase tracking-[0.18em] text-ink">Map layers</h2>
      </div>
      <div className="border-t border-slate-100 pt-1">
        <ToggleRow
          checked={layers.demandHeatmap}
          color="bg-coral"
          icon={<Activity size={15} />}
          label="Demand heatmap"
          onToggle={() => toggle("demandHeatmap")}
        />
        <ToggleRow
          checked={layers.responseHeatmap}
          color="bg-amber"
          icon={<CircleDot size={15} />}
          label="Response-time heatmap"
          onToggle={() => toggle("responseHeatmap")}
        />
        <ToggleRow
          checked={layers.equityLayer}
          color="bg-rose-600"
          icon={<HeartHandshake size={15} />}
          label="Equity layer"
          onToggle={() => toggle("equityLayer")}
        />
        <ToggleRow
          checked={layers.zoneGrid}
          color="bg-slate-700"
          icon={<LayoutGrid size={15} />}
          label="Zone grid (click to inspect)"
          onToggle={() => toggle("zoneGrid")}
        />
      </div>
      <div className="mt-2 rounded-xl bg-slate-50 px-3 py-2.5">
        <div className="flex items-center gap-2 text-[10px] font-bold uppercase tracking-[0.14em] text-slate-400">
          <span className={`h-2 w-2 rounded-full ${scenario === "optimized" ? "bg-emerald-600" : "bg-blue-600"}`} />
          {scenario === "optimized" ? "Optimized station counts" : "Modeled baseline station counts"}
        </div>
        <p className="mt-2 text-[10px] font-medium leading-4 text-slate-400">
          Marker numbers show ambulance units. Candidate stations appear purple only if the optimizer opens them.
        </p>
      </div>
    </div>
  );
}
