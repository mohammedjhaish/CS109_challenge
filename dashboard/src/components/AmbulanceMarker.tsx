import { useMemo } from "react";
import L from "leaflet";
import { Marker, Tooltip } from "react-leaflet";
import type { Ambulance } from "../types";

interface AmbulanceMarkerProps {
  ambulance: Ambulance;
}

export default function AmbulanceMarker({ ambulance }: AmbulanceMarkerProps) {
  const markerVariant = ambulance.is_new_station ? "new-station" : ambulance.allocation;
  const allocationLabel =
    ambulance.allocation === "current"
      ? "modeled baseline"
      : ambulance.is_new_station
        ? "opened candidate station"
        : "optimized existing station";

  const icon = useMemo(
    () =>
      L.divIcon({
        className: "",
        html: `<div class="ambulance-pin ambulance-pin--${markerVariant}">
          <span class="ambulance-pin__count">${ambulance.count}</span>
        </div>`,
        iconAnchor: [15, 28],
        tooltipAnchor: [5, -24],
      }),
    [ambulance.count, markerVariant],
  );

  return (
    <Marker
      position={ambulance.position}
      icon={icon}
      zIndexOffset={ambulance.is_new_station ? 475 : ambulance.allocation === "optimized" ? 400 : 250}
    >
      <Tooltip direction="top" className="zone-tooltip">
        <div className="min-w-32">
          <p className="text-xs font-bold text-ink">{ambulance.base_name}</p>
          <p className="text-[11px] capitalize text-slate-500">
            {allocationLabel} · {ambulance.count} unit{ambulance.count === 1 ? "" : "s"}
          </p>
          <p className="mt-1 font-mono text-[10px] text-slate-500">
            {ambulance.position[0].toFixed(6)}, {ambulance.position[1].toFixed(6)}
          </p>
        </div>
      </Tooltip>
    </Marker>
  );
}
