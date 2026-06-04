import { MapContainer, Polyline, TileLayer, ZoomControl } from "react-leaflet";
import ClusteredAmbulanceLayer from "./ClusteredAmbulanceLayer";
import HeatmapLayer from "./HeatmapLayer";
import ZoneLayer from "./ZoneLayer";
import type { Ambulance, LayerVisibility, Scenario, ZoneFeature, ZoneFeatureCollection } from "../types";

interface MapViewProps {
  zones: ZoneFeatureCollection;
  ambulances: Ambulance[];
  layers: LayerVisibility;
  scenario: Scenario;
  selectedZoneId?: string;
  onZoneSelect: (zone: ZoneFeature) => void;
}

const bayAreaCenter: [number, number] = [37.61, -122.14];
const maxDisplayedRoutes = 10;

export default function MapView({
  zones,
  ambulances,
  layers,
  scenario,
  selectedZoneId,
  onZoneSelect,
}: MapViewProps) {
  const visibleAmbulances = ambulances.filter((ambulance) => ambulance.allocation === scenario);
  const openedCandidateStations = visibleAmbulances.filter((ambulance) => ambulance.is_new_station);
  const openedCandidateUnits = openedCandidateStations.reduce((total, ambulance) => total + ambulance.count, 0);
  const visibleRoutes = visibleAmbulances
    .filter((ambulance) => ambulance.route.length >= 2)
    .slice(0, maxDisplayedRoutes);
  const stationModeMessage =
    scenario === "current"
      ? "Blue markers are modeled baseline station allocations. Numbers are ambulance units at each station."
      : openedCandidateStations.length > 0
        ? `Green markers are existing official stations. Purple markers are ${openedCandidateStations.length} opened candidate station${openedCandidateStations.length === 1 ? "" : "s"} with ${openedCandidateUnits} total unit${openedCandidateUnits === 1 ? "" : "s"}.`
        : "Optimized plan uses existing official stations only; no new candidate stations were opened. Numbers are ambulance units at each station.";

  return (
    <div className="map-grid relative h-full overflow-hidden rounded-[26px] border border-white/80 bg-white shadow-panel">
      <MapContainer
        center={bayAreaCenter}
        zoom={9}
        minZoom={8}
        maxZoom={13}
        zoomControl={false}
        scrollWheelZoom
        className="z-0"
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        <ZoomControl position="bottomright" />
        {layers.demandHeatmap && <HeatmapLayer zones={zones} metric="demand" />}
        {layers.responseHeatmap && <HeatmapLayer zones={zones} metric="response" />}
        {layers.equityLayer && <HeatmapLayer zones={zones} metric="equity" />}
        {layers.zoneGrid && (
          <ZoneLayer
            zones={zones}
            selectedZoneId={selectedZoneId}
            equityLayer={layers.equityLayer}
            onSelect={onZoneSelect}
          />
        )}
        {scenario === "current" &&
          visibleRoutes.map((ambulance) => (
            <Polyline
              key={`${ambulance.id}-route`}
              positions={ambulance.route}
              pathOptions={{
                color: "#1967d2",
                opacity: 0.38,
                dashArray: "5 8",
                weight: 2,
              }}
            />
          ))}
        <ClusteredAmbulanceLayer ambulances={visibleAmbulances} />
      </MapContainer>
      <div className="pointer-events-none absolute bottom-5 left-5 z-[650] rounded-2xl border border-white/80 bg-white/90 px-4 py-3 shadow-lg backdrop-blur">
        <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-slate-400">Map guidance</p>
        <p className="mt-1 text-xs font-semibold text-ink">
          Marker numbers are ambulance units at that station. Cluster bubbles show total units in an area.
        </p>
        <p className="mt-1 text-[11px] font-medium text-slate-500">
          {stationModeMessage}
        </p>
        <p className="mt-1 text-[11px] font-medium text-slate-500">
          {layers.zoneGrid
            ? "Click a zone grid cell for resident-impact details."
            : "Zone grid is hidden to reduce clutter. Turn it on only when inspecting zone details."}
        </p>
        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] font-bold uppercase tracking-[0.14em] text-slate-500">
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-full bg-[#1967d2]" />
            Current
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-full bg-[#087f5b]" />
            Optimized existing
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-full bg-[#7c3aed]" />
            Opened candidate
          </span>
        </div>
      </div>
    </div>
  );
}
