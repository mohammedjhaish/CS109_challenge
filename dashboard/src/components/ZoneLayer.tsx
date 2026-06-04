import { GeoJSON } from "react-leaflet";
import type { Layer, PathOptions } from "leaflet";
import type { Feature, Geometry } from "geojson";
import type { ZoneFeature, ZoneFeatureCollection } from "../types";

interface ZoneLayerProps {
  zones: ZoneFeatureCollection;
  selectedZoneId?: string;
  equityLayer: boolean;
  onSelect: (zone: ZoneFeature) => void;
}

function responseColor(minutes: number) {
  if (minutes >= 7) return "#f9735b";
  if (minutes >= 6.2) return "#f3b33d";
  return "#49a078";
}

function equityColor(score: number) {
  if (score >= 85) return "#e11d48";
  if (score >= 70) return "#f9735b";
  if (score >= 55) return "#f3b33d";
  return "#49a078";
}

export default function ZoneLayer({
  zones,
  selectedZoneId,
  equityLayer,
  onSelect,
}: ZoneLayerProps) {
  const style = (feature?: Feature<Geometry, ZoneFeature["properties"]>): PathOptions => {
    if (!feature) return {};
    const { properties } = feature;
    const selected = properties.zone_id === selectedZoneId;
    return {
      className: properties.equity_score >= 88 ? "risk-pulse" : "",
      color: selected ? "#0f172a" : "#0f172a",
      fillColor: equityLayer
        ? equityColor(properties.equity_score)
        : responseColor(properties.response_time_after),
      fillOpacity: selected ? 0.62 : 0.18,
      opacity: selected ? 0.95 : 0.22,
      weight: selected ? 3 : 1,
      dashArray: selected ? undefined : "4 6",
    };
  };

  const onEachFeature = (feature: Feature<Geometry, ZoneFeature["properties"]>, layer: Layer) => {
    const zone = feature as ZoneFeature;
    layer.on({ click: () => onSelect(zone) });
    layer.bindTooltip(
      `<div><strong>${feature.properties.name}</strong><br/><span>${feature.properties.predicted_calls_per_day.toFixed(1)} predicted calls/day</span></div>`,
      { className: "zone-tooltip", sticky: true },
    );
  };

  return (
    <GeoJSON
      key={`${selectedZoneId}-${equityLayer}`}
      data={zones}
      style={style}
      onEachFeature={onEachFeature}
    />
  );
}
