import { useEffect, useMemo } from "react";
import L from "leaflet";
import "leaflet.heat";
import { useMap } from "react-leaflet";
import type { ZoneFeatureCollection } from "../types";

export type HeatMetric = "demand" | "response" | "equity";

interface HeatmapLayerProps {
  zones: ZoneFeatureCollection;
  metric: HeatMetric;
}

function polygonCenter(coordinates: number[][][]): [number, number] {
  const points = coordinates[0];
  const [lng, lat] = points.reduce(
    ([sumLng, sumLat], [pointLng, pointLat]) => [sumLng + pointLng, sumLat + pointLat],
    [0, 0],
  );
  return [lat / points.length, lng / points.length];
}

export default function HeatmapLayer({ zones, metric }: HeatmapLayerProps) {
  const map = useMap();
  const points = useMemo<[number, number, number][]>(() => {
    const demandMax = Math.max(
      1,
      ...zones.features.map((zone) => Number(zone.properties.predicted_calls_per_day ?? 0)),
    );
    const responseMax = Math.max(
      1,
      ...zones.features.map((zone) => Number(zone.properties.response_time_after ?? 0)),
    );
    return zones.features.map((zone) => {
      const [lat, lng] = polygonCenter(zone.geometry.coordinates);
      const value =
        metric === "demand"
          ? zone.properties.predicted_calls_per_day / demandMax
          : metric === "response"
            ? zone.properties.response_time_after / responseMax
            : zone.properties.equity_score / 100;
      return [lat, lng, Math.min(value, 1)];
    });
  }, [metric, zones]);

  useEffect(() => {
    const gradient: Record<number, string> =
      metric === "equity"
        ? { 0.2: "#fef3c7", 0.55: "#fb923c", 0.82: "#e11d48", 1: "#881337" }
        : { 0.2: "#fde68a", 0.5: "#fb923c", 0.78: "#ef4444", 1: "#991b1b" };
    const layer = L.heatLayer(points, {
      radius: metric === "demand" ? 42 : 38,
      blur: 28,
      minOpacity: 0.28,
      maxZoom: 12,
      gradient,
    });
    layer.addTo(map);
    return () => {
      map.removeLayer(layer);
    };
  }, [map, metric, points]);

  return null;
}
