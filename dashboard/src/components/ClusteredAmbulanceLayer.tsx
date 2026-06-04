import { useMemo, useState } from "react";
import L from "leaflet";
import { Marker, Tooltip, useMap, useMapEvents } from "react-leaflet";
import type { Ambulance } from "../types";
import AmbulanceMarker from "./AmbulanceMarker";

interface ClusteredAmbulanceLayerProps {
  ambulances: Ambulance[];
}

interface AmbulanceCluster {
  id: string;
  allocation: Ambulance["allocation"];
  markerKind: Ambulance["allocation"] | "new-station";
  position: [number, number];
  unitCount: number;
  stationCount: number;
  stations: Ambulance[];
}

const clusterZoomThreshold = 11;

function clusterCellPixelsForZoom(zoom: number) {
  if (zoom <= 8) {
    return 240;
  }
  if (zoom <= 9) {
    return 180;
  }
  if (zoom <= 10) {
    return 130;
  }
  return 96;
}

function clusterIcon(cluster: AmbulanceCluster) {
  return L.divIcon({
    className: "",
    html: `<div class="ambulance-cluster ambulance-cluster--${cluster.markerKind}">
      <span>${cluster.unitCount}</span>
    </div>`,
    iconAnchor: [23, 23],
    tooltipAnchor: [0, -25],
  });
}

function markerKindFor(ambulance: Ambulance): AmbulanceCluster["markerKind"] {
  return ambulance.is_new_station ? "new-station" : ambulance.allocation;
}

function clusterLabel(cluster: AmbulanceCluster) {
  if (cluster.markerKind === "current") {
    return "baseline";
  }
  if (cluster.markerKind === "new-station") {
    return "opened candidate";
  }
  return "optimized existing";
}

export default function ClusteredAmbulanceLayer({ ambulances }: ClusteredAmbulanceLayerProps) {
  const map = useMap();
  const [mapVersion, setMapVersion] = useState(0);

  useMapEvents({
    zoomend: () => setMapVersion((version) => version + 1),
    moveend: () => setMapVersion((version) => version + 1),
  });

  const zoom = map.getZoom();
  const clusters = useMemo(() => {
    if (zoom > clusterZoomThreshold) {
      return ambulances.map<AmbulanceCluster>((ambulance) => ({
        id: ambulance.id,
        allocation: ambulance.allocation,
        markerKind: markerKindFor(ambulance),
        position: ambulance.position,
        unitCount: ambulance.count,
        stationCount: 1,
        stations: [ambulance],
      }));
    }

    const grouped = new Map<string, AmbulanceCluster>();
    const clusterCellPixels = clusterCellPixelsForZoom(zoom);
    for (const ambulance of ambulances) {
      const markerKind = markerKindFor(ambulance);
      const point = map.latLngToLayerPoint(L.latLng(ambulance.position[0], ambulance.position[1]));
      const key = [
        markerKind,
        Math.floor(point.x / clusterCellPixels),
        Math.floor(point.y / clusterCellPixels),
      ].join(":");
      const existing = grouped.get(key);
      if (!existing) {
        grouped.set(key, {
          id: `cluster-${key}`,
          allocation: ambulance.allocation,
          markerKind,
          position: ambulance.position,
          unitCount: ambulance.count,
          stationCount: 1,
          stations: [ambulance],
        });
        continue;
      }
      const totalUnits = existing.unitCount + ambulance.count;
      existing.position = [
        (existing.position[0] * existing.unitCount + ambulance.position[0] * ambulance.count) / totalUnits,
        (existing.position[1] * existing.unitCount + ambulance.position[1] * ambulance.count) / totalUnits,
      ];
      existing.unitCount = totalUnits;
      existing.stationCount += 1;
      existing.stations.push(ambulance);
    }
    return [...grouped.values()];
  }, [ambulances, map, mapVersion, zoom]);

  return (
    <>
      {clusters.map((cluster) =>
        zoom > clusterZoomThreshold && cluster.stationCount === 1 ? (
          <AmbulanceMarker key={cluster.id} ambulance={cluster.stations[0]} />
        ) : (
          <Marker
            key={cluster.id}
            position={cluster.position}
            icon={clusterIcon(cluster)}
            zIndexOffset={cluster.markerKind === "new-station" ? 490 : cluster.allocation === "optimized" ? 420 : 270}
          >
            <Tooltip direction="top" className="zone-tooltip">
              <div className="min-w-40">
                <p className="text-xs font-bold text-ink">
                  {cluster.stationCount} station{cluster.stationCount === 1 ? "" : "s"} collected
                </p>
                <p className="text-[11px] text-slate-500">
                  {cluster.unitCount} {clusterLabel(cluster)} units across {cluster.stationCount} station
                  {cluster.stationCount === 1 ? "" : "s"}
                </p>
                <p className="mt-1 text-[10px] font-semibold text-slate-500">
                  Zoom in to separate individual station markers.
                </p>
              </div>
            </Tooltip>
          </Marker>
        ),
      )}
    </>
  );
}
