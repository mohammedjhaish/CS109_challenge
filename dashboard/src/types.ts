import type { Feature, FeatureCollection, Polygon } from "geojson";

export interface ZoneProperties {
  zone_id: string;
  name: string;
  centroid: [number, number];
  population: number;
  predicted_calls_per_day: number;
  response_time_before: number;
  response_time_after: number;
  p_over_8_before: number;
  p_over_8_after: number;
  equity_score: number;
  explanation: string;
  nearest_base_id: string;
  current_nearby_ambulances: number;
  optimized_nearby_ambulances: number;
}

export type ZoneFeature = Feature<Polygon, ZoneProperties>;
export type ZoneFeatureCollection = FeatureCollection<Polygon, ZoneProperties>;

export interface Ambulance {
  id: string;
  label: string;
  allocation: "current" | "optimized";
  base_id: string;
  base_name: string;
  position: [number, number];
  route: [number, number][];
  count: number;
  is_new_station?: boolean;
}

export type Scenario = "current" | "optimized";

export interface LayerVisibility {
  demandHeatmap: boolean;
  responseHeatmap: boolean;
  equityLayer: boolean;
  zoneGrid: boolean;
}

export interface AllocationSummary {
  ambulances: number;
  total_simulated_calls: number;
  average_response_time: number;
  median_response_time: number;
  p90_response_time: number;
  probability_over_8: number;
}

export interface ResponseHistogramBin {
  range: string;
  current_percent: number;
  optimized_percent: number;
}

export interface ImprovementCurvePoint {
  ambulances: number;
  average_response_time: number;
  p_over_8: number;
  opened_new_stations?: number;
  new_station_units?: number;
  curve_id?: string;
  curve_label?: string;
  candidate_stations_considered?: number;
}

export interface ServiceTargetLibrary {
  metadata: {
    generated_at?: string;
    model?: string;
    selection_rule?: string;
    max_ambulances: number;
    candidate_stations_requested?: number;
    candidate_stations_evaluated: number;
    max_ambulances_per_base?: number;
    optimization_replications?: number;
    curves?: {
      curve_id: string;
      curve_label: string;
      max_ambulances: number;
      candidate_stations_considered: number;
      points: number;
    }[];
  };
  plans: ImprovementCurvePoint[];
}

export interface ResponseTimeResults {
  metadata: {
    warning: string;
    model: string;
    optimization: string;
    ambulances: number;
    max_ambulances_per_base?: number;
    response_time_plateau_after_ambulances?: number | null;
    response_threshold_minutes: number;
    gamma_poisson_shape?: number;
    surge_probability_daily?: number;
    surge_duration_hours?: number;
    surge_multiplier_mean?: number;
    candidate_search_mode?: "up_to" | string;
    candidate_stations_evaluated?: number;
    selected_new_stations?: number;
    selected_new_station_units?: number;
  };
  system_metrics: {
    current: AllocationSummary;
    optimized: AllocationSummary;
  };
  response_histogram: ResponseHistogramBin[];
  improvement_curve: ImprovementCurvePoint[];
  refinement_moves: Record<string, unknown>[];
  underserved_zones_after_optimization: {
    zone_id: string;
    name: string;
    response_time_before: number;
    response_time_after: number;
    p_over_8_before: number;
    p_over_8_after: number;
    equity_score: number;
  }[];
}

export interface StationAllocationSummary {
  base_id: string;
  base_name: string;
  lat: number;
  lon: number;
  nearest_address?: string;
  current_ambulances: number;
  optimized_ambulances: number;
  difference: number;
  unit_capacity?: number;
  staff_on_duty_estimate?: number;
  station_address_source?: string;
  coordinates_source?: string;
  staffing_source?: string;
  capacity_source?: string;
  is_new_station?: boolean;
}
