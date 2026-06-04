import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from bay_area_backend import (
    BackendConfig,
    evaluate_allocation,
    export_frontend_json,
    greedy_optimize,
    load_inputs,
    make_current_allocation,
    make_distance_matrix,
    predict_zone_demand,
    reverse_geocode_station_addresses,
    simulate_calls,
)


class BayAreaBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.zones = pd.DataFrame(
            {
                "zone_id": ["Z-A", "Z-B", "Z-C"],
                "zone_name": ["North", "Central", "South"],
                "center_lat": [37.82, 37.66, 37.48],
                "center_lon": [-122.31, -122.18, -122.08],
                "population": [180_000, 130_000, 155_000],
                "median_age": [41.0, 35.0, 38.0],
                "median_income": [78_000, 62_000, 91_000],
                "risk_multiplier": [1.15, 1.28, 0.92],
                "traffic_factor": [1.08, 1.18, 0.94],
                "zone_radius_miles": [3.0, 3.4, 2.8],
            }
        )
        self.bases = pd.DataFrame(
            {
                "base_id": ["B-A", "B-B", "B-C"],
                "base_name": ["North Base", "Central Base", "South Base"],
                "lat": [37.80, 37.65, 37.50],
                "lon": [-122.30, -122.17, -122.09],
                "current_ambulances": [2, 1, 1],
            }
        )
        self.config = BackendConfig(base_calls_per_1000_daily=0.055)
        self.predicted_zones = predict_zone_demand(self.zones, self.config)
        self.distances = make_distance_matrix(self.predicted_zones, self.bases, self.config)

    def test_load_inputs_adds_optional_risk_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            zones = self.zones.drop(columns=["median_age", "median_income", "traffic_factor"])
            bases = self.bases.drop(columns=["current_ambulances"])
            zones.to_csv(temp_path / "zones.csv", index=False)
            bases.to_csv(temp_path / "bases.csv", index=False)
            loaded_zones, loaded_bases = load_inputs(
                temp_path / "zones.csv", temp_path / "bases.csv"
            )
        self.assertTrue({"median_age", "median_income", "traffic_factor"}.issubset(loaded_zones))
        self.assertIn("current_ambulances", loaded_bases)

    def test_demand_and_greedy_allocation_are_valid(self) -> None:
        self.assertTrue((self.predicted_zones["predicted_lambda"] > 0).all())
        allocation, history = greedy_optimize(
            self.predicted_zones,
            self.bases,
            self.distances,
            3,
            self.config,
            n_replications=2,
            seed=7,
        )
        self.assertEqual(int(allocation.sum()), 3)
        self.assertEqual(len(history), 3)
        self.assertTrue(np.isfinite(history["average_response_time"]).all())

    def test_gamma_poisson_calls_include_hourly_uncertainty_and_surges(self) -> None:
        config = BackendConfig(
            base_calls_per_1000_daily=0.25,
            surge_probability_daily=1.0,
            surge_duration_hours=24,
            surge_multiplier_mean=1.8,
            surge_multiplier_sigma=0.0,
        )
        zones = predict_zone_demand(self.zones, config)
        calls = simulate_calls(zones, np.random.default_rng(109), config)
        self.assertFalse(calls.empty)
        self.assertTrue(
            {
                "latent_hourly_lambda",
                "regional_surge_multiplier",
                "surge_scenario",
            }.issubset(calls.columns)
        )
        self.assertTrue(calls["surge_scenario"].any())
        surge_calls = calls[calls["surge_scenario"]]
        self.assertTrue((surge_calls["regional_surge_multiplier"] > 1.0).all())

    def test_station_specific_capacity_limits_greedy_allocation(self) -> None:
        bases = self.bases.copy()
        bases["unit_capacity"] = [1, 1, 3]
        distances = make_distance_matrix(self.predicted_zones, bases, self.config)
        allocation, _ = greedy_optimize(
            self.predicted_zones,
            bases,
            distances,
            4,
            self.config,
            n_replications=1,
            seed=12,
        )
        self.assertTrue((allocation <= pd.Series([1, 1, 3], index=bases["base_id"])).all())

    def test_frontend_export_writes_all_required_json_contracts(self) -> None:
        current = make_current_allocation(self.bases, 3)
        optimized, history = greedy_optimize(
            self.predicted_zones,
            self.bases,
            self.distances,
            3,
            self.config,
            n_replications=2,
            seed=9,
        )
        current_evaluation = evaluate_allocation(
            current,
            self.predicted_zones,
            self.bases,
            self.distances,
            self.config,
            n_replications=4,
            seed=9,
        )
        optimized_evaluation = evaluate_allocation(
            optimized,
            self.predicted_zones,
            self.bases,
            self.distances,
            self.config,
            n_replications=4,
            seed=9,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            generated = export_frontend_json(
                self.predicted_zones,
                self.bases,
                self.distances,
                current,
                optimized,
                current_evaluation,
                optimized_evaluation,
                history,
                pd.DataFrame(),
                3,
                self.config,
                temp_dir,
            )
            self.assertEqual(
                {path.name for path in generated},
                {
                    "zones.json",
                    "current_ambulances.json",
                    "optimized_ambulances.json",
                    "station_allocation_summary.json",
                    "heatmap_points.json",
                    "response_time_results.json",
                    "simulation_routes.json",
                },
            )
            zones_payload = json.loads((Path(temp_dir) / "zones.json").read_text())
            feature = zones_payload["features"][0]
            self.assertEqual(zones_payload["type"], "FeatureCollection")
            self.assertEqual(feature["geometry"]["type"], "Polygon")
            self.assertTrue(
                {
                    "zone_id",
                    "name",
                    "polygon_coordinates",
                    "centroid",
                    "predicted_calls_per_day",
                    "response_time_before",
                    "response_time_after",
                    "p_over_8_before",
                    "p_over_8_after",
                    "equity_score",
                    "explanation",
                }.issubset(feature["properties"])
            )
            current_payload = json.loads(
                (Path(temp_dir) / "current_ambulances.json").read_text()
            )
            optimized_payload = json.loads(
                (Path(temp_dir) / "optimized_ambulances.json").read_text()
            )
            route_payload = json.loads(
                (Path(temp_dir) / "simulation_routes.json").read_text()
            )
            results_payload = json.loads(
                (Path(temp_dir) / "response_time_results.json").read_text()
            )
            station_payload = json.loads(
                (Path(temp_dir) / "station_allocation_summary.json").read_text()
            )
            self.assertEqual(len(current_payload), 3)
            self.assertEqual(len(optimized_payload), 3)
            self.assertEqual(len(route_payload), 6)
            self.assertEqual(results_payload["metadata"]["max_ambulances_per_base"], 10)
            self.assertIn(
                "response_time_plateau_after_ambulances",
                results_payload["metadata"],
            )
            self.assertIn("surge_probability_daily", results_payload["metadata"])
            self.assertIn("candidate_stations_evaluated", results_payload["metadata"])
            self.assertIn("opened_new_stations", results_payload["improvement_curve"][0])
            self.assertEqual(
                station_payload[0]["annual_operating_cost_usd"],
                station_payload[0]["current_ambulances"] * 1_200_000,
            )
            self.assertEqual(
                station_payload[0]["recommended_annual_operating_cost_usd"],
                station_payload[0]["optimized_ambulances"] * 1_200_000,
            )

    def test_reverse_geocoder_caches_station_address(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "station_address_cache.json"
            with patch("bay_area_backend.requests.get") as get:
                get.return_value.json.return_value = {
                    "display_name": "123 Test Street, Test City, California"
                }
                addresses = reverse_geocode_station_addresses(
                    self.bases.head(1),
                    cache_path=cache_path,
                    enabled=True,
                    endpoint="https://example.test",
                    request_delay_seconds=0.0,
                )
                self.assertEqual(
                    addresses["B-A"],
                    "123 Test Street, Test City, California",
                )
                get.assert_called_once()

            with patch("bay_area_backend.requests.get") as get:
                addresses = reverse_geocode_station_addresses(
                    self.bases.head(1),
                    cache_path=cache_path,
                    enabled=True,
                    endpoint="https://example.test",
                    request_delay_seconds=0.0,
                )
                self.assertEqual(
                    addresses["B-A"],
                    "123 Test Street, Test City, California",
                )
                get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
