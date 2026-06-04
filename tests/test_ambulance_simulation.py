import unittest

import numpy as np
import pandas as pd

from ambulance_simulation import (
    SimulationConfig,
    compare_strategies,
    compute_response_time,
    estimate_lambda,
    greedy_optimize,
    simulate_calls,
)


class AmbulanceSimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.zones = pd.DataFrame(
            {
                "zone_id": ["Z01", "Z02", "Z03"],
                "x": [0.0, 5.0, 10.0],
                "y": [0.0, 0.0, 0.0],
                "population": [8_000, 4_000, 6_000],
                "age_65_pct": [0.15, 0.24, 0.12],
                "risk_index": [1.0, 1.2, 0.9],
            }
        )
        self.bases = pd.DataFrame(
            {
                "base_id": ["B01", "B02"],
                "x": [0.0, 10.0],
                "y": [0.0, 0.0],
            }
        )
        self.estimated_zones = estimate_lambda(self.zones, base_rate_per_1000=1.0)

    def test_estimate_lambda_builds_valid_probability_distribution(self) -> None:
        self.assertTrue((self.estimated_zones["lambda_daily"] > 0).all())
        self.assertAlmostEqual(
            float(self.estimated_zones["demand_probability"].sum()), 1.0
        )

    def test_simulate_calls_returns_chronological_zone_calls(self) -> None:
        rng = np.random.default_rng(7)
        calls = simulate_calls(self.estimated_zones, rng)
        self.assertGreater(len(calls), 0)
        self.assertTrue(calls["arrival_time"].is_monotonic_increasing)
        self.assertTrue(set(calls["zone_id"]).issubset(set(self.zones["zone_id"])))

    def test_dispatch_uses_available_unit_then_queues_when_all_are_busy(self) -> None:
        calls = pd.DataFrame(
            {
                "call_id": [1, 2, 3],
                "arrival_time": [0.0, 0.0, 0.0],
                "zone_id": ["Z01", "Z03", "Z02"],
                "zone_x": [0.0, 10.0, 5.0],
                "zone_y": [0.0, 0.0, 0.0],
            }
        )
        config = SimulationConfig(
            traffic_noise_mean_minutes=0.001,
            traffic_noise_sigma=0.001,
            service_time_mean_minutes=30.0,
            service_time_sigma=0.001,
        )
        responses = compute_response_time(
            calls,
            self.estimated_zones,
            self.bases,
            {"B01": 1, "B02": 1},
            config,
            np.random.default_rng(11),
        )
        self.assertEqual(responses["dispatch_type"].tolist(), ["available", "available", "queued"])
        self.assertEqual(responses["base_id"].tolist()[:2], ["B01", "B02"])
        self.assertGreater(float(responses.iloc[2]["wait_time"]), 0.0)

    def test_optimization_and_baselines_place_exactly_k_ambulances(self) -> None:
        config = SimulationConfig()
        greedy, history = greedy_optimize(
            self.estimated_zones,
            self.bases,
            3,
            config,
            n_replications=3,
            seed=4,
        )
        self.assertEqual(int(greedy.sum()), 3)
        self.assertEqual(len(history), 3)

        summary, allocations, _ = compare_strategies(
            self.estimated_zones,
            self.bases,
            3,
            config,
            greedy_allocation=greedy,
            n_replications=4,
            seed=4,
        )
        totals = allocations.groupby("strategy")["ambulances"].sum()
        self.assertTrue((totals == 3).all())
        self.assertEqual(len(summary), 3)


if __name__ == "__main__":
    unittest.main()
