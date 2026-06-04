import unittest

import numpy as np
import pandas as pd

from ambulance_simulation import SimulationConfig
from ml_ambulance_optimization import (
    TARGET,
    compare_ml_strategies,
    generate_synthetic_demand_data,
    greedy_optimize_ml,
    simulate_calls_from_forecast,
    train_demand_models,
    underserved_zones_before_after,
)


class MLAmbulanceOptimizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.zones = pd.DataFrame(
            {
                "zone_id": ["Z01", "Z02", "Z03"],
                "x": [0.0, 5.0, 10.0],
                "y": [0.0, 1.0, 0.0],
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

    def test_synthetic_data_contains_requested_zone_time_fields(self) -> None:
        demand, enriched_zones = generate_synthetic_demand_data(self.zones, n_days=8, seed=2)
        requested = {
            "zone_id",
            "population",
            "median_age",
            "income",
            "hour_of_day",
            "day_of_week",
            "weekend",
            "weather_severity",
            "previous_call_count",
            TARGET,
        }
        self.assertTrue(requested.issubset(demand.columns))
        self.assertEqual(len(demand), 8 * 24 * len(self.zones))
        self.assertTrue((demand[TARGET] >= 0).all())
        self.assertTrue({"median_age", "income"}.issubset(enriched_zones.columns))

    def test_models_produce_nonnegative_lambda_hat_and_metrics(self) -> None:
        demand, _ = generate_synthetic_demand_data(self.zones, n_days=10, seed=3)
        result = train_demand_models(demand, seed=3, random_forest_trees=8)
        self.assertIn("Poisson regression", set(result.metrics["model"]))
        self.assertIn("Random Forest", set(result.metrics["model"]))
        self.assertTrue((result.test_predictions["lambda_hat"] > 0).all())
        self.assertTrue((result.metrics[["mae", "rmse"]] >= 0).all().all())

    def test_forecast_sampling_and_greedy_comparison(self) -> None:
        forecast_rows = []
        for hour in range(24):
            for zone in self.zones.itertuples(index=False):
                forecast_rows.append(
                    {
                        "date": "2026-01-01",
                        "zone_id": zone.zone_id,
                        "x": zone.x,
                        "y": zone.y,
                        "hour_of_day": hour,
                        "lambda_hat": 0.08,
                    }
                )
        forecast = pd.DataFrame(forecast_rows)
        calls = simulate_calls_from_forecast(forecast, np.random.default_rng(4))
        self.assertTrue(calls["arrival_time"].is_monotonic_increasing)

        config = SimulationConfig()
        greedy, history = greedy_optimize_ml(
            self.zones,
            self.bases,
            forecast,
            2,
            config,
            n_replications=2,
            seed=4,
        )
        self.assertEqual(int(greedy.sum()), 2)
        self.assertEqual(len(history), 2)
        summary, allocations, evaluations = compare_ml_strategies(
            self.zones,
            self.bases,
            forecast,
            2,
            config,
            greedy,
            n_replications=3,
            seed=4,
        )
        self.assertEqual(len(summary), 3)
        self.assertTrue((allocations.groupby("strategy")["ambulances"].sum() == 2).all())
        underserved = underserved_zones_before_after(evaluations)
        self.assertIn("average_response_time_improvement", underserved.columns)


if __name__ == "__main__":
    unittest.main()
