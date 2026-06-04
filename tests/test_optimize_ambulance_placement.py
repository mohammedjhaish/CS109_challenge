import unittest

import numpy as np
import pandas as pd

from optimize_ambulance_placement import (
    CallBatch,
    DataBundle,
    SimulationConfig,
    greedy_optimize,
    population_allocation,
    random_allocation,
    simulate_dispatch,
)


def make_bundle() -> DataBundle:
    zones = pd.DataFrame(
        [
            {
                "zone_id": "Z0",
                "zone_name": "Near Base Zero",
                "center_lat": 37.0,
                "center_lon": -122.0,
                "population": 1000,
                "risk_multiplier": 1.0,
                "traffic_factor": 1.0,
            },
            {
                "zone_id": "Z1",
                "zone_name": "Near Base One",
                "center_lat": 37.1,
                "center_lon": -122.1,
                "population": 3000,
                "risk_multiplier": 1.1,
                "traffic_factor": 1.0,
            },
        ]
    )
    bases = pd.DataFrame(
        [
            {
                "base_id": "B0",
                "base_name": "Base Zero",
                "lat": 37.0,
                "lon": -122.0,
                "current_ambulances": 1,
            },
            {
                "base_id": "B1",
                "base_name": "Base One",
                "lat": 37.1,
                "lon": -122.1,
                "current_ambulances": 1,
            },
        ]
    )
    distances = pd.DataFrame(
        [
            {"zone_id": "Z0", "base_id": "B0", "estimated_road_miles": 1.0},
            {"zone_id": "Z0", "base_id": "B1", "estimated_road_miles": 2.0},
            {"zone_id": "Z1", "base_id": "B0", "estimated_road_miles": 5.0},
            {"zone_id": "Z1", "base_id": "B1", "estimated_road_miles": 1.0},
        ]
    )
    return DataBundle(
        zones=zones,
        bases=bases,
        calls=pd.DataFrame(),
        distances=distances,
        road_miles=np.array([[1.0, 2.0], [5.0, 1.0]]),
        zone_ids=["Z0", "Z1"],
        base_ids=["B0", "B1"],
        zone_index={"Z0": 0, "Z1": 1},
        base_index={"B0": 0, "B1": 1},
    )


def make_batch(zone_indices: list[int], arrivals: list[float]) -> CallBatch:
    return CallBatch(
        call_ids=np.asarray([f"C{index}" for index in range(len(zone_indices))]),
        arrival_time_min=np.asarray(arrivals, dtype=float),
        zone_indices=np.asarray(zone_indices, dtype=int),
        service_time_min=np.full(len(zone_indices), 30.0),
        severities=np.full(len(zone_indices), "medium"),
    )


class AmbulancePlacementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = make_bundle()
        self.config = SimulationConfig(
            average_speed_mph=60.0,
            traffic_noise_sigma=0.0,
            dispatch_delay_mean_min=0.0,
            dispatch_delay_sd_min=0.0,
            rush_hour_multiplier=1.0,
            return_trip_fraction=0.0,
            missed_wait_threshold_min=30.0,
        )

    def test_dispatch_uses_next_closest_available_base(self) -> None:
        result = simulate_dispatch(
            self.bundle,
            allocation=np.array([1, 1]),
            call_batch=make_batch([0, 0], [0.0, 0.0]),
            config=self.config,
            rng=np.random.default_rng(1),
        )

        self.assertEqual(result.responses["ambulance_base_used"].tolist(), ["B0", "B1"])
        self.assertEqual(result.responses["response_time_min"].tolist(), [1.0, 2.0])
        self.assertEqual(result.metrics["queued_calls"], 0)

    def test_whole_fleet_overload_creates_queue_and_missed_demand(self) -> None:
        result = simulate_dispatch(
            self.bundle,
            allocation=np.array([1, 1]),
            call_batch=make_batch([0, 0, 0], [0.0, 0.0, 0.0]),
            config=self.config,
            rng=np.random.default_rng(1),
        )

        self.assertEqual(result.metrics["queued_calls"], 1)
        self.assertEqual(result.metrics["max_queue_length"], 1)
        self.assertEqual(result.metrics["missed_demand"], 1)
        self.assertGreater(result.responses.iloc[2]["response_time_min"], 30.0)

    def test_allocators_preserve_total_fleet_size(self) -> None:
        population = population_allocation(self.bundle, total_ambulances=7)
        random = random_allocation(2, total_ambulances=7, rng=np.random.default_rng(2))

        self.assertEqual(int(population.sum()), 7)
        self.assertEqual(int(random.sum()), 7)
        self.assertTrue(np.all(population >= 0))
        self.assertTrue(np.all(random >= 0))

    def test_greedy_prefers_the_closest_base(self) -> None:
        allocation, history = greedy_optimize(
            self.bundle,
            total_ambulances=1,
            calls=make_batch([0], [0.0]),
            config=self.config,
            seed=5,
        )

        self.assertEqual(allocation.tolist(), [1, 0])
        self.assertEqual(history.iloc[0]["base_id_added"], "B0")


if __name__ == "__main__":
    unittest.main()
