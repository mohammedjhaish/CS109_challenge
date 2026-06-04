"""
synthetic_bay_area_ems_data.py

Synthetic data generator for a CS 109 ambulance placement / EMS response-time project.

What it creates:
1. zones.csv
2. ambulance_bases.csv
3. calls.csv
4. distance_matrix.csv
5. model_inputs.json

The data is fake but Bay Area-shaped:
- zones are centered around real-ish Bay Area cities/neighborhoods
- EMS demand is generated using Poisson distributions
- call locations are sampled around zone centers
- travel time depends on haversine distance, time of day, traffic, and random noise

Run:
    python synthetic_bay_area_ems_data.py

Optional:
    python synthetic_bay_area_ems_data.py --days 30 --seed 42 --out data
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ----------------------------
# Geography helpers
# ----------------------------

def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles."""
    R = 3958.8  # Earth radius in miles
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    )
    return 2 * R * math.asin(math.sqrt(a))


def random_point_near(lat: float, lon: float, radius_miles: float) -> Tuple[float, float]:
    """
    Sample a random point near a center.
    This is approximate but good enough for simulation.
    """
    angle = random.uniform(0, 2 * math.pi)
    radius = radius_miles * math.sqrt(random.random())

    # Rough conversion
    dlat = radius / 69.0
    dlon = radius / (69.0 * math.cos(math.radians(lat)))

    return lat + dlat * math.cos(angle), lon + dlon * math.sin(angle)


# ----------------------------
# Synthetic zone data
# ----------------------------

def make_zones(seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)

    # Real-ish Bay Area centers. Populations are synthetic but plausible scale.
    raw_zones = [
        ("San Francisco", 37.7749, -122.4194, 808000, 0.95),
        ("Oakland", 37.8044, -122.2712, 440000, 1.10),
        ("Berkeley", 37.8715, -122.2730, 125000, 0.90),
        ("Richmond", 37.9358, -122.3477, 116000, 1.15),
        ("Hayward", 37.6688, -122.0808, 163000, 1.05),
        ("Fremont", 37.5485, -121.9886, 230000, 0.85),
        ("San Jose", 37.3382, -121.8863, 970000, 0.95),
        ("Santa Clara", 37.3541, -121.9552, 130000, 0.80),
        ("Sunnyvale", 37.3688, -122.0363, 155000, 0.78),
        ("Palo Alto", 37.4419, -122.1430, 68000, 0.70),
        ("Mountain View", 37.3861, -122.0839, 82000, 0.75),
        ("Redwood City", 37.4852, -122.2364, 86000, 0.82),
        ("San Mateo", 37.5630, -122.3255, 105000, 0.83),
        ("Daly City", 37.6879, -122.4702, 103000, 1.00),
        ("San Rafael", 37.9735, -122.5311, 61000, 0.85),
        ("Vallejo", 38.1041, -122.2566, 126000, 1.08),
        ("Concord", 37.9780, -122.0311, 125000, 0.92),
        ("Walnut Creek", 37.9101, -122.0652, 70000, 0.78),
        ("Livermore", 37.6819, -121.7680, 87000, 0.80),
        ("Antioch", 38.0049, -121.8058, 115000, 1.05),
    ]

    rows = []
    for idx, (name, lat, lon, pop, risk_mult) in enumerate(raw_zones):
        median_age = np.random.normal(38, 7)
        income = np.random.normal(105_000, 28_000)
        traffic_factor = np.random.uniform(0.85, 1.35)

        # Base EMS call rate: roughly calls per person per day.
        # This is synthetic. Real EMS call rates vary by region.
        daily_lambda = (pop / 1000) * 0.23 * risk_mult

        rows.append(
            {
                "zone_id": f"Z{idx:03d}",
                "zone_name": name,
                "center_lat": lat,
                "center_lon": lon,
                "population": int(pop),
                "median_age": round(max(22, median_age), 1),
                "median_income": int(max(35_000, income)),
                "risk_multiplier": round(risk_mult, 3),
                "traffic_factor": round(traffic_factor, 3),
                "base_daily_lambda": round(daily_lambda, 3),
                "zone_radius_miles": round(np.random.uniform(2.0, 6.5), 2),
            }
        )

    return pd.DataFrame(rows)


def make_ambulance_bases(zones: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)

    # Candidate base locations: mostly selected near major zones.
    base_zone_names = [
        "San Francisco",
        "Oakland",
        "Berkeley",
        "Hayward",
        "Fremont",
        "San Jose",
        "Palo Alto",
        "San Mateo",
        "San Rafael",
        "Vallejo",
        "Concord",
        "Livermore",
    ]

    rows = []
    for idx, zone_name in enumerate(base_zone_names):
        z = zones[zones["zone_name"] == zone_name].iloc[0]
        lat, lon = random_point_near(z.center_lat, z.center_lon, 1.2)

        # Give bigger cities more current ambulances.
        current_ambulances = max(1, int(round(z.population / 250_000)))
        if zone_name in {"San Francisco", "San Jose", "Oakland"}:
            current_ambulances += 1

        rows.append(
            {
                "base_id": f"B{idx:03d}",
                "base_name": f"{zone_name} EMS Base",
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "current_ambulances": current_ambulances,
                "candidate_base": True,
            }
        )

    return pd.DataFrame(rows)


# ----------------------------
# Demand and call simulation
# ----------------------------

def hourly_multiplier(hour: int) -> float:
    """Synthetic time-of-day effect."""
    if 0 <= hour <= 5:
        return 0.55
    if 6 <= hour <= 9:
        return 1.10
    if 10 <= hour <= 15:
        return 1.00
    if 16 <= hour <= 19:
        return 1.35
    return 1.05


def weekend_multiplier(day: int) -> float:
    """day 0 is Monday, 6 is Sunday."""
    return 1.12 if day in [5, 6] else 1.0


def simulate_calls(zones: pd.DataFrame, days: int, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)

    calls = []
    call_id = 0

    for day in range(days):
        day_of_week = day % 7

        for _, z in zones.iterrows():
            for hour in range(24):
                lam_hour = (
                    z.base_daily_lambda
                    * hourly_multiplier(hour)
                    * weekend_multiplier(day_of_week)
                    / 24.0
                )

                # Poisson number of calls for this zone-hour.
                num_calls = np.random.poisson(lam_hour)

                for _ in range(num_calls):
                    lat, lon = random_point_near(
                        z.center_lat, z.center_lon, z.zone_radius_miles
                    )

                    severity = np.random.choice(
                        ["low", "medium", "high"],
                        p=[0.45, 0.40, 0.15],
                    )

                    if severity == "low":
                        service_time = np.random.lognormal(mean=3.0, sigma=0.25)
                    elif severity == "medium":
                        service_time = np.random.lognormal(mean=3.35, sigma=0.30)
                    else:
                        service_time = np.random.lognormal(mean=3.75, sigma=0.35)

                    calls.append(
                        {
                            "call_id": f"C{call_id:06d}",
                            "day": day,
                            "day_of_week": day_of_week,
                            "hour": hour,
                            "zone_id": z.zone_id,
                            "zone_name": z.zone_name,
                            "lat": round(lat, 6),
                            "lon": round(lon, 6),
                            "severity": severity,
                            "estimated_service_time_min": round(float(service_time), 2),
                        }
                    )
                    call_id += 1

    return pd.DataFrame(calls)


# ----------------------------
# Distances and response times
# ----------------------------

def make_distance_matrix(zones: pd.DataFrame, bases: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, z in zones.iterrows():
        for _, b in bases.iterrows():
            dist = haversine_miles(z.center_lat, z.center_lon, b.lat, b.lon)

            # Road network is longer than straight-line distance.
            road_distance = dist * 1.28

            rows.append(
                {
                    "zone_id": z.zone_id,
                    "zone_name": z.zone_name,
                    "base_id": b.base_id,
                    "base_name": b.base_name,
                    "straight_line_miles": round(dist, 3),
                    "estimated_road_miles": round(road_distance, 3),
                }
            )

    return pd.DataFrame(rows)


def estimate_response_time_min(
    road_miles: float,
    hour: int,
    traffic_factor: float,
    severity: str,
) -> float:
    """
    Synthetic response time:
    travel time + dispatch delay + random noise.
    """
    rush_hour = hour in [7, 8, 9, 16, 17, 18, 19]
    base_speed_mph = 34 if rush_hour else 43

    # Emergency vehicles still face congestion, but less than normal cars.
    effective_speed = base_speed_mph / traffic_factor

    travel_min = (road_miles / effective_speed) * 60

    dispatch_delay = {
        "low": np.random.normal(2.2, 0.4),
        "medium": np.random.normal(1.6, 0.35),
        "high": np.random.normal(1.1, 0.25),
    }[severity]

    random_noise = np.random.lognormal(mean=0.0, sigma=0.18)

    return max(0.5, travel_min * random_noise + dispatch_delay)


def attach_nearest_base_and_response_times(
    calls: pd.DataFrame,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distance_matrix: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    np.random.seed(seed)

    z_lookup = zones.set_index("zone_id")
    dist_lookup = distance_matrix.copy()

    # Nearest base by estimated road miles.
    nearest = (
        dist_lookup.sort_values("estimated_road_miles")
        .groupby("zone_id")
        .first()
        .reset_index()
    )

    nearest = nearest[["zone_id", "base_id", "base_name", "estimated_road_miles"]]
    merged = calls.merge(nearest, on="zone_id", how="left")

    response_times = []
    for _, row in merged.iterrows():
        traffic_factor = z_lookup.loc[row.zone_id, "traffic_factor"]
        t = estimate_response_time_min(
            row.estimated_road_miles,
            row.hour,
            traffic_factor,
            row.severity,
        )
        response_times.append(round(float(t), 2))

    merged["nearest_base_response_time_min"] = response_times
    merged["response_over_8_min"] = merged["nearest_base_response_time_min"] > 8

    return merged


# ----------------------------
# JSON export for website
# ----------------------------

def make_model_inputs_json(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    calls_with_response: pd.DataFrame,
    distance_matrix: pd.DataFrame,
) -> Dict:
    zone_summaries = []

    for _, z in zones.iterrows():
        z_calls = calls_with_response[calls_with_response["zone_id"] == z.zone_id]
        if len(z_calls) == 0:
            avg_rt = None
            p_over_8 = None
            calls_per_day = 0
        else:
            avg_rt = round(float(z_calls["nearest_base_response_time_min"].mean()), 2)
            p_over_8 = round(float(z_calls["response_over_8_min"].mean()), 3)
            calls_per_day = round(float(len(z_calls) / (calls_with_response["day"].max() + 1)), 2)

        zone_summaries.append(
            {
                "zone_id": z.zone_id,
                "zone_name": z.zone_name,
                "center": [float(z.center_lat), float(z.center_lon)],
                "population": int(z.population),
                "predicted_calls_per_day": calls_per_day,
                "base_daily_lambda": float(z.base_daily_lambda),
                "current_avg_response_time_min": avg_rt,
                "current_p_over_8_min": p_over_8,
                "risk_multiplier": float(z.risk_multiplier),
                "traffic_factor": float(z.traffic_factor),
            }
        )

    bases_json = [
        {
            "base_id": b.base_id,
            "base_name": b.base_name,
            "location": [float(b.lat), float(b.lon)],
            "current_ambulances": int(b.current_ambulances),
        }
        for _, b in bases.iterrows()
    ]

    heatmap_points = [
        [
            float(z.center_lat),
            float(z.center_lon),
            float(z.base_daily_lambda),
        ]
        for _, z in zones.iterrows()
    ]

    return {
        "metadata": {
            "description": "Synthetic Bay Area EMS data for CS 109 ambulance optimization project.",
            "warning": "All data is synthetic and should not be used for real emergency planning.",
            "num_zones": int(len(zones)),
            "num_bases": int(len(bases)),
            "num_calls": int(len(calls_with_response)),
        },
        "zones": zone_summaries,
        "ambulance_bases": bases_json,
        "heatmap_points": heatmap_points,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30, help="Number of days to simulate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", type=str, default="synthetic_ems_data", help="Output folder.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating zones...")
    zones = make_zones(seed=args.seed)

    print("Generating ambulance bases...")
    bases = make_ambulance_bases(zones, seed=args.seed)

    print("Generating synthetic EMS calls...")
    calls = simulate_calls(zones, days=args.days, seed=args.seed)

    print("Computing distance matrix...")
    distance_matrix = make_distance_matrix(zones, bases)

    print("Adding nearest-base response times...")
    calls_with_response = attach_nearest_base_and_response_times(
        calls, zones, bases, distance_matrix, seed=args.seed
    )

    print("Exporting files...")
    zones.to_csv(out_dir / "zones.csv", index=False)
    bases.to_csv(out_dir / "ambulance_bases.csv", index=False)
    calls_with_response.to_csv(out_dir / "calls.csv", index=False)
    distance_matrix.to_csv(out_dir / "distance_matrix.csv", index=False)

    model_inputs = make_model_inputs_json(
        zones, bases, calls_with_response, distance_matrix
    )
    with open(out_dir / "model_inputs.json", "w") as f:
        json.dump(model_inputs, f, indent=2)

    print()
    print(f"Done. Wrote files to: {out_dir.resolve()}")
    print(f"Zones: {len(zones)}")
    print(f"Bases: {len(bases)}")
    print(f"Calls: {len(calls_with_response)}")
    print()
    print("Main files:")
    print(f"- {out_dir / 'zones.csv'}")
    print(f"- {out_dir / 'ambulance_bases.csv'}")
    print(f"- {out_dir / 'calls.csv'}")
    print(f"- {out_dir / 'distance_matrix.csv'}")
    print(f"- {out_dir / 'model_inputs.json'}")


if __name__ == "__main__":
    main()
