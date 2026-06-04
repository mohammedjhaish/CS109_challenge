"""Bay Area EMS demand simulation, greedy placement, and frontend JSON export.

The backend accepts zone and candidate-base CSV files, predicts daily demand,
draws hourly Gamma-Poisson call counts, simulates busy ambulance dispatch,
optimizes K ambulances with capacity and cost constraints, and writes static
JSON artifacts for the React dashboard.

The generated data is synthetic and must not be used for real emergency
planning.
"""
from __future__ import annotations
import heapq
import os
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import argparse
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
import requests
try:
    # SciPy gives a better small-sample confidence interval via Student-t.
    from scipy import stats as scipy_stats  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    scipy_stats = None
from statistics import NormalDist


DEFAULT_NOMINATIM_URL = "https://nominatim.openstreetmap.org"
DEFAULT_GEOCODER_USER_AGENT = "cs109-ambulance-placement-dashboard/1.0"
BAY_AREA_LAT_RANGE = (36.8, 38.8)
BAY_AREA_LON_RANGE = (-123.6, -121.0)
MAX_EXHAUSTIVE_REFINEMENT_BASES = 120


@dataclass(frozen=True)
class BackendConfig:
    """Parameters for demand, travel-time uncertainty, and dispatch."""

    base_calls_per_1000_daily: float = 0.055
    road_distance_multiplier: float = 1.18
    average_speed_mph: float = 44.0
    rush_hour_speed_multiplier: float = 0.78
    traffic_noise_sigma: float = 0.22
    dispatch_delay_mean_minutes: float = 0.95
    dispatch_delay_sd_minutes: float = 0.28
    service_time_mean_minutes: float = 32.0
    service_time_sigma: float = 0.34
    return_trip_multiplier: float = 0.75
    no_available_penalty_minutes: float = 1.25
    response_threshold_minutes: float = 8.0
    horizon_minutes: float = 24.0 * 60.0
    gamma_poisson_shape: float = 14.0
    surge_probability_daily: float = 0.10
    surge_duration_hours: int = 4
    surge_multiplier_mean: float = 1.65
    surge_multiplier_sigma: float = 0.20


@dataclass
class AllocationEvaluation:
    """Repeated simulation results for one ambulance allocation."""

    summary: dict[str, float | int]
    replication_metrics: pd.DataFrame
    response_records: pd.DataFrame
    zone_metrics: pd.DataFrame


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _bay_area_coordinate_mask(frame: pd.DataFrame, *, lat_col: str, lon_col: str) -> pd.Series:
    lat = pd.to_numeric(frame[lat_col], errors="coerce")
    lon = pd.to_numeric(frame[lon_col], errors="coerce")
    return lat.between(*BAY_AREA_LAT_RANGE) & lon.between(*BAY_AREA_LON_RANGE)


def _clean_zone_name(value: object) -> str:
    return str(value or "").strip().lower()


def _is_pseudo_candidate_zone(zone_name: object) -> bool:
    """Return True for zone labels that are not actionable station siting areas."""

    name = _clean_zone_name(zone_name)
    if not name or name == "nan":
        return True
    if re.search(r"(^|:\s*)station\s+\d+(\.\d+)?\b", name):
        return True
    if re.search(r"(^|:\s*)(admin|misc|mutai|unknown|unmapped|grid)\b", name):
        return True
    return False


def _is_plausible_candidate_coordinate(zone_name: object, lat: float, lon: float) -> bool:
    """Conservative coordinate sanity check for proposed new stations.

    The dashboard uses public incident centroids and synthetic square zones, not
    official parcels. This filter keeps candidate stations out of obvious Bay
    water pockets while still allowing real island demand areas like Treasure
    Island.
    """

    if not (
        BAY_AREA_LAT_RANGE[0] <= float(lat) <= BAY_AREA_LAT_RANGE[1]
        and BAY_AREA_LON_RANGE[0] <= float(lon) <= BAY_AREA_LON_RANGE[1]
    ):
        return False

    name = _clean_zone_name(zone_name)
    is_sf = name.startswith("san francisco:")
    is_treasure_island = "treasure island" in name
    if is_sf and not is_treasure_island:
        # Southeast/east SF shoreline guard: these coordinates are in the bay,
        # not on a plausible land parcel for a new EMS station.
        if 37.68 <= float(lat) <= 37.77 and float(lon) > -122.36:
            return False
        if 37.77 < float(lat) <= 37.82 and float(lon) > -122.37:
            return False
    return True


def load_inputs(
    zones_path: str | Path = "synthetic_ems_data/zones.csv",
    bases_path: str | Path = "synthetic_ems_data/ambulance_bases.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and normalize Bay Area zones and candidate ambulance bases."""

    zones = pd.read_csv(zones_path)
    bases = pd.read_csv(bases_path)
    _require_columns(zones, {"zone_id", "population"}, "zones")
    _require_columns(bases, {"base_id"}, "bases")

    zones = zones.copy()
    bases = bases.copy()
    rename_zone_columns = {
        "name": "zone_name",
        "lat": "center_lat",
        "lon": "center_lon",
        "income": "median_income",
        "risk_index": "risk_multiplier",
    }
    zones = zones.rename(
        columns={
            old: new
            for old, new in rename_zone_columns.items()
            if old in zones and new not in zones
        }
    )
    bases = bases.rename(
        columns={
            old: new
            for old, new in {"name": "base_name", "center_lat": "lat", "center_lon": "lon"}.items()
            if old in bases and new not in bases
        }
    )
    _require_columns(zones, {"zone_name", "center_lat", "center_lon"}, "zones")
    _require_columns(bases, {"base_name", "lat", "lon"}, "bases")

    zone_defaults: dict[str, float] = {
        "median_age": 38.0,
        "median_income": 95_000.0,
        "risk_multiplier": 1.0,
        "traffic_factor": 1.0,
        "zone_radius_miles": 2.8,
    }
    base_defaults: dict[str, float] = {
        "current_ambulances": 1.0,
        "unit_capacity": 10.0,
        "staff_on_duty_estimate": 2.0,
        "annual_cost_per_ambulance_usd": 1_200_000.0,
        "annual_operating_cost_usd": 0.0,
        "unit_cost_penalty": 0.0,
        "fixed_open_cost_penalty": 0.0,
    }
    for column, default in zone_defaults.items():
        if column not in zones:
            zones[column] = default
    for column, default in base_defaults.items():
        if column not in bases:
            bases[column] = default

    numeric_zone_columns = [
        "center_lat",
        "center_lon",
        "population",
        "median_age",
        "median_income",
        "risk_multiplier",
        "traffic_factor",
        "zone_radius_miles",
    ]
    numeric_base_columns = [
        "lat",
        "lon",
        "current_ambulances",
        "unit_capacity",
        "staff_on_duty_estimate",
        "annual_cost_per_ambulance_usd",
        "annual_operating_cost_usd",
        "unit_cost_penalty",
        "fixed_open_cost_penalty",
    ]
    zones[numeric_zone_columns] = zones[numeric_zone_columns].apply(pd.to_numeric)
    bases[numeric_base_columns] = bases[numeric_base_columns].apply(pd.to_numeric)
    if (zones["population"] <= 0).any():
        raise ValueError("Zone populations must be positive.")
    if zones[["center_lat", "center_lon"]].isna().any().any():
        raise ValueError("Every zone needs a latitude/longitude center.")
    if bases[["lat", "lon"]].isna().any().any():
        raise ValueError("Every candidate base needs latitude and longitude.")
    if (bases["unit_capacity"] <= 0).any():
        raise ValueError("Every candidate base needs a positive unit_capacity.")
    return zones, bases


DEFAULT_HOURLY_DEMAND_WEIGHTS = np.asarray(
    [
        0.026,
        0.022,
        0.019,
        0.017,
        0.017,
        0.020,
        0.027,
        0.036,
        0.043,
        0.047,
        0.050,
        0.052,
        0.054,
        0.055,
        0.056,
        0.056,
        0.055,
        0.055,
        0.054,
        0.052,
        0.049,
        0.044,
        0.038,
        0.031,
    ],
    dtype=float,
)
DEFAULT_HOURLY_DEMAND_WEIGHTS /= DEFAULT_HOURLY_DEMAND_WEIGHTS.sum()


def _hourly_weight_columns() -> list[str]:
    return [f"hourly_weight_{hour:02d}" for hour in range(24)]


def _normalized_hourly_weights(zones: pd.DataFrame) -> np.ndarray:
    """Return one normalized 24-hour demand profile per zone."""

    columns = _hourly_weight_columns()
    if not set(columns).issubset(zones.columns):
        return np.tile(DEFAULT_HOURLY_DEMAND_WEIGHTS, (len(zones), 1))
    values = zones[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    values = np.clip(np.nan_to_num(values, nan=0.0), 0.0, None)
    totals = values.sum(axis=1, keepdims=True)
    missing = np.isclose(totals[:, 0], 0.0)
    if missing.any():
        values[missing] = DEFAULT_HOURLY_DEMAND_WEIGHTS
        totals = values.sum(axis=1, keepdims=True)
    return values / totals


def predict_zone_demand(zones: pd.DataFrame, config: BackendConfig) -> pd.DataFrame:
    """Predict each zone's daily mean demand and preserve hourly profiles."""

    predicted = zones.copy()
    age_factor = np.clip(
        1.0 + 0.018 * (predicted["median_age"] - predicted["median_age"].median()),
        0.78,
        1.32,
    )
    income_factor = np.clip(
        1.0
        + 0.16
        * (
            predicted["median_income"].median()
            / predicted["median_income"].clip(lower=25_000.0)
            - 1.0
        ),
        0.84,
        1.28,
    )
    predicted["age_factor"] = age_factor
    predicted["income_vulnerability_factor"] = income_factor
    predicted["predicted_lambda"] = (
        predicted["population"]
        / 1_000.0
        * config.base_calls_per_1000_daily
        * predicted["risk_multiplier"]
        * age_factor
        * income_factor
    ).clip(lower=0.05)
    hourly_weights = _normalized_hourly_weights(predicted)
    for hour, column in enumerate(_hourly_weight_columns()):
        predicted[column] = hourly_weights[:, hour]
    if "demand_dispersion_shape" not in predicted:
        predicted["demand_dispersion_shape"] = float(config.gamma_poisson_shape)
    predicted["demand_dispersion_shape"] = (
        pd.to_numeric(predicted["demand_dispersion_shape"], errors="coerce")
        .fillna(float(config.gamma_poisson_shape))
        .clip(lower=0.2)
    )
    return predicted


def generate_new_station_candidates(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    *,
    count: int,
) -> pd.DataFrame:
    """Generate candidate station locations from the highest-demand zones.

    This is primarily intended for San Francisco-only real demand grids, where
    each zone represents a demand cell derived from call coordinates.
    """

    if count <= 0:
        return bases
    _require_columns(zones, {"zone_id", "center_lat", "center_lon", "predicted_lambda"}, "zones")
    bases = bases.copy()
    if "is_new_station" not in bases.columns:
        bases["is_new_station"] = False

    in_bay_area = _bay_area_coordinate_mask(zones, lat_col="center_lat", lon_col="center_lon")
    actionable_zone = ~zones["zone_name"].apply(_is_pseudo_candidate_zone)
    plausible_land = zones.apply(
        lambda zone: _is_plausible_candidate_coordinate(
            zone.get("zone_name", ""),
            float(zone.get("center_lat", np.nan)),
            float(zone.get("center_lon", np.nan)),
        ),
        axis=1,
    )
    source_mask = in_bay_area & actionable_zone & plausible_land
    skipped = int((~source_mask).sum())
    if skipped:
        print(
            "[candidate stations] Skipping "
            f"{skipped} non-actionable, non-land, or out-of-bounds zone(s) "
            "when generating new stations.",
            file=sys.stderr,
        )
    candidate_source_zones = zones.loc[source_mask].copy()
    if candidate_source_zones.empty:
        raise ValueError(
            "No valid land-based zone centroids are available for new station generation."
        )

    existing_ids = set(bases["base_id"].astype(str))
    ranked_zones = candidate_source_zones.sort_values(
        "predicted_lambda", ascending=False
    ).reset_index(drop=True)
    if ranked_zones.empty:
        return bases
    candidates: list[dict[str, object]] = []
    suffix = 0
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    max_attempts = max(int(count) * 6, len(ranked_zones) * 3)
    candidate_number = 0
    attempts = 0
    while len(candidates) < int(count) and attempts < max_attempts:
        attempts += 1
        zone = ranked_zones.iloc[candidate_number % len(ranked_zones)]
        ring = candidate_number // len(ranked_zones)
        candidate_number += 1
        offset_miles = 0.0 if ring == 0 else min(0.75, 0.16 + 0.08 * ring)
        angle = candidate_number * golden_angle
        lat = float(zone.center_lat) + (offset_miles * math.sin(angle)) / 69.0
        lon = float(zone.center_lon) + (
            (offset_miles * math.cos(angle))
            / (69.0 * max(0.2, math.cos(math.radians(float(zone.center_lat)))))
        )
        if not _is_plausible_candidate_coordinate(zone.zone_name, lat, lon):
            continue
        while True:
            base_id = f"N{suffix:03d}"
            suffix += 1
            if base_id not in existing_ids:
                existing_ids.add(base_id)
                break
        candidates.append(
            {
                "base_id": base_id,
                "base_name": (
                    f"Candidate Station ({zone.zone_name})"
                    if ring == 0
                    else f"Candidate Station ({zone.zone_name}) #{ring + 1}"
                ),
                "lat": lat,
                "lon": lon,
                "current_ambulances": 0.0,
                "unit_capacity": 6.0,
                "staff_on_duty_estimate": 0.0,
                "annual_cost_per_ambulance_usd": 1_200_000.0,
                "annual_operating_cost_usd": 0.0,
                "unit_cost_penalty": 0.0,
                "fixed_open_cost_penalty": 0.0,
                "is_new_station": True,
                "staffing_source": "new-station scenario assumption",
                "capacity_source": "new-station scenario assumption",
                "cost_source": "new-station scenario assumption",
            }
        )
    if not candidates:
        return bases
    return pd.concat([bases, pd.DataFrame(candidates)], ignore_index=True)


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance between two latitude/longitude points."""

    radius_miles = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    value = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * radius_miles * math.asin(math.sqrt(value))


def make_distance_matrix(
    zones: pd.DataFrame, bases: pd.DataFrame, config: BackendConfig
) -> pd.DataFrame:
    """Precompute estimated road distance from every candidate base to every zone."""

    rows: list[dict[str, float | str]] = []
    for zone in zones.itertuples(index=False):
        for base in bases.itertuples(index=False):
            straight_line = haversine_miles(
                float(base.lat),
                float(base.lon),
                float(zone.center_lat),
                float(zone.center_lon),
            )
            rows.append(
                {
                    "zone_id": zone.zone_id,
                    "base_id": base.base_id,
                    "straight_line_miles": straight_line,
                    "road_miles": straight_line * config.road_distance_multiplier,
                }
            )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class DispatchCache:
    """Precomputed lookups needed during dispatch simulation."""

    zone_ids: np.ndarray
    base_ids: np.ndarray
    zone_index: pd.Index
    road_miles: np.ndarray
    traffic_factor_by_zone: np.ndarray
    rush_multipliers: np.ndarray


def build_dispatch_cache(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distances: pd.DataFrame,
    config: BackendConfig,
) -> DispatchCache:
    _require_columns(zones, {"zone_id", "traffic_factor"}, "zones")
    _require_columns(bases, {"base_id"}, "bases")
    _require_columns(distances, {"zone_id", "base_id", "road_miles"}, "distances")

    zone_ids = zones["zone_id"].to_numpy(dtype=object)
    base_ids = bases["base_id"].to_numpy(dtype=object)
    zone_index = pd.Index(zone_ids)

    # Dense matrix [zone, base] of road miles.
    table = distances.pivot(index="zone_id", columns="base_id", values="road_miles")
    table = table.reindex(index=zone_ids, columns=base_ids)
    road_miles = table.to_numpy(dtype=float)
    road_miles = np.nan_to_num(road_miles, nan=np.inf, posinf=np.inf, neginf=np.inf)

    traffic_factor = zones["traffic_factor"].to_numpy(dtype=float)
    traffic_factor = np.nan_to_num(traffic_factor, nan=1.0, posinf=1.0, neginf=1.0)

    rush_multipliers = np.ones(24, dtype=float)
    rush_hours = [7, 8, 9, 16, 17, 18, 19]
    rush_multipliers[rush_hours] = float(config.rush_hour_speed_multiplier)

    return DispatchCache(
        zone_ids=zone_ids,
        base_ids=base_ids,
        zone_index=zone_index,
        road_miles=road_miles,
        traffic_factor_by_zone=traffic_factor,
        rush_multipliers=rush_multipliers,
    )


def simulate_calls(
    zones: pd.DataFrame,
    rng: np.random.Generator,
    config: BackendConfig | None = None,
    horizon_minutes: float = 24.0 * 60.0,
) -> pd.DataFrame:
    """Draw hourly Gamma-Poisson calls with optional shared regional surges.

    Conditional on the latent Gamma rate, counts are Poisson. Marginally, each
    zone-hour count follows a negative binomial distribution. This captures
    overdispersion while keeping the latent-rate uncertainty interpretable.
    """

    _require_columns(zones, {"zone_id", "predicted_lambda"}, "zones")
    config = config or BackendConfig(horizon_minutes=horizon_minutes)
    lambdas = zones["predicted_lambda"].to_numpy(dtype=float)
    lambdas = np.clip(lambdas, 0.0, None)
    total_lambda = float(np.nansum(lambdas))
    columns = [
        "call_id",
        "arrival_time",
        "hour_of_day",
        "zone_id",
        "latent_hourly_lambda",
        "regional_surge_multiplier",
        "surge_scenario",
    ]
    if not np.isfinite(total_lambda) or total_lambda <= 0.0:
        return pd.DataFrame(columns=columns)

    hourly_weights = _normalized_hourly_weights(zones)
    if "demand_dispersion_shape" in zones:
        shapes = (
            pd.to_numeric(zones["demand_dispersion_shape"], errors="coerce")
            .fillna(float(config.gamma_poisson_shape))
            .clip(lower=0.2)
            .to_numpy(dtype=float)
        )
    else:
        shapes = np.full(len(zones), float(config.gamma_poisson_shape), dtype=float)

    n_hours = max(1, int(math.ceil(float(horizon_minutes) / 60.0)))
    surge_active = bool(rng.random() < float(config.surge_probability_daily))
    surge_start = int(rng.integers(0, max(1, n_hours))) if surge_active else -1
    surge_end = min(n_hours, surge_start + max(1, int(config.surge_duration_hours)))
    surge_mu = (
        math.log(max(float(config.surge_multiplier_mean), 1.0))
        - float(config.surge_multiplier_sigma) ** 2 / 2.0
    )
    surge_multiplier = (
        float(rng.lognormal(mean=surge_mu, sigma=float(config.surge_multiplier_sigma)))
        if surge_active
        else 1.0
    )
    records: list[dict[str, object]] = []
    zone_ids = zones["zone_id"].to_numpy(dtype=object)
    for sequential_hour in range(n_hours):
        hour = sequential_hour % 24
        hour_start = sequential_hour * 60.0
        hour_end = min(float(horizon_minutes), hour_start + 60.0)
        fraction = max(0.0, (hour_end - hour_start) / 60.0)
        regional_multiplier = (
            surge_multiplier
            if surge_active and surge_start <= sequential_hour < surge_end
            else 1.0
        )
        expected_rates = lambdas * hourly_weights[:, hour] * fraction * regional_multiplier
        latent_rates = rng.gamma(shape=shapes, scale=np.divide(expected_rates, shapes))
        counts = rng.poisson(latent_rates)
        for zone_index, count in enumerate(counts):
            for arrival in rng.uniform(hour_start, hour_end, size=int(count)):
                records.append(
                    {
                        "arrival_time": float(arrival),
                        "hour_of_day": int(hour),
                        "zone_id": zone_ids[zone_index],
                        "latent_hourly_lambda": float(latent_rates[zone_index]),
                        "regional_surge_multiplier": float(regional_multiplier),
                        "surge_scenario": bool(regional_multiplier > 1.0),
                    }
                )
    if not records:
        return pd.DataFrame(columns=columns)
    records.sort(key=lambda row: float(row["arrival_time"]))
    for call_id, row in enumerate(records, start=1):
        row["call_id"] = call_id
    return pd.DataFrame(records, columns=columns)


def normalize_allocation(
    allocation: Mapping[str, int] | pd.Series, bases: pd.DataFrame
) -> pd.Series:
    """Return nonnegative integer ambulance counts indexed by candidate base."""

    if isinstance(allocation, pd.Series):
        normalized = allocation.reindex(bases["base_id"], fill_value=0)
    else:
        normalized = pd.Series(allocation, dtype=int).reindex(
            bases["base_id"], fill_value=0
        )
    normalized = normalized.astype(int)
    if (normalized < 0).any():
        raise ValueError("Ambulance counts cannot be negative.")
    return normalized


def apportion_integer_counts(weights: pd.Series, total: int) -> pd.Series:
    """Allocate an integer total proportionally with largest remainders."""

    if total <= 0:
        raise ValueError("The ambulance total K must be positive.")
    weights = weights.astype(float).clip(lower=0.0)
    if np.isclose(float(weights.sum()), 0.0):
        weights = pd.Series(1.0, index=weights.index)
    raw = total * weights / weights.sum()
    counts = np.floor(raw).astype(int)
    remaining = total - int(counts.sum())
    order = (raw - counts).sort_values(ascending=False).index
    counts.loc[order[:remaining]] += 1
    return counts.astype(int)


def make_current_allocation(
    bases: pd.DataFrame,
    k_ambulances: int,
    *,
    max_ambulances_per_base: int = 10,
) -> pd.Series:
    """Scale the modeled baseline deployment pattern to K without exceeding capacities."""

    weights = pd.Series(
        bases["current_ambulances"].to_numpy(dtype=float),
        index=bases["base_id"],
    )
    capacities = pd.Series(
        base_capacity_limits(bases, max_ambulances_per_base),
        index=bases["base_id"],
        dtype=int,
    )
    if k_ambulances > int(capacities.sum()):
        raise ValueError(
            f"K={k_ambulances} exceeds combined station capacity={int(capacities.sum())}."
        )
    weights = weights.clip(lower=0.0)
    if np.isclose(float(weights.sum()), 0.0):
        weights[:] = 1.0
    allocation = pd.Series(0, index=weights.index, dtype=int)
    # D'Hondt-style proportional apportionment with station-specific ceilings.
    for _ in range(k_ambulances):
        eligible = allocation < capacities
        scores = (weights / (allocation + 1)).where(eligible, -np.inf)
        allocation.loc[scores.idxmax()] += 1
    allocation.name = "ambulances"
    return allocation


def station_cost_penalty(
    allocation: pd.Series,
    bases: pd.DataFrame,
    fixed_cost: float,
) -> float:
    normalized = allocation.reindex(bases["base_id"], fill_value=0).astype(float)
    if "unit_cost_penalty" in bases:
        unit_costs = pd.to_numeric(bases["unit_cost_penalty"], errors="coerce").fillna(0.0)
        variable_cost = float(np.dot(normalized.to_numpy(), unit_costs.to_numpy()))
    else:
        variable_cost = 0.0

    fixed_penalties = (
        pd.to_numeric(bases["fixed_open_cost_penalty"], errors="coerce").fillna(0.0)
        if "fixed_open_cost_penalty" in bases
        else pd.Series(0.0, index=bases.index)
    )
    is_new_station = (
        bases["is_new_station"].astype(bool)
        if "is_new_station" in bases
        else pd.Series(False, index=bases.index)
    )
    if fixed_cost > 0.0:
        fixed_penalties = fixed_penalties.where(~is_new_station, float(fixed_cost))
    opened = normalized.to_numpy() > 0
    opened_cost = float(fixed_penalties.to_numpy()[opened].sum())
    return variable_cost + opened_cost


def base_capacity_limits(bases: pd.DataFrame, max_ambulances_per_base: int) -> np.ndarray:
    """Return station-specific limits bounded by the global planning ceiling."""

    if max_ambulances_per_base <= 0:
        raise ValueError("max_ambulances_per_base must be positive.")
    if "unit_capacity" in bases:
        capacities = (
            pd.to_numeric(bases["unit_capacity"], errors="coerce")
            .fillna(float(max_ambulances_per_base))
            .clip(lower=1.0)
            .astype(int)
            .to_numpy()
        )
    else:
        capacities = np.full(len(bases), int(max_ambulances_per_base), dtype=int)
    return np.minimum(capacities, int(max_ambulances_per_base))


def allocation_objective(
    summary: Mapping[str, float | int],
    *,
    station_cost: float,
) -> float:
    avg = float(summary["average_response_time"])
    p_over_8 = float(summary["probability_over_8"])
    return avg + 12.0 * p_over_8 + float(station_cost)


def _expand_ambulances(allocation: pd.Series, bases: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for base in bases.itertuples(index=False):
        for number in range(int(allocation.loc[base.base_id])):
            rows.append(
                {
                    "ambulance_id": f"{base.base_id}-A{number + 1:02d}",
                    "base_id": base.base_id,
                    "base_name": base.base_name,
                    "base_lat": float(base.lat),
                    "base_lon": float(base.lon),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["ambulance_id", "base_id", "base_name", "base_lat", "base_lon"],
    )


def dispatch_calls(
    calls: pd.DataFrame,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distances: pd.DataFrame,
    allocation: Mapping[str, int] | pd.Series,
    config: BackendConfig,
    rng: np.random.Generator,
    *,
    dispatch_cache: DispatchCache | None = None,
) -> pd.DataFrame:
    """Dispatch the nearest available ambulance and calculate response times."""

    columns = [
        *calls.columns,
        "ambulance_id",
        "base_id",
        "dispatch_type",
        "wait_time",
        "travel_time",
        "response_time",
    ]
    if calls.empty:
        return pd.DataFrame(columns=columns)
    normalized = normalize_allocation(allocation, bases)
    if dispatch_cache is None:
        dispatch_cache = build_dispatch_cache(zones, bases, distances, config)

    base_counts = normalized.to_numpy(dtype=int)
    if np.sum(base_counts) <= 0:
        raise ValueError("At least one ambulance is needed to dispatch calls.")

    # Materialize ambulance IDs for record-keeping (K is small, so this is cheap).
    ambulances = _expand_ambulances(normalized, bases)
    ambulance_ids = ambulances["ambulance_id"].astype(str).to_numpy()
    ambulance_base_ids = ambulances["base_id"].to_numpy(dtype=object)

    n_bases = int(len(dispatch_cache.base_ids))
    base_id_to_index = {base_id: idx for idx, base_id in enumerate(dispatch_cache.base_ids)}
    base_heaps: list[list[tuple[float, int]]] = [[] for _ in range(n_bases)]
    for amb_idx, base_id in enumerate(ambulance_base_ids):
        base_index = base_id_to_index.get(base_id)
        if base_index is None:
            continue
        base_heaps[base_index].append((0.0, amb_idx))
    for heap in base_heaps:
        if heap:
            heapq.heapify(heap)

    next_available_by_base = np.full(n_bases, np.inf, dtype=float)
    for base_index, heap in enumerate(base_heaps):
        if heap:
            next_available_by_base[base_index] = float(heap[0][0])

    zone_indices = dispatch_cache.zone_index.get_indexer(calls["zone_id"].to_numpy(dtype=object))
    if (zone_indices < 0).any():
        missing = calls.loc[zone_indices < 0, "zone_id"].astype(str).unique().tolist()
        raise ValueError(f"Calls reference unknown zone_id values: {missing[:8]}")

    arrival_times = calls["arrival_time"].to_numpy(dtype=float)
    hours = calls["hour_of_day"].to_numpy(dtype=int)
    service_mu = math.log(config.service_time_mean_minutes) - config.service_time_sigma**2 / 2.0

    n_calls = int(len(calls))
    chosen_ambulance = np.empty(n_calls, dtype=int)
    chosen_base = np.empty(n_calls, dtype=int)
    wait_times = np.empty(n_calls, dtype=float)
    travel_times = np.empty(n_calls, dtype=float)
    response_times = np.empty(n_calls, dtype=float)
    dispatch_types: list[str] = []

    for idx in range(n_calls):
        zone_idx = int(zone_indices[idx])
        arrival = float(arrival_times[idx])
        hour = int(hours[idx])
        rush_multiplier = float(dispatch_cache.rush_multipliers[min(max(hour, 0), 23)])
        traffic_factor = float(dispatch_cache.traffic_factor_by_zone[zone_idx])

        road_miles_row = dispatch_cache.road_miles[zone_idx]
        base_travel = (
            road_miles_row / (config.average_speed_mph * rush_multiplier) * 60.0 * traffic_factor
        )
        travel_time_by_base = (
            base_travel
            * rng.lognormal(mean=0.0, sigma=config.traffic_noise_sigma, size=n_bases)
            + np.maximum(
                rng.normal(
                    config.dispatch_delay_mean_minutes,
                    config.dispatch_delay_sd_minutes,
                    size=n_bases,
                ),
                0.3,
            )
        )

        wait_by_base = np.maximum(next_available_by_base - arrival, 0.0)
        available_mask = wait_by_base == 0.0
        if available_mask.any():
            base_idx = int(np.argmin(np.where(available_mask, travel_time_by_base, np.inf)))
            penalty = 0.0
        else:
            base_idx = int(np.argmin(wait_by_base + travel_time_by_base))
            penalty = float(config.no_available_penalty_minutes)

        heap = base_heaps[base_idx]
        if not heap:
            raise RuntimeError(
                "Dispatch heap is empty for a selected base. "
                "This usually indicates an allocation mismatch."
            )
        available_time, amb_idx = heapq.heappop(heap)
        wait = float(max(available_time - arrival, 0.0))
        dispatch_type = "available" if wait <= 1e-12 else "queued"
        travel = float(travel_time_by_base[base_idx])
        response = wait + travel + float(penalty)

        service_time = float(rng.lognormal(mean=service_mu, sigma=config.service_time_sigma))
        new_available_time = (
            arrival
            + response
            + service_time
            + config.return_trip_multiplier * float(base_travel[base_idx])
        )
        heapq.heappush(heap, (new_available_time, int(amb_idx)))
        next_available_by_base[base_idx] = float(heap[0][0])

        chosen_ambulance[idx] = int(amb_idx)
        chosen_base[idx] = base_idx
        wait_times[idx] = wait
        travel_times[idx] = travel
        response_times[idx] = response
        dispatch_types.append(dispatch_type)

    result = calls.copy()
    result["ambulance_id"] = ambulance_ids[chosen_ambulance]
    result["base_id"] = dispatch_cache.base_ids[chosen_base]
    result["dispatch_type"] = dispatch_types
    result["wait_time"] = wait_times
    result["travel_time"] = travel_times
    result["response_time"] = response_times
    return result.loc[:, columns]


def dispatch_response_times(
    calls: pd.DataFrame,
    bases: pd.DataFrame,
    allocation: Mapping[str, int] | pd.Series,
    config: BackendConfig,
    rng: np.random.Generator,
    *,
    dispatch_cache: DispatchCache,
) -> np.ndarray:
    """Faster dispatch simulation that returns only response-time samples."""

    if calls.empty:
        return np.asarray([], dtype=float)
    normalized = normalize_allocation(allocation, bases)
    base_counts = normalized.to_numpy(dtype=int)
    if np.sum(base_counts) <= 0:
        raise ValueError("At least one ambulance is needed to dispatch calls.")

    n_bases = int(len(dispatch_cache.base_ids))
    base_heaps: list[list[float]] = [[] for _ in range(n_bases)]
    for base_idx, count in enumerate(base_counts):
        if int(count) <= 0:
            continue
        base_heaps[base_idx] = [0.0] * int(count)
        heapq.heapify(base_heaps[base_idx])

    next_available_by_base = np.array(
        [heap[0] if heap else np.inf for heap in base_heaps],
        dtype=float,
    )

    zone_indices = dispatch_cache.zone_index.get_indexer(calls["zone_id"].to_numpy(dtype=object))
    if (zone_indices < 0).any():
        missing = calls.loc[zone_indices < 0, "zone_id"].astype(str).unique().tolist()
        raise ValueError(f"Calls reference unknown zone_id values: {missing[:8]}")

    arrival_times = calls["arrival_time"].to_numpy(dtype=float)
    hours = calls["hour_of_day"].to_numpy(dtype=int)
    service_mu = math.log(config.service_time_mean_minutes) - config.service_time_sigma**2 / 2.0

    n_calls = int(len(calls))
    response_times = np.empty(n_calls, dtype=float)

    for idx in range(n_calls):
        zone_idx = int(zone_indices[idx])
        arrival = float(arrival_times[idx])
        hour = int(hours[idx])
        rush_multiplier = float(dispatch_cache.rush_multipliers[min(max(hour, 0), 23)])
        traffic_factor = float(dispatch_cache.traffic_factor_by_zone[zone_idx])

        road_miles_row = dispatch_cache.road_miles[zone_idx]
        base_travel = (
            road_miles_row / (config.average_speed_mph * rush_multiplier) * 60.0 * traffic_factor
        )
        travel_time_by_base = (
            base_travel
            * rng.lognormal(mean=0.0, sigma=config.traffic_noise_sigma, size=n_bases)
            + np.maximum(
                rng.normal(
                    config.dispatch_delay_mean_minutes,
                    config.dispatch_delay_sd_minutes,
                    size=n_bases,
                ),
                0.3,
            )
        )

        wait_by_base = np.maximum(next_available_by_base - arrival, 0.0)
        available_mask = wait_by_base == 0.0
        if available_mask.any():
            base_idx = int(np.argmin(np.where(available_mask, travel_time_by_base, np.inf)))
            penalty = 0.0
        else:
            base_idx = int(np.argmin(wait_by_base + travel_time_by_base))
            penalty = float(config.no_available_penalty_minutes)

        heap = base_heaps[base_idx]
        if not heap:
            raise RuntimeError(
                "Dispatch heap is empty for a selected base. "
                "This usually indicates an allocation mismatch."
            )
        available_time = float(heapq.heappop(heap))
        wait = float(max(available_time - arrival, 0.0))
        response = wait + float(travel_time_by_base[base_idx]) + float(penalty)
        response_times[idx] = response

        service_time = float(rng.lognormal(mean=service_mu, sigma=config.service_time_sigma))
        new_available_time = (
            arrival
            + response
            + service_time
            + config.return_trip_multiplier * float(base_travel[base_idx])
        )
        heapq.heappush(heap, float(new_available_time))
        next_available_by_base[base_idx] = float(heap[0])

    return response_times


def _confidence_interval(values: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    cleaned = values.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if cleaned.empty:
        return float("nan"), float("nan")
    if len(cleaned) == 1 or np.isclose(float(cleaned.std(ddof=1)), 0.0):
        point = float(cleaned.iloc[0])
        return point, point
    mean = float(cleaned.mean())
    std = float(cleaned.std(ddof=1))
    n = int(len(cleaned))
    sem = std / math.sqrt(n)

    # Prefer Student-t if SciPy is available; otherwise fall back to normal.
    if scipy_stats is not None:
        interval = scipy_stats.t.interval(
            confidence,
            df=n - 1,
            loc=mean,
            scale=float(scipy_stats.sem(cleaned)),
        )
        return float(interval[0]), float(interval[1])

    alpha = 0.5 + float(confidence) / 2.0
    z = float(NormalDist().inv_cdf(alpha))
    return mean - z * sem, mean + z * sem


def evaluate_allocation(
    allocation: Mapping[str, int] | pd.Series,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distances: pd.DataFrame,
    config: BackendConfig,
    n_replications: int = 30,
    seed: int = 109,
    *,
    dispatch_cache: DispatchCache | None = None,
    include_records: bool = True,
    include_zone_metrics: bool = True,
    show_progress: bool = False,
) -> AllocationEvaluation:
    """Evaluate a placement over repeated simulated days with confidence intervals."""

    if n_replications <= 0:
        raise ValueError("n_replications must be positive.")
    normalized = normalize_allocation(allocation, bases)
    if dispatch_cache is None:
        dispatch_cache = build_dispatch_cache(zones, bases, distances, config)
    seed_sequences = np.random.SeedSequence(seed).spawn(n_replications)
    response_frames: list[pd.DataFrame] = []
    daily_metrics: list[dict[str, float | int]] = []
    iterator = seed_sequences
    if show_progress:
        iterator = tqdm(seed_sequences, desc="Monte Carlo", leave=False)
    for replication, seed_sequence in enumerate(iterator, start=1):
        rng = np.random.default_rng(seed_sequence)
        calls = simulate_calls(zones, rng, config, config.horizon_minutes)
        if include_records:
            responses = dispatch_calls(
                calls,
                zones,
                bases,
                distances,
                normalized,
                config,
                rng,
                dispatch_cache=dispatch_cache,
            )
            responses["replication"] = replication
            response_frames.append(responses)
            values = responses["response_time"].to_numpy(dtype=float)
        else:
            values = dispatch_response_times(
                calls,
                bases,
                normalized,
                config,
                rng,
                dispatch_cache=dispatch_cache,
            )
        daily_metrics.append(
            {
                "replication": replication,
                "call_count": len(values),
                "surge_scenario": bool(
                    not calls.empty and calls["surge_scenario"].astype(bool).any()
                ),
                "max_regional_surge_multiplier": (
                    float(calls["regional_surge_multiplier"].max())
                    if not calls.empty
                    else 1.0
                ),
                "average_response_time": float(np.mean(values)) if len(values) else np.nan,
                "median_response_time": float(np.median(values)) if len(values) else np.nan,
                "p90_response_time": float(np.percentile(values, 90)) if len(values) else np.nan,
                "probability_over_8": (
                    float(np.mean(values > config.response_threshold_minutes))
                    if len(values)
                    else np.nan
                ),
            }
        )
    replication_metrics = pd.DataFrame(daily_metrics)
    if replication_metrics.empty or int(replication_metrics["call_count"].sum()) <= 0:
        raise RuntimeError("No EMS calls were sampled across the repeated simulations.")

    records = pd.concat(response_frames, ignore_index=True) if include_records else pd.DataFrame()
    summary: dict[str, float | int] = {
        "ambulances": int(normalized.sum()),
        "total_simulated_calls": int(replication_metrics["call_count"].sum()),
        "mean_simulated_calls_per_day": float(replication_metrics["call_count"].mean()),
        "surge_replications": int(replication_metrics["surge_scenario"].sum()),
    }
    for metric in [
        "average_response_time",
        "median_response_time",
        "p90_response_time",
        "probability_over_8",
    ]:
        summary[metric] = float(replication_metrics[metric].mean())
        low, high = _confidence_interval(replication_metrics[metric])
        summary[f"{metric}_ci_low"] = low
        summary[f"{metric}_ci_high"] = high

    if include_records and include_zone_metrics and not records.empty:
        zone_metrics = (
            records.groupby("zone_id")["response_time"]
            .agg(
                simulated_calls="size",
                average_response_time="mean",
                median_response_time="median",
                p90_response_time=lambda values: float(np.percentile(values, 90)),
                probability_over_8=lambda values: float(
                    np.mean(values > config.response_threshold_minutes)
                ),
            )
            .reset_index()
        )
        zone_metrics = zones.merge(zone_metrics, on="zone_id", how="left")
        fallback_metrics = {
            "simulated_calls": 0,
            "average_response_time": summary["average_response_time"],
            "median_response_time": summary["median_response_time"],
            "p90_response_time": summary["p90_response_time"],
            "probability_over_8": summary["probability_over_8"],
        }
        zone_metrics = zone_metrics.fillna(value=fallback_metrics)
    else:
        zone_metrics = pd.DataFrame()
    return AllocationEvaluation(
        summary=summary,
        replication_metrics=replication_metrics,
        response_records=records,
        zone_metrics=zone_metrics,
    )


# --- Greedy optimization worker context ------------------------------------

_GREEDY_ZONES: pd.DataFrame | None = None
_GREEDY_BASES: pd.DataFrame | None = None
_GREEDY_DISTANCES: pd.DataFrame | None = None
_GREEDY_CONFIG: BackendConfig | None = None
_GREEDY_CACHE: DispatchCache | None = None
_GREEDY_N_REPLICATIONS: int = 0
_GREEDY_SEED: int = 0
_GREEDY_MAX_AMB_PER_BASE: int = 0
_GREEDY_BASE_CAPACITIES: np.ndarray | None = None
_GREEDY_NEW_STATION_FIXED_COST: float = 0.0


def _init_greedy_worker(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distances: pd.DataFrame,
    config: BackendConfig,
    n_replications: int,
    seed: int,
    max_ambulances_per_base: int,
    new_station_fixed_cost: float,
) -> None:
    """Initializer for ProcessPoolExecutor workers used by greedy_optimize()."""

    global _GREEDY_ZONES
    global _GREEDY_BASES
    global _GREEDY_DISTANCES
    global _GREEDY_CONFIG
    global _GREEDY_CACHE
    global _GREEDY_N_REPLICATIONS
    global _GREEDY_SEED
    global _GREEDY_MAX_AMB_PER_BASE
    global _GREEDY_BASE_CAPACITIES
    global _GREEDY_NEW_STATION_FIXED_COST

    _GREEDY_ZONES = zones
    _GREEDY_BASES = bases
    _GREEDY_DISTANCES = distances
    _GREEDY_CONFIG = config
    _GREEDY_CACHE = build_dispatch_cache(zones, bases, distances, config)
    _GREEDY_N_REPLICATIONS = int(n_replications)
    _GREEDY_SEED = int(seed)
    _GREEDY_MAX_AMB_PER_BASE = int(max_ambulances_per_base)
    _GREEDY_BASE_CAPACITIES = base_capacity_limits(bases, max_ambulances_per_base)
    _GREEDY_NEW_STATION_FIXED_COST = float(new_station_fixed_cost)


def _evaluate_greedy_candidate_worker(task: tuple[int, np.ndarray]) -> tuple[float, int, dict]:
    """Score a greedy placement candidate using the process-local context."""

    base_index, allocation_values = task
    zones = _GREEDY_ZONES
    bases = _GREEDY_BASES
    distances = _GREEDY_DISTANCES
    config = _GREEDY_CONFIG
    cache = _GREEDY_CACHE
    if zones is None or bases is None or distances is None or config is None or cache is None:
        raise RuntimeError("Greedy worker context was not initialized.")

    base_index = int(base_index)
    allocation_values = np.asarray(allocation_values, dtype=int)
    if base_index < 0 or base_index >= len(allocation_values):
        raise ValueError("Invalid base index for greedy candidate.")

    capacities = _GREEDY_BASE_CAPACITIES
    if capacities is None:
        capacities = np.full(len(allocation_values), int(_GREEDY_MAX_AMB_PER_BASE), dtype=int)
    if int(allocation_values[base_index]) >= int(capacities[base_index]):
        return float("inf"), base_index, {}

    candidate_values = allocation_values.copy()
    candidate_values[base_index] += 1
    candidate = pd.Series(candidate_values, index=bases["base_id"], dtype=int)

    result = evaluate_allocation(
        candidate,
        zones,
        bases,
        distances,
        config,
        n_replications=int(_GREEDY_N_REPLICATIONS),
        seed=int(_GREEDY_SEED),
        dispatch_cache=cache,
        include_records=False,
        include_zone_metrics=False,
        show_progress=False,
    )

    cost = station_cost_penalty(candidate, bases, float(_GREEDY_NEW_STATION_FIXED_COST))
    objective = allocation_objective(result.summary, station_cost=cost)
    payload = dict(result.summary)
    payload["station_cost_penalty"] = cost
    payload["objective"] = objective
    return float(objective), base_index, payload

def _evaluate_greedy_candidate(args):
    (
        base_id,
        allocation,
        zones,
        bases,
        distances,
        config,
        n_replications,
        seed,
        max_ambulances_per_base,
        new_station_fixed_cost,
    ) = args

    matching_indices = np.flatnonzero(bases["base_id"].to_numpy(dtype=object) == base_id)
    if len(matching_indices) != 1:
        raise ValueError(f"Expected exactly one base_id={base_id!r}.")
    base_index = int(matching_indices[0])
    capacities = base_capacity_limits(bases, max_ambulances_per_base)
    if int(allocation.loc[base_id]) >= int(capacities[base_index]):
        return float("inf"), str(base_id), {}

    candidate = allocation.copy()
    candidate.loc[base_id] += 1

    result = evaluate_allocation(
        candidate,
        zones,
        bases,
        distances,
        config,
        n_replications=n_replications,
        seed=seed,
    )

    cost = station_cost_penalty(candidate, bases, float(new_station_fixed_cost))
    objective = allocation_objective(result.summary, station_cost=cost)
    payload = dict(result.summary)
    payload["station_cost_penalty"] = cost
    payload["objective"] = objective
    return float(objective), str(base_id), payload

def greedy_optimize(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distances: pd.DataFrame,
    k_ambulances: int,
    config: BackendConfig,
    n_replications: int = 6,
    seed: int = 109,
    *,
    max_ambulances_per_base: int = 10,
    new_station_fixed_cost: float = 0.0,
    parallel: bool | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Add ambulances at the base that most reduces simulated mean response time."""

    if parallel is None:
        # ProcessPoolExecutor can break in REPL / notebook style runs where the
        # main module has no real file path (e.g., __main__.__file__ == "<stdin>").
        try:
            import __main__  # type: ignore

            main_file = getattr(__main__, "__file__", None)
            parallel = bool(main_file and Path(str(main_file)).exists())
        except Exception:
            parallel = False

    if k_ambulances <= 0:
        raise ValueError("k_ambulances must be positive.")
    if max_ambulances_per_base <= 0:
        raise ValueError("max_ambulances_per_base must be positive.")
    capacity_limits = base_capacity_limits(bases, max_ambulances_per_base)
    is_new_station_mask = (
        bases["is_new_station"].astype(bool).to_numpy()
        if "is_new_station" in bases
        else np.zeros(len(bases), dtype=bool)
    )
    if k_ambulances > int(capacity_limits.sum()):
        raise ValueError(
            "Total ambulances exceeds available base capacity. "
            f"K={k_ambulances} > combined station capacity={int(capacity_limits.sum())}."
        )

    base_ids = bases["base_id"].to_numpy(dtype=object)
    allocation_values = np.zeros(len(base_ids), dtype=int)
    history: list[dict[str, float | int | str]] = []
    previous_objective: float | None = None

    max_workers = max(1, (os.cpu_count() or 1) - 1)

    executor: ProcessPoolExecutor | None = None
    if parallel and max_workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_greedy_worker,
            initargs=(
                zones,
                bases,
                distances,
                config,
                int(n_replications),
                int(seed),
                int(max_ambulances_per_base),
                float(new_station_fixed_cost),
            ),
        )
    else:
        # Initialize the same worker context in-process so sequential runs reuse
        # the cached distance matrix and avoid progress-bar spam.
        _init_greedy_worker(
            zones,
            bases,
            distances,
            config,
            int(n_replications),
            int(seed),
            int(max_ambulances_per_base),
            float(new_station_fixed_cost),
        )

    try:
        for step in tqdm(range(1, k_ambulances + 1), desc="Placing ambulances"):
            eligible_indices = [
                index
                for index in range(len(base_ids))
                if int(allocation_values[index]) < int(capacity_limits[index])
            ]
            if not eligible_indices:
                raise RuntimeError(
                    "No eligible bases remain under max_ambulances_per_base; cannot place all ambulances."
                )
            tasks: list[tuple[int, np.ndarray]] = [
                (int(index), allocation_values) for index in eligible_indices
            ]
            if executor is None:
                candidates = [_evaluate_greedy_candidate_worker(task) for task in tasks]
            else:
                chunksize = max(1, len(tasks) // (max_workers * 4) or 1)
                candidates = list(
                    tqdm(
                        executor.map(
                            _evaluate_greedy_candidate_worker,
                            tasks,
                            chunksize=chunksize,
                        ),
                        total=len(tasks),
                        desc=f"Step {step}/{k_ambulances}: testing bases",
                        leave=False,
                    )
                )

            objective, chosen_index, summary = min(candidates, key=lambda item: item[0])
            chosen_index = int(chosen_index)
            chosen_base = base_ids[chosen_index]

            allocation_values[chosen_index] += 1
            if progress_callback is not None:
                progress_callback(step, k_ambulances)
            opened_new_stations = int(
                ((allocation_values > 0) & is_new_station_mask).sum()
            )
            new_station_units = int(allocation_values[is_new_station_mask].sum())

            history.append(
                {
                    "step": step,
                    "added_base": chosen_base,
                    "objective": objective,
                    "objective_improvement": (
                        np.nan if previous_objective is None else previous_objective - objective
                    ),
                    "average_response_time": summary.get("average_response_time", np.nan),
                    "probability_over_8": summary.get("probability_over_8", np.nan),
                    "station_cost_penalty": summary.get("station_cost_penalty", 0.0),
                    "opened_new_stations": opened_new_stations,
                    "new_station_units": new_station_units,
                }
            )

            previous_objective = float(objective)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    allocation = pd.Series(allocation_values, index=bases["base_id"], dtype=int)
    allocation.name = "ambulances"
    return allocation, pd.DataFrame(history)

def refine_allocation(
    allocation: pd.Series,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distances: pd.DataFrame,
    config: BackendConfig,
    n_replications: int = 6,
    seed: int = 109,
    max_passes: int = 1,
    *,
    max_ambulances_per_base: int = 10,
    new_station_fixed_cost: float = 0.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Improve a placement by greedily relocating one ambulance at a time."""

    refined = normalize_allocation(allocation, bases)
    capacity_limits = base_capacity_limits(bases, max_ambulances_per_base)
    capacity_by_base = pd.Series(capacity_limits, index=bases["base_id"])
    dispatch_cache = build_dispatch_cache(zones, bases, distances, config)
    baseline = evaluate_allocation(
        refined,
        zones,
        bases,
        distances,
        config,
        n_replications=n_replications,
        seed=seed,
        dispatch_cache=dispatch_cache,
        include_records=False,
        include_zone_metrics=False,
        show_progress=False,
    )
    base_cost = station_cost_penalty(refined, bases, float(new_station_fixed_cost))
    score = allocation_objective(baseline.summary, station_cost=base_cost)
    moves: list[dict[str, float | int | str]] = []
    for pass_number in range(1, max_passes + 1):
        candidates: list[tuple[float, object, object]] = []
        for source_base in refined[refined > 0].index:
            for target_base in refined.index:
                if source_base == target_base:
                    continue
                if int(refined.loc[target_base]) >= int(capacity_by_base.loc[target_base]):
                    continue
                candidate = refined.copy()
                candidate.loc[source_base] -= 1
                candidate.loc[target_base] += 1
                result = evaluate_allocation(
                    candidate,
                    zones,
                    bases,
                    distances,
                    config,
                    n_replications=n_replications,
                    seed=seed,
                    dispatch_cache=dispatch_cache,
                    include_records=False,
                    include_zone_metrics=False,
                    show_progress=False,
                )
                cost = station_cost_penalty(candidate, bases, float(new_station_fixed_cost))
                candidates.append(
                    (
                        allocation_objective(result.summary, station_cost=cost),
                        source_base,
                        target_base,
                    )
                )
        candidate_score, source_base, target_base = min(
            candidates, key=lambda item: item[0]
        )
        if candidate_score >= score - 1e-9:
            break
        refined.loc[source_base] -= 1
        refined.loc[target_base] += 1
        moves.append(
            {
                "pass": pass_number,
                "moved_from": source_base,
                "moved_to": target_base,
                "objective": candidate_score,
                "objective_improvement": score - candidate_score,
            }
        )
        score = candidate_score
    refined.name = "ambulances"
    return refined, pd.DataFrame(moves)


def _zone_polygon(zone: pd.Series) -> list[list[float]]:
    """Create a compact synthetic polygon around a zone center for map display."""

    lat = float(zone["center_lat"])
    lon = float(zone["center_lon"])
    zone_name = str(zone.get("zone_name", ""))

    # The dashboard needs *some* polygon so users can click zones, but a real
    # neighborhood boundary is often unavailable. Use a small square around the
    # centroid (smaller in dense SF, slightly larger in suburban areas).
    if zone_name.lower().startswith("san francisco"):
        base_half_side_miles = 0.28
    elif zone_name.lower().startswith("san jose"):
        base_half_side_miles = 0.45
    else:
        base_half_side_miles = 0.55

    demand = float(zone.get("predicted_lambda", 0.0) or 0.0)
    demand = max(0.0, demand)
    # More demand -> slightly smaller clickable cells (reduces visual overlap).
    multiplier = 0.7 + 0.4 * (1.0 / (1.0 + demand / 8.0))
    half_side_miles = float(np.clip(base_half_side_miles * multiplier, 0.18, 0.85))

    lat_delta = half_side_miles / 69.0
    lon_delta = half_side_miles / (69.0 * max(0.2, math.cos(math.radians(lat))))
    return [
        [lon - lon_delta, lat - lat_delta],
        [lon + lon_delta, lat - lat_delta],
        [lon + lon_delta, lat + lat_delta],
        [lon - lon_delta, lat + lat_delta],
        [lon - lon_delta, lat - lat_delta],
    ]


def _nearest_base_by_zone(distances: pd.DataFrame) -> pd.Series:
    return (
        distances.sort_values("road_miles")
        .groupby("zone_id", as_index=True)["base_id"]
        .first()
    )


def _equity_score(zone: pd.Series, before_response: float) -> int:
    risk = float(zone["risk_multiplier"])
    income = float(zone["median_income"])
    population = float(zone["population"])
    score = (
        46.0
        + 32.0 * (risk - 1.0)
        + 0.28 * max(before_response - 5.5, 0.0)
        + 8.0 * max(75_000.0 / max(income, 25_000.0) - 1.0, 0.0)
        + 2.0 * min(population / 250_000.0, 2.0)
    )
    return int(round(np.clip(score, 20.0, 98.0)))


def _explanation(
    zone: pd.Series,
    before: pd.Series,
    after: pd.Series,
    current_count: int,
    optimized_count: int,
    equity_score: int,
) -> str:
    improvement = float(before["average_response_time"] - after["average_response_time"])
    demand = float(zone["predicted_lambda"])
    if optimized_count > current_count:
        return (
            f"{zone['zone_name']} receives more nearby ambulance capacity because the model "
            f"forecasts {demand:.1f} calls per day and identifies a meaningful access gap. "
            f"The added coverage reduces simulated average response time by {max(improvement, 0.0):.1f} "
            f"minutes while prioritizing an equity-risk score of {equity_score}/100."
        )
    if optimized_count < current_count:
        return (
            f"The model shifts some nearby capacity away from {zone['zone_name']} because adjacent "
            "bases can preserve acceptable coverage while additional ambulances create larger "
            f"resident benefits elsewhere. Simulated response time here changes from "
            f"{before['average_response_time']:.1f} to {after['average_response_time']:.1f} minutes."
        )
    return (
        f"{zone['zone_name']} keeps the same nearby ambulance capacity. Its forecast demand of "
        f"{demand:.1f} calls per day remains covered while the greedy search directs new capacity "
        "toward zones with larger simulated response-time and equity gaps."
    )


def make_zones_geojson(
    zones: pd.DataFrame,
    current_evaluation: AllocationEvaluation,
    optimized_evaluation: AllocationEvaluation,
    current_allocation: pd.Series,
    optimized_allocation: pd.Series,
    distances: pd.DataFrame,
    *,
    warning: str,
) -> dict[str, object]:
    """Build Leaflet-ready GeoJSON with resident-impact properties."""

    current_metrics = current_evaluation.zone_metrics.set_index("zone_id")
    optimized_metrics = optimized_evaluation.zone_metrics.set_index("zone_id")
    nearest_base = _nearest_base_by_zone(distances)
    features: list[dict[str, object]] = []
    for _, zone in zones.iterrows():
        zone_id = str(zone["zone_id"])
        current = current_metrics.loc[zone_id]
        optimized = optimized_metrics.loc[zone_id]
        base_id = nearest_base.loc[zone_id]
        current_count = int(current_allocation.loc[base_id])
        optimized_count = int(optimized_allocation.loc[base_id])
        before_time = float(current["average_response_time"])
        after_time = float(optimized["average_response_time"])
        equity = _equity_score(zone, before_time)
        polygon = _zone_polygon(zone)
        properties: dict[str, object] = {
            "zone_id": zone_id,
            "name": str(zone["zone_name"]),
            "polygon_coordinates": polygon,
            "centroid": [float(zone["center_lat"]), float(zone["center_lon"])],
            "population": int(zone["population"]),
            "predicted_calls_per_day": round(float(zone["predicted_lambda"]), 3),
            "response_time_before": round(before_time, 3),
            "response_time_after": round(after_time, 3),
            "p_over_8_before": round(float(current["probability_over_8"]), 4),
            "p_over_8_after": round(float(optimized["probability_over_8"]), 4),
            "equity_score": equity,
            "explanation": _explanation(
                zone, current, optimized, current_count, optimized_count, equity
            ),
            "nearest_base_id": str(base_id),
            "current_nearby_ambulances": current_count,
            "optimized_nearby_ambulances": optimized_count,
        }
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": {"type": "Polygon", "coordinates": [polygon]},
            }
        )
    return {
        "type": "FeatureCollection",
        "metadata": {
            "warning": warning,
            "zone_count": len(features),
        },
        "features": features,
    }


def _ambulance_rows(
    allocation: pd.Series,
    bases: pd.DataFrame,
    allocation_name: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if "is_new_station" in bases.columns:
        is_new_by_base = (
            bases.set_index("base_id")["is_new_station"].fillna(False).astype(bool).to_dict()
        )
    else:
        is_new_by_base = {}
    for base in bases.itertuples(index=False):
        count = int(allocation.loc[base.base_id])
        is_new_station = bool(is_new_by_base.get(base.base_id, False))
        for number in range(count):
            ambulance_id = f"{allocation_name[:3].upper()}-{base.base_id}-{number + 1:02d}"
            rows.append(
                {
                    "ambulance_id": ambulance_id,
                    "label": f"{'Medic' if allocation_name == 'current' else 'Unit'} {number + 1:02d}",
                    "allocation": allocation_name,
                    "base_id": base.base_id,
                    "base_name": base.base_name,
                    "position": [round(float(base.lat), 6), round(float(base.lon), 6)],
                    "lat": round(float(base.lat), 6),
                    "lon": round(float(base.lon), 6),
                    "is_new_station": is_new_station,
                }
            )
    return rows


def make_heatmap_points(zones_geojson: dict[str, object]) -> list[dict[str, object]]:
    """Build map heat points from predicted demand and simulated outcomes."""

    features = zones_geojson["features"]
    assert isinstance(features, list)
    max_demand = max(
        float(feature["properties"]["predicted_calls_per_day"]) for feature in features
    )
    points: list[dict[str, object]] = []
    for feature in features:
        properties = feature["properties"]
        lat, lon = properties["centroid"]
        points.append(
            {
                "zone_id": properties["zone_id"],
                "lat": lat,
                "lon": lon,
                "demand_intensity": round(
                    float(properties["predicted_calls_per_day"]) / max_demand, 4
                ),
                "response_time_intensity": round(
                    min(float(properties["response_time_after"]) / 12.0, 1.0), 4
                ),
                "equity_intensity": round(float(properties["equity_score"]) / 100.0, 4),
                "predicted_calls_per_day": properties["predicted_calls_per_day"],
            }
        )
    return points


def _histogram_percentages(values: pd.Series) -> list[float]:
    bins = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, np.inf]
    counts, _ = np.histogram(values.to_numpy(dtype=float), bins=bins)
    return [round(float(value), 3) for value in counts / counts.sum() * 100.0]


def _response_time_plateau_step(
    greedy_history: pd.DataFrame,
    *,
    tolerance_minutes: float = 0.00005,
) -> int | None:
    """Return the first fleet size whose response time is effectively the final floor."""

    if greedy_history.empty or "average_response_time" not in greedy_history:
        return None
    response_times = greedy_history["average_response_time"].to_numpy(dtype=float)
    if not np.isfinite(response_times).any():
        return None
    final_floor = float(np.nanmin(response_times))
    for index, response_time in enumerate(response_times):
        remaining = response_times[index:]
        if (
            np.isfinite(response_time)
            and float(response_time) <= final_floor + tolerance_minutes
            and np.all(remaining <= final_floor + tolerance_minutes)
        ):
            return int(greedy_history.iloc[index]["step"])
    return None


def make_response_results(
    current_evaluation: AllocationEvaluation,
    optimized_evaluation: AllocationEvaluation,
    greedy_history: pd.DataFrame,
    refinement_history: pd.DataFrame,
    zones_geojson: dict[str, object],
    k_ambulances: int,
    config: BackendConfig,
    max_ambulances_per_base: int = 10,
    candidate_stations_evaluated: int = 0,
    selected_new_stations: int = 0,
    selected_new_station_units: int = 0,
    new_station_fixed_cost: float = 0.0,
) -> dict[str, object]:
    """Build frontend metrics, confidence intervals, histograms, and underserved zones."""

    labels = ["0-2", "2-4", "4-6", "6-8", "8-10", "10-12", "12+"]
    current_histogram = _histogram_percentages(current_evaluation.response_records["response_time"])
    optimized_histogram = _histogram_percentages(
        optimized_evaluation.response_records["response_time"]
    )
    features = zones_geojson["features"]
    assert isinstance(features, list)
    underserved = sorted(
        [
            {
                "zone_id": feature["properties"]["zone_id"],
                "name": feature["properties"]["name"],
                "response_time_before": feature["properties"]["response_time_before"],
                "response_time_after": feature["properties"]["response_time_after"],
                "p_over_8_before": feature["properties"]["p_over_8_before"],
                "p_over_8_after": feature["properties"]["p_over_8_after"],
                "equity_score": feature["properties"]["equity_score"],
            }
            for feature in features
        ],
        key=lambda zone: float(zone["response_time_after"]),
        reverse=True,
    )
    refinement_skipped = bool(
        "skipped" in refinement_history.columns
        and refinement_history["skipped"].astype(bool).any()
    )
    objective_label = (
        "Capacity- and cost-aware"
        if float(new_station_fixed_cost) > 0.0
        else "Capacity-aware"
    )
    optimization_label = (
        f"{objective_label} additive greedy placement; exhaustive relocation refinement skipped for large candidate sweep"
        if refinement_skipped
        else f"{objective_label} additive greedy placement with one-unit relocation refinement"
    )
    return {
        "metadata": {
            "warning": str(zones_geojson.get("metadata", {}).get("warning", "")),
            "model": "Hourly Gamma-Poisson negative-binomial demand with Bayesian rate uncertainty and surge scenarios",
            "optimization": optimization_label,
            "refinement_skipped": refinement_skipped,
            "ambulances": k_ambulances,
            "max_ambulances_per_base": int(max_ambulances_per_base),
            "response_time_plateau_after_ambulances": _response_time_plateau_step(
                greedy_history
            ),
            "response_threshold_minutes": config.response_threshold_minutes,
            "gamma_poisson_shape": config.gamma_poisson_shape,
            "surge_probability_daily": config.surge_probability_daily,
            "surge_duration_hours": config.surge_duration_hours,
            "surge_multiplier_mean": config.surge_multiplier_mean,
            "candidate_search_mode": "up_to",
            "candidate_stations_evaluated": int(candidate_stations_evaluated),
            "selected_new_stations": int(selected_new_stations),
            "selected_new_station_units": int(selected_new_station_units),
            "new_station_fixed_cost": float(new_station_fixed_cost),
        },
        "system_metrics": {
            "current": current_evaluation.summary,
            "optimized": optimized_evaluation.summary,
        },
        "response_histogram": [
            {
                "range": label,
                "current_percent": current_percent,
                "optimized_percent": optimized_percent,
            }
            for label, current_percent, optimized_percent in zip(
                labels, current_histogram, optimized_histogram
            )
        ],
        "improvement_curve": [
            {
                "ambulances": int(row.step),
                "average_response_time": round(float(row.average_response_time), 4),
                "p_over_8": round(float(row.probability_over_8), 4),
                "opened_new_stations": int(getattr(row, "opened_new_stations", 0)),
                "new_station_units": int(getattr(row, "new_station_units", 0)),
            }
            for row in greedy_history.itertuples(index=False)
        ],
        "refinement_moves": refinement_history.to_dict(orient="records"),
        "underserved_zones_after_optimization": underserved[:8],
    }


def _route_midpoints(
    origin: tuple[float, float], destination: tuple[float, float], seed_offset: int
) -> list[list[float]]:
    lat1, lon1 = origin
    lat2, lon2 = destination
    bend = 0.004 * ((seed_offset % 3) - 1)
    return [
        [round(lat1, 6), round(lon1, 6)],
        [
            round(lat1 + (lat2 - lat1) * 0.34 + bend, 6),
            round(lon1 + (lon2 - lon1) * 0.34 - bend, 6),
        ],
        [
            round(lat1 + (lat2 - lat1) * 0.70 - bend, 6),
            round(lon1 + (lon2 - lon1) * 0.70 + bend, 6),
        ],
        [round(lat2, 6), round(lon2, 6)],
    ]


def make_simulation_routes(
    ambulance_rows: list[dict[str, object]],
    zones: pd.DataFrame,
    distances: pd.DataFrame,
) -> list[dict[str, object]]:
    """Create representative animation routes from bases to high-demand zones."""

    distance_lookup = distances.merge(
        zones[["zone_id", "zone_name", "center_lat", "center_lon", "predicted_lambda"]],
        on="zone_id",
    )
    routes: list[dict[str, object]] = []
    for index, ambulance in enumerate(ambulance_rows):
        base_distances = distance_lookup[distance_lookup["base_id"] == ambulance["base_id"]].copy()
        base_distances["route_priority"] = (
            base_distances["predicted_lambda"] / (1.0 + base_distances["road_miles"])
        )
        zone = base_distances.sort_values("route_priority", ascending=False).iloc[index % min(3, len(base_distances))]
        origin = (float(ambulance["lat"]), float(ambulance["lon"]))
        destination = (float(zone["center_lat"]), float(zone["center_lon"]))
        route_id = f"ROUTE-{ambulance['ambulance_id']}"
        routes.append(
            {
                "route_id": route_id,
                "ambulance_id": ambulance["ambulance_id"],
                "allocation": ambulance["allocation"],
                "base_id": ambulance["base_id"],
                "zone_id": str(zone["zone_id"]),
                "destination_name": str(zone["zone_name"]),
                "estimated_road_miles": round(float(zone["road_miles"]), 3),
                "path": _route_midpoints(origin, destination, index),
            }
        )
        ambulance["route_id"] = route_id
        ambulance["zone_id"] = str(zone["zone_id"])
    return routes


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2, allow_nan=False)


def _station_coordinate_key(lat: float, lon: float) -> str:
    return f"{float(lat):.6f},{float(lon):.6f}"


def load_station_address_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: unable to read station address cache {path}: {exc}")
        return {}
    if not isinstance(payload, dict):
        print(f"Warning: ignoring invalid station address cache {path}")
        return {}
    return {
        str(key): str(value)
        for key, value in payload.items()
        if isinstance(value, str) and value.strip()
    }


def reverse_geocode_station_addresses(
    bases: pd.DataFrame,
    *,
    cache_path: Path,
    enabled: bool,
    endpoint: str | None = None,
    user_agent: str | None = None,
    request_delay_seconds: float = 1.05,
    timeout_seconds: float = 8.0,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, str]:
    """Return nearest OpenStreetMap addresses for station coordinates.

    Public Nominatim usage is intentionally single-threaded, cached, and kept
    below one request per second. Network failures do not block simulation
    exports; the dashboard can still display coordinates.
    """

    if not enabled:
        return {}

    cache = load_station_address_cache(cache_path)
    endpoint = (endpoint or os.environ.get("NOMINATIM_BASE_URL") or DEFAULT_NOMINATIM_URL).rstrip("/")
    user_agent = (
        user_agent
        or os.environ.get("EMS_GEOCODER_USER_AGENT")
        or DEFAULT_GEOCODER_USER_AGENT
    )
    coordinates = [
        (str(base.base_id), float(base.lat), float(base.lon))
        for base in bases.itertuples(index=False)
    ]
    total = len(coordinates)
    addresses: dict[str, str] = {}
    last_request_at: float | None = None

    for completed, (base_id, lat, lon) in enumerate(coordinates, start=1):
        cache_key = _station_coordinate_key(lat, lon)
        address = cache.get(cache_key, "")
        if not address:
            if last_request_at is not None:
                wait_seconds = request_delay_seconds - (time.monotonic() - last_request_at)
                if wait_seconds > 0.0:
                    time.sleep(wait_seconds)
            try:
                response = requests.get(
                    f"{endpoint}/reverse",
                    params={
                        "format": "jsonv2",
                        "lat": f"{lat:.6f}",
                        "lon": f"{lon:.6f}",
                        "addressdetails": 1,
                        "layer": "address",
                    },
                    headers={"User-Agent": user_agent},
                    timeout=timeout_seconds,
                )
                last_request_at = time.monotonic()
                response.raise_for_status()
                payload = response.json()
                address = str(payload.get("display_name", "")).strip()
                if address:
                    cache[cache_key] = address
                    write_json(cache_path, cache)
            except (requests.RequestException, ValueError) as exc:
                last_request_at = time.monotonic()
                print(f"Warning: reverse geocoding failed for {base_id}: {exc}")
        addresses[base_id] = address or "Address unavailable; use coordinates"
        if progress_callback is not None:
            progress_callback(completed, total)
    return addresses


def _demand_coverage_warning(zones: pd.DataFrame, bases: pd.DataFrame | None = None) -> str:
    """User-facing warning about real-data coverage."""

    cities: list[str] = []
    if "zone_name" in zones.columns and not zones.empty:
        prefixes = (
            zones["zone_name"]
            .astype(str)
            .str.split(":", n=1)
            .str[0]
            .str.strip()
        )
        cities = sorted({c for c in prefixes.tolist() if c and c.lower() != "nan"})

    if not cities:
        coverage = "available sources"
    elif len(cities) == 1:
        coverage = cities[0]
    elif len(cities) == 2:
        coverage = f"{cities[0]} and {cities[1]}"
    else:
        coverage = ", ".join(cities[:-1]) + f", and {cities[-1]}"

    uses_official_addresses = bool(
        bases is not None
        and "station_address_source" in bases
        and bases["station_address_source"].fillna("").astype(str).str.strip().ne("").any()
    )
    station_note = (
        "Baseline station addresses come from official city fire-department directories, "
        "but ambulance counts, staffing, station capacities, and costs are modeled planning "
        "estimates rather than verified operational data. "
        if uses_official_addresses
        else "Baseline station locations and unit counts are illustrative planning inputs, "
        "not a verified official EMS station roster. "
    )
    return (
        "Demand zones are derived from real public EMS/fire incident records "
        f"from {coverage}. {station_note}Ambulance placement, "
        "travel times, and response outcomes are simulated planning estimates only. Other "
        "Bay Area cities do not yet have real incident demand coverage in this dashboard. "
        "Not for real emergency operations."
    )


def export_frontend_json(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    distances: pd.DataFrame,
    current_allocation: pd.Series,
    optimized_allocation: pd.Series,
    current_evaluation: AllocationEvaluation,
    optimized_evaluation: AllocationEvaluation,
    greedy_history: pd.DataFrame,
    refinement_history: pd.DataFrame,
    k_ambulances: int,
    config: BackendConfig,
    output_dir: str | Path = "dashboard/public/data",
    station_addresses: Mapping[str, str] | None = None,
    max_ambulances_per_base: int = 10,
    new_station_fixed_cost: float = 0.0,
) -> list[Path]:
    """Write the six JSON artifacts consumed by the React dashboard."""

    output_path = Path(output_dir)
    warning = _demand_coverage_warning(zones, bases)
    zones_geojson = make_zones_geojson(
        zones,
        current_evaluation,
        optimized_evaluation,
        current_allocation,
        optimized_allocation,
        distances,
        warning=warning,
    )
    current_ambulances = _ambulance_rows(current_allocation, bases, "current")
    optimized_ambulances = _ambulance_rows(optimized_allocation, bases, "optimized")
    routes = make_simulation_routes(current_ambulances, zones, distances)
    routes.extend(make_simulation_routes(optimized_ambulances, zones, distances))
    station_addresses = station_addresses or {}
    is_new_station = (
        bases["is_new_station"].astype(bool)
        if "is_new_station" in bases
        else pd.Series(False, index=bases.index)
    )
    optimized_counts = optimized_allocation.reindex(bases["base_id"], fill_value=0).astype(int)
    new_station_mask = is_new_station.to_numpy(dtype=bool)
    selected_new_stations = int(((optimized_counts.to_numpy() > 0) & new_station_mask).sum())
    selected_new_station_units = int(optimized_counts.to_numpy()[new_station_mask].sum())
    candidate_stations_evaluated = int(new_station_mask.sum())
    station_summary = [
        {
            "base_id": str(base.base_id),
            "base_name": str(base.base_name),
            "lat": round(float(base.lat), 6),
            "lon": round(float(base.lon), 6),
            "nearest_address": (
                str(getattr(base, "official_address"))
                if str(getattr(base, "official_address", "")).strip()
                and str(getattr(base, "official_address", "")).lower() != "nan"
                else station_addresses.get(
                    str(base.base_id), "Address unavailable; use coordinates"
                )
            ),
            "current_ambulances": int(current_allocation.loc[base.base_id]),
            "optimized_ambulances": int(optimized_allocation.loc[base.base_id]),
            "difference": int(optimized_allocation.loc[base.base_id])
            - int(current_allocation.loc[base.base_id]),
            "unit_capacity": int(getattr(base, "unit_capacity", max_ambulances_per_base)),
            "staff_on_duty_estimate": int(getattr(base, "staff_on_duty_estimate", 0)),
            "annual_cost_per_ambulance_usd": int(
                getattr(base, "annual_cost_per_ambulance_usd", 1_200_000)
            ),
            "annual_operating_cost_usd": int(
                round(
                    int(current_allocation.loc[base.base_id])
                    * float(getattr(base, "annual_cost_per_ambulance_usd", 1_200_000))
                )
            ),
            "recommended_annual_operating_cost_usd": int(
                round(
                    int(optimized_allocation.loc[base.base_id])
                    * float(getattr(base, "annual_cost_per_ambulance_usd", 1_200_000))
                )
            ),
            "station_address_source": str(getattr(base, "station_address_source", "")),
            "coordinates_source": str(getattr(base, "coordinates_source", "")),
            "staffing_source": str(getattr(base, "staffing_source", "")),
            "capacity_source": str(getattr(base, "capacity_source", "")),
            "cost_source": str(getattr(base, "cost_source", "")),
            "is_new_station": bool(getattr(base, "is_new_station", False)),
        }
        for base in bases.itertuples(index=False)
    ]
    artifacts: dict[str, object] = {
        "zones.json": zones_geojson,
        "current_ambulances.json": current_ambulances,
        "optimized_ambulances.json": optimized_ambulances,
        "station_allocation_summary.json": station_summary,
        "heatmap_points.json": make_heatmap_points(zones_geojson),
        "response_time_results.json": make_response_results(
            current_evaluation,
            optimized_evaluation,
            greedy_history,
            refinement_history,
            zones_geojson,
            k_ambulances,
            config,
            max_ambulances_per_base,
            candidate_stations_evaluated,
            selected_new_stations,
            selected_new_station_units,
            new_station_fixed_cost,
        ),
        "simulation_routes.json": routes,
    }
    generated: list[Path] = []
    for filename, payload in artifacts.items():
        path = output_path / filename
        write_json(path, payload)
        generated.append(path)
    return generated


def _service_target_points_from_history(
    history: pd.DataFrame,
    *,
    curve_id: str,
    curve_label: str,
    candidate_stations_considered: int,
) -> list[dict[str, object]]:
    """Convert a greedy history table into frontend-searchable target plans."""

    points: list[dict[str, object]] = []
    if history.empty:
        return points
    for row in history.itertuples(index=False):
        points.append(
            {
                "ambulances": int(row.step),
                "average_response_time": round(float(row.average_response_time), 4),
                "p_over_8": round(float(row.probability_over_8), 4),
                "opened_new_stations": int(getattr(row, "opened_new_stations", 0)),
                "new_station_units": int(getattr(row, "new_station_units", 0)),
                "curve_id": curve_id,
                "curve_label": curve_label,
                "candidate_stations_considered": int(candidate_stations_considered),
            }
        )
    return points


def _existing_service_target_library_covers(
    path: Path,
    *,
    max_ambulances: int,
    new_station_count: int,
    new_station_fixed_cost: float,
) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    metadata = payload.get("metadata", {}) if isinstance(payload, dict) else {}
    if not isinstance(metadata, dict):
        return False
    cached_candidate_request = int(
        metadata.get(
            "candidate_stations_requested",
            metadata.get("candidate_stations_evaluated", 0),
        )
        or 0
    )
    cached_fixed_cost = float(metadata.get("new_station_fixed_cost", 0.0) or 0.0)
    return (
        int(metadata.get("max_ambulances", 0) or 0) >= int(max_ambulances)
        and cached_candidate_request >= int(new_station_count)
        and math.isclose(cached_fixed_cost, float(new_station_fixed_cost), abs_tol=1e-12)
        and isinstance(payload.get("plans"), list)
        and len(payload.get("plans", [])) > 0
    )


def precompute_service_target_library(
    zones_path: str | Path = "real_ems_data/processed/zones_for_bay_backend.csv",
    bases_path: str | Path = "real_bay_area_processed/official_station_roster.csv",
    output_path: str | Path = "dashboard/public/data/service_target_library.json",
    *,
    max_ambulances: int = 600,
    new_station_count: int = 200,
    max_ambulances_per_base: int = 10,
    optimization_replications: int = 1,
    seed: int = 109,
    config: BackendConfig | None = None,
    new_station_fixed_cost: float = 0.0,
    force: bool = False,
) -> dict[str, object]:
    """Precompute a larger target-search library for the dashboard.

    The regular dashboard export is tied to one selected K. This library lets
    the service-target card answer "what is the least station/ambulance plan?"
    without re-running Python each time. It stores two simulated greedy sweeps:
    official/current stations only, and official stations plus the top demand
    candidate stations.
    """

    output_path = Path(output_path)
    if not force and _existing_service_target_library_covers(
        output_path,
        max_ambulances=max_ambulances,
        new_station_count=new_station_count,
        new_station_fixed_cost=float(new_station_fixed_cost),
    ):
        return json.loads(output_path.read_text(encoding="utf-8"))

    if max_ambulances <= 0:
        raise ValueError("max_ambulances must be positive.")
    if new_station_count < 0:
        raise ValueError("new_station_count cannot be negative.")

    config = config or BackendConfig()
    zones, official_bases = load_inputs(zones_path, bases_path)
    zones = predict_zone_demand(zones, config)

    plans: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []

    sweeps: list[tuple[str, str, pd.DataFrame, int, float]] = [
        (
            "official_only",
            "Official/current stations only",
            official_bases.copy(),
            0,
            0.0,
        )
    ]
    if new_station_count > 0:
        candidate_bases = generate_new_station_candidates(
            zones,
            official_bases,
            count=int(new_station_count),
        )
        actual_candidate_count = int(
            candidate_bases.get("is_new_station", pd.Series(False, index=candidate_bases.index))
            .astype(bool)
            .sum()
        )
        sweeps.append(
            (
                "candidate_stations",
                f"Official stations + up to {actual_candidate_count} candidate stations",
                candidate_bases,
                actual_candidate_count,
                float(new_station_fixed_cost),
            )
        )

    for curve_index, (
        curve_id,
        curve_label,
        curve_bases,
        candidates_considered,
        fixed_cost,
    ) in enumerate(sweeps, start=1):
        capacity = int(base_capacity_limits(curve_bases, max_ambulances_per_base).sum())
        curve_max_ambulances = min(int(max_ambulances), capacity)
        if curve_max_ambulances < int(max_ambulances):
            print(
                f"Warning: {curve_label} capacity is {curve_max_ambulances}; "
                f"requested {max_ambulances}."
            )
        distances = make_distance_matrix(zones, curve_bases, config)
        print(
            f"Precomputing service targets ({curve_index}/{len(sweeps)}): "
            f"{curve_label}, K<= {curve_max_ambulances}"
        )
        _, history = greedy_optimize(
            zones,
            curve_bases,
            distances,
            curve_max_ambulances,
            config,
            n_replications=int(optimization_replications),
            seed=int(seed),
            max_ambulances_per_base=int(max_ambulances_per_base),
            new_station_fixed_cost=float(fixed_cost),
        )
        curve_points = _service_target_points_from_history(
            history,
            curve_id=curve_id,
            curve_label=curve_label,
            candidate_stations_considered=candidates_considered,
        )
        plans.extend(curve_points)
        curves.append(
            {
                "curve_id": curve_id,
                "curve_label": curve_label,
                "max_ambulances": curve_max_ambulances,
                "candidate_stations_considered": int(candidates_considered),
                "points": len(curve_points),
            }
        )

    payload: dict[str, object] = {
        "metadata": {
            "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "model": (
                "Precomputed service-target sweeps using hourly Gamma-Poisson "
                "negative-binomial demand and greedy simulated dispatch."
            ),
            "selection_rule": (
                "Frontend picks the qualifying plan with the fewest new stations, "
                "then the fewest ambulances, then the fewest units at new stations."
            ),
            "max_ambulances": int(max_ambulances),
            "candidate_stations_requested": int(new_station_count),
            "candidate_stations_evaluated": int(
                max((int(curve["candidate_stations_considered"]) for curve in curves), default=0)
            ),
            "max_ambulances_per_base": int(max_ambulances_per_base),
            "new_station_fixed_cost": float(new_station_fixed_cost),
            "optimization_replications": int(optimization_replications),
            "curves": curves,
        },
        "plans": plans,
    }
    write_json(output_path, payload)
    return payload


def run_backend(
    zones_path: str | Path = "synthetic_ems_data/zones.csv",
    bases_path: str | Path = "real_bay_area_processed/official_station_roster.csv",
    output_dir: str | Path = "dashboard/public/data",
    k_ambulances: int = 21,
    optimization_replications: int = 6,
    evaluation_replications: int = 36,
    seed: int = 109,
    config: BackendConfig | None = None,
    max_ambulances_per_base: int = 10,
    allow_new_stations: bool = False,
    new_station_count: int = 12,
    new_station_fixed_cost: float = 0.0,
    reverse_geocode_stations: bool = False,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, object]:
    """Run demand prediction, optimization, simulation, and JSON export."""

    def report_progress(percent: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(int(np.clip(percent, 0, 100)), message)

    report_progress(2, "Loading demand zones and candidate stations")
    config = config or BackendConfig()
    if not 0.0 <= float(config.surge_probability_daily) <= 1.0:
        raise ValueError("surge_probability_daily must be between 0 and 1.")
    if int(config.surge_duration_hours) <= 0:
        raise ValueError("surge_duration_hours must be positive.")
    if float(config.surge_multiplier_mean) < 1.0:
        raise ValueError("surge_multiplier_mean must be at least 1.")
    if float(config.gamma_poisson_shape) <= 0.0:
        raise ValueError("gamma_poisson_shape must be positive.")
    zones, bases = load_inputs(zones_path, bases_path)
    zones = predict_zone_demand(zones, config)
    if allow_new_stations:
        bases = generate_new_station_candidates(zones, bases, count=new_station_count)
    capacity_limits = base_capacity_limits(bases, max_ambulances_per_base)
    if k_ambulances > int(capacity_limits.sum()):
        raise ValueError(
            "Requested ambulance count exceeds base capacity under max_ambulances_per_base. "
            f"K={k_ambulances} > combined station capacity={int(capacity_limits.sum())}."
        )
    report_progress(5, "Preparing travel-time matrix")
    distances = make_distance_matrix(zones, bases, config)
    dispatch_cache = build_dispatch_cache(zones, bases, distances, config)
    current_allocation = make_current_allocation(
        bases,
        k_ambulances,
        max_ambulances_per_base=max_ambulances_per_base,
    )
    report_progress(7, "Starting greedy ambulance placement")
    optimized_allocation, greedy_history = greedy_optimize(
        zones,
        bases,
        distances,
        k_ambulances,
        config,
        n_replications=optimization_replications,
        seed=seed,
        max_ambulances_per_base=max_ambulances_per_base,
        new_station_fixed_cost=new_station_fixed_cost if allow_new_stations else 0.0,
        progress_callback=lambda step, total: report_progress(
            7 + round(73 * step / max(total, 1)),
            f"Placing ambulances: {step}/{total}",
        ),
    )

    report_progress(82, "Comparing candidate allocation with the modeled baseline")
    current_candidate = evaluate_allocation(
        current_allocation,
        zones,
        bases,
        distances,
        config,
        n_replications=optimization_replications,
        seed=seed,
        dispatch_cache=dispatch_cache,
        include_records=False,
        include_zone_metrics=False,
        show_progress=False,
    )
    greedy_candidate = evaluate_allocation(
        optimized_allocation,
        zones,
        bases,
        distances,
        config,
        n_replications=optimization_replications,
        seed=seed,
        dispatch_cache=dispatch_cache,
        include_records=False,
        include_zone_metrics=False,
        show_progress=False,
    )
    current_cost = station_cost_penalty(
        current_allocation,
        bases,
        float(new_station_fixed_cost) if allow_new_stations else 0.0,
    )
    greedy_cost = station_cost_penalty(
        optimized_allocation,
        bases,
        float(new_station_fixed_cost) if allow_new_stations else 0.0,
    )
    current_score = allocation_objective(current_candidate.summary, station_cost=current_cost)
    greedy_score = allocation_objective(greedy_candidate.summary, station_cost=greedy_cost)

    # Only fall back to the (scaled) current allocation when it satisfies the
    # same per-base cap; otherwise keep the capped greedy candidate so the
    # backend never exports an "optimized" plan that violates the cap.
    current_respects_cap = (
        bool((current_allocation.to_numpy(dtype=int) <= capacity_limits).all())
        if len(current_allocation) > 0
        else True
    )
    refinement_start = (
        optimized_allocation
        if float(greedy_score) < float(current_score) or not current_respects_cap
        else current_allocation
    )
    if len(bases) > MAX_EXHAUSTIVE_REFINEMENT_BASES:
        report_progress(87, "Skipping exhaustive refinement for large candidate sweep")
        optimized_allocation = refinement_start
        refinement_history = pd.DataFrame(
            [
                {
                    "skipped": True,
                    "reason": (
                        "Exhaustive one-unit relocation refinement was skipped because "
                        f"{len(bases)} bases exceeds the limit of {MAX_EXHAUSTIVE_REFINEMENT_BASES}."
                    ),
                }
            ]
        )
    else:
        report_progress(87, "Checking station refinements")
        optimized_allocation, refinement_history = refine_allocation(
            refinement_start,
            zones,
            bases,
            distances,
            config,
            n_replications=optimization_replications,
            seed=seed,
            max_ambulances_per_base=max_ambulances_per_base,
            new_station_fixed_cost=new_station_fixed_cost if allow_new_stations else 0.0,
        )
    report_progress(91, "Evaluating current-system simulations")
    current_evaluation = evaluate_allocation(
        current_allocation,
        zones,
        bases,
        distances,
        config,
        n_replications=evaluation_replications,
        seed=seed,
        dispatch_cache=dispatch_cache,
        include_records=True,
        include_zone_metrics=True,
        show_progress=False,
    )
    report_progress(95, "Evaluating optimized-plan simulations")
    optimized_evaluation = evaluate_allocation(
        optimized_allocation,
        zones,
        bases,
        distances,
        config,
        n_replications=evaluation_replications,
        seed=seed,
        dispatch_cache=dispatch_cache,
        include_records=True,
        include_zone_metrics=True,
        show_progress=False,
    )
    optimized_cost = station_cost_penalty(
        optimized_allocation,
        bases,
        float(new_station_fixed_cost) if allow_new_stations else 0.0,
    )
    optimized_score = allocation_objective(
        optimized_evaluation.summary, station_cost=optimized_cost
    )
    current_eval_cost = station_cost_penalty(
        current_allocation,
        bases,
        float(new_station_fixed_cost) if allow_new_stations else 0.0,
    )
    current_eval_score = allocation_objective(
        current_evaluation.summary, station_cost=current_eval_cost
    )
    if float(optimized_score) > float(current_eval_score) and current_respects_cap:
        optimized_allocation = current_allocation.copy()
        optimized_evaluation = current_evaluation
        refinement_history = pd.DataFrame(
            [
                {
                    "pass": 0,
                    "moved_from": "verified_candidate",
                    "moved_to": "current_baseline",
                    "objective": current_eval_score,
                    "objective_improvement": 0.0,
                }
            ]
        )
    report_progress(96, "Preparing station-address enrichment")
    station_addresses = reverse_geocode_station_addresses(
        bases,
        cache_path=Path(output_dir) / "station_address_cache.json",
        enabled=reverse_geocode_stations,
        progress_callback=lambda completed, total: report_progress(
            96 + round(3 * completed / max(total, 1)),
            f"Looking up station addresses: {completed}/{total}",
        ),
    )
    report_progress(99, "Exporting dashboard data")
    files = export_frontend_json(
        zones,
        bases,
        distances,
        current_allocation,
        optimized_allocation,
        current_evaluation,
        optimized_evaluation,
        greedy_history,
        refinement_history,
        k_ambulances,
        config,
        output_dir,
        station_addresses=station_addresses,
        max_ambulances_per_base=max_ambulances_per_base,
        new_station_fixed_cost=float(new_station_fixed_cost) if allow_new_stations else 0.0,
    )
    report_progress(100, "Dashboard data refreshed")
    return {
        "config": asdict(config),
        "zones": zones,
        "bases": bases,
        "current_allocation": current_allocation,
        "optimized_allocation": optimized_allocation,
        "greedy_history": greedy_history,
        "refinement_history": refinement_history,
        "current_evaluation": current_evaluation,
        "optimized_evaluation": optimized_evaluation,
        "files": files,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    default_real_zones = Path("real_ems_data/processed/zones_for_bay_backend.csv")
    default_zones = (
        default_real_zones if default_real_zones.exists() else Path("synthetic_ems_data/zones.csv")
    )
    parser.add_argument("--zones", type=Path, default=default_zones)
    parser.add_argument(
        "--bases",
        type=Path,
        default=Path("real_bay_area_processed/official_station_roster.csv"),
    )
    parser.add_argument("--ambulances", type=int, default=21, help="Number of ambulances K.")
    parser.add_argument(
        "--refresh-real-data",
        action="store_true",
        help="Run process_bay_area_ems.py before optimization (refreshes zones_for_bay_backend.csv).",
    )
    parser.add_argument(
        "--refresh-download-sanjose",
        action="store_true",
        help="When refreshing real data, allow downloading San Jose incident CSVs if missing.",
    )
    parser.add_argument(
        "--refresh-station-roster",
        action="store_true",
        help="Rebuild the official-address SF and San Jose station roster before optimization.",
    )
    parser.add_argument(
        "--max-ambulances-per-base",
        type=int,
        default=10,
        help="Cap on ambulances assigned to any single base (default: 10).",
    )
    parser.add_argument("--allow-new-stations", action="store_true")
    parser.add_argument("--new-station-count", type=int, default=12)
    parser.add_argument("--new-station-fixed-cost", type=float, default=0.0)
    parser.add_argument(
        "--reverse-geocode-stations",
        action="store_true",
        help="Add cached nearest OpenStreetMap addresses to station_allocation_summary.json.",
    )
    parser.add_argument("--optimization-replications", type=int, default=6)
    parser.add_argument("--evaluation-replications", type=int, default=36)
    parser.add_argument(
        "--precompute-service-target-library",
        action="store_true",
        help="Build dashboard/public/data/service_target_library.json and exit.",
    )
    parser.add_argument(
        "--service-target-max-ambulances",
        type=int,
        default=600,
        help="Maximum K to precompute for service-target lookup (default: 600).",
    )
    parser.add_argument(
        "--service-target-new-station-count",
        type=int,
        default=200,
        help="Candidate new stations to include in the precomputed target library (default: 200).",
    )
    parser.add_argument(
        "--service-target-output",
        type=Path,
        default=Path("dashboard/public/data/service_target_library.json"),
        help="Output JSON for the precomputed service target library.",
    )
    parser.add_argument(
        "--service-target-replications",
        type=int,
        default=1,
        help="Monte Carlo replications per greedy candidate in the target library (default: 1).",
    )
    parser.add_argument(
        "--force-service-target-precompute",
        action="store_true",
        help="Rebuild the service target library even if an existing file already covers the requested range.",
    )
    parser.add_argument(
        "--gamma-poisson-shape",
        type=float,
        default=14.0,
        help="Fallback Gamma shape for zones without an estimated dispersion parameter.",
    )
    parser.add_argument(
        "--surge-probability-daily",
        type=float,
        default=0.10,
        help="Probability that a simulated day includes a regional demand surge.",
    )
    parser.add_argument(
        "--surge-duration-hours",
        type=int,
        default=4,
        help="Duration of a simulated regional demand surge.",
    )
    parser.add_argument(
        "--surge-multiplier-mean",
        type=float,
        default=1.65,
        help="Average demand multiplier during simulated regional surges.",
    )
    parser.add_argument("--seed", type=int, default=109)
    parser.add_argument("--output-dir", type=Path, default=Path("dashboard/public/data"))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.refresh_real_data:
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "process_bay_area_ems.py")]
        if not args.refresh_download_sanjose:
            cmd.append("--no-download-sanjose")
        subprocess.run(cmd, check=True)
    if args.refresh_station_roster or args.refresh_real_data:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent / "build_station_roster.py")],
            check=True,
        )
    config = BackendConfig(
        gamma_poisson_shape=args.gamma_poisson_shape,
        surge_probability_daily=args.surge_probability_daily,
        surge_duration_hours=args.surge_duration_hours,
        surge_multiplier_mean=args.surge_multiplier_mean,
    )
    if args.precompute_service_target_library:
        payload = precompute_service_target_library(
            zones_path=args.zones,
            bases_path=args.bases,
            output_path=args.service_target_output,
            max_ambulances=args.service_target_max_ambulances,
            new_station_count=args.service_target_new_station_count,
            max_ambulances_per_base=args.max_ambulances_per_base,
            optimization_replications=args.service_target_replications,
            seed=args.seed,
            config=config,
            new_station_fixed_cost=args.new_station_fixed_cost,
            force=args.force_service_target_precompute,
        )
        metadata = payload["metadata"]
        print("\nService target library:")
        print(f"- {args.service_target_output}")
        print(f"- max ambulances: {metadata['max_ambulances']}")
        print(f"- candidate stations evaluated: {metadata['candidate_stations_evaluated']}")
        print(f"- plans: {len(payload['plans'])}")
        return
    result = run_backend(
        zones_path=args.zones,
        bases_path=args.bases,
        output_dir=args.output_dir,
        k_ambulances=args.ambulances,
        optimization_replications=args.optimization_replications,
        evaluation_replications=args.evaluation_replications,
        seed=args.seed,
        config=config,
        max_ambulances_per_base=args.max_ambulances_per_base,
        allow_new_stations=args.allow_new_stations,
        new_station_count=args.new_station_count,
        new_station_fixed_cost=args.new_station_fixed_cost,
        reverse_geocode_stations=args.reverse_geocode_stations,
    )
    print(f"Predicted EMS calls per day: {result['zones']['predicted_lambda'].sum():.2f}")
    print("\nModeled baseline allocation:")
    print(result["current_allocation"].to_string())
    print("\nOptimized allocation:")
    print(result["optimized_allocation"].to_string())
    print("\nResponse-time comparison:")
    for label, evaluation_key in [
        ("Modeled baseline", "current_evaluation"),
        ("Optimized", "optimized_evaluation"),
    ]:
        summary = result[evaluation_key].summary
        print(
            f"- {label}: average {summary['average_response_time']:.2f} min, "
            f"median {summary['median_response_time']:.2f} min, "
            f"p90 {summary['p90_response_time']:.2f} min, "
            f"P(>8 min) {summary['probability_over_8']:.1%}"
        )
    print("\nFrontend JSON:")
    for path in result["files"]:
        print(f"- {path}")


if __name__ == "__main__":
    main()
