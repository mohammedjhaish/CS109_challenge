"""Monte Carlo simulation and greedy optimization for ambulance placement.

The model uses a Poisson process for daily EMS call volume. Conditional on the
number of calls, emergency locations follow a multinomial distribution over
geographic zones. Ambulances are dispatched through a small discrete-event
simulation so that busy units and queueing affect response times.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters controlling demand, travel, and optimization scoring."""

    base_rate_per_1000: float = 0.28
    age_weight: float = 0.75
    risk_weight: float = 0.65
    average_speed_mph: float = 30.0
    traffic_noise_mean_minutes: float = 1.25
    traffic_noise_sigma: float = 0.45
    service_time_mean_minutes: float = 38.0
    service_time_sigma: float = 0.35
    return_trip_multiplier: float = 0.90
    no_available_penalty_minutes: float = 1.50
    response_threshold_minutes: float = 8.0
    exceedance_weight_minutes: float = 12.0
    simulation_horizon_minutes: float = 24.0 * 60.0


@dataclass
class EvaluationResult:
    """Outputs from repeated simulation of one ambulance allocation."""

    summary: dict[str, float | int]
    replication_metrics: pd.DataFrame
    response_records: pd.DataFrame
    zone_metrics: pd.DataFrame


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_data(
    zones_path: str | Path | None = None,
    bases_path: str | Path | None = None,
    seed: int = 109,
    n_zones: int = 25,
    n_bases: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load zone/base CSV files or generate a synthetic city.

    Coordinates are interpreted as miles in a local Cartesian coordinate
    system. Synthetic data is intentionally reproducible for use in a report.
    """

    if (zones_path is None) != (bases_path is None):
        raise ValueError("Provide both zones_path and bases_path, or neither.")

    if zones_path is not None and bases_path is not None:
        zones = pd.read_csv(zones_path)
        bases = pd.read_csv(bases_path)
        _require_columns(
            zones,
            {"zone_id", "x", "y", "population", "age_65_pct", "risk_index"},
            "zones",
        )
        _require_columns(bases, {"base_id", "x", "y"}, "bases")
        return zones.copy(), bases.copy()

    rng = np.random.default_rng(seed)
    centers = np.array([[3.0, 3.0], [8.5, 3.5], [5.8, 8.0]])
    center_ids = rng.choice(len(centers), size=n_zones, p=[0.36, 0.38, 0.26])
    zone_xy = centers[center_ids] + rng.normal(0.0, [1.25, 1.05], size=(n_zones, 2))
    zone_xy[:, 0] = np.clip(zone_xy[:, 0], 0.5, 11.5)
    zone_xy[:, 1] = np.clip(zone_xy[:, 1], 0.5, 9.5)

    population = rng.integers(1_800, 8_500, size=n_zones)
    age_65_pct = np.clip(rng.normal(0.165, 0.055, size=n_zones), 0.07, 0.33)
    risk_index = np.clip(rng.lognormal(mean=0.0, sigma=0.22, size=n_zones), 0.65, 1.55)
    zones = pd.DataFrame(
        {
            "zone_id": [f"Z{i + 1:02d}" for i in range(n_zones)],
            "x": zone_xy[:, 0],
            "y": zone_xy[:, 1],
            "population": population,
            "age_65_pct": age_65_pct,
            "risk_index": risk_index,
        }
    )

    base_xy = np.array(
        [
            [2.2, 2.0],
            [4.0, 3.7],
            [7.2, 2.4],
            [9.8, 4.2],
            [5.1, 5.8],
            [6.4, 8.3],
            [9.0, 7.4],
            [1.8, 7.2],
        ]
    )
    if n_bases != len(base_xy):
        base_xy = np.column_stack(
            [rng.uniform(1.0, 11.0, size=n_bases), rng.uniform(1.0, 9.0, size=n_bases)]
        )
    bases = pd.DataFrame(
        {
            "base_id": [f"B{i + 1:02d}" for i in range(n_bases)],
            "x": base_xy[:, 0],
            "y": base_xy[:, 1],
        }
    )
    return zones, bases


def estimate_lambda(
    zones: pd.DataFrame,
    base_rate_per_1000: float = 0.28,
    age_weight: float = 0.75,
    risk_weight: float = 0.65,
) -> pd.DataFrame:
    """Estimate each zone's daily Poisson rate from population and risk."""

    _require_columns(
        zones,
        {"zone_id", "x", "y", "population", "age_65_pct", "risk_index"},
        "zones",
    )
    estimated = zones.copy()
    average_age_share = float(estimated["age_65_pct"].mean())
    estimated["age_multiplier"] = (
        1.0 + age_weight * (estimated["age_65_pct"] / average_age_share - 1.0)
    ).clip(lower=0.45)
    estimated["risk_multiplier"] = (
        1.0 + risk_weight * (estimated["risk_index"] - 1.0)
    ).clip(lower=0.45)
    estimated["lambda_daily"] = (
        estimated["population"]
        / 1_000.0
        * base_rate_per_1000
        * estimated["age_multiplier"]
        * estimated["risk_multiplier"]
    )
    total_lambda = float(estimated["lambda_daily"].sum())
    if total_lambda <= 0:
        raise ValueError("Estimated daily demand must be positive.")
    estimated["demand_probability"] = estimated["lambda_daily"] / total_lambda
    return estimated


def simulate_calls(
    zones: pd.DataFrame,
    rng: np.random.Generator,
    horizon_minutes: float = 24.0 * 60.0,
) -> pd.DataFrame:
    """Draw one day of emergency calls.

    Independent zone-level Poisson counts are equivalent to drawing a Poisson
    citywide total and then a multinomial split using normalized lambdas.
    """

    _require_columns(zones, {"zone_id", "x", "y", "lambda_daily"}, "zones")
    total_lambda = float(zones["lambda_daily"].sum())
    n_calls = int(rng.poisson(total_lambda))
    columns = ["call_id", "arrival_time", "zone_id", "zone_x", "zone_y"]
    if n_calls == 0:
        return pd.DataFrame(columns=columns)

    probabilities = zones["lambda_daily"].to_numpy(dtype=float) / total_lambda
    zone_counts = rng.multinomial(n_calls, probabilities)
    zone_indexes = np.repeat(np.arange(len(zones)), zone_counts)
    rng.shuffle(zone_indexes)
    arrival_times = np.sort(rng.uniform(0.0, horizon_minutes, size=n_calls))
    selected_zones = zones.iloc[zone_indexes]
    return pd.DataFrame(
        {
            "call_id": np.arange(1, n_calls + 1),
            "arrival_time": arrival_times,
            "zone_id": selected_zones["zone_id"].to_numpy(),
            "zone_x": selected_zones["x"].to_numpy(dtype=float),
            "zone_y": selected_zones["y"].to_numpy(dtype=float),
        }
    )


def _allocation_series(
    allocation: Mapping[str, int] | pd.Series, bases: pd.DataFrame
) -> pd.Series:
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


def _expand_ambulances(
    allocation: Mapping[str, int] | pd.Series, bases: pd.DataFrame
) -> pd.DataFrame:
    normalized = _allocation_series(allocation, bases)
    rows: list[dict[str, str | float]] = []
    for base in bases.itertuples(index=False):
        for unit_number in range(int(normalized.loc[base.base_id])):
            rows.append(
                {
                    "ambulance_id": f"{base.base_id}-A{unit_number + 1}",
                    "base_id": base.base_id,
                    "base_x": float(base.x),
                    "base_y": float(base.y),
                }
            )
    return pd.DataFrame(rows, columns=["ambulance_id", "base_id", "base_x", "base_y"])


def _lognormal_mu(mean: float, sigma: float) -> float:
    if mean <= 0:
        raise ValueError("Lognormal mean must be positive.")
    return float(np.log(mean) - sigma**2 / 2.0)


def compute_response_time(
    calls: pd.DataFrame,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    allocation: Mapping[str, int] | pd.Series,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Dispatch ambulances chronologically and return call-level outcomes.

    Available units are ranked by travel time. If every unit is busy, the
    chosen unit minimizes queue wait plus travel time and incurs a dispatch
    penalty representing the operational cost of an overloaded system.
    """

    del zones  # Locations are already attached to calls by simulate_calls().
    result_columns = [
        *calls.columns,
        "ambulance_id",
        "base_id",
        "dispatch_type",
        "wait_time",
        "travel_time",
        "dispatch_penalty",
        "service_time",
        "response_time",
    ]
    if calls.empty:
        return pd.DataFrame(columns=result_columns)

    ambulances = _expand_ambulances(allocation, bases)
    if ambulances.empty:
        no_service = calls.copy()
        no_service["ambulance_id"] = None
        no_service["base_id"] = None
        no_service["dispatch_type"] = "no_ambulance"
        no_service["wait_time"] = np.inf
        no_service["travel_time"] = np.inf
        no_service["dispatch_penalty"] = np.inf
        no_service["service_time"] = np.nan
        no_service["response_time"] = np.inf
        return no_service[result_columns]

    available_at = np.zeros(len(ambulances), dtype=float)
    unit_x = ambulances["base_x"].to_numpy(dtype=float)
    unit_y = ambulances["base_y"].to_numpy(dtype=float)
    traffic_mu = _lognormal_mu(
        config.traffic_noise_mean_minutes, config.traffic_noise_sigma
    )
    service_mu = _lognormal_mu(
        config.service_time_mean_minutes, config.service_time_sigma
    )
    records: list[dict[str, object]] = []

    for call in calls.itertuples(index=False):
        distance = np.hypot(unit_x - float(call.zone_x), unit_y - float(call.zone_y))
        traffic_noise = rng.lognormal(
            mean=traffic_mu, sigma=config.traffic_noise_sigma, size=len(ambulances)
        )
        travel_time = distance / config.average_speed_mph * 60.0 + traffic_noise
        wait_time = np.maximum(available_at - float(call.arrival_time), 0.0)
        available_mask = wait_time == 0.0

        if available_mask.any():
            candidate_score = np.where(available_mask, travel_time, np.inf)
            chosen = int(np.argmin(candidate_score))
            dispatch_type = "available"
            dispatch_penalty = 0.0
        else:
            candidate_score = wait_time + travel_time
            chosen = int(np.argmin(candidate_score))
            dispatch_type = "queued"
            dispatch_penalty = config.no_available_penalty_minutes

        service_time = float(rng.lognormal(mean=service_mu, sigma=config.service_time_sigma))
        chosen_wait = float(wait_time[chosen])
        chosen_travel = float(travel_time[chosen])
        response_time = chosen_wait + chosen_travel + dispatch_penalty
        available_at[chosen] = (
            float(call.arrival_time)
            + response_time
            + service_time
            + config.return_trip_multiplier * chosen_travel
        )
        unit = ambulances.iloc[chosen]
        record = call._asdict()
        record.update(
            {
                "ambulance_id": unit["ambulance_id"],
                "base_id": unit["base_id"],
                "dispatch_type": dispatch_type,
                "wait_time": chosen_wait,
                "travel_time": chosen_travel,
                "dispatch_penalty": dispatch_penalty,
                "service_time": service_time,
                "response_time": response_time,
            }
        )
        records.append(record)

    return pd.DataFrame.from_records(records, columns=result_columns)


def _confidence_interval(values: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    cleaned = values.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if cleaned.empty:
        return float("nan"), float("nan")
    if len(cleaned) == 1 or np.isclose(float(cleaned.std(ddof=1)), 0.0):
        point = float(cleaned.iloc[0])
        return point, point
    interval = stats.t.interval(
        confidence,
        df=len(cleaned) - 1,
        loc=float(cleaned.mean()),
        scale=float(stats.sem(cleaned)),
    )
    return float(interval[0]), float(interval[1])


def evaluate_allocation(
    allocation: Mapping[str, int] | pd.Series,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    config: SimulationConfig,
    n_replications: int = 100,
    seed: int = 2026,
) -> EvaluationResult:
    """Evaluate an allocation over repeated simulated days with 95% CIs."""

    if n_replications <= 0:
        raise ValueError("n_replications must be positive.")
    normalized = _allocation_series(allocation, bases)
    response_frames: list[pd.DataFrame] = []
    replication_rows: list[dict[str, float | int]] = []
    seed_sequences = np.random.SeedSequence(seed).spawn(n_replications)

    for replication, seed_sequence in enumerate(seed_sequences, start=1):
        rng = np.random.default_rng(seed_sequence)
        calls = simulate_calls(zones, rng, config.simulation_horizon_minutes)
        responses = compute_response_time(calls, zones, bases, normalized, config, rng)
        responses["replication"] = replication
        response_frames.append(responses)
        values = responses["response_time"].to_numpy(dtype=float)
        replication_rows.append(
            {
                "replication": replication,
                "call_count": len(responses),
                "average_response_time": float(np.mean(values)) if len(values) else np.nan,
                "median_response_time": float(np.median(values)) if len(values) else np.nan,
                "p90_response_time": (
                    float(np.percentile(values, 90)) if len(values) else np.nan
                ),
                "probability_over_8": (
                    float(np.mean(values > config.response_threshold_minutes))
                    if len(values)
                    else np.nan
                ),
            }
        )

    responses_all = pd.concat(response_frames, ignore_index=True)
    replication_metrics = pd.DataFrame(replication_rows)
    response_values = responses_all["response_time"].to_numpy(dtype=float)
    if len(response_values) == 0:
        raise RuntimeError("No calls were generated across all replications.")

    summary: dict[str, float | int] = {
        "ambulances": int(normalized.sum()),
        "total_simulated_calls": int(len(response_values)),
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
    summary["objective_score"] = float(
        summary["average_response_time"]
        + config.exceedance_weight_minutes * summary["probability_over_8"]
    )

    zone_metrics = (
        responses_all.groupby("zone_id")["response_time"]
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
    return EvaluationResult(summary, replication_metrics, responses_all, zone_metrics)


def greedy_optimize(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    k_ambulances: int,
    config: SimulationConfig,
    n_replications: int = 35,
    seed: int = 2026,
) -> tuple[pd.Series, pd.DataFrame]:
    """Add ambulances one at a time at the base with the best MC improvement."""

    if k_ambulances <= 0:
        raise ValueError("k_ambulances must be positive.")
    allocation = pd.Series(0, index=bases["base_id"], dtype=int)
    history_rows: list[dict[str, float | int | str]] = []
    previous_score: float | None = None

    for step in range(1, k_ambulances + 1):
        candidates: list[tuple[float, str, dict[str, float | int]]] = []
        for base_id in bases["base_id"]:
            candidate = allocation.copy()
            candidate.loc[base_id] += 1
            evaluation = evaluate_allocation(
                candidate,
                zones,
                bases,
                config,
                n_replications=n_replications,
                seed=seed,
            )
            score = float(evaluation.summary["objective_score"])
            candidates.append((score, base_id, evaluation.summary))

        score, chosen_base, summary = min(candidates, key=lambda candidate: candidate[0])
        allocation.loc[chosen_base] += 1
        history_rows.append(
            {
                "step": step,
                "added_base": chosen_base,
                "objective_score": score,
                "objective_improvement": (
                    np.nan if previous_score is None else previous_score - score
                ),
                "average_response_time": summary["average_response_time"],
                "probability_over_8": summary["probability_over_8"],
            }
        )
        previous_score = score

    allocation.name = "ambulances"
    return allocation, pd.DataFrame(history_rows)


def _population_proportional_allocation(
    zones: pd.DataFrame, bases: pd.DataFrame, k_ambulances: int
) -> pd.Series:
    distances = np.hypot(
        zones["x"].to_numpy()[:, None] - bases["x"].to_numpy()[None, :],
        zones["y"].to_numpy()[:, None] - bases["y"].to_numpy()[None, :],
    )
    nearest_base_indexes = np.argmin(distances, axis=1)
    catchment_population = np.bincount(
        nearest_base_indexes,
        weights=zones["population"].to_numpy(dtype=float),
        minlength=len(bases),
    )
    if np.isclose(catchment_population.sum(), 0.0):
        catchment_population = np.ones(len(bases))
    raw_counts = k_ambulances * catchment_population / catchment_population.sum()
    counts = np.floor(raw_counts).astype(int)
    remainder_order = np.argsort(-(raw_counts - counts))
    counts[remainder_order[: k_ambulances - counts.sum()]] += 1
    return pd.Series(counts, index=bases["base_id"], dtype=int, name="ambulances")


def compare_strategies(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    k_ambulances: int,
    config: SimulationConfig,
    greedy_allocation: pd.Series | None = None,
    n_replications: int = 120,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, EvaluationResult]]:
    """Compare greedy, uniform-random, and population-proportional placement."""

    if greedy_allocation is None:
        greedy_allocation, _ = greedy_optimize(
            zones, bases, k_ambulances, config, seed=seed
        )
    rng = np.random.default_rng(seed + 109)
    strategies = {
        "Greedy optimized": _allocation_series(greedy_allocation, bases),
        "Random placement": pd.Series(
            rng.multinomial(k_ambulances, np.repeat(1.0 / len(bases), len(bases))),
            index=bases["base_id"],
            dtype=int,
        ),
        "Population proportional": _population_proportional_allocation(
            zones, bases, k_ambulances
        ),
    }

    evaluations: dict[str, EvaluationResult] = {}
    summary_rows: list[dict[str, float | int | str]] = []
    allocation_rows: list[dict[str, float | int | str]] = []
    for strategy, allocation in strategies.items():
        evaluation = evaluate_allocation(
            allocation,
            zones,
            bases,
            config,
            n_replications=n_replications,
            seed=seed,
        )
        evaluations[strategy] = evaluation
        summary_rows.append({"strategy": strategy, **evaluation.summary})
        for base_id, ambulances in allocation.items():
            allocation_rows.append(
                {
                    "strategy": strategy,
                    "base_id": base_id,
                    "ambulances": int(ambulances),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(allocation_rows), evaluations


def plot_results(
    summary: pd.DataFrame,
    allocations: pd.DataFrame,
    evaluations: dict[str, EvaluationResult],
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    greedy_history: pd.DataFrame,
    output_dir: str | Path = "outputs",
) -> list[Path]:
    """Save comparison charts and an underserved-zone response-time map."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    plt.style.use("seaborn-v0_8-whitegrid")

    strategies = summary["strategy"].tolist()
    colors = ["#1565C0", "#EF6C00", "#2E7D32"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(strategies))
    average = summary["average_response_time"].to_numpy(dtype=float)
    average_error = np.vstack(
        [
            average - summary["average_response_time_ci_low"].to_numpy(dtype=float),
            summary["average_response_time_ci_high"].to_numpy(dtype=float) - average,
        ]
    )
    axes[0].bar(x, average, color=colors, yerr=average_error, capsize=5)
    axes[0].set_title("Average response time")
    axes[0].set_ylabel("Minutes (95% CI)")
    axes[0].set_xticks(x, strategies, rotation=15, ha="right")

    exceedance = summary["probability_over_8"].to_numpy(dtype=float) * 100.0
    exceedance_error = np.vstack(
        [
            exceedance
            - summary["probability_over_8_ci_low"].to_numpy(dtype=float) * 100.0,
            summary["probability_over_8_ci_high"].to_numpy(dtype=float) * 100.0
            - exceedance,
        ]
    )
    axes[1].bar(x, exceedance, color=colors, yerr=exceedance_error, capsize=5)
    axes[1].set_title("Calls exceeding 8 minutes")
    axes[1].set_ylabel("Percent of calls (95% CI)")
    axes[1].set_xticks(x, strategies, rotation=15, ha="right")
    fig.suptitle("Ambulance placement strategy comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    chart_path = output_path / "strategy_comparison.png"
    fig.savefig(chart_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(chart_path)

    greedy_zones = evaluations["Greedy optimized"].zone_metrics
    greedy_bases = allocations[allocations["strategy"] == "Greedy optimized"].merge(
        bases, on="base_id"
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        greedy_zones["x"],
        greedy_zones["y"],
        s=40 + greedy_zones["population"] / 45.0,
        c=greedy_zones["average_response_time"],
        cmap="YlOrRd",
        edgecolor="black",
        linewidth=0.55,
        alpha=0.85,
    )
    for zone in greedy_zones.itertuples(index=False):
        ax.annotate(zone.zone_id, (zone.x, zone.y), xytext=(4, 4), textcoords="offset points")
    for base in greedy_bases.itertuples(index=False):
        ax.scatter(
            base.x,
            base.y,
            marker="^",
            s=95 + 80 * base.ambulances,
            color="#0D47A1" if base.ambulances else "#90A4AE",
            edgecolor="white",
            linewidth=1.0,
            zorder=5,
        )
        ax.annotate(
            f"{base.base_id}: {base.ambulances}",
            (base.x, base.y),
            xytext=(5, -12),
            textcoords="offset points",
            fontweight="bold",
        )
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Average response time (minutes)")
    ax.set_title("Underserved-zone map under greedy placement", fontweight="bold")
    ax.set_xlabel("X coordinate (miles)")
    ax.set_ylabel("Y coordinate (miles)")
    ax.text(
        0.01,
        0.01,
        "Zone size represents population. Triangles show candidate bases and ambulance counts.",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )
    fig.tight_layout()
    map_path = output_path / "underserved_zones.png"
    fig.savefig(map_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(map_path)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        greedy_history["step"],
        greedy_history["objective_score"],
        color="#6A1B9A",
        marker="o",
        linewidth=2.0,
    )
    ax.set_title("Greedy optimization progress", fontweight="bold")
    ax.set_xlabel("Number of ambulances placed")
    ax.set_ylabel("Objective: mean minutes + exceedance penalty")
    ax.set_xticks(greedy_history["step"])
    fig.tight_layout()
    history_path = output_path / "greedy_progress.png"
    fig.savefig(history_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(history_path)
    return generated


def _save_results(
    output_dir: str | Path,
    config: SimulationConfig,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    summary: pd.DataFrame,
    allocations: pd.DataFrame,
    history: pd.DataFrame,
    evaluations: dict[str, EvaluationResult],
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    zones.to_csv(output_path / "zones.csv", index=False)
    bases.to_csv(output_path / "candidate_bases.csv", index=False)
    summary.to_csv(output_path / "strategy_summary.csv", index=False)
    allocations.to_csv(output_path / "strategy_allocations.csv", index=False)
    history.to_csv(output_path / "greedy_history.csv", index=False)
    evaluations["Greedy optimized"].zone_metrics.to_csv(
        output_path / "greedy_zone_metrics.csv", index=False
    )
    with (output_path / "simulation_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(asdict(config), config_file, indent=2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zones", type=Path, help="Optional CSV of geographic zones.")
    parser.add_argument("--bases", type=Path, help="Optional CSV of candidate bases.")
    parser.add_argument("--ambulances", type=int, default=8, help="Number of ambulances K.")
    parser.add_argument(
        "--optimization-replications",
        type=int,
        default=35,
        help="Repeated days used to score each greedy candidate.",
    )
    parser.add_argument(
        "--evaluation-replications",
        type=int,
        default=120,
        help="Repeated days used for final strategy comparison.",
    )
    parser.add_argument("--seed", type=int, default=109, help="Random seed.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    config = SimulationConfig()
    zones, bases = load_data(args.zones, args.bases, seed=args.seed)
    zones = estimate_lambda(
        zones,
        base_rate_per_1000=config.base_rate_per_1000,
        age_weight=config.age_weight,
        risk_weight=config.risk_weight,
    )
    greedy_allocation, history = greedy_optimize(
        zones,
        bases,
        args.ambulances,
        config,
        n_replications=args.optimization_replications,
        seed=args.seed,
    )
    summary, allocations, evaluations = compare_strategies(
        zones,
        bases,
        args.ambulances,
        config,
        greedy_allocation=greedy_allocation,
        n_replications=args.evaluation_replications,
        seed=args.seed,
    )
    _save_results(
        args.output_dir,
        config,
        zones,
        bases,
        summary,
        allocations,
        history,
        evaluations,
    )
    generated_plots = plot_results(
        summary, allocations, evaluations, zones, bases, history, args.output_dir
    )

    print(f"Estimated calls per day: {zones['lambda_daily'].sum():.2f}")
    print("\nGreedy allocation:")
    print(greedy_allocation.to_string())
    print("\nStrategy comparison:")
    print(
        summary[
            [
                "strategy",
                "average_response_time",
                "median_response_time",
                "p90_response_time",
                "probability_over_8",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    print("\nPlots:")
    for plot_path in generated_plots:
        print(f"- {plot_path}")


if __name__ == "__main__":
    main()
