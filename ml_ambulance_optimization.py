"""ML-driven EMS demand forecasting and ambulance placement optimization.

This extension predicts hourly EMS demand for each geographic zone, samples
calls from the predicted Poisson rates, and places ambulances with a greedy
Monte Carlo search. It reuses the original project's dispatch engine so busy
ambulances, queueing, service time, and traffic uncertainty remain part of the
simulation.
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ambulance_simulation import (
    SimulationConfig,
    _allocation_series,
    compute_response_time,
    load_data,
)


@dataclass
class ModelTrainingResult:
    """Fitted demand models, held-out metrics, and best-model predictions."""

    models: dict[str, Pipeline]
    metrics: pd.DataFrame
    test_predictions: pd.DataFrame
    best_model_name: str


@dataclass
class MLEvaluationResult:
    """Repeated simulation outputs for one ambulance placement strategy."""

    summary: dict[str, float | int]
    replication_metrics: pd.DataFrame
    response_records: pd.DataFrame
    zone_metrics: pd.DataFrame


DEMAND_FEATURES = [
    "zone_id",
    "population",
    "median_age",
    "income",
    "hour_of_day",
    "day_of_week",
    "weekend",
    "weather_severity",
    "previous_call_count",
    "hour_sin",
    "hour_cos",
]
CATEGORICAL_FEATURES = ["zone_id", "day_of_week"]
NUMERIC_FEATURES = [feature for feature in DEMAND_FEATURES if feature not in CATEGORICAL_FEATURES]
TARGET = "observed_ems_call_count"


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    featured = frame.copy()
    featured["hour_sin"] = np.sin(2.0 * np.pi * featured["hour_of_day"] / 24.0)
    featured["hour_cos"] = np.cos(2.0 * np.pi * featured["hour_of_day"] / 24.0)
    return featured


def _zone_demographics(zones: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Attach stable synthetic demographic attributes when they are unavailable."""

    demographics = zones.copy()
    rng = np.random.default_rng(seed)
    if "median_age" not in demographics:
        age_share = demographics.get("age_65_pct", pd.Series(0.16, index=demographics.index))
        demographics["median_age"] = np.clip(
            28.0 + 64.0 * age_share.to_numpy(dtype=float) + rng.normal(0.0, 2.2, len(zones)),
            29.0,
            51.0,
        )
    if "income" not in demographics:
        demographics["income"] = np.clip(
            rng.normal(68_000.0, 16_000.0, len(zones)),
            31_000.0,
            125_000.0,
        )
    return demographics


def generate_synthetic_demand_data(
    zones: pd.DataFrame,
    n_days: int = 70,
    seed: int = 109,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate hourly zone-time observations with realistic count patterns.

    The generated target is a Poisson draw whose rate depends on demographics,
    time of day, weekend status, weather, and the previous hourly count.
    """

    if n_days < 7:
        raise ValueError("n_days must be at least 7 for a meaningful time split.")
    _require_columns(zones, {"zone_id", "x", "y", "population"}, "zones")
    zone_data = _zone_demographics(zones, seed)
    rng = np.random.default_rng(seed + 1)
    start_date = pd.Timestamp("2026-01-05")
    previous_counts = {zone_id: 0 for zone_id in zone_data["zone_id"]}
    rows: list[dict[str, object]] = []

    for day_index in range(n_days):
        date = start_date + pd.Timedelta(days=day_index)
        day_of_week = int(date.dayofweek)
        weekend = int(day_of_week >= 5)
        daily_weather = float(
            np.clip(rng.gamma(shape=1.25, scale=0.65) + rng.binomial(1, 0.08) * 1.5, 0.0, 4.0)
        )
        for hour in range(24):
            rush_hour = 0.30 * int(hour in {7, 8, 9, 16, 17, 18})
            overnight = -0.30 * int(hour in {0, 1, 2, 3, 4, 5})
            hour_wave = 0.18 * np.sin(2.0 * np.pi * (hour - 7) / 24.0)
            weather = float(np.clip(daily_weather + rng.normal(0.0, 0.18), 0.0, 4.0))
            for zone in zone_data.itertuples(index=False):
                previous_count = int(previous_counts[zone.zone_id])
                log_rate = (
                    np.log(max(float(zone.population), 1.0) / 1_000.0)
                    - 4.65
                    + 0.024 * (float(zone.median_age) - 38.0)
                    - 0.0000025 * (float(zone.income) - 65_000.0)
                    + rush_hour
                    + overnight
                    + hour_wave
                    + 0.12 * weekend
                    + 0.14 * weather
                    + 0.11 * min(previous_count, 4)
                )
                true_lambda = float(np.exp(log_rate))
                observed_count = int(rng.poisson(true_lambda))
                rows.append(
                    {
                        "timestamp": date + pd.Timedelta(hours=hour),
                        "date": date.date().isoformat(),
                        "day_index": day_index,
                        "zone_id": zone.zone_id,
                        "x": float(zone.x),
                        "y": float(zone.y),
                        "population": int(zone.population),
                        "median_age": float(zone.median_age),
                        "income": float(zone.income),
                        "hour_of_day": hour,
                        "day_of_week": day_of_week,
                        "weekend": weekend,
                        "weather_severity": weather,
                        "previous_call_count": previous_count,
                        "true_lambda": true_lambda,
                        TARGET: observed_count,
                    }
                )
                previous_counts[zone.zone_id] = observed_count
    return _add_time_features(pd.DataFrame(rows)), zone_data


def load_demand_data(
    zones: pd.DataFrame,
    demand_path: str | Path | None = None,
    n_days: int = 70,
    seed: int = 109,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load zone-time demand observations or generate synthetic observations."""

    if demand_path is None:
        return generate_synthetic_demand_data(zones, n_days=n_days, seed=seed)

    demand = pd.read_csv(demand_path, parse_dates=["timestamp"])
    required = {
        "timestamp",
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
    _require_columns(demand, required, "demand data")
    if "date" not in demand:
        demand["date"] = demand["timestamp"].dt.date.astype(str)
    if "day_index" not in demand:
        ordered_dates = {date: index for index, date in enumerate(sorted(demand["date"].unique()))}
        demand["day_index"] = demand["date"].map(ordered_dates)
    coordinates = zones[["zone_id", "x", "y"]]
    demand = demand.drop(columns=["x", "y"], errors="ignore").merge(
        coordinates, on="zone_id", how="left", validate="many_to_one"
    )
    if demand[["x", "y"]].isna().any().any():
        raise ValueError("Every demand-data zone_id must be present in the zones file.")
    demographics = zones.merge(
        demand[["zone_id", "median_age", "income"]].drop_duplicates("zone_id"),
        on="zone_id",
        how="left",
        validate="one_to_one",
    )
    return _add_time_features(demand), demographics


def _make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ]
    )


def _candidate_models(seed: int, random_forest_trees: int) -> dict[str, Pipeline]:
    models: dict[str, Pipeline] = {
        "Poisson regression": Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=True)),
                ("model", PoissonRegressor(alpha=0.05, max_iter=600)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=random_forest_trees,
                        min_samples_leaf=3,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = Pipeline(
            [
                ("preprocess", _make_preprocessor(scale_numeric=False)),
                (
                    "model",
                    XGBRegressor(
                        objective="count:poisson",
                        n_estimators=220,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    except ImportError:
        pass
    return models


def train_demand_models(
    demand_data: pd.DataFrame,
    train_fraction: float = 0.80,
    seed: int = 109,
    random_forest_trees: int = 160,
) -> ModelTrainingResult:
    """Train count-prediction models on earlier days and evaluate later days."""

    _require_columns(demand_data, set(DEMAND_FEATURES) | {TARGET, "day_index"}, "demand data")
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be at least 0.5 and less than 1.0.")
    unique_days = np.sort(demand_data["day_index"].unique())
    split_index = max(1, min(len(unique_days) - 1, int(len(unique_days) * train_fraction)))
    training_days = unique_days[:split_index]
    train = demand_data[demand_data["day_index"].isin(training_days)]
    test = demand_data[~demand_data["day_index"].isin(training_days)].copy()
    if test.empty:
        raise ValueError("Demand data must contain multiple days for held-out evaluation.")

    models = _candidate_models(seed, random_forest_trees)
    metric_rows: list[dict[str, float | str]] = []
    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        model.fit(train[DEMAND_FEATURES], train[TARGET])
        lambda_hat = np.clip(model.predict(test[DEMAND_FEATURES]), 0.001, None)
        predictions[name] = lambda_hat
        metric_rows.append(
            {
                "model": name,
                "mae": float(mean_absolute_error(test[TARGET], lambda_hat)),
                "rmse": float(np.sqrt(mean_squared_error(test[TARGET], lambda_hat))),
            }
        )
    metrics = pd.DataFrame(metric_rows).sort_values("rmse").reset_index(drop=True)
    best_model_name = str(metrics.iloc[0]["model"])
    test["lambda_hat"] = predictions[best_model_name]
    test["selected_model"] = best_model_name
    return ModelTrainingResult(models, metrics, test, best_model_name)


def simulate_calls_from_forecast(
    forecast_day: pd.DataFrame,
    rng: np.random.Generator,
    period_minutes: float = 60.0,
) -> pd.DataFrame:
    """Sample calls from hourly zone-level lambda_hat forecasts."""

    _require_columns(
        forecast_day,
        {"zone_id", "x", "y", "hour_of_day", "lambda_hat"},
        "forecast day",
    )
    calls: list[dict[str, float | int | str]] = []
    call_id = 1
    for row in forecast_day.itertuples(index=False):
        count = int(rng.poisson(max(float(row.lambda_hat), 0.0)))
        for _ in range(count):
            calls.append(
                {
                    "call_id": call_id,
                    "arrival_time": float(row.hour_of_day) * period_minutes
                    + float(rng.uniform(0.0, period_minutes)),
                    "zone_id": row.zone_id,
                    "zone_x": float(row.x),
                    "zone_y": float(row.y),
                }
            )
            call_id += 1
    columns = ["call_id", "arrival_time", "zone_id", "zone_x", "zone_y"]
    return pd.DataFrame(calls, columns=columns).sort_values("arrival_time").reset_index(drop=True)


def _confidence_interval(values: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    cleaned = values.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if cleaned.empty:
        return float("nan"), float("nan")
    if len(cleaned) == 1 or np.isclose(float(cleaned.std(ddof=1)), 0.0):
        value = float(cleaned.iloc[0])
        return value, value
    interval = stats.t.interval(
        confidence,
        df=len(cleaned) - 1,
        loc=float(cleaned.mean()),
        scale=float(stats.sem(cleaned)),
    )
    return float(interval[0]), float(interval[1])


def evaluate_ml_allocation(
    allocation: Mapping[str, int] | pd.Series,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    forecast: pd.DataFrame,
    config: SimulationConfig,
    n_replications: int = 60,
    seed: int = 109,
) -> MLEvaluationResult:
    """Evaluate an allocation over repeated forecast-driven simulated days."""

    if n_replications <= 0:
        raise ValueError("n_replications must be positive.")
    normalized = _allocation_series(allocation, bases)
    forecast_days = [day for _, day in forecast.groupby("date", sort=True)]
    if not forecast_days:
        raise ValueError("Forecast must include at least one date.")

    response_frames: list[pd.DataFrame] = []
    replication_rows: list[dict[str, float | int]] = []
    seed_sequences = np.random.SeedSequence(seed).spawn(n_replications)
    for replication, seed_sequence in enumerate(seed_sequences, start=1):
        rng = np.random.default_rng(seed_sequence)
        forecast_index = int(rng.integers(0, len(forecast_days)))
        selected_day = forecast_days[forecast_index]
        calls = simulate_calls_from_forecast(selected_day, rng)
        responses = compute_response_time(calls, zones, bases, normalized, config, rng)
        responses["replication"] = replication
        responses["forecast_date"] = str(selected_day.iloc[0]["date"])
        response_frames.append(responses)
        values = responses["response_time"].to_numpy(dtype=float)
        replication_rows.append(
            {
                "replication": replication,
                "call_count": len(values),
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

    responses_all = pd.concat(response_frames, ignore_index=True)
    if responses_all.empty:
        raise RuntimeError("No calls were generated across all ML-driven replications.")
    replication_metrics = pd.DataFrame(replication_rows)
    summary: dict[str, float | int] = {
        "ambulances": int(normalized.sum()),
        "total_simulated_calls": int(len(responses_all)),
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
    return MLEvaluationResult(summary, replication_metrics, responses_all, zone_metrics)


def greedy_optimize_ml(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    forecast: pd.DataFrame,
    k_ambulances: int,
    config: SimulationConfig,
    n_replications: int = 18,
    seed: int = 109,
) -> tuple[pd.Series, pd.DataFrame]:
    """Add units at the base that most reduces simulated average response time."""

    if k_ambulances <= 0:
        raise ValueError("k_ambulances must be positive.")
    allocation = pd.Series(0, index=bases["base_id"], dtype=int)
    history: list[dict[str, float | int | str]] = []
    previous_score: float | None = None
    for step in range(1, k_ambulances + 1):
        candidates: list[tuple[float, str]] = []
        for base_id in bases["base_id"]:
            candidate = allocation.copy()
            candidate.loc[base_id] += 1
            evaluation = evaluate_ml_allocation(
                candidate,
                zones,
                bases,
                forecast,
                config,
                n_replications=n_replications,
                seed=seed,
            )
            candidates.append((float(evaluation.summary["average_response_time"]), base_id))
        score, chosen_base = min(candidates, key=lambda candidate: candidate[0])
        allocation.loc[chosen_base] += 1
        history.append(
            {
                "step": step,
                "added_base": chosen_base,
                "average_response_time": score,
                "average_response_time_improvement": (
                    np.nan if previous_score is None else previous_score - score
                ),
            }
        )
        previous_score = score
    allocation.name = "ambulances"
    return allocation, pd.DataFrame(history)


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
    raw_counts = k_ambulances * catchment_population / catchment_population.sum()
    counts = np.floor(raw_counts).astype(int)
    remainder_order = np.argsort(-(raw_counts - counts))
    counts[remainder_order[: k_ambulances - int(counts.sum())]] += 1
    return pd.Series(counts, index=bases["base_id"], dtype=int, name="ambulances")


def compare_ml_strategies(
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    forecast: pd.DataFrame,
    k_ambulances: int,
    config: SimulationConfig,
    greedy_allocation: pd.Series,
    n_replications: int = 80,
    seed: int = 109,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, MLEvaluationResult]]:
    """Compare ML-greedy placement against random and population baselines."""

    rng = np.random.default_rng(seed + 109)
    strategies = {
        "ML greedy optimized": _allocation_series(greedy_allocation, bases),
        "Random placement": pd.Series(
            rng.multinomial(k_ambulances, np.repeat(1.0 / len(bases), len(bases))),
            index=bases["base_id"],
            dtype=int,
        ),
        "Population proportional": _population_proportional_allocation(
            zones, bases, k_ambulances
        ),
    }
    summary_rows: list[dict[str, float | int | str]] = []
    allocation_rows: list[dict[str, float | int | str]] = []
    evaluations: dict[str, MLEvaluationResult] = {}
    for strategy, allocation in strategies.items():
        evaluation = evaluate_ml_allocation(
            allocation,
            zones,
            bases,
            forecast,
            config,
            n_replications=n_replications,
            seed=seed,
        )
        evaluations[strategy] = evaluation
        summary_rows.append({"strategy": strategy, **evaluation.summary})
        for base_id, count in allocation.items():
            allocation_rows.append(
                {"strategy": strategy, "base_id": base_id, "ambulances": int(count)}
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(allocation_rows), evaluations


def underserved_zones_before_after(
    evaluations: dict[str, MLEvaluationResult],
) -> pd.DataFrame:
    """Compare zone-level service before and after greedy optimization."""

    before = evaluations["Random placement"].zone_metrics[
        ["zone_id", "average_response_time", "probability_over_8"]
    ].rename(
        columns={
            "average_response_time": "before_average_response_time",
            "probability_over_8": "before_probability_over_8",
        }
    )
    after = evaluations["ML greedy optimized"].zone_metrics[
        ["zone_id", "average_response_time", "probability_over_8"]
    ].rename(
        columns={
            "average_response_time": "after_average_response_time",
            "probability_over_8": "after_probability_over_8",
        }
    )
    comparison = before.merge(after, on="zone_id", how="outer")
    comparison["average_response_time_improvement"] = (
        comparison["before_average_response_time"] - comparison["after_average_response_time"]
    )
    return comparison.sort_values("after_average_response_time", ascending=False)


def _plot_demand_heatmap(forecast: pd.DataFrame, output_path: Path) -> None:
    heatmap = forecast.pivot_table(
        index="zone_id", columns="hour_of_day", values="lambda_hat", aggfunc="mean"
    ).sort_index()
    fig, ax = plt.subplots(figsize=(12, 7))
    image = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd")
    ax.set_title("Predicted hourly EMS demand by zone", fontweight="bold")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Geographic zone")
    ax.set_xticks(np.arange(0, 24, 2), np.arange(0, 24, 2))
    ax.set_yticks(np.arange(len(heatmap.index)), heatmap.index)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Predicted calls per hour")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_response_time_heatmap(
    zones: pd.DataFrame,
    evaluations: dict[str, MLEvaluationResult],
    output_path: Path,
) -> None:
    before = evaluations["Random placement"].zone_metrics
    after = evaluations["ML greedy optimized"].zone_metrics
    minimum = float(
        min(before["average_response_time"].min(), after["average_response_time"].min())
    )
    maximum = float(
        max(before["average_response_time"].max(), after["average_response_time"].max())
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharex=True, sharey=True)
    scatter = None
    for ax, frame, title in [
        (axes[0], before, "Before optimization: random placement"),
        (axes[1], after, "After optimization: ML greedy placement"),
    ]:
        scatter = ax.scatter(
            frame["x"],
            frame["y"],
            s=45 + frame["population"] / 38.0,
            c=frame["average_response_time"],
            cmap="YlOrRd",
            vmin=minimum,
            vmax=maximum,
            edgecolor="black",
            linewidth=0.55,
        )
        for zone in frame.itertuples(index=False):
            ax.annotate(zone.zone_id, (zone.x, zone.y), xytext=(4, 4), textcoords="offset points")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("X coordinate (miles)")
    axes[0].set_ylabel("Y coordinate (miles)")
    fig.subplots_adjust(left=0.07, right=0.86, bottom=0.11, top=0.84, wspace=0.10)
    colorbar_axis = fig.add_axes([0.89, 0.16, 0.018, 0.66])
    colorbar = fig.colorbar(scatter, cax=colorbar_axis)
    colorbar.set_label("Average response time (minutes)")
    fig.suptitle("Response-time heatmap: underserved zones before and after optimization", fontweight="bold")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_strategy_comparison(summary: pd.DataFrame, output_path: Path) -> None:
    strategies = summary["strategy"].tolist()
    colors = ["#1565C0", "#EF6C00", "#2E7D32"]
    x = np.arange(len(strategies))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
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
    probability = summary["probability_over_8"].to_numpy(dtype=float) * 100.0
    probability_error = np.vstack(
        [
            probability - summary["probability_over_8_ci_low"].to_numpy(dtype=float) * 100.0,
            summary["probability_over_8_ci_high"].to_numpy(dtype=float) * 100.0 - probability,
        ]
    )
    axes[1].bar(x, probability, color=colors, yerr=probability_error, capsize=5)
    axes[1].set_title("Calls exceeding 8 minutes")
    axes[1].set_ylabel("Percent of calls (95% CI)")
    axes[1].set_xticks(x, strategies, rotation=15, ha="right")
    fig.suptitle("ML-informed ambulance placement comparison", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_predicted_vs_actual(
    predictions: pd.DataFrame, metrics: pd.DataFrame, model_name: str, output_path: Path
) -> None:
    metric = metrics[metrics["model"] == model_name].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        predictions[TARGET],
        predictions["lambda_hat"],
        alpha=0.25,
        s=18,
        color="#1565C0",
        edgecolor="none",
    )
    limit = max(float(predictions[TARGET].max()), float(predictions["lambda_hat"].max()), 1.0)
    ax.plot([0.0, limit], [0.0, limit], color="#C62828", linestyle="--", linewidth=1.5)
    ax.set_title(f"Predicted vs. actual hourly EMS demand\nSelected model: {model_name}", fontweight="bold")
    ax.set_xlabel("Observed calls for zone-hour")
    ax.set_ylabel("Predicted lambda_hat")
    ax.text(
        0.97,
        0.06,
        f"MAE = {metric['mae']:.3f}\nRMSE = {metric['rmse']:.3f}",
        transform=ax.transAxes,
        ha="right",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#BDBDBD"},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_model_metrics(metrics: pd.DataFrame, output_path: Path) -> None:
    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.bar(x - width / 2, metrics["mae"], width, label="MAE", color="#1565C0")
    ax.bar(x + width / 2, metrics["rmse"], width, label="RMSE", color="#EF6C00")
    ax.set_title("Held-out demand prediction accuracy", fontweight="bold")
    ax.set_ylabel("Calls per zone-hour")
    ax.set_xticks(x, metrics["model"], rotation=12, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ml_results(
    forecast: pd.DataFrame,
    training: ModelTrainingResult,
    summary: pd.DataFrame,
    evaluations: dict[str, MLEvaluationResult],
    zones: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Save demand, prediction, response-time, and strategy visualizations."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    generated = [
        output_path / "demand_heatmap.png",
        output_path / "response_time_heatmap.png",
        output_path / "strategy_comparison.png",
        output_path / "predicted_vs_actual.png",
        output_path / "model_metrics.png",
    ]
    _plot_demand_heatmap(forecast, generated[0])
    _plot_response_time_heatmap(zones, evaluations, generated[1])
    _plot_strategy_comparison(summary, generated[2])
    _plot_predicted_vs_actual(
        training.test_predictions, training.metrics, training.best_model_name, generated[3]
    )
    _plot_model_metrics(training.metrics, generated[4])
    return generated


def save_ml_results(
    output_dir: str | Path,
    zones: pd.DataFrame,
    bases: pd.DataFrame,
    demand_data: pd.DataFrame,
    training: ModelTrainingResult,
    summary: pd.DataFrame,
    allocations: pd.DataFrame,
    greedy_history: pd.DataFrame,
    underserved: pd.DataFrame,
    config: SimulationConfig,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    zones.to_csv(output_path / "zones.csv", index=False)
    bases.to_csv(output_path / "candidate_bases.csv", index=False)
    demand_data.to_csv(output_path / "synthetic_zone_time_demand.csv", index=False)
    training.test_predictions.to_csv(output_path / "test_demand_predictions.csv", index=False)
    training.metrics.to_csv(output_path / "ml_model_metrics.csv", index=False)
    summary.to_csv(output_path / "strategy_summary.csv", index=False)
    allocations.to_csv(output_path / "strategy_allocations.csv", index=False)
    greedy_history.to_csv(output_path / "greedy_history.csv", index=False)
    underserved.to_csv(output_path / "underserved_zones_before_after.csv", index=False)
    with (output_path / "simulation_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(asdict(config), config_file, indent=2)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zones", type=Path, help="Optional zones CSV used by the original project.")
    parser.add_argument("--bases", type=Path, help="Optional candidate-bases CSV.")
    parser.add_argument("--demand-data", type=Path, help="Optional real zone-time demand CSV.")
    parser.add_argument("--days", type=int, default=70, help="Synthetic history length.")
    parser.add_argument("--ambulances", type=int, default=8, help="Number of ambulances K.")
    parser.add_argument(
        "--optimization-replications",
        type=int,
        default=18,
        help="Simulated days used for each greedy candidate.",
    )
    parser.add_argument(
        "--evaluation-replications",
        type=int,
        default=80,
        help="Simulated days used for final comparison.",
    )
    parser.add_argument("--random-forest-trees", type=int, default=160)
    parser.add_argument("--seed", type=int, default=109)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_ml"))
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    config = SimulationConfig()
    zones, bases = load_data(args.zones, args.bases, seed=args.seed)
    demand_data, zones = load_demand_data(
        zones, args.demand_data, n_days=args.days, seed=args.seed
    )
    training = train_demand_models(
        demand_data, seed=args.seed, random_forest_trees=args.random_forest_trees
    )
    forecast = training.test_predictions
    greedy_allocation, greedy_history = greedy_optimize_ml(
        zones,
        bases,
        forecast,
        args.ambulances,
        config,
        n_replications=args.optimization_replications,
        seed=args.seed,
    )
    summary, allocations, evaluations = compare_ml_strategies(
        zones,
        bases,
        forecast,
        args.ambulances,
        config,
        greedy_allocation,
        n_replications=args.evaluation_replications,
        seed=args.seed,
    )
    underserved = underserved_zones_before_after(evaluations)
    save_ml_results(
        args.output_dir,
        zones,
        bases,
        demand_data,
        training,
        summary,
        allocations,
        greedy_history,
        underserved,
        config,
    )
    generated_plots = plot_ml_results(
        forecast, training, summary, evaluations, zones, args.output_dir
    )

    print("Demand-model comparison:")
    print(training.metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected demand model: {training.best_model_name}")
    print("\nML-greedy allocation:")
    print(greedy_allocation.to_string())
    print("\nAmbulance strategy comparison:")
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
    print("\nMost underserved zones after optimization:")
    print(
        underserved.head(5).to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    print("\nPlots:")
    for plot_path in generated_plots:
        print(f"- {plot_path}")


if __name__ == "__main__":
    main()
