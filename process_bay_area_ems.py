"""process_bay_area_ems.py

Standardize real EMS / fire incident datasets from multiple Bay Area cities into
one shared schema for the dashboard and optimizer.

Supported:
- San Francisco DataSF EMS dispatched calls extract
- San Jose Fire Incidents downloaded online from data.sanjoseca.gov

Important:
- Many San Jose yearly exports include `near_x` / `near_y` coordinate columns.
- Some later years can omit coordinates (street-only records). Those rows are
  skipped by default because the dashboard/optimizer needs lat/lon.

Run:
    python3 -m pip install -r requirements.txt
    python3 -m pip install requests pyproj
    python3 process_bay_area_ems.py --keep-all-sanjose

To process only one SJ year (instead of all CSVs in the folder):
    python3 process_bay_area_ems.py --sanjose-year 2021 --sanjose-only-year

To download/process all available SJ years:
    python3 process_bay_area_ems.py --sanjose-all-years --keep-all-sanjose
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
BAY_AREA_LAT_RANGE = (36.8, 38.8)
BAY_AREA_LON_RANGE = (-123.6, -121.0)

STANDARD_COLUMNS = [
    "source_city",
    "call_id",
    "incident_id",
    "call_type",
    "call_type_group",
    "received_time",
    "dispatch_time",
    "response_time",
    "on_scene_time",
    "station",
    "neighborhood",
    "lat",
    "lon",
    "dispatch_delay_min",
    "travel_time_min",
    "total_response_time_min",
]


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.columns = [
        re.sub(r"[^a-z0-9_]+", "", c.strip().lower().replace(" ", "_"))
        for c in out.columns
    ]
    return out


def _extract_wkt_point(value: object) -> tuple[float | None, float | None]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, None
    match = re.search(r"POINT\s*\(\s*([-0-9.]+)\s+([-0-9.]+)\s*\)", str(value))
    if not match:
        return None, None
    lon = float(match.group(1))
    lat = float(match.group(2))
    return lat, lon


def _best_column_match(
    columns: Iterable[str],
    include: list[str],
    exclude: list[str] | None = None,
) -> Optional[str]:
    exclude = exclude or []
    best: tuple[int, str] | None = None
    for col in columns:
        c = col.lower()
        if any(token in c for token in exclude):
            continue
        score = sum(1 for token in include if token in c)
        if score <= 0:
            continue
        if best is None or score > best[0]:
            best = (score, col)
    return best[1] if best else None


def _coerce_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def _duration_minutes(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / 60.0


def _bay_area_coordinate_mask(
    frame: pd.DataFrame,
    *,
    lat_col: str = "lat",
    lon_col: str = "lon",
) -> pd.Series:
    lat = pd.to_numeric(frame[lat_col], errors="coerce")
    lon = pd.to_numeric(frame[lon_col], errors="coerce")
    return lat.between(*BAY_AREA_LAT_RANGE) & lon.between(*BAY_AREA_LON_RANGE)


def _filter_bay_area_coordinates(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if frame.empty:
        return frame
    mask = _bay_area_coordinate_mask(frame)
    dropped = int((~mask).sum())
    if dropped:
        _log(
            f"[{label}] Dropped {dropped} row(s) outside Bay Area coordinate bounds "
            f"{BAY_AREA_LAT_RANGE} lat, {BAY_AREA_LON_RANGE} lon."
        )
    return frame.loc[mask].copy()


def _infer_duration_minutes(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if values.dropna().empty:
        return values
    p90 = float(values.dropna().quantile(0.9))
    if p90 > 120.0:
        return values / 60.0
    return values


def _year_from_text(text: str) -> Optional[int]:
    match = re.search(r"20\d{2}", text)
    return int(match.group(0)) if match else None


def download_san_jose_fire_data(
    out_dir: Path,
    *,
    year: int | None = 2022,
    all_years: bool = False,
) -> Path:
    """Download San Jose Fire Incidents CSVs.

    By default this downloads only 2022, because the later files may not include
    coordinate columns. Use --sanjose-all-years to fetch every available year.
    """
    import requests

    out_dir.mkdir(parents=True, exist_ok=True)

    package_url = "https://data.sanjoseca.gov/api/3/action/package_show?id=san-jose-fire-incidents"
    print(f"[San Jose] Checking online dataset: {package_url}")
    resp = requests.get(package_url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    resources = data.get("result", {}).get("resources", [])
    if not resources:
        raise RuntimeError("San Jose API returned no resources.")

    downloaded = 0
    matched_resources = 0

    for resource in resources:
        name = str(resource.get("name", ""))
        url = str(resource.get("url", ""))
        resource_year = _year_from_text(name + " " + url)

        if "fire incidents" not in name.lower():
            continue
        if resource_year is None:
            continue
        if not all_years and year is not None and resource_year != int(year):
            continue
        if not url.lower().split("?")[0].endswith(".csv"):
            continue

        matched_resources += 1
        filename = f"san_jose_fire_incidents_{resource_year}.csv"
        path = out_dir / filename

        if path.exists() and path.stat().st_size > 0:
            print(f"[San Jose] Already have {filename}")
            downloaded += 1
            continue

        print(f"[San Jose] Downloading {name} -> {filename}")
        file_resp = requests.get(url, timeout=180)
        file_resp.raise_for_status()
        path.write_bytes(file_resp.content)
        downloaded += 1

    if matched_resources == 0:
        chosen = "all years" if all_years else str(year)
        raise RuntimeError(f"No San Jose CSV resource matched year={chosen}.")

    print(f"[San Jose] Downloaded/found {downloaded} CSV file(s) in {out_dir}")
    return out_dir


def standardize_san_francisco(sf_csv: Path, *, max_response_minutes: float) -> pd.DataFrame:
    if not sf_csv.exists():
        _log(f"[SF] Missing file: {sf_csv}")
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    usecols = [
        "call_number",
        "unit_id",
        "incident_number",
        "call_type",
        "call_type_group",
        "received_dttm",
        "dispatch_dttm",
        "response_dttm",
        "on_scene_dttm",
        "station_area",
        "neighborhoods_analysis_boundaries",
        "case_location",
    ]

    raw = pd.read_csv(sf_csv, low_memory=False, usecols=lambda c: c in set(usecols))
    df = raw.copy()

    coords = df["case_location"].apply(_extract_wkt_point)
    df["lat"] = [c[0] for c in coords]
    df["lon"] = [c[1] for c in coords]

    for col in ["received_dttm", "dispatch_dttm", "response_dttm", "on_scene_dttm"]:
        if col in df.columns:
            df[col] = _coerce_datetime(df[col])

    df["total_response_time_min"] = _duration_minutes(df["on_scene_dttm"] - df["received_dttm"])
    df["dispatch_delay_min"] = _duration_minutes(df["dispatch_dttm"] - df["received_dttm"])
    df["travel_time_min"] = _duration_minutes(df["on_scene_dttm"] - df["dispatch_dttm"])

    df = df.dropna(subset=["lat", "lon", "total_response_time_min"]).copy()
    df = df[
        (df["total_response_time_min"] >= 0)
        & (df["total_response_time_min"] <= float(max_response_minutes))
    ].copy()

    out = pd.DataFrame(
        {
            "source_city": "San Francisco",
            "call_id": df["call_number"].astype(str),
            "incident_id": df["incident_number"].astype(str),
            "call_type": df.get("call_type"),
            "call_type_group": df.get("call_type_group"),
            "received_time": df["received_dttm"],
            "dispatch_time": df["dispatch_dttm"],
            "response_time": df.get("response_dttm"),
            "on_scene_time": df["on_scene_dttm"],
            "station": df.get("station_area"),
            "neighborhood": df.get("neighborhoods_analysis_boundaries"),
            "lat": df["lat"].astype(float),
            "lon": df["lon"].astype(float),
            "dispatch_delay_min": df["dispatch_delay_min"].astype(float),
            "travel_time_min": df["travel_time_min"].astype(float),
            "total_response_time_min": df["total_response_time_min"].astype(float),
        }
    )

    for time_col in ["received_time", "dispatch_time", "response_time", "on_scene_time"]:
        out[time_col] = pd.to_datetime(out[time_col], errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S")

    out = _filter_bay_area_coordinates(out, "SF")
    return out.reindex(columns=STANDARD_COLUMNS)


def _sanjose_call_type_group(call_type: str) -> str:
    lowered = str(call_type).lower()
    if any(token in lowered for token in ["medical", "ems", "overdose", "cardiac", "injury", "sick", "cp", "cpr", "med", "als", "bls"]):
        return "Medical/EMS"
    if any(token in lowered for token in ["fire", "smoke", "alarm", "hazmat", "gas", "explosion"]):
        return "Fire"
    if any(token in lowered for token in ["traffic", "collision", "mva", "vehicle", "tc"]):
        return "Traffic"
    return "Other"


def _convert_sanjose_near_xy_to_lat_lon(x: pd.Series, y: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Convert San Jose near_x / near_y into lat/lon.

    Handles:
    1. Already-lon/lat values.
    2. EPSG:2227 California State Plane Zone III feet, using pyproj.
    3. EPSG:3857 Web Mercator, using pyproj.

    If pyproj is missing and the coordinates are projected, this returns NaNs
    and prints a clear install message.
    """
    xnum = pd.to_numeric(x, errors="coerce")
    ynum = pd.to_numeric(y, errors="coerce")

    # Case 1: already lon/lat.
    direct_mask = xnum.between(-123.5, -120.5) & ynum.between(36.5, 38.5)
    if direct_mask.mean(skipna=True) > 0.5:
        return ynum, xnum

    try:
        from pyproj import Transformer
    except Exception:
        _log(
            "[San Jose] near_x/near_y look projected, but pyproj is not installed. "
            "Run: pip install pyproj"
        )
        return pd.Series(np.nan, index=x.index), pd.Series(np.nan, index=x.index)

    # Try likely CRS options. San Jose / Santa Clara County public-safety data
    # commonly uses California State Plane Zone III feet.
    candidates = [
        ("EPSG:2227", "NAD83 / California zone III ftUS"),
        ("EPSG:3857", "Web Mercator"),
    ]

    best_lat = pd.Series(np.nan, index=x.index, dtype=float)
    best_lon = pd.Series(np.nan, index=x.index, dtype=float)
    best_score = -1
    best_name = None

    for epsg, label in candidates:
        try:
            transformer = Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
            lon_arr, lat_arr = transformer.transform(xnum.to_numpy(), ynum.to_numpy())
            lat = pd.Series(lat_arr, index=x.index, dtype=float)
            lon = pd.Series(lon_arr, index=x.index, dtype=float)
            score = int((lat.between(36.5, 38.5) & lon.between(-123.5, -120.5)).sum())
            if score > best_score:
                best_score = score
                best_lat = lat
                best_lon = lon
                best_name = label
        except Exception:
            continue

    if best_score <= 0:
        _log("[San Jose] Could not convert near_x/near_y to Bay Area lat/lon.")
    else:
        print(f"[San Jose] Converted near_x/near_y using {best_name}; valid rows: {best_score}")

    return best_lat, best_lon


def standardize_san_jose_folder(
    sanjose_dir: Path,
    *,
    max_response_minutes: float,
    keep_ems_only: bool = True,
    allowed_years: set[int] | None = None,
) -> pd.DataFrame:
    if not sanjose_dir.exists():
        _log(f"[San Jose] Folder not found: {sanjose_dir}")
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    files = sorted(path for path in sanjose_dir.glob("*.csv") if path.is_file())
    if not files:
        _log(f"[San Jose] No CSV files found in {sanjose_dir}")
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    frames: list[pd.DataFrame] = []

    for path in files:
        if allowed_years is not None:
            year = _year_from_text(path.name)
            if year is None or year not in allowed_years:
                continue
        try:
            raw = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            _log(f"[San Jose] Failed reading {path.name}: {exc}")
            continue

        df = _canonicalize_columns(raw)
        print(f"[San Jose] Reading {path.name}: {len(df)} raw rows")

        # San Jose columns seen in downloaded files:
        # incident_no, date_time_of_event, dispatched_time, unit_on_the_way_time,
        # unit_on_scene_timestamp, final_incident_type, final_incident_category,
        # near_x, near_y, station, battalion
        #
        # Robust coordinate detection:
        # 1) Prefer near_x/near_y if present (may be projected).
        # 2) Fall back to obvious lat/lon columns if present.
        # 3) Fall back to generic x/y columns if present (treated like near_x/near_y).
        if "near_x" in df.columns and "near_y" in df.columns:
            lat, lon = _convert_sanjose_near_xy_to_lat_lon(df["near_x"], df["near_y"])
        else:
            lat_col = _best_column_match(df.columns, ["lat", "latitude"], exclude=["plate"])
            lon_col = _best_column_match(df.columns, ["lon", "lng", "longitude"], exclude=["along", "belongs"])
            if lat_col and lon_col:
                lat = pd.to_numeric(df[lat_col], errors="coerce")
                lon = pd.to_numeric(df[lon_col], errors="coerce")
            else:
                x_col = _best_column_match(df.columns, ["x"], exclude=["text", "next"])
                y_col = _best_column_match(df.columns, ["y"], exclude=["type", "year"])
                if x_col and y_col:
                    lat, lon = _convert_sanjose_near_xy_to_lat_lon(df[x_col], df[y_col])
                else:
                    # Some yearly exports can have only street_name, station, battalion; no usable coords.
                    _log(
                        f"[San Jose] {path.name}: could not find usable coordinates. "
                        f"Columns: {list(df.columns)[:40]}. Skipping because map needs lat/lon."
                    )
                    continue

        received_time = _coerce_datetime(df["date_time_of_event"]) if "date_time_of_event" in df.columns else pd.Series(pd.NaT, index=df.index)
        dispatch_time = _coerce_datetime(df["dispatched_time"]) if "dispatched_time" in df.columns else pd.Series(pd.NaT, index=df.index)
        response_time = _coerce_datetime(df["unit_on_the_way_time"]) if "unit_on_the_way_time" in df.columns else pd.Series(pd.NaT, index=df.index)
        on_scene_time = _coerce_datetime(df["unit_on_scene_timestamp"]) if "unit_on_scene_timestamp" in df.columns else pd.Series(pd.NaT, index=df.index)

        if "date_time_of_event" in df.columns and "unit_on_scene_timestamp" in df.columns:
            total_response = _duration_minutes(on_scene_time - received_time)
        else:
            # Fallback: try an existing duration column if timestamps are missing.
            duration_col = _best_column_match(
                df.columns,
                include=["response", "time", "min"],
                exclude=["date", "dttm", "timestamp", "time_of", "dispatch", "scene", "way"],
            )
            if duration_col:
                total_response = _infer_duration_minutes(df[duration_col])
            else:
                total_response = pd.Series(np.nan, index=df.index, dtype=float)

        if "date_time_of_event" in df.columns and "dispatched_time" in df.columns:
            dispatch_delay = _duration_minutes(dispatch_time - received_time)
        else:
            dispatch_delay = pd.Series(np.nan, index=df.index, dtype=float)

        if "dispatched_time" in df.columns and "unit_on_scene_timestamp" in df.columns:
            travel_time = _duration_minutes(on_scene_time - dispatch_time)
        else:
            travel_time = pd.Series(np.nan, index=df.index, dtype=float)

        call_type = (
            df["final_incident_type"].astype(str)
            if "final_incident_type" in df.columns
            else (
                df["final_incident_category"].astype(str)
                if "final_incident_category" in df.columns
                else pd.Series("Unknown", index=df.index)
            )
        )

        category = df["final_incident_category"].astype(str) if "final_incident_category" in df.columns else call_type

        out = pd.DataFrame(
            {
                "source_city": "San Jose",
                "call_id": df["incident_no"].astype(str) if "incident_no" in df.columns else pd.Series("", index=df.index),
                "incident_id": df["incident_no"].astype(str) if "incident_no" in df.columns else pd.Series("", index=df.index),
                "call_type": call_type,
                "call_type_group": category.map(_sanjose_call_type_group),
                "received_time": received_time,
                "dispatch_time": dispatch_time,
                "response_time": response_time,
                "on_scene_time": on_scene_time,
                "station": df["station"].astype(str) if "station" in df.columns else pd.Series("", index=df.index),
                "neighborhood": df["battalion"].astype(str) if "battalion" in df.columns else pd.Series("", index=df.index),
                "lat": lat,
                "lon": lon,
                "dispatch_delay_min": dispatch_delay,
                "travel_time_min": travel_time,
                "total_response_time_min": total_response,
            }
        )

        before = len(out)
        if keep_ems_only:
            out = out[out["call_type_group"].isin(["Medical/EMS"])].copy()

        after_type = len(out)
        out = out.dropna(subset=["lat", "lon", "total_response_time_min"]).copy()
        after_dropna = len(out)
        out = out[
            (out["total_response_time_min"] >= 0)
            & (out["total_response_time_min"] <= float(max_response_minutes))
        ].copy()
        out = _filter_bay_area_coordinates(out, f"San Jose {path.name}")

        print(
            f"[San Jose] {path.name}: rows raw={before}, "
            f"after_type_filter={after_type}, after_required_fields={after_dropna}, "
            f"final={len(out)}"
        )

        if out.empty:
            _log(f"[San Jose] {path.name}: 0 usable rows after filters.")
            continue

        for time_col in ["received_time", "dispatch_time", "response_time", "on_scene_time"]:
            out[time_col] = pd.to_datetime(out[time_col], errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%S")

        frames.append(out.reindex(columns=STANDARD_COLUMNS))

    if not frames:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    return pd.concat(frames, ignore_index=True)


def _zone_key(row: pd.Series) -> str:
    source_city = str(row.get("source_city") or "").strip()
    neighborhood = str(row.get("neighborhood") or "").strip()
    station = str(row.get("station") or "").strip()
    if neighborhood and neighborhood.lower() != "nan":
        return neighborhood
    if source_city.lower() == "san francisco":
        return "Unmapped San Francisco calls"
    if station and station.lower() != "nan":
        return f"Station {station}"
    try:
        lat = float(row["lat"])
        lon = float(row["lon"])
        return f"Grid {lat:.2f}, {lon:.2f}"
    except Exception:
        return "Unknown zone"


def build_zone_summaries(calls: pd.DataFrame) -> pd.DataFrame:
    if calls.empty:
        return pd.DataFrame(
            columns=[
                "zone_id",
                "zone_name",
                "source_city",
                "num_calls",
                "avg_response_time",
                "lat",
                "lon",
                "probability_over_8",
                "predicted_calls_daily",
            ]
        )

    df = calls.copy()
    df["zone_name"] = df.apply(_zone_key, axis=1)
    df["received_dt"] = pd.to_datetime(df["received_time"], errors="coerce")
    df["received_date"] = df["received_dt"].dt.date
    df["over_8"] = df["total_response_time_min"] > 8.0

    grouped = (
        df.groupby(["source_city", "zone_name"])
        .agg(
            num_calls=("call_id", "size"),
            avg_response_time=("total_response_time_min", "mean"),
            p_over_8=("over_8", "mean"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
            distinct_days=("received_date", lambda s: int(pd.Series(s).dropna().nunique())),
        )
        .reset_index()
    )

    grouped["distinct_days"] = grouped["distinct_days"].clip(lower=1)
    grouped["predicted_calls_daily"] = grouped["num_calls"] / grouped["distinct_days"]
    grouped = grouped.rename(columns={"p_over_8": "probability_over_8"})

    grouped["zone_id"] = [
        f"{city.lower().replace(' ', '_')}_zone_{i:04d}"
        for i, city in enumerate(grouped["source_city"].tolist())
    ]

    grouped["avg_response_time"] = grouped["avg_response_time"].round(2)
    grouped["probability_over_8"] = grouped["probability_over_8"].round(4)
    grouped["predicted_calls_daily"] = grouped["predicted_calls_daily"].round(3)

    return grouped[
        [
            "zone_id",
            "zone_name",
            "source_city",
            "num_calls",
            "avg_response_time",
            "lat",
            "lon",
            "predicted_calls_daily",
            "probability_over_8",
        ]
    ]


def build_zone_demand_parameters(calls: pd.DataFrame) -> pd.DataFrame:
    """Estimate hourly profiles and Gamma-Poisson dispersion by demand zone."""

    if calls.empty:
        return pd.DataFrame(columns=["source_city", "zone_name", "demand_dispersion_shape"])
    df = calls.copy()
    df["zone_name"] = df.apply(_zone_key, axis=1)
    df["received_dt"] = pd.to_datetime(df["received_time"], errors="coerce")
    df = df.dropna(subset=["received_dt"]).copy()
    df["hour_of_day"] = df["received_dt"].dt.hour
    df["received_date"] = df["received_dt"].dt.date

    hourly = (
        df.groupby(["source_city", "zone_name", "hour_of_day"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=range(24), fill_value=0)
        .astype(float)
        + 1.0
    )
    hourly = hourly.div(hourly.sum(axis=1), axis=0)
    hourly.columns = [f"hourly_weight_{hour:02d}" for hour in range(24)]

    observed_daily = (
        df.groupby(["source_city", "zone_name", "received_date"])
        .size()
        .rename("daily_calls")
        .reset_index()
    )
    # Include zero-call dates so low-volume zones do not look artificially
    # stable merely because absent days vanished during aggregation.
    daily_frames: list[pd.DataFrame] = []
    for source_city, city_calls in df.groupby("source_city"):
        city_dates = pd.date_range(
            city_calls["received_dt"].min().normalize(),
            city_calls["received_dt"].max().normalize(),
            freq="D",
        ).date
        city_zones = sorted(city_calls["zone_name"].dropna().unique())
        city_index = pd.MultiIndex.from_product(
            [[source_city], city_zones, city_dates],
            names=["source_city", "zone_name", "received_date"],
        )
        daily_frames.append(city_index.to_frame(index=False))
    daily = (
        pd.concat(daily_frames, ignore_index=True)
        .merge(
            observed_daily,
            on=["source_city", "zone_name", "received_date"],
            how="left",
        )
        .fillna({"daily_calls": 0})
    )
    dispersion = (
        daily.groupby(["source_city", "zone_name"])["daily_calls"]
        .agg(["mean", "var"])
        .fillna(0.0)
    )
    extra_variance = (dispersion["var"] - dispersion["mean"]).clip(lower=0.0)
    shape = np.where(
        extra_variance > 1e-9,
        dispersion["mean"] ** 2 / extra_variance,
        80.0,
    )
    dispersion["demand_dispersion_shape"] = np.clip(shape, 2.0, 80.0)
    return hourly.join(dispersion[["demand_dispersion_shape"]]).reset_index()


def _square_polygon(lon: float, lat: float, *, half_side_miles: float) -> list[list[list[float]]]:
    lat_delta = half_side_miles / 69.0
    lon_delta = half_side_miles / (69.0 * max(0.2, np.cos(np.deg2rad(lat))))
    return [
        [
            [lon - lon_delta, lat - lat_delta],
            [lon + lon_delta, lat - lat_delta],
            [lon + lon_delta, lat + lat_delta],
            [lon - lon_delta, lat + lat_delta],
            [lon - lon_delta, lat - lat_delta],
        ]
    ]


def zones_to_geojson(zones: pd.DataFrame) -> dict[str, object]:
    if zones.empty:
        return {"type": "FeatureCollection", "features": []}

    max_calls = int(zones["num_calls"].max()) if len(zones) else 1
    features: list[dict[str, object]] = []

    for zone in zones.itertuples(index=False):
        city = str(zone.source_city)
        county = "San Francisco County" if city == "San Francisco" else ("Santa Clara County" if city == "San Jose" else "Unknown County")

        base_half_side = 0.28 if city == "San Francisco" else 0.45
        intensity = float(zone.num_calls) / float(max_calls) if max_calls else 0.0
        half_side_miles = base_half_side * (0.75 + 0.5 * (1.0 - intensity))

        current_rt = float(zone.avg_response_time)
        predicted_calls_daily = float(zone.predicted_calls_daily)
        p_over_8 = float(zone.probability_over_8)
        optimized_rt = max(3.5, current_rt * 0.92)

        equity_score = int(
            min(
                100,
                max(
                    0,
                    round(
                        35
                        + 55 * (float(zone.num_calls) / float(max_calls))
                        + 25 * p_over_8
                        + 2.0 * max(0.0, current_rt - 8.0)
                    ),
                ),
            )
        )

        recommendation = (
            f"{zone.zone_name} ({city}) has {int(zone.num_calls)} observed responses in the processed dataset. "
            f"The average total response time is {current_rt:.1f} minutes, with {p_over_8:.0%} exceeding 8 minutes. "
            "This layer is a standardized data view for simulation and planning, not a live operations feed."
        )

        features.append(
            {
                "type": "Feature",
                "properties": {
                    "zone_id": str(zone.zone_id),
                    "neighborhood": str(zone.zone_name),
                    "county": county,
                    "population": None,
                    "predicted_calls_daily": round(predicted_calls_daily, 3),
                    "current_response_minutes": round(current_rt, 2),
                    "optimized_response_minutes": round(float(optimized_rt), 2),
                    "probability_over_8": round(p_over_8, 4),
                    "equity_risk_score": equity_score,
                    "current_ambulances": 0,
                    "optimized_ambulances": 0,
                    "recommendation": recommendation,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": _square_polygon(float(zone.lon), float(zone.lat), half_side_miles=half_side_miles),
                },
            }
        )

    return {"type": "FeatureCollection", "features": features}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _default_sanjose_dir() -> Path:
    return PROJECT_ROOT / "dashboard" / "real_ems_data" / "raw" / "san_jose"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--sf-path",
        type=Path,
        default=PROJECT_ROOT / "dashboard" / "real_ems_data" / "raw" / "sf_ems_dispatched_calls_raw.csv",
    )
    parser.add_argument(
        "--sanjose-dir",
        type=Path,
        default=None,
        help="Directory containing San Jose Fire Incidents CSV files.",
    )
    parser.add_argument(
        "--download-sanjose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download San Jose data from data.sanjoseca.gov if needed. Default: true.",
    )
    parser.add_argument(
        "--sanjose-year",
        type=int,
        default=2022,
        help="San Jose year to prefer when downloading data (and when --sanjose-only-year is set).",
    )
    parser.add_argument(
        "--sanjose-all-years",
        action="store_true",
        help="Download/process all available San Jose years instead of one year.",
    )
    parser.add_argument(
        "--sanjose-only-year",
        action="store_true",
        help="Process only the `--sanjose-year` file (if present) instead of all CSVs in the San Jose folder.",
    )
    parser.add_argument(
        "--max-response-minutes",
        type=float,
        default=60.0,
        help="Drop incidents with total response time outside [0, max].",
    )
    parser.add_argument(
        "--keep-all-sanjose",
        action="store_true",
        help="Do not filter San Jose incidents to EMS/medical-only calls.",
    )
    parser.add_argument(
        "--public-out",
        type=Path,
        default=PROJECT_ROOT / "dashboard" / "public" / "data",
    )
    parser.add_argument(
        "--src-out",
        type=Path,
        default=PROJECT_ROOT / "dashboard" / "src" / "data",
    )
    parser.add_argument(
        "--processed-out",
        type=Path,
        default=PROJECT_ROOT / "real_bay_area_processed",
    )
    parser.add_argument(
        "--backend-zones-out",
        type=Path,
        default=PROJECT_ROOT / "real_ems_data" / "processed" / "zones_for_bay_backend.csv",
        help="Write zones CSV compatible with bay_area_backend.py.",
    )
    parser.add_argument(
        "--calls-per-1000-daily",
        type=float,
        default=0.055,
        help="Used to convert observed calls/day into population-equivalent.",
    )

    args = parser.parse_args()

    sf_calls = standardize_san_francisco(
        args.sf_path, max_response_minutes=args.max_response_minutes
    )
    print(f"San Francisco calls loaded: {len(sf_calls)}")

    sj_dir = args.sanjose_dir or _default_sanjose_dir()
    if args.download_sanjose:
        try:
            sj_dir = download_san_jose_fire_data(
                sj_dir,
                year=args.sanjose_year,
                all_years=bool(args.sanjose_all_years),
            )
        except Exception as exc:
            _log(f"[San Jose] Download failed ({type(exc).__name__}): {exc}. Continuing with SF-only.")

    allowed_years: set[int] | None
    if bool(args.sanjose_all_years):
        allowed_years = None
    elif bool(args.sanjose_only_year):
        allowed_years = {int(args.sanjose_year)}
    else:
        # Default: process every CSV present in the folder (robust if a user has
        # multiple yearly exports already downloaded).
        allowed_years = None

    sj_calls = standardize_san_jose_folder(
        sj_dir,
        max_response_minutes=float(args.max_response_minutes),
        keep_ems_only=not bool(args.keep_all_sanjose),
        allowed_years=allowed_years,
    )
    print(f"San Jose calls loaded: {len(sj_calls)}")

    frames: list[pd.DataFrame] = []
    if not sf_calls.empty:
        frames.append(sf_calls)
    if not sj_calls.empty:
        frames.append(sj_calls)

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=STANDARD_COLUMNS)
    if combined.empty:
        raise SystemExit("No calls were standardized. Check input file paths.")
    combined = _filter_bay_area_coordinates(combined, "Combined")

    zones = build_zone_summaries(combined)
    geojson = zones_to_geojson(zones)

    calls_per_1000 = float(args.calls_per_1000_daily)
    if calls_per_1000 <= 0:
        raise ValueError("--calls-per-1000-daily must be positive.")

    backend_zones = zones.copy()
    backend_zones["center_lat"] = backend_zones["lat"].astype(float)
    backend_zones["center_lon"] = backend_zones["lon"].astype(float)
    backend_zones["population"] = (
        backend_zones["predicted_calls_daily"].astype(float) * 1000.0 / calls_per_1000
    ).round().astype(int)
    zone_demand_parameters = build_zone_demand_parameters(combined)
    backend_zones = backend_zones.merge(
        zone_demand_parameters,
        on=["source_city", "zone_name"],
        how="left",
    )
    hourly_columns = [f"hourly_weight_{hour:02d}" for hour in range(24)]
    backend_zones["demand_dispersion_shape"] = (
        backend_zones["demand_dispersion_shape"].fillna(14.0).clip(lower=0.2)
    )
    for column in hourly_columns:
        backend_zones[column] = backend_zones[column].fillna(1.0 / 24.0)
    backend_zones["zone_name"] = backend_zones.apply(
        lambda row: f"{row['source_city']}: {row['zone_name']}", axis=1
    )
    backend_zones = backend_zones[
        [
            "zone_id",
            "zone_name",
            "center_lat",
            "center_lon",
            "population",
            "demand_dispersion_shape",
            *hourly_columns,
        ]
    ]

    calls_json_path = args.public_out / "bay_area_calls.json"
    zones_json_path = args.public_out / "bay_area_zones.json"
    heatmap_json_path = args.public_out / "bay_area_heatmap_points.json"
    city_summary_path = args.public_out / "bay_area_city_summary.json"
    geojson_public_path = args.public_out / "bay_area_zones_geojson.json"
    geojson_src_path = args.src_out / "bay_area_zones_geojson.json"
    standardized_csv_path = args.processed_out / "standardized_calls.csv"

    _write_json(calls_json_path, combined.to_dict(orient="records"))
    _write_csv(standardized_csv_path, combined)

    _write_json(zones_json_path, zones.to_dict(orient="records"))
    _write_json(geojson_public_path, geojson)
    _write_json(geojson_src_path, geojson)

    heatmap_points = zones[["zone_id", "lat", "lon", "num_calls", "predicted_calls_daily"]].copy()
    heatmap_points = heatmap_points.rename(columns={"num_calls": "weight"})
    _write_json(heatmap_json_path, heatmap_points.to_dict(orient="records"))

    combined_dt = combined.copy()
    combined_dt["received_dt"] = pd.to_datetime(combined_dt["received_time"], errors="coerce")
    city_summary = (
        combined_dt.groupby("source_city")
        .agg(
            num_calls=("call_id", "size"),
            avg_response_time=("total_response_time_min", "mean"),
            start_time=("received_dt", "min"),
            end_time=("received_dt", "max"),
        )
        .reset_index()
    )
    city_summary["avg_response_time"] = city_summary["avg_response_time"].round(3)
    city_summary["start_time"] = pd.to_datetime(city_summary["start_time"], errors="coerce").dt.strftime("%Y-%m-%d")
    city_summary["end_time"] = pd.to_datetime(city_summary["end_time"], errors="coerce").dt.strftime("%Y-%m-%d")
    city_summary["zones"] = city_summary["source_city"].map(
        zones.groupby("source_city")["zone_id"].nunique().to_dict()
    )
    _write_json(city_summary_path, city_summary.to_dict(orient="records"))

    _write_csv(args.backend_zones_out, backend_zones)

    print(f"Total standardized calls: {len(combined)}")
    print(f"Number of zones: {len(zones)}")
    print("Outputs:")
    for path in [
        calls_json_path,
        standardized_csv_path,
        args.backend_zones_out,
        zones_json_path,
        geojson_public_path,
        geojson_src_path,
        heatmap_json_path,
        city_summary_path,
    ]:
        print(f"- {path.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        _log(f"ERROR: {exc}")
        raise
