"""Build an address-backed SF and San Jose station roster for EMS planning.

Published city pages provide station addresses, but they do not provide a
complete EMS staffing, ambulance-bay, or operating-cost inventory. This script
keeps those distinctions explicit:

- addresses are sourced from official city fire-department pages;
- coordinates are cached OpenStreetMap Nominatim geocodes of those addresses;
- current units, personnel, capacities, and costs are modeled planning inputs.

The output is suitable for the CS 109 simulation only. It is not an operational
deployment roster.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from html import unescape
from pathlib import Path

import numpy as np
import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parent
SF_STATION_URL = "https://sf-fire.org/fire-station-locations"
SJ_STATION_URL = (
    "https://www.sanjoseca.gov/your-government/departments-offices/"
    "fire-department/fire-stations"
)
NOMINATIM_URL = "https://nominatim.openstreetmap.org"
USER_AGENT = "cs109-ambulance-placement-dashboard/1.0"


# San Jose's official directory is protected by an edge filter that may reject
# scripted requests. Keep a reviewed copy of the address list from the official
# page so the roster remains reproducible offline.
SAN_JOSE_OFFICIAL_ADDRESSES = {
    "01": "225 N. Market St.",
    "02": "2949 Alum Rock Ave.",
    "03": "98 Martha St.",
    "04": "710 Leigh Ave.",
    "05": "1380 N. 10th St.",
    "06": "1386 Cherry Ave.",
    "07": "800 Emory St.",
    "08": "802 E. Santa Clara St.",
    "09": "3410 Ross Ave.",
    "10": "511 S. Monroe St.",
    "11": "2840 The Villages Pkwy",
    "12": "5912 Cahalan Ave.",
    "13": "4380 Pearl Ave.",
    "14": "1201 San Tomas Aquino Rd.",
    "15": "1248 S. Blaney Ave.",
    "16": "2001 S. King Rd.",
    "17": "5170 Coniston Way",
    "18": "4430 Monterey Rd.",
    "19": "3292 Sierra Rd.",
    "20": "1120 Coleman Ave.",
    "21": "2100 S. White Rd.",
    "22": "6461 Bose Ln.",
    "23": "1771 Via Cinco de Mayo",
    "24": "1924 Yerba Buena Rd.",
    "25": "5125 Wilson Way",
    "26": "528 Tully Rd.",
    "27": "6027 San Ignacio Ave.",
    "28": "19911 McKean Rd.",
    "29": "199 Innovation Dr.",
    "30": "454 Auzerais Ave.",
    "31": "3100 Ruby Ave.",
    "34": "1634 Las Plumas Ave.",
    "35": "135 Poughkeepsie Rd.",
    "37": "2191 Lincoln Ave.",
}


@dataclass(frozen=True)
class StationAddress:
    source_city: str
    station_code: str
    official_address: str
    address_source_url: str


def _normalize_station_code(city: str, value: object) -> str:
    text = str(value or "").strip()
    if not text or text.lower() == "nan":
        return ""
    match = re.search(r"\d+", text)
    if not match:
        return text
    number = int(match.group(0))
    return f"{number:02d}" if city == "San Jose" else str(number)


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def fetch_san_francisco_addresses() -> list[StationAddress]:
    """Load SFFD addresses from the official station-location table."""

    response = requests.get(SF_STATION_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()
    table_match = re.search(
        r"<table[^>]*>.*?<caption>\s*Table:\s*Stations List\s*</caption>(.*?)</table>",
        response.text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not table_match:
        raise RuntimeError("Unable to find the San Francisco Stations List table.")
    pattern = re.compile(
        r"<td[^>]*>\s*(?:<p>)?\s*Station\s+(\d+)\s*(?:</p>)?\s*</td>"
        r"\s*<td[^>]*>(.*?)</td>",
        flags=re.IGNORECASE | re.DOTALL,
    )
    stations = [
        StationAddress(
            source_city="San Francisco",
            station_code=str(int(code)),
            official_address=f"{_strip_tags(address_html)}, San Francisco, CA",
            address_source_url=SF_STATION_URL,
        )
        for code, address_html in pattern.findall(table_match.group(1))
    ]
    if not stations:
        raise RuntimeError("Unable to parse San Francisco station addresses from the official page.")
    return stations


def san_jose_addresses() -> list[StationAddress]:
    return [
        StationAddress(
            source_city="San Jose",
            station_code=code,
            official_address=f"{address}, San Jose, CA",
            address_source_url=SJ_STATION_URL,
        )
        for code, address in SAN_JOSE_OFFICIAL_ADDRESSES.items()
    ]


def _load_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_station_activity(calls_path: Path) -> pd.DataFrame:
    columns = ["source_city", "station", "lat", "lon"]
    if not calls_path.exists():
        return pd.DataFrame(columns=["source_city", "station_code", "observed_calls", "fallback_lat", "fallback_lon"])
    calls = pd.read_csv(calls_path, usecols=lambda column: column in columns, low_memory=False)
    calls["station_code"] = [
        _normalize_station_code(city, station)
        for city, station in zip(calls["source_city"], calls["station"])
    ]
    calls = calls[calls["station_code"] != ""].copy()
    if calls.empty:
        return pd.DataFrame(columns=["source_city", "station_code", "observed_calls", "fallback_lat", "fallback_lon"])
    return (
        calls.groupby(["source_city", "station_code"])
        .agg(
            observed_calls=("station_code", "size"),
            fallback_lat=("lat", "median"),
            fallback_lon=("lon", "median"),
        )
        .reset_index()
    )


def geocode_addresses(
    stations: list[StationAddress],
    *,
    cache_path: Path,
    request_delay_seconds: float,
    enabled: bool,
) -> dict[str, dict[str, object]]:
    cache = _load_json(cache_path)
    output: dict[str, dict[str, object]] = {}
    last_request_at: float | None = None
    for index, station in enumerate(stations, start=1):
        cache_key = f"{station.source_city}:{station.station_code}"
        cached = cache.get(cache_key)
        if isinstance(cached, dict) and cached.get("lat") is not None and cached.get("lon") is not None:
            output[cache_key] = cached
            continue
        if not enabled:
            continue
        if last_request_at is not None:
            elapsed = time.monotonic() - last_request_at
            time.sleep(max(0.0, request_delay_seconds - elapsed))
        print(f"Geocoding {index}/{len(stations)}: {station.source_city} Station {station.station_code}")
        try:
            query = re.sub(
                r"\s+at\s+[^,]+(?=,)",
                "",
                station.official_address,
                flags=re.IGNORECASE,
            )
            response = requests.get(
                f"{NOMINATIM_URL}/search",
                params={
                    "q": query,
                    "format": "jsonv2",
                    "limit": 1,
                    "addressdetails": 1,
                },
                headers={"User-Agent": USER_AGENT},
                timeout=15,
            )
            last_request_at = time.monotonic()
            response.raise_for_status()
            payload = response.json()
            if payload:
                record = {
                    "lat": float(payload[0]["lat"]),
                    "lon": float(payload[0]["lon"]),
                    "display_name": str(payload[0].get("display_name", station.official_address)),
                }
                cache[cache_key] = record
                output[cache_key] = record
                _write_json(cache_path, cache)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            last_request_at = time.monotonic()
            print(f"Warning: geocoding failed for {cache_key}: {exc}")
    return output


def _modeled_station_values(observed_calls: float, city_calls: pd.Series) -> tuple[int, int, int]:
    """Convert observed activity into transparent staffing/capacity assumptions."""

    values = city_calls[city_calls > 0]
    if values.empty or observed_calls <= 0:
        staffed_units = 1
    else:
        percentile = float((values <= observed_calls).mean())
        staffed_units = 1 + int(percentile >= 0.60) + int(percentile >= 0.86)
    personnel = staffed_units * 2
    unit_capacity = min(6, staffed_units + 2)
    return staffed_units, personnel, unit_capacity


def build_roster(
    stations: list[StationAddress],
    activity: pd.DataFrame,
    geocodes: dict[str, dict[str, object]],
    *,
    annual_cost_per_staffed_unit: float,
    cost_penalty_per_ambulance: float,
) -> pd.DataFrame:
    activity_lookup = {
        (str(row.source_city), str(row.station_code)): row
        for row in activity.itertuples(index=False)
    }
    city_activity = {
        str(city): group["observed_calls"].astype(float)
        for city, group in activity.groupby("source_city")
    }
    rows: list[dict[str, object]] = []
    for station in stations:
        key = f"{station.source_city}:{station.station_code}"
        observed = activity_lookup.get((station.source_city, station.station_code))
        observed_calls = float(getattr(observed, "observed_calls", 0.0))
        staffed_units, personnel, unit_capacity = _modeled_station_values(
            observed_calls,
            city_activity.get(station.source_city, pd.Series(dtype=float)),
        )
        geocode = geocodes.get(key, {})
        lat = geocode.get("lat")
        lon = geocode.get("lon")
        coordinates_source = "OpenStreetMap Nominatim geocode of official city address"
        if lat is None or lon is None:
            lat = getattr(observed, "fallback_lat", np.nan)
            lon = getattr(observed, "fallback_lon", np.nan)
            coordinates_source = "median coordinates of historical calls assigned to station; inferred fallback"
        if not np.isfinite(float(lat)) or not np.isfinite(float(lon)):
            print(f"Warning: dropping {key}; no usable coordinate.")
            continue
        base_id = f"{'SF' if station.source_city == 'San Francisco' else 'SJ'}-{station.station_code}"
        rows.append(
            {
                "base_id": base_id,
                "base_name": f"{station.source_city} Fire Station {station.station_code}",
                "source_city": station.source_city,
                "station_code": station.station_code,
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
                "official_address": station.official_address,
                "current_ambulances": staffed_units,
                "staff_on_duty_estimate": personnel,
                "unit_capacity": unit_capacity,
                "annual_cost_per_ambulance_usd": int(round(annual_cost_per_staffed_unit)),
                "annual_operating_cost_usd": int(round(staffed_units * annual_cost_per_staffed_unit)),
                "unit_cost_penalty": float(cost_penalty_per_ambulance),
                "fixed_open_cost_penalty": 0.0,
                "observed_assigned_calls": int(observed_calls),
                "candidate_base": True,
                "is_new_station": False,
                "station_address_source": station.address_source_url,
                "coordinates_source": coordinates_source,
                "staffing_source": "modeled estimate from historical station activity; not official staffing data",
                "capacity_source": "modeled planning estimate; not official bay or staffing capacity",
                "cost_source": "modeled annual operating-cost assumption; not an agency budget figure",
            }
        )
    return pd.DataFrame(rows).sort_values(["source_city", "station_code"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calls",
        type=Path,
        default=PROJECT_ROOT / "real_bay_area_processed" / "standardized_calls.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "real_bay_area_processed" / "official_station_roster.csv",
    )
    parser.add_argument(
        "--geocode-cache",
        type=Path,
        default=PROJECT_ROOT / "real_bay_area_processed" / "official_station_geocode_cache.json",
    )
    parser.add_argument("--no-geocode", action="store_true")
    parser.add_argument("--geocode-delay-seconds", type=float, default=1.05)
    parser.add_argument("--annual-cost-per-staffed-unit", type=float, default=1_200_000.0)
    parser.add_argument("--unit-cost-penalty", type=float, default=0.01)
    args = parser.parse_args()

    stations = fetch_san_francisco_addresses() + san_jose_addresses()
    activity = load_station_activity(args.calls)
    geocodes = geocode_addresses(
        stations,
        cache_path=args.geocode_cache,
        request_delay_seconds=max(1.0, float(args.geocode_delay_seconds)),
        enabled=not bool(args.no_geocode),
    )
    roster = build_roster(
        stations,
        activity,
        geocodes,
        annual_cost_per_staffed_unit=float(args.annual_cost_per_staffed_unit),
        cost_penalty_per_ambulance=float(args.unit_cost_penalty),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    roster.to_csv(args.output, index=False)
    print(f"Official-address station rows: {len(roster)}")
    print(f"Output: {args.output.resolve()}")
    print("Reminder: staffing, unit capacity, and operating cost are modeled estimates.")


if __name__ == "__main__":
    main()
