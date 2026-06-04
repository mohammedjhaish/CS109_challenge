"""
download_real_bay_area_ems_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.parse import quote

import pandas as pd


SF_EMS_DISPATCHED_CALLS = "https://data.sfgov.org/resource/nuek-vuh3.csv"
SF_FIRE_CALLS = "https://data.sfgov.org/resource/f7i4-96ff.csv"


def socrata_csv_url(base_url: str, limit: int, offset: int = 0, where: str | None = None) -> str:
    parts = [f"$limit={limit}", f"$offset={offset}"]
    if where:
        parts.append("$where=" + quote(where))
    return base_url + "?" + "&".join(parts)


def download_socrata_dataset(
    base_url: str,
    output_path: Path,
    limit: int = 50000,
    where: str | None = None,
    chunk_size: int = 50000,
) -> pd.DataFrame:
    frames = []
    downloaded = 0
    offset = 0

    while downloaded < limit:
        this_limit = min(chunk_size, limit - downloaded)
        url = socrata_csv_url(base_url, this_limit, offset, where)

        print(f"Downloading {this_limit} rows from offset {offset}...")
        df = pd.read_csv(url)

        if df.empty:
            break

        frames.append(df)
        n = len(df)
        downloaded += n
        offset += n

        if n < this_limit:
            break

    if not frames:
        raise RuntimeError(f"No data downloaded from {base_url}")

    out = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


def standardize_sf_ems(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # DataSF stores coordinates in case_location like:
    # POINT (-122.4194 37.7749)
    if "case_location" in df.columns:
        coords = df["case_location"].astype(str).str.extract(
            r"POINT\s*\(\s*([-0-9.]+)\s+([-0-9.]+)\s*\)"
        )
        df["lon"] = pd.to_numeric(coords[0], errors="coerce")
        df["lat"] = pd.to_numeric(coords[1], errors="coerce")

    possible_call_cols = ["call_number", "call_number_"]
    possible_incident_cols = ["incident_number", "incident_number_"]
    possible_date_cols = ["call_date", "received_dttm", "entry_dttm", "dispatch_dttm"]
    possible_type_cols = ["call_type", "original_priority", "priority"]
    possible_lat_cols = ["lat", "latitude", "point_latitude"]
    possible_lon_cols = ["lon", "longitude", "point_longitude"]
    possible_resp_cols = [
        "response_time",
        "response_dttm",
        "on_scene_dttm",
        "received_dttm",
        "dispatch_dttm",
    ]

    def first_existing(cols):
        for c in cols:
            if c in df.columns:
                return c
        return None

    call_col = first_existing(possible_call_cols)
    incident_col = first_existing(possible_incident_cols)
    date_col = first_existing(possible_date_cols)
    type_col = first_existing(possible_type_cols)
    lat_col = first_existing(possible_lat_cols)
    lon_col = first_existing(possible_lon_cols)

    keep = []
    rename = {}

    if call_col:
        keep.append(call_col)
        rename[call_col] = "call_id"
    elif incident_col:
        keep.append(incident_col)
        rename[incident_col] = "call_id"

    if incident_col and incident_col not in keep:
        keep.append(incident_col)
        rename[incident_col] = "incident_id"

    if date_col:
        keep.append(date_col)
        rename[date_col] = "event_time"

    if type_col:
        keep.append(type_col)
        rename[type_col] = "call_type"

    if lat_col:
        keep.append(lat_col)
        rename[lat_col] = "lat"

    if lon_col:
        keep.append(lon_col)
        rename[lon_col] = "lon"

    for c in possible_resp_cols:
        if c in df.columns and c not in keep:
            keep.append(c)

    for c in [
        "neighborhood_district",
        "neighborhoods_analysis_boundaries",
        "battalion",
        "station_area",
        "supervisor_district",
        "zipcode_of_incident",
    ]:
        if c in df.columns and c not in keep:
            keep.append(c)

    std = df[keep].rename(columns=rename).copy()

    if "lat" in std.columns and "lon" in std.columns:
        std = std.dropna(subset=["lat", "lon"])

    return std


def build_zone_counts_from_points(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    if "lat" not in df.columns or "lon" not in df.columns:
        raise ValueError("Need lat/lon columns to build zone counts.")

    z = df.copy()
    z["lat_grid"] = z["lat"].astype(float).round(2)
    z["lon_grid"] = z["lon"].astype(float).round(2)

    zone_counts = (
        z.groupby(["lat_grid", "lon_grid"])
        .size()
        .reset_index(name="num_calls")
        .sort_values("num_calls", ascending=False)
    )

    zone_counts["zone_id"] = ["REAL_Z%04d" % i for i in range(len(zone_counts))]
    zone_counts["center_lat"] = zone_counts["lat_grid"]
    zone_counts["center_lon"] = zone_counts["lon_grid"]

    zone_counts = zone_counts[
        ["zone_id", "center_lat", "center_lon", "num_calls", "lat_grid", "lon_grid"]
    ]

    zone_counts.to_csv(out_path, index=False)
    return zone_counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--limit", type=int, default=50000)
    parser.add_argument("--out", type=str, default="real_ems_data")
    parser.add_argument("--show-columns", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    processed_dir = out_dir / "processed"

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading San Francisco Fire/EMS dispatched calls...")
    sf_ems_raw = download_socrata_dataset(
        SF_EMS_DISPATCHED_CALLS,
        raw_dir / "sf_ems_dispatched_calls_raw.csv",
        limit=args.limit,
    )

    print("Downloading San Francisco Fire Calls for Service...")
    sf_fire_raw = download_socrata_dataset(
        SF_FIRE_CALLS,
        raw_dir / "sf_fire_calls_raw.csv",
        limit=args.limit,
    )

    if args.show_columns:
        print("\nSF EMS dispatched columns:")
        print(list(sf_ems_raw.columns))
        print("\nSF Fire calls columns:")
        print(list(sf_fire_raw.columns))

    print("Standardizing SF EMS dispatched calls...")
    sf_ems_std = standardize_sf_ems(sf_ems_raw)
    sf_ems_std.to_csv(processed_dir / "sf_ems_standardized.csv", index=False)

    if "lat" in sf_ems_std.columns and "lon" in sf_ems_std.columns:
        print("Building real zone counts from coordinates...")
        build_zone_counts_from_points(
            sf_ems_std,
            processed_dir / "sf_real_zone_counts.csv",
        )
    else:
        print("Could not build zone counts because lat/lon were not found.")

    print("\nDone.")
    print(f"Raw files: {raw_dir.resolve()}")
    print(f"Processed files: {processed_dir.resolve()}")
    print("\nNext files to use:")
    print(f"- {processed_dir / 'sf_ems_standardized.csv'}")
    print(f"- {processed_dir / 'sf_real_zone_counts.csv'}")


if __name__ == "__main__":
    main()