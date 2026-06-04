import pandas as pd
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

raw_path = BASE_DIR / "dashboard" / "real_ems_data" / "raw" / "sf_ems_dispatched_calls_raw.csv"
out_dir = Path("dashboard/public/data")
out_dir.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(raw_path, low_memory=False)

def extract_point(s):
    if pd.isna(s):
        return None, None
    m = re.search(r"POINT\s*\(\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*\)", str(s))
    if not m:
        return None, None
    lon = float(m.group(1))
    lat = float(m.group(2))
    return lat, lon

raw[["lat", "lon"]] = raw["case_location"].apply(lambda x: pd.Series(extract_point(x)))

for c in ["received_dttm", "dispatch_dttm", "response_dttm", "on_scene_dttm"]:
    raw[c] = pd.to_datetime(raw[c], errors="coerce")

raw["total_response_time_min"] = (
    raw["on_scene_dttm"] - raw["received_dttm"]
).dt.total_seconds() / 60

df = raw.dropna(subset=["lat", "lon", "total_response_time_min"]).copy()
df = df[(df["total_response_time_min"] >= 0) & (df["total_response_time_min"] <= 60)]

calls = df[
    [
        "call_number",
        "call_type",
        "call_type_group",
        "received_dttm",
        "station_area",
        "neighborhoods_analysis_boundaries",
        "lat",
        "lon",
        "total_response_time_min",
    ]
].copy()

calls["received_dttm"] = calls["received_dttm"].astype(str)

calls.to_json(out_dir / "sf_calls.json", orient="records")

zones = (
    calls.groupby("neighborhoods_analysis_boundaries")
    .agg(
        num_calls=("call_number", "count"),
        avg_response_time=("total_response_time_min", "mean"),
        lat=("lat", "mean"),
        lon=("lon", "mean"),
    )
    .reset_index()
    .dropna()
)

zones = zones.rename(columns={"neighborhoods_analysis_boundaries": "zone_name"})
zones["zone_id"] = ["sf_zone_" + str(i) for i in range(len(zones))]
zones["avg_response_time"] = zones["avg_response_time"].round(2)

zones.to_json(out_dir / "sf_zones.json", orient="records")

heatmap = calls[["lat", "lon"]].copy()
heatmap["weight"] = 1
heatmap.to_json(out_dir / "sf_heatmap_points.json", orient="records")

print("Saved:")
print(out_dir / "sf_calls.json")
print(out_dir / "sf_zones.json")
print(out_dir / "sf_heatmap_points.json")
print("calls:", len(calls))
print("zones:", len(zones))