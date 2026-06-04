import json
from pathlib import Path

zones_path = Path("dashboard/public/data/sf_zones.json")
out_path = Path("dashboard/public/data/sf_zones_geojson.json")

with open(zones_path) as f:
    zones = json.load(f)

max_calls = max(z["num_calls"] for z in zones)

features = []

for z in zones:
    lat = float(z["lat"])
    lon = float(z["lon"])
    calls = int(z["num_calls"])
    current_rt = float(z["avg_response_time"])

    # Fake optimized response until optimizer is connected:
    # more improvement for zones with worse current response.
    improvement = min(3.0, max(0.7, (current_rt - 7.0) * 0.45))
    optimized_rt = max(4.5, current_rt - improvement)

    equity_score = int(
        min(100, max(20, 45 + 35 * (calls / max_calls) + 3.5 * max(0, current_rt - 8)))
    )

    current_amb = 1 if calls > 1500 else 0
    optimized_amb = 2 if equity_score >= 85 else (1 if equity_score >= 60 else 0)

    # Small square polygon around the real neighborhood center.
    # This is not the official neighborhood boundary yet, but it lets your existing map work.
    delta = 0.008
    polygon = [
        [
            [lon - delta, lat - delta],
            [lon + delta, lat - delta],
            [lon + delta, lat + delta],
            [lon - delta, lat + delta],
            [lon - delta, lat - delta],
        ]
    ]

    features.append(
        {
            "type": "Feature",
            "properties": {
                "zone_id": z["zone_id"],
                "neighborhood": z["zone_name"],
                "county": "San Francisco County",
                "population": None,
                "predicted_calls_daily": round(calls / 365, 2),
                "current_response_minutes": round(current_rt, 2),
                "optimized_response_minutes": round(optimized_rt, 2),
                "probability_over_8": round(min(0.95, max(0.02, (current_rt - 6) / 10)), 2),
                "equity_risk_score": equity_score,
                "current_ambulances": current_amb,
                "optimized_ambulances": optimized_amb,
                "recommendation": (
                    f"{z['zone_name']} had {calls} observed EMS responses in the downloaded SF dataset. "
                    f"The current average response time is {current_rt:.1f} minutes. "
                    f"The model flags this area based on call volume and delay risk."
                ),
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": polygon,
            },
        }
    )

geojson = {
    "type": "FeatureCollection",
    "features": features,
}

with open(out_path, "w") as f:
    json.dump(geojson, f)

print(f"saved {out_path}")
print(f"features: {len(features)}")