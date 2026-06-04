# CS 109 Final Project: ML-Informed Ambulance Placement

This project predicts EMS demand with machine learning, then uses Monte Carlo
simulation and greedy optimization to place ambulances among candidate bases.
The goal is to reduce both expected emergency response time and the probability
that a response takes longer than 8 minutes.

The included example uses synthetic zones, so the project runs without an
external dataset. It can also accept CSV files for a real city.

## ML Upgrade

The upgraded workflow is implemented in `ml_ambulance_optimization.py`. Each
synthetic row represents one zone-hour pair with:

```text
zone_id,population,median_age,income,hour_of_day,day_of_week,weekend,
weather_severity,previous_call_count,observed_ems_call_count
```

The script trains:

- **Poisson regression:** interpretable count-model baseline.
- **Random Forest regression:** nonlinear ensemble model.
- **XGBoost:** automatically included when the optional `xgboost` package is
  installed.

The model with the lowest held-out RMSE supplies `lambda_hat` for each
zone-hour. The simulation samples:

\[
C_{i,t} \sim \text{Poisson}(\widehat{\lambda}_{i,t})
\]

and dispatches the closest available ambulance for each sampled call.

## Model

The original non-ML workflow remains available in `ambulance_simulation.py`.
For zone \(i\), daily emergency demand is:

\[
C_i \sim \text{Poisson}(\lambda_i)
\]

where:

\[
\lambda_i =
\frac{\text{population}_i}{1000}
\times \text{base rate}
\times \text{age multiplier}_i
\times \text{risk multiplier}_i
\]

Independent zone-level Poisson counts are simulated efficiently by drawing:

\[
C_{\text{total}} \sim \text{Poisson}\left(\sum_i \lambda_i\right)
\]

and then splitting total calls across zones:

\[
(C_1, \ldots, C_n) \sim
\text{Multinomial}\left(C_{\text{total}}, p_i =
\frac{\lambda_i}{\sum_k \lambda_k}\right)
\]

Travel time from a candidate base to a zone is:

\[
\text{travel time} =
\frac{\text{distance}}{\text{average speed}} +
\text{Lognormal traffic noise}
\]

Calls are processed chronologically. The closest available ambulance is sent.
When all units are busy, the simulation sends the unit with the smallest
queue-wait-plus-travel time and adds a configurable overload penalty.

## Optimization

The greedy algorithm begins with zero ambulances. At each step it tests adding
one ambulance to every candidate base and keeps the placement with the lowest:

\[
\text{objective} =
\text{average response minutes} +
12 \times P(\text{response time} > 8)
\]

Candidate placements are tested against the same seeded simulated scenarios.
This common-random-number approach makes Monte Carlo comparisons less noisy.

The final greedy allocation is compared against:

- **Random placement:** allocate each ambulance uniformly across candidate bases.
- **Population proportional:** assign each zone to its nearest base, then
  distribute ambulances in proportion to each base's population catchment.

## Run

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Generate the upgraded ML-driven analysis:

```bash
python ml_ambulance_optimization.py
```

The default demonstration places `K=8` ambulances. Use `--ambulances` to test a
different fleet size.

For a faster demo:

```bash
python ml_ambulance_optimization.py \
  --days 28 \
  --optimization-replications 6 \
  --evaluation-replications 20 \
  --random-forest-trees 60
```

Run the original non-ML analysis:

```bash
python ambulance_simulation.py --zones data/zones.csv --bases data/bases.csv
```

To use real demand data with the ML workflow, provide the zone, base, and
zone-time CSV files:

```bash
python ml_ambulance_optimization.py \
  --zones data/zones.csv \
  --bases data/bases.csv \
  --demand-data data/zone_time_demand.csv
```

Required zone columns:

```text
zone_id,x,y,population,age_65_pct,risk_index
```

Required base columns:

```text
base_id,x,y
```

Coordinates are interpreted as miles in a local Cartesian coordinate system.

## Outputs

Running the ML script writes:

- `outputs_ml/ml_model_metrics.csv`: held-out MAE and RMSE for each demand model.
- `outputs_ml/test_demand_predictions.csv`: held-out rows with `lambda_hat`.
- `outputs_ml/strategy_summary.csv`: average, median, 90th percentile, probability
  over 8 minutes, and 95% confidence intervals.
- `outputs_ml/underserved_zones_before_after.csv`: zone-level service before and
  after optimization, using random placement as the before-optimization baseline.
- `outputs_ml/demand_heatmap.png`: predicted demand by zone and hour.
- `outputs_ml/response_time_heatmap.png`: underserved-zone comparison.
- `outputs_ml/strategy_comparison.png`: strategy bar chart with confidence intervals.
- `outputs_ml/predicted_vs_actual.png`: demand forecast diagnostic chart.
- `outputs_ml/model_metrics.png`: model MAE and RMSE comparison.

## Code Structure

The original simulation functions remain implemented in `ambulance_simulation.py`:

1. `load_data()`
2. `estimate_lambda()`
3. `simulate_calls()`
4. `compute_response_time()`
5. `evaluate_allocation()`
6. `greedy_optimize()`
7. `compare_strategies()`
8. `plot_results()`

The ML extension adds modular functions for synthetic zone-time data, training,
forecast-driven simulation, ML greedy optimization, baseline comparison,
underserved-zone reporting, plotting, and output export.

Run the focused tests with:

```bash
python -m unittest discover -s tests -v
```

## Interactive React Dashboard

The `dashboard/` directory contains a polished React + Vite research dashboard
for exploring the ambulance-placement results on an interactive Bay Area map.
It uses mock GeoJSON zones and mock optimization outputs so it runs without a
backend.

Install and launch the frontend:

```bash
cd dashboard
npm install
npm run dev
```

Then open `http://127.0.0.1:5173`.

The dashboard includes:

- OpenStreetMap tiles with clickable Bay Area GeoJSON polygons.
- Predicted-demand, response-time, and equity heat layers.
- Animated current ambulance routes and optimized ambulance markers.
- A human-centered-design sidebar explaining resident impact by zone.
- Before/after response charts, a simulated response-time histogram, and the
  greedy optimization improvement curve.

Verify the production bundle with:

```bash
cd dashboard
npm run build
```

## Bay Area Python Backend

The frontend JSON export pipeline lives in `bay_area_backend.py`. It reads Bay
Area zone centers and candidate bases, predicts daily EMS demand, samples calls
from zone-level Poisson distributions, simulates nearest-available ambulance
dispatch with traffic uncertainty, and places `K` ambulances with additive
greedy search followed by a one-unit relocation refinement. A final safeguard
keeps the modeled baseline when a noisy Monte Carlo candidate does not
actually improve the composite objective (and when the baseline respects the
per-base cap). The included `synthetic_ems_data/ambulance_bases.csv` file is a
city-level planning example, not a verified official inventory of Bay Area EMS
stations or deployed units.

Generate the frontend artifacts:

```bash
python bay_area_backend.py --ambulances 21
```

To refresh the real SF+San Jose zone CSV from raw incident files first:

```bash
python bay_area_backend.py --refresh-real-data --ambulances 21
```

Interactive reruns from the dashboard (development only)

The dashboard is a static site, so it cannot run Python in the browser. To make
the "Ambulances (K)" textbox re-run the backend, start the optional local API
server:

```bash
python3 -m pip install -r requirements.txt
uvicorn backend_server:app --port 8000
```

Then start the dashboard dev server (`cd dashboard && npm run dev`) and use the
"Re-run" button (only shown in dev mode).

The dashboard also includes a service-target calculator. Enter a maximum average
response time and a minimum percentage of calls that should be answered within
8 minutes. When `service_target_library.json` is present, the calculator searches
that saved library first and reports the qualifying plan with the fewest new
stations, then the fewest ambulances. Use the `Use K` button to place that
estimate in the rerun textbox, then rerun the backend to regenerate the station
plan for that fleet size.

Precompute the extended target library once so users can ask target questions
without rerunning Python each time:

```bash
python bay_area_backend.py \
  --zones real_ems_data/processed/zones_for_bay_backend.csv \
  --bases real_bay_area_processed/official_station_roster.csv \
  --precompute-service-target-library \
  --service-target-max-ambulances 600 \
  --service-target-new-station-count 200 \
  --max-ambulances-per-base 10 \
  --service-target-replications 1
```

If the saved library already covers the requested range, the command reuses it.
Add `--force-service-target-precompute` to rebuild it.

When the requested candidate count is larger than the number of available
demand-zone centroids, the backend keeps the first candidate at each high-demand
centroid and then creates small offset candidates around those same high-demand
areas. These are planning alternatives, not official station addresses.

Use custom CSV inputs when real or revised planning data is available:

```bash
python bay_area_backend.py \
  --zones data/zones.csv \
  --bases data/ambulance_bases.csv \
  --ambulances 21 \
  --output-dir dashboard/public/data
```

Run the capped greedy optimization (prevents collapsing the entire fleet at one
station):

```bash
python bay_area_backend.py --zones real_ems_data/processed/zones_for_bay_backend.csv --bases real_bay_area_processed/official_station_roster.csv --ambulances 90 --max-ambulances-per-base 10
```

Run optimization while allowing candidate new stations. The count is a maximum:
the optimizer evaluates up to that many candidate sites and may open zero, some,
or all of them depending on simulated response-time benefit. By default, no
station-opening cost penalty is used; add `--new-station-fixed-cost X` only for
an explicit sensitivity analysis.

```bash
python bay_area_backend.py --zones real_ems_data/processed/zones_for_bay_backend.csv --bases real_bay_area_processed/official_station_roster.csv --ambulances 90 --max-ambulances-per-base 10 --allow-new-stations --new-station-count 12
```

Add cached nearest OpenStreetMap addresses to the station table:

```bash
python bay_area_backend.py --zones real_ems_data/processed/zones_for_bay_backend.csv --bases real_bay_area_processed/official_station_roster.csv --ambulances 90 --max-ambulances-per-base 10 --allow-new-stations --new-station-count 12 --reverse-geocode-stations
```

Station address enrichment uses the public OpenStreetMap Nominatim reverse API
with a local `station_address_cache.json`, a single request thread, and at most
one request per second. Set `NOMINATIM_BASE_URL` to switch providers or use a
self-hosted instance. Set `EMS_GEOCODER_USER_AGENT` to override the identifying
User-Agent. Reverse geocoding returns the nearest suitable mapped object, so
coordinates remain the authoritative simulated location. Review the
[Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/)
before broader deployment.

The backend writes:

- `dashboard/public/data/zones.json`
- `dashboard/public/data/current_ambulances.json`
- `dashboard/public/data/optimized_ambulances.json`
- `dashboard/public/data/station_allocation_summary.json`
- `dashboard/public/data/heatmap_points.json`
- `dashboard/public/data/response_time_results.json`
- `dashboard/public/data/simulation_routes.json`
- `dashboard/public/data/service_target_library.json` when the extended
  service-target cache is precomputed

Historical demand zones use public SF and San Jose incident records. Baseline
station locations, unit counts, travel times, and optimization results remain
planning assumptions or simulations and should not be used for real emergency
operations.

### Address-Backed Station Roster

Build a station roster from official SF and San Jose fire-department directory
addresses, then enrich it with cached OpenStreetMap geocodes:

```bash
python build_station_roster.py
```

The generated file is:

```text
real_bay_area_processed/official_station_roster.csv
```

The roster uses published city addresses where available. It joins historical
incident station activity to create transparent planning estimates for staffed
units, on-duty personnel, per-station unit capacity, and annual operating cost.
These values are not official staffing, bay-capacity, or agency-budget figures.
They are included so the optimizer can apply station-specific constraints and
cost-aware comparisons without pretending unavailable operational data is known.

### Hourly Bayesian Demand Model

The backend uses a zone-hour Gamma-Poisson model. For zone `i` and hour `t`:

```text
latent_lambda[i,t] ~ Gamma(shape[i], expected_lambda[i,t] / shape[i])
calls[i,t]        ~ Poisson(latent_lambda[i,t])
```

Marginally, zone-hour calls follow a negative binomial distribution. The
Gamma draw represents latent-rate uncertainty and captures overdispersion beyond
a simple Poisson model. Hourly weights and dispersion parameters are estimated
from standardized historical calls by `process_bay_area_ems.py`.

Simulated days also include an optional regional surge scenario. By default,
surges occur on `10%` of simulated days, last `4` hours, and multiply demand by
an average factor of `1.65`. Override these settings through `BackendConfig` or
the CLI switches `--surge-probability-daily`, `--surge-duration-hours`,
`--surge-multiplier-mean`, and `--gamma-poisson-shape`.

## Real Bay Area EMS Data Pipeline (SF + San Jose)

`process_bay_area_ems.py` standardizes multiple city incident datasets into a
shared schema, then exports lightweight JSON/GeoJSON artifacts that can be
loaded by the dashboard (separate from the simulator outputs).

San Francisco input (required):

- `dashboard/real_ems_data/raw/sf_ems_dispatched_calls_raw.csv`

San Jose inputs (optional):

- Put yearly Fire Incidents CSV exports into a folder like
  `dashboard/real_ems_data/raw/san_jose/` (or pass `--sanjose-dir`).

Run:

```bash
python3 process_bay_area_ems.py
```

To process only a single San Jose year (faster):

```bash
python3 process_bay_area_ems.py --sanjose-only-year --sanjose-year 2022
```

Outputs:

- `dashboard/public/data/bay_area_calls.json`
- `dashboard/public/data/bay_area_zones.json`
- `dashboard/public/data/bay_area_zones_geojson.json`
- `dashboard/public/data/bay_area_heatmap_points.json`
- `dashboard/public/data/bay_area_city_summary.json`
- `real_bay_area_processed/standardized_calls.csv`

## Capacity-Aware Placement Optimization

The standalone `optimize_ambulance_placement.py` workflow reads the four CSV
files generated by `synthetic_bay_area_ems_data.py`:

```text
synthetic_ems_data/zones.csv
synthetic_ems_data/ambulance_bases.csv
synthetic_ems_data/calls.csv
synthetic_ems_data/distance_matrix.csv
```

It evaluates the current fleet, models one-call-at-a-time ambulance capacity,
places the existing fleet with Monte Carlo greedy search, compares random and
population-proportional baselines, ranks underserved zones, creates plots, and
exports frontend-ready JSON.

Run the full 1000-simulation analysis:

```bash
python optimize_ambulance_placement.py
```

Compare optional search refinements:

```bash
python optimize_ambulance_placement.py \
  --greedy \
  --hill-climb \
  --simulated-annealing \
  --genetic-algorithm
```

For a quick development run:

```bash
python optimize_ambulance_placement.py \
  --monte-carlo-simulations 20 \
  --optimization-scenarios 4
```

The script writes:

- `baseline_results.json`
- `optimized_allocation.csv`
- `monte_carlo_results.json`
- `underserved_zones.csv`
- `optimization_results.json`
- `report_summary.md`
- `results/plots/*.png`

When every local ambulance would remain busy for more than 30 minutes, the
simulation records missed local demand and applies a mutual-aid response
penalty. This keeps overload visible without carrying an unstable queue across
independent operating days.
