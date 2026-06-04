"""Local API server for re-running the Bay Area EMS backend from the dashboard.

The React dashboard is a static site that reads JSON artifacts from
`dashboard/public/data/`. A browser cannot execute Python directly, so this
server provides a small HTTP bridge for development demos:

- Start this server (FastAPI + uvicorn).
- The dashboard calls POST /api/run with a new ambulance count.
- The backend regenerates the JSON artifacts and the dashboard reloads them.

This is for research demos only and must not be used for real EMS operations.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

import subprocess
import sys
import threading
import time
import traceback
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from bay_area_backend import BackendConfig, run_backend

PROJECT_ROOT = Path(__file__).resolve().parent
JOB_PROGRESS: dict[str, dict[str, object]] = {}
JOB_PROGRESS_LOCK = threading.Lock()


def update_job_progress(
    job_id: str,
    *,
    percent: int,
    message: str,
    status: str = "running",
) -> None:
    with JOB_PROGRESS_LOCK:
        JOB_PROGRESS[job_id] = {
            "job_id": job_id,
            "percent": max(0, min(int(percent), 100)),
            "message": message,
            "status": status,
            "updated_at": time.time(),
        }
        if len(JOB_PROGRESS) > 50:
            oldest_job_id = min(
                JOB_PROGRESS,
                key=lambda key: float(JOB_PROGRESS[key].get("updated_at", 0.0)),
            )
            if oldest_job_id != job_id:
                JOB_PROGRESS.pop(oldest_job_id, None)


class RunRequest(BaseModel):
    job_id: Optional[str] = Field(
        default=None,
        description="Client-generated identifier used to poll rerun progress.",
    )
    refresh_real_data: bool = Field(
        default=False,
        description="If true, run process_bay_area_ems.py before optimization to refresh zones_for_bay_backend.csv.",
    )
    refresh_download_sanjose: bool = Field(
        default=False,
        description="If true, allow process_bay_area_ems.py to download San Jose CSVs if missing.",
    )
    refresh_station_roster: bool = Field(
        default=False,
        description="If true, rebuild the official-address station roster before optimization.",
    )

    zones: str = Field(default="real_ems_data/processed/zones_for_bay_backend.csv")
    bases: str = Field(default="real_bay_area_processed/official_station_roster.csv")
    ambulances: int = Field(ge=1, default=50)
    max_ambulances_per_base: int = Field(ge=1, default=10)

    allow_new_stations: bool = False
    new_station_count: int = Field(ge=0, default=12)
    new_station_fixed_cost: float = Field(ge=0.0, default=0.0)
    reverse_geocode_stations: bool = True

    optimization_replications: int = Field(ge=1, default=3)
    evaluation_replications: int = Field(ge=1, default=12)
    seed: int = 109
    output_dir: str = "dashboard/public/data"

    # Optional override of backend config fields (advanced demos only).
    config: Optional[dict] = None


app = FastAPI(title="EMS Placement Backend API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    # Dev-only: allow any localhost port so Vite can auto-pick a free port.
    allow_origin_regex=r"^https?://(localhost|127\\.0\\.0\\.1)(:\\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/progress/{job_id}")
def job_progress(job_id: str) -> dict[str, object]:
    with JOB_PROGRESS_LOCK:
        progress = JOB_PROGRESS.get(job_id)
    if progress is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return progress


@app.post("/api/run")
def run_backend_job(payload: RunRequest) -> dict[str, object]:
    job_id = payload.job_id or uuid.uuid4().hex
    update_job_progress(job_id, percent=0, message="Starting backend rerun")
    if payload.refresh_real_data:
        update_job_progress(job_id, percent=1, message="Refreshing real EMS data")
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "process_bay_area_ems.py"),
        ]
        if not payload.refresh_download_sanjose:
            cmd.append("--no-download-sanjose")
        try:
            subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            if not detail:
                detail = f"process_bay_area_ems.py failed with exit code {exc.returncode}"
            update_job_progress(job_id, percent=0, message=detail, status="error")
            raise HTTPException(status_code=400, detail=detail) from exc
    if payload.refresh_station_roster or payload.refresh_real_data:
        update_job_progress(job_id, percent=3, message="Refreshing official-address station roster")
        try:
            subprocess.run(
                [sys.executable, str(PROJECT_ROOT / "build_station_roster.py")],
                cwd=str(PROJECT_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "").strip()
            if not detail:
                detail = f"build_station_roster.py failed with exit code {exc.returncode}"
            update_job_progress(job_id, percent=0, message=detail, status="error")
            raise HTTPException(status_code=400, detail=detail) from exc

    zones_path = Path(payload.zones)
    bases_path = Path(payload.bases)
    output_dir = Path(payload.output_dir)
    if not zones_path.is_absolute():
        zones_path = PROJECT_ROOT / zones_path
    if not bases_path.is_absolute():
        bases_path = PROJECT_ROOT / bases_path
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if not zones_path.exists():
        update_job_progress(job_id, percent=0, message=f"zones file not found: {zones_path}", status="error")
        raise HTTPException(status_code=400, detail=f"zones file not found: {zones_path}")
    if not bases_path.exists():
        update_job_progress(job_id, percent=0, message=f"bases file not found: {bases_path}", status="error")
        raise HTTPException(status_code=400, detail=f"bases file not found: {bases_path}")

    config = BackendConfig()
    if payload.config:
        try:
            config = BackendConfig(**payload.config)
        except TypeError as exc:
            update_job_progress(job_id, percent=0, message=f"Invalid config override: {exc}", status="error")
            raise HTTPException(status_code=400, detail=f"Invalid config override: {exc}") from exc

    try:
        result = run_backend(
            zones_path=zones_path,
            bases_path=bases_path,
            output_dir=output_dir,
            k_ambulances=int(payload.ambulances),
            optimization_replications=int(payload.optimization_replications),
            evaluation_replications=int(payload.evaluation_replications),
            seed=int(payload.seed),
            config=config,
            max_ambulances_per_base=int(payload.max_ambulances_per_base),
            allow_new_stations=bool(payload.allow_new_stations),
            new_station_count=int(payload.new_station_count),
            new_station_fixed_cost=float(payload.new_station_fixed_cost),
            reverse_geocode_stations=bool(payload.reverse_geocode_stations),
            progress_callback=lambda percent, message: update_job_progress(
                job_id,
                percent=percent,
                message=message,
            ),
        )
    except ValueError as exc:
        update_job_progress(job_id, percent=0, message=str(exc), status="error")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - demo server should surface failures
        # Include the exception type + a short traceback in logs for debugging.
        print("Backend run failed:\n" + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        update_job_progress(job_id, percent=0, message=f"{type(exc).__name__}: {exc}", status="error")
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {exc}",
        ) from exc

    current_summary = result["current_evaluation"].summary
    optimized_summary = result["optimized_evaluation"].summary
    update_job_progress(job_id, percent=100, message="Dashboard data refreshed", status="complete")
    return {
        "ok": True,
        "job_id": job_id,
        "config": asdict(config),
        "paths": [str(path) for path in result["files"]],
        "metrics": {
            "current": current_summary,
            "optimized": optimized_summary,
        },
    }
