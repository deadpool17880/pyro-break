"""FastAPI entrypoint for PyroBreak RL: XYZ topographic tiles, Nilgiris & global sectors, NetworkX routes, and RL weights."""

from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
from fastapi import FastAPI, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from backend.mission_sim import benchmark_mission
from backend.nilgiris_data import (
    CURATED_SECTORS,
    DATA_DIR,
    DISPATCH_HUBS,
    GRID_SIZE,
    build_data_provenance,
    compute_dispatch_and_evacuation,
    extract_sector,
    get_store,
)
from backend.optimizer import WEIGHTS_PATH, get_ppo_model, optimize_containment
from backend.tile_renderer import render_topographic_tile

ROOT_DIR = Path(__file__).resolve().parent
TILES_DIR = DATA_DIR / "tiles"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    get_store()
    get_ppo_model()
    yield


def _warmup() -> None:
    get_store()
    get_ppo_model()


app = FastAPI(title="PyroBreak RL — Mission 01: The Fireline", version="1.0.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RouteRequest(BaseModel):
    sector_bounds: dict[str, float]
    ignition_rc: list[int]
    barrier_cells: list[list[int]]
    burned_at: list[float] | None = None


class OptimizeRequest(BaseModel):
    center_lat: float
    center_lon: float
    sector_id: str | None = None
    ignition_rc: list[int]
    ignition_points: list[list[int]] | None = None
    wind_speed_kmh: float = 28.0
    wind_from_deg: float = 225.0
    temperature_c: float = 28.0
    rel_humidity_pct: float = 36.0
    dryness_mult: float = 1.0
    slope_mult: float = 1.0
    spotting_mult: float = 1.0
    n_trucks: int = 3
    lead_time_min: float = 20.0
    action_mode: str = "auto"
    wind_shift_step: int = 12
    wind_veer_deg: float = 55.0
    moisture_drop: float = 0.14


class MissionBenchmarkRequest(BaseModel):
    center_lat: float
    center_lon: float
    sector_id: str | None = None
    ignition_rc: list[int] | None = None
    seed: int = 42
    mc_runs: int = 12
    wind_speed_kmh: float = 28.0
    wind_from_deg: float = 225.0
    rel_humidity_pct: float = 36.0
    wind_shift_step: int = 12
    wind_veer_deg: float = 55.0
    moisture_drop: float = 0.14
    spotting_mult: float = 1.0
    fog_occlusion: bool = False
    n_crews: int = 3
    crew_capacity: int = 4
    crew2_ridge_prestage: bool = False
    enable_backburn: bool = True


def _synthesize_fallback_tile(z: int, x: int, y: int) -> bytes:
    """Crop-upscale from cached parent zoom tile or return dark slate tile."""
    cur_z, cur_x, cur_y = z, x, y
    steps = 0
    while cur_z > 10 and steps < 4:
        cur_z -= 1
        cur_x //= 2
        cur_y //= 2
        steps += 1
        parent_path = TILES_DIR / str(cur_z) / str(cur_x) / f"{cur_y}.png"
        if parent_path.exists():
            img = Image.open(parent_path).convert("RGB")
            scale = 2**steps
            sub_size = 256 // scale
            ox = (x % scale) * sub_size
            oy = (y % scale) * sub_size
            crop = img.crop((ox, oy, ox + sub_size, oy + sub_size)).resize((256, 256), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            return buf.getvalue()

    blank = Image.new("RGB", (256, 256), (17, 24, 39))
    buf = io.BytesIO()
    blank.save(buf, format="PNG")
    return buf.getvalue()


@app.get("/api/health")
def health() -> dict[str, Any]:
    _, meta = get_ppo_model()
    return {"status": "ok", "ppo_ready": bool(meta), "ppo_metrics": meta}


@app.get("/tiles/{z}/{x}/{y}.png")
def get_tile(z: int, x: int, y: int) -> Response:
    if 9 <= z <= 17:
        return Response(content=render_topographic_tile(z, x, y), media_type="image/png")
    return Response(content=_synthesize_fallback_tile(z, x, y), media_type="image/png")


@app.get("/api/bootstrap")
def bootstrap() -> dict[str, Any]:
    store = get_store()
    default_sec = CURATED_SECTORS[0]
    sector_data = extract_sector(default_sec["center_lat"], default_sec["center_lon"], default_sec["id"])
    ppo_weights = json.loads(WEIGHTS_PATH.read_text()) if WEIGHTS_PATH.exists() else None

    major_settlements = [
        s
        for s in store.settlements
        if s.get("place") in ("town", "city")
        or any(
            k in s["name"].lower()
            for k in ("masinagudi", "theppakadu", "mudumalai", "gudalur", "coonoor", "ooty", "udhagamandalam", "kotagiri", "pykara")
        )
    ]

    reserves_water_path = DATA_DIR / "osm" / "nilgiris_reserves_water.json"
    reserves_water = (
        json.loads(reserves_water_path.read_text())
        if reserves_water_path.exists()
        else {"reserves": [], "waterbodies": [], "waterways": []}
    )

    firms_path = DATA_DIR / "fire" / "firms_viirs_sample_schema.csv"
    firms_hotspots: list[dict[str, Any]] = []
    if firms_path.exists():
        with firms_path.open("r", encoding="utf-8") as fh:
            for idx, row in enumerate(csv.DictReader(fh), start=1):
                firms_hotspots.append(
                    {
                        "id": f"VIIRS-{idx:02d}",
                        "lat": float(row["latitude"]),
                        "lon": float(row["longitude"]),
                        "bright_ti4": float(row.get("bright_ti4", 330.0)),
                        "scan": float(row.get("scan", 0.39)),
                        "track": float(row.get("track", 0.36)),
                        "frp": float(row.get("frp", 12.0)),
                        "acq_date": row.get("acq_date", ""),
                        "acq_time": row.get("acq_time", ""),
                        "confidence": row.get("confidence", "n"),
                    }
                )

    return {
        "nilgiris_bounds": store.bounds,
        "sectors": CURATED_SECTORS,
        "dispatch_hubs": DISPATCH_HUBS,
        "peaks": store.peaks[:30],
        "settlements": major_settlements[:40],
        "reserves": reserves_water.get("reserves", []),
        "waterbodies": reserves_water.get("waterbodies", []),
        "waterways": reserves_water.get("waterways", []),
        "firms_hotspots": firms_hotspots,
        "default_sector": sector_data,
        "ppo_weights": ppo_weights,
        "data_provenance": build_data_provenance(is_synthetic_fallback=False),
    }


@app.get("/api/data/provenance")
def get_data_provenance() -> dict[str, Any]:
    return build_data_provenance(is_synthetic_fallback=False)


@app.get("/api/sector")
def get_sector(
    lat: float = Query(..., ge=-82.0, le=82.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    sector_id: str | None = Query(None),
) -> dict[str, Any]:
    return extract_sector(lat, lon, sector_id)


@app.post("/api/routes")
def compute_routes(req: RouteRequest) -> dict[str, Any]:
    burned_grid = None
    if req.burned_at and len(req.burned_at) == GRID_SIZE * GRID_SIZE:
        burned_grid = np.array(req.burned_at, dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    ign = (int(req.ignition_rc[0]), int(req.ignition_rc[1]))
    bar_cells = [(int(r), int(c)) for r, c in req.barrier_cells]
    return compute_dispatch_and_evacuation(req.sector_bounds, ign, bar_cells, burned_grid)


@app.post("/api/optimize")
def run_optimize(req: OptimizeRequest) -> dict[str, Any]:
    sec = extract_sector(req.center_lat, req.center_lon, req.sector_id)
    ign = (
        max(0, min(GRID_SIZE - 1, int(req.ignition_rc[0]))),
        max(0, min(GRID_SIZE - 1, int(req.ignition_rc[1]))),
    )
    ign_pts = (
        [(max(0, min(GRID_SIZE - 1, int(p[0]))), max(0, min(GRID_SIZE - 1, int(p[1])))) for p in req.ignition_points]
        if req.ignition_points
        else [ign]
    )
    opt = optimize_containment(
        sec,
        ign,
        req.wind_speed_kmh,
        req.wind_from_deg,
        req.rel_humidity_pct,
        req.n_trucks,
        req.lead_time_min,
        req.action_mode,
        ignition_points=ign_pts,
        temperature_c=req.temperature_c,
        dryness_mult=req.dryness_mult,
        slope_mult=req.slope_mult,
        spotting_mult=req.spotting_mult,
        wind_shift_step=req.wind_shift_step,
        wind_veer_deg=req.wind_veer_deg,
        moisture_drop=req.moisture_drop,
    )
    burned_grid = np.array(opt["contained_burned_at"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    bar_cells = [cell for seg in opt["segments"] for cell in seg["cells"]]
    routes = compute_dispatch_and_evacuation(sec["bounds"], ign, bar_cells, burned_grid)
    return {**opt, "routes": routes}


@app.post("/api/mission/benchmark")
def run_mission_benchmark(req: MissionBenchmarkRequest) -> dict[str, Any]:
    sec = extract_sector(req.center_lat, req.center_lon, req.sector_id)
    ign = (
        (
            max(0, min(GRID_SIZE - 1, int(req.ignition_rc[0]))),
            max(0, min(GRID_SIZE - 1, int(req.ignition_rc[1]))),
        )
        if req.ignition_rc
        else tuple(sec["default_ignition"])
    )
    return benchmark_mission(
        sec,
        seed=req.seed,
        mc_runs=req.mc_runs,
        ignition_rc=ign,
        wind_speed_kmh=req.wind_speed_kmh,
        wind_from_deg=req.wind_from_deg,
        rel_humidity_pct=req.rel_humidity_pct,
        wind_shift_step=req.wind_shift_step,
        wind_veer_deg=req.wind_veer_deg,
        moisture_drop=req.moisture_drop,
        spotting_mult=req.spotting_mult,
        fog_occlusion=req.fog_occlusion,
        n_crews=req.n_crews,
        crew_capacity=req.crew_capacity,
        crew2_ridge_prestage=req.crew2_ridge_prestage,
        enable_backburn=req.enable_backburn,
    )


@app.post("/api/mission/brief")
def export_mission_brief(req: MissionBenchmarkRequest) -> JSONResponse:
    sec = extract_sector(req.center_lat, req.center_lon, req.sector_id)
    ign = (
        (
            max(0, min(GRID_SIZE - 1, int(req.ignition_rc[0]))),
            max(0, min(GRID_SIZE - 1, int(req.ignition_rc[1]))),
        )
        if req.ignition_rc
        else tuple(sec["default_ignition"])
    )
    bm = benchmark_mission(
        sec,
        seed=req.seed,
        mc_runs=req.mc_runs,
        ignition_rc=ign,
        wind_speed_kmh=req.wind_speed_kmh,
        wind_from_deg=req.wind_from_deg,
        rel_humidity_pct=req.rel_humidity_pct,
        wind_shift_step=req.wind_shift_step,
        wind_veer_deg=req.wind_veer_deg,
        moisture_drop=req.moisture_drop,
        spotting_mult=req.spotting_mult,
        fog_occlusion=req.fog_occlusion,
        n_crews=req.n_crews,
        crew_capacity=req.crew_capacity,
        crew2_ridge_prestage=req.crew2_ridge_prestage,
        enable_backburn=req.enable_backburn,
    )
    brief = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mission": "Ooty Hacks 2026 — Mission 01: The Fireline (Pyro-Break)",
        "sector": {
            "id": sec["sector_id"],
            "name": sec["name"],
            "grid_spec": f"{sec['grid_size']}x{sec['grid_size']} @ {sec['pixel_m']}m/cell ({sec['cell_area_ha']} ha/cell)",
            "bounds": sec["bounds"],
            "ignition_rc": list(ign),
            "weather_snapshot": sec["weather"],
        },
        "simulation_params": bm["params"],
        "benchmark_metrics": {k: v["metrics"] for k, v in bm["strategies"].items()},
        "counterfactual_crew2_prestage": bm["counterfactual"],
        "monte_carlo_envelope": bm["monte_carlo"],
        "spot_fire_events": bm["strategies"]["pyro_break"]["spot_fire_events"],
        "backburn_escape_events": bm["strategies"]["pyro_break"]["backburn_escape_events"],
        "dispatch_rationale_log": bm["strategies"]["pyro_break"]["rationale_log"],
        "data_provenance": sec.get("data_provenance"),
    }
    return JSONResponse(
        content=brief,
        headers={"Content-Disposition": 'attachment; filename="incident_brief.json"'},
    )


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
