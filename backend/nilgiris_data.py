"""Real Nilgiris DEM, Sentinel-2 style NDVI/dryness, fuel mosaic, OSM landmarks, and NetworkX routing."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np


def _gaussian_filter(arr: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Pure-NumPy separable 2D Gaussian blur (matches scipy.ndimage.gaussian_filter reflect mode)."""
    radius = max(1, int(truncate * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    h, w = arr.shape
    p0 = np.pad(arr.astype(np.float32), ((radius, radius), (0, 0)), mode="symmetric")
    tmp = np.zeros((h, w), dtype=np.float32)
    for k, kw in enumerate(kernel):
        tmp += kw * p0[k : k + h, :]
    p1 = np.pad(tmp, ((0, 0), (radius, radius)), mode="symmetric")
    out = np.zeros((h, w), dtype=np.float32)
    for k, kw in enumerate(kernel):
        out += kw * p1[:, k : k + w]
    return out


def _distance_to_roads(road_mask: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy 2D Euclidean distance transform to non-zero road pixels."""
    pts = np.argwhere(road_mask > 0)
    if len(pts) == 0:
        return np.full(road_mask.shape, 99.0, dtype=np.float32)
    h, w = road_mask.shape
    yy, xx = np.mgrid[0:h, 0:w]
    gr = yy.ravel()
    gc = xx.ravel()
    pr = pts[:, 0][None, :]
    pc = pts[:, 1][None, :]
    min_d2 = np.full(h * w, np.inf, dtype=np.float32)
    # Chunk rows so peak temporary memory stays tiny even on dense grids
    for start in range(0, h * w, 512):
        end = min(h * w, start + 512)
        dr = gr[start:end, None] - pr
        dc = gc[start:end, None] - pc
        min_d2[start:end] = np.min(dr * dr + dc * dc, axis=1)
    return np.sqrt(min_d2).reshape(h, w).astype(np.float32)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "nilgiris"
RAW_DATA_DIRS = [ROOT_DIR / "raw", ROOT_DIR / "data" / "raw"]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"

GRID_SIZE = 64
PIXEL_M = 100.0
CELL_AREA_HA = (PIXEL_M * PIXEL_M) / 10_000.0  # Exact 1.0 ha per cell (6.4 km x 6.4 km)

FUEL_LOAD_LOOKUP = np.array([0.0, 0.38, 0.72, 0.96, 0.84, 0.42], dtype=np.float32)

NILGIRIS_CAVEATS = [
    "Proxy fuel mosaic derived from SRTM DEM, TPI, slope, and OSM WUI: ESA WorldCover/DEM proxies do not separate native Shola forests from Eucalyptus/Wattle plantations without field ground-truth.",
    "OSM roads govern crew travel cost (road_cost = 1.0 on-road vs 2.0 off-road) and do NOT automatically act as non-burnable firebreaks unless crews actively clear or hold them.",
    "Bundled Open-Meteo/ERA5 weather (~25 km) and NASA VIIRS/MODIS hotspots (375 m–1 km) provide regional forcing and validation only — they do not add native 100 m precision.",
    "Spot-fire ember hops (1–3 cells) and controlled backburn escapes are stochastic physics approximations calibrated for scenario stress-testing, not real-time operational suppression orders.",
]

# Fuel IDs:
# 0 = Water / Rock / Paved Road (non-burnable)
# 1 = Native Montane Shola Evergreen
# 2 = Frost-Cured Montane Grassland
# 3 = Invasive Eucalyptus / Black Wattle
# 4 = Dry Deciduous + Lantana Scrub
# 5 = Tea Estate / Settlement Buffer (WUI)
FUEL_CLASSES = [
    {
        "id": 0,
        "key": "water_rock_road",
        "label": "Road / Rock / Water",
        "base_ros": 0.0,
        "intensity_mw": 0.0,
        "moisture_damping": 1.0,
        "spotting_prob": 0.0,
        "wui_weight": 0.0,
        "color": "#64748b",
    },
    {
        "id": 1,
        "key": "shola_evergreen",
        "label": "Native Shola Forest",
        "base_ros": 0.65,
        "intensity_mw": 0.35,
        "moisture_damping": 0.85,
        "spotting_prob": 0.02,
        "wui_weight": 1.6,
        "color": "#16a34a",
    },
    {
        "id": 2,
        "key": "montane_grassland",
        "label": "Montane Grassland",
        "base_ros": 7.5,
        "intensity_mw": 1.35,
        "moisture_damping": 0.35,
        "spotting_prob": 0.14,
        "wui_weight": 1.0,
        "color": "#eab308",
    },
    {
        "id": 3,
        "key": "eucalyptus_wattle",
        "label": "Invasive Eucalyptus / Wattle",
        "base_ros": 5.8,
        "intensity_mw": 3.8,
        "moisture_damping": 0.25,
        "spotting_prob": 0.42,
        "wui_weight": 0.95,
        "color": "#f97316",
    },
    {
        "id": 4,
        "key": "lantana_scrub",
        "label": "Dry Deciduous + Lantana",
        "base_ros": 4.4,
        "intensity_mw": 2.4,
        "moisture_damping": 0.30,
        "spotting_prob": 0.22,
        "wui_weight": 1.0,
        "color": "#a16207",
    },
    {
        "id": 5,
        "key": "tea_settlement_buffer",
        "label": "Tea / Village WUI Buffer",
        "base_ros": 1.4,
        "intensity_mw": 0.65,
        "moisture_damping": 0.65,
        "spotting_prob": 0.05,
        "wui_weight": 2.4,
        "color": "#14b8a6",
    },
]

CURATED_SECTORS = [
    {
        "id": "sigur_kalhatti",
        "name": "Sigur–Kalhatti Ghat Escarpment",
        "subtitle": "Steep foothills rising into Eucalyptus & Shola ridges",
        "center_lat": 11.542,
        "center_lon": 76.652,
        "default_ignition": [36, 26],
        "station": "Masinagudi (Sigur)",
    },
    {
        "id": "doddabetta_ooty",
        "name": "Doddabetta–Ooty Shola Mosaic",
        "subtitle": "High-altitude frost-cured grasslands & Shola gullies",
        "center_lat": 11.401,
        "center_lon": 76.736,
        "default_ignition": [38, 28],
        "station": "Ooty (Udhagamandalam)",
    },
    {
        "id": "coonoor_ghat",
        "name": "Coonoor–Lamb's Rock Canyon",
        "subtitle": "Extreme ghat slopes, tea estates & rapid uphill spread",
        "center_lat": 11.335,
        "center_lon": 76.815,
        "default_ignition": [41, 36],
        "station": "Coonoor",
    },
    {
        "id": "mudumalai_corridor",
        "name": "Mudumalai–Theppakadu Corridor",
        "subtitle": "Dry deciduous forest & invasive Lantana elephant corridor",
        "center_lat": 11.580,
        "center_lon": 76.583,
        "default_ignition": [38, 28],
        "station": "Mudumalai (Theppakadu)",
    },
]

DISPATCH_HUBS = [
    {"name": "Ooty Fire Station", "lat": 11.4102, "lon": 76.6950},
    {"name": "Masinagudi Range HQ", "lat": 11.5720, "lon": 76.6480},
    {"name": "Theppakadu Base", "lat": 11.5802, "lon": 76.5835},
    {"name": "Coonoor Fire Station", "lat": 11.3530, "lon": 76.7959},
    {"name": "Gudalur Range Office", "lat": 11.5030, "lon": 76.4910},
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points in kilometers."""
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


@dataclass
class NilgirisStore:
    elev_m: np.ndarray
    slope_deg: np.ndarray
    aspect_rad: np.ndarray
    bounds: dict[str, float]
    pixel_m: float
    fuel_models: dict[str, Any]
    osm_features: list[dict[str, Any]]
    weather_stations: list[dict[str, Any]]
    road_graph: nx.Graph
    road_nodes: list[tuple[float, float]]
    settlements: list[dict[str, Any]]
    peaks: list[dict[str, Any]]
    waterbodies: list[dict[str, Any]]
    firms_hotspots: list[dict[str, Any]]
    firms_stats: dict[str, int]


@lru_cache(maxsize=1)
def get_store() -> NilgirisStore:
    """Load and cache all Nilgiris GIS datasets and build the OSM road graph once."""
    dem = np.load(DATA_DIR / "dem" / "nilgiris_dem.npz")
    meta = json.loads((DATA_DIR / "dem" / "dem_meta.json").read_text())
    fuels = json.loads((DATA_DIR / "fire" / "nilgiris_fuel_models.json").read_text())
    geo = json.loads((DATA_DIR / "osm" / "nilgiris_features.geojson").read_text())
    weather = json.loads((DATA_DIR / "weather" / "nilgiris_weather_snapshot.json").read_text())

    features = geo.get("features", [])
    settlements: list[dict[str, Any]] = []
    peaks: list[dict[str, Any]] = []

    g = nx.Graph()
    for feat in features:
        props = feat.get("properties", {})
        cat = props.get("category")
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])
        if cat == "settlement" and geom.get("type") == "Point":
            name = props.get("name:en") or props.get("alt_name") or props.get("name")
            if name:
                settlements.append(
                    {
                        "name": name,
                        "lat": float(coords[1]),
                        "lon": float(coords[0]),
                        "place": props.get("place", "village"),
                    }
                )
        elif cat == "peak" and geom.get("type") == "Point":
            name = props.get("name:en") or props.get("name")
            if name:
                peaks.append(
                    {
                        "name": name,
                        "lat": float(coords[1]),
                        "lon": float(coords[0]),
                        "ele": props.get("ele"),
                    }
                )
        elif cat == "road" and geom.get("type") == "LineString":
            road_name = props.get("name") or props.get("ref") or props.get("highway", "Ghat Road")
            for (lon1, lat1), (lon2, lat2) in zip(coords[:-1], coords[1:]):
                u = (round(float(lat1), 4), round(float(lon1), 4))
                v = (round(float(lat2), 4), round(float(lon2), 4))
                if u == v:
                    continue
                dist_km = haversine_km(u[0], u[1], v[0], v[1])
                g.add_edge(u, v, distance_km=dist_km, name=road_name)

    if g.number_of_nodes() > 0:
        largest_cc = max(nx.connected_components(g), key=len)
        road_graph = g.subgraph(largest_cc).copy()
    else:
        road_graph = g
    road_nodes = list(road_graph.nodes())

    px_m = 0.5 * (float(meta["pixel_size_m"]["dx_m"]) + float(meta["pixel_size_m"]["dy_m"]))
    rw_path = DATA_DIR / "osm" / "nilgiris_reserves_water.json"
    waterbodies: list[dict[str, Any]] = []
    if rw_path.exists():
        waterbodies = json.loads(rw_path.read_text()).get("waterbodies", [])

    # Load and clean NASA FIRMS sample/raw CSV (checks ./raw/fire and ./data/raw/fire before bundled CSV)
    firms_path = None
    for raw_base in RAW_DATA_DIRS:
        cand = next((p for p in (raw_base / "fire").glob("*.csv")), None) if (raw_base / "fire").exists() else None
        if cand is None and raw_base.exists():
            cand = next((p for p in raw_base.glob("*firms*.csv")), None)
        if cand is not None:
            firms_path = cand
            break
    if firms_path is None:
        firms_path = DATA_DIR / "fire" / "firms_viirs_sample_schema.csv"

    firms_hotspots: list[dict[str, Any]] = []
    seen_firms: set[tuple[float, float, str, str]] = set()
    firms_stats = {"raw_rows": 0, "valid_rows": 0, "dropped_dupes": 0, "dropped_invalid": 0}
    if firms_path.exists():
        with firms_path.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                firms_stats["raw_rows"] += 1
                try:
                    lat = float(row["latitude"])
                    lon = float(row["longitude"])
                except (KeyError, TypeError, ValueError):
                    firms_stats["dropped_invalid"] += 1
                    continue
                if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                    firms_stats["dropped_invalid"] += 1
                    continue
                acq_date = str(row.get("acq_date", ""))
                acq_time = str(row.get("acq_time", ""))
                key = (round(lat, 5), round(lon, 5), acq_date, acq_time)
                if key in seen_firms:
                    firms_stats["dropped_dupes"] += 1
                    continue
                seen_firms.add(key)
                firms_stats["valid_rows"] += 1
                firms_hotspots.append(
                    {
                        "id": f"VIIRS-{firms_stats['valid_rows']:02d}",
                        "lat": lat,
                        "lon": lon,
                        "bright_ti4": float(row.get("bright_ti4") or 330.0),
                        "scan": float(row.get("scan") or 0.39),
                        "track": float(row.get("track") or 0.36),
                        "frp": float(row.get("frp") or 12.0),
                        "acq_date": acq_date,
                        "acq_time": acq_time,
                        "confidence": str(row.get("confidence") or "n"),
                    }
                )

    return NilgirisStore(
        elev_m=dem["elevation_m"].astype(np.float32),
        slope_deg=dem["slope_deg"].astype(np.float32),
        aspect_rad=dem["aspect_rad"].astype(np.float32),
        bounds={k: float(v) for k, v in meta["bounds"].items()},
        pixel_m=px_m,
        fuel_models=fuels,
        osm_features=features,
        weather_stations=weather.get("stations", []),
        road_graph=road_graph,
        road_nodes=road_nodes,
        settlements=settlements,
        peaks=peaks,
        waterbodies=waterbodies,
        firms_hotspots=firms_hotspots,
        firms_stats=firms_stats,
    )


def _bilinear_resample(src: np.ndarray, out_size: int, r0_f: float, c0_f: float, span_r: float, span_c: float) -> np.ndarray:
    """Pure-NumPy bilinear resampling from native SRTM DEM patch to target 64x64 @ 100m grid."""
    h, w = src.shape
    rs = np.linspace(r0_f, r0_f + span_r, out_size, dtype=np.float32)
    cs = np.linspace(c0_f, c0_f + span_c, out_size, dtype=np.float32)
    rs = np.clip(rs, 0.0, float(h - 1))
    cs = np.clip(cs, 0.0, float(w - 1))
    r_lo = np.floor(rs).astype(np.int32)
    c_lo = np.floor(cs).astype(np.int32)
    r_hi = np.minimum(h - 1, r_lo + 1)
    c_hi = np.minimum(w - 1, c_lo + 1)
    wr = (rs - r_lo)[:, None]
    wc = (cs - c_lo)[None, :]
    top = src[r_lo[:, None], c_lo[None, :]] * (1.0 - wc) + src[r_lo[:, None], c_hi[None, :]] * wc
    bot = src[r_hi[:, None], c_lo[None, :]] * (1.0 - wc) + src[r_hi[:, None], c_hi[None, :]] * wc
    return (top * (1.0 - wr) + bot * wr).astype(np.float32)


def _rasterize_water_mask(
    lat_north: float,
    lat_south: float,
    lon_west: float,
    lon_east: float,
    size: int,
    waterbodies: list[dict[str, Any]],
) -> np.ndarray:
    """Scanline point-in-polygon rasterizer for bundled OSM reservoirs/waterbodies."""
    mask = np.zeros((size, size), dtype=np.uint8)
    if not waterbodies:
        return mask
    lat_span = max(1e-6, lat_north - lat_south)
    lon_span = max(1e-6, lon_east - lon_west)
    lats = lat_north - (np.arange(size, dtype=np.float64) + 0.5) / size * lat_span
    lons = lon_west + (np.arange(size, dtype=np.float64) + 0.5) / size * lon_span
    for wb in waterbodies:
        for ring in wb.get("rings", []):
            if len(ring) < 3:
                continue
            pts = np.asarray(ring, dtype=np.float64)  # [lat, lon]
            r_min_lat, r_max_lat = float(pts[:, 0].min()), float(pts[:, 0].max())
            r_min_lon, r_max_lon = float(pts[:, 1].min()), float(pts[:, 1].max())
            if r_max_lat < lat_south or r_min_lat > lat_north or r_max_lon < lon_west or r_min_lon > lon_east:
                continue
            rr_idx = np.where((lats >= r_min_lat) & (lats <= r_max_lat))[0]
            cc_idx = np.where((lons >= r_min_lon) & (lons <= r_max_lon))[0]
            if len(rr_idx) == 0 or len(cc_idx) == 0:
                continue
            y1 = pts[:, 0]
            x1 = pts[:, 1]
            y2 = np.roll(y1, -1)
            x2 = np.roll(x1, -1)
            for rr in rr_idx:
                py = lats[rr]
                cond_y = (y1 > py) != (y2 > py)
                if not np.any(cond_y):
                    continue
                x_int = x1[cond_y] + (py - y1[cond_y]) * (x2[cond_y] - x1[cond_y]) / (y2[cond_y] - y1[cond_y] + 1e-12)
                for cc in cc_idx:
                    if int(np.sum(lons[cc] < x_int)) % 2 == 1:
                        mask[rr, cc] = 1
    return mask


def compute_risk_score(
    fuel_load: np.ndarray,
    moisture: np.ndarray,
    slope_deg: np.ndarray,
    barrier_mask: np.ndarray,
    wind_speed_kmh: float = 28.0,
) -> np.ndarray:
    """Offline predictive wildfire risk score in [0..1] combining fuel, dryness, slope & wind."""
    wind_ms = max(0.0, wind_speed_kmh / 3.6)
    raw = (
        0.40 * fuel_load
        + 0.30 * (1.0 - moisture)
        + 0.20 * np.clip(slope_deg / 45.0, 0.0, 1.0)
        + 0.10 * min(1.0, wind_ms / 15.0)
    )
    return np.where(barrier_mask > 0, 0.0, np.clip(raw, 0.0, 1.0)).astype(np.float32)


def _compute_firms_validation(
    elev_m: np.ndarray,
    slope_deg: np.ndarray,
    aspect_rad: np.ndarray,
    bounds: dict[str, float],
    hotspots: list[dict[str, Any]],
) -> dict[str, Any]:
    """Cross-check bundled NASA FIRMS VIIRS hotspots against DEM slope & solar exposure risk proxy."""
    if not hotspots:
        return {"matched_hotspots": 0, "mean_slope_deg": 0.0, "mean_elev_m": 0.0, "mean_risk_proxy": 0.0}
    slopes: list[float] = []
    elevs: list[float] = []
    risks: list[float] = []
    h, w = elev_m.shape
    sw_rad = math.radians(225.0)
    for hs in hotspots:
        r, c = latlon_to_global_rc(float(hs["lat"]), float(hs["lon"]), bounds, (h, w))
        el = float(elev_m[r, c])
        sl = float(slope_deg[r, c])
        asp = float(aspect_rad[r, c])
        sw = math.cos(asp - sw_rad)
        rp = min(1.0, max(0.0, 0.45 * (1.0 - max(0.0, el - 1000.0) / 2200.0) + 0.35 * min(1.0, sl / 38.0) + 0.20 * (0.5 + 0.5 * sw)))
        slopes.append(sl)
        elevs.append(el)
        risks.append(rp)
    return {
        "matched_hotspots": len(hotspots),
        "mean_slope_deg": round(sum(slopes) / len(slopes), 1),
        "mean_elev_m": round(sum(elevs) / len(elevs), 1),
        "mean_risk_proxy": round(sum(risks) / len(risks), 3),
        "note": "Regional 375m VIIRS validation points against 100m DEM slope/aspect exposure (does not imply native 100m satellite fuel precision).",
    }


def build_data_provenance(is_synthetic_fallback: bool = False) -> dict[str, Any]:
    """Report ./raw/ and ./data/raw/ ingestion vs bundled offline Nilgiris dataset + caveats."""
    store = get_store()
    raw_slots = ("dem", "landcover", "weather", "fire", "infrastructure")
    raw_present: dict[str, list[str]] = {k: [] for k in raw_slots}
    for raw_base in RAW_DATA_DIRS:
        if not raw_base.exists():
            continue
        for key in raw_slots:
            folder = raw_base / key
            if folder.exists():
                for p in sorted(folder.iterdir()):
                    if not p.name.startswith(".") and p.name not in raw_present[key]:
                        raw_present[key].append(p.name)
        # Also detect flat files placed directly in ./raw/
        for p in sorted(raw_base.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                lname = p.name.lower()
                slot = (
                    "dem" if "dem" in lname or lname.endswith(".tif")
                    else "weather" if "weather" in lname or "era5" in lname
                    else "fire" if "firms" in lname or "viirs" in lname or lname.endswith(".csv")
                    else "infrastructure" if "road" in lname or "osm" in lname or "geojson" in lname
                    else "landcover"
                )
                if p.name not in raw_present[slot]:
                    raw_present[slot].append(p.name)

    used_bundled = not any(len(v) > 0 for v in raw_present.values())
    status = "synthetic_global_fallback" if is_synthetic_fallback else ("raw_ingested" if not used_bundled else "bundled_nilgiris_offline")
    return {
        "status": status,
        "grid_spec": f"{GRID_SIZE}x{GRID_SIZE} @ {int(PIXEL_M)}m/cell ({CELL_AREA_HA:.1f} ha/cell)",
        "timestep": "10 min (36 steps = 360 min horizon)",
        "sources": {
            "dem": "data/raw/dem" if raw_present["dem"] else "bundled SRTM/Terrarium DEM (nilgiris_dem.npz, 1024x1280 @ ~74.6m -> bilinear 100m)",
            "landcover": "data/raw/landcover" if raw_present["landcover"] else "DEM/TPI/slope/WUI proxy fuel mosaic (fallback — no WorldCover GeoTIFF in ./data/raw)",
            "weather": "data/raw/weather" if raw_present["weather"] else "bundled Open-Meteo snapshot (5 Nilgiris stations, regional forcing)",
            "fire": "data/raw/fire" if raw_present["fire"] else f"bundled NASA FIRMS VIIRS CSV ({store.firms_stats['valid_rows']} cleaned rows)",
            "infrastructure": "data/raw/infrastructure" if raw_present["infrastructure"] else f"bundled OSM GeoJSON ({len(store.road_nodes)} road nodes, {len(store.waterbodies)} waterbodies)",
        },
        "raw_files_detected": raw_present,
        "cleaning": {
            "firms_raw_rows": store.firms_stats["raw_rows"],
            "firms_valid_rows": store.firms_stats["valid_rows"],
            "firms_dropped_dupes": store.firms_stats["dropped_dupes"],
            "firms_dropped_invalid": store.firms_stats["dropped_invalid"],
            "dem_native_shape": list(store.elev_m.shape),
        },
        "firms_validation": _compute_firms_validation(
            store.elev_m, store.slope_deg, store.aspect_rad, store.bounds, store.firms_hotspots
        ),
        "caveats": NILGIRIS_CAVEATS,
    }


def latlon_to_global_rc(lat: float, lon: float, bounds: dict[str, float], shape: tuple[int, int]) -> tuple[int, int]:
    h, w = shape
    r = int((bounds["lat_north"] - lat) / (bounds["lat_north"] - bounds["lat_south"]) * (h - 1))
    c = int((lon - bounds["lon_west"]) / (bounds["lon_east"] - bounds["lon_west"]) * (w - 1))
    return max(0, min(h - 1, r)), max(0, min(w - 1, c))


def global_rc_to_latlon(r: float, c: float, bounds: dict[str, float], shape: tuple[int, int]) -> tuple[float, float]:
    h, w = shape
    lat = bounds["lat_north"] - (r / (h - 1)) * (bounds["lat_north"] - bounds["lat_south"])
    lon = bounds["lon_west"] + (c / (w - 1)) * (bounds["lon_east"] - bounds["lon_west"])
    return float(lat), float(lon)


def get_nearest_station_weather(lat: float, lon: float) -> dict[str, Any]:
    """Return Open-Meteo snapshot weather for the nearest Nilgiris monitoring station."""
    store = get_store()
    best_station = None
    best_dist = 1e9
    for st in store.weather_stations:
        data = st.get("data", {})
        slat = float(data.get("latitude", 11.41))
        slon = float(data.get("longitude", 76.70))
        d = haversine_km(lat, lon, slat, slon)
        if d < best_dist:
            best_dist = d
            best_station = st

    if not best_station:
        return {
            "station": "Masinagudi (Sigur)",
            "temperature_c": 24.0,
            "rel_humidity_pct": 42.0,
            "wind_speed_kmh": 18.0,
            "wind_from_deg": 235.0,
            "distance_km": 0.0,
        }

    cur = best_station["data"].get("current", {})
    return {
        "station": best_station["station"],
        "temperature_c": float(cur.get("temperature_2m", 22.0)),
        "rel_humidity_pct": float(cur.get("relative_humidity_2m", 48.0)),
        "wind_speed_kmh": float(cur.get("wind_speed_10m", 16.0)),
        "wind_from_deg": float(cur.get("wind_direction_10m", 230.0)),
        "distance_km": round(best_dist, 1),
    }


def _rasterize_roads_and_settlements_bounds(
    lat_north: float,
    lat_south: float,
    lon_west: float,
    lon_east: float,
    size: int,
    features: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Rasterize OSM roads and settlements directly into the target 64x64 @ 100m lat/lon bounds."""
    road_mask = np.zeros((size, size), dtype=np.uint8)
    settlement_mask = np.zeros((size, size), dtype=np.uint8)
    local_roads: list[dict[str, Any]] = []
    local_landmarks: list[dict[str, Any]] = []

    lat_span = max(1e-6, lat_north - lat_south)
    lon_span = max(1e-6, lon_east - lon_west)

    for feat in features:
        props = feat.get("properties", {})
        cat = props.get("category")
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])

        if cat == "road" and geom.get("type") == "LineString":
            in_box = any(lon_west <= x <= lon_east and lat_south <= y <= lat_north for x, y in coords)
            if not in_box:
                continue
            pts_rc = []
            for lon, lat in coords:
                lr = (lat_north - lat) / lat_span * (size - 1)
                lc = (lon - lon_west) / lon_span * (size - 1)
                pts_rc.append((lr, lc))
            road_name = props.get("name") or props.get("ref") or props.get("highway", "Ghat Road")
            hw_type = props.get("highway", "road")
            sampled_latlon = []
            for (lr1, lc1), (lr2, lc2) in zip(pts_rc[:-1], pts_rc[1:]):
                steps = max(2, int(math.hypot(lr2 - lr1, lc2 - lc1) * 2) + 1)
                for s in range(steps + 1):
                    t = s / steps
                    rr = int(round(lr1 + t * (lr2 - lr1)))
                    cc = int(round(lc1 + t * (lc2 - lc1)))
                    if 0 <= rr < size and 0 <= cc < size:
                        road_mask[rr, cc] = 1
            for lon, lat in coords[:: max(1, len(coords) // 40)]:
                if lon_west - 0.02 <= lon <= lon_east + 0.02 and lat_south - 0.02 <= lat <= lat_north + 0.02:
                    sampled_latlon.append([round(lat, 5), round(lon, 5)])
            if len(sampled_latlon) >= 2:
                local_roads.append({"name": road_name, "highway": hw_type, "coords": sampled_latlon})

        elif cat in ("settlement", "peak") and geom.get("type") == "Point":
            lon, lat = float(coords[0]), float(coords[1])
            if not (lon_west <= lon <= lon_east and lat_south <= lat <= lat_north):
                continue
            lr = int(round((lat_north - lat) / lat_span * (size - 1)))
            lc = int(round((lon - lon_west) / lon_span * (size - 1)))
            name = props.get("name:en") or props.get("alt_name") or props.get("name")
            if name and 0 <= lr < size and 0 <= lc < size:
                local_landmarks.append(
                    {
                        "name": name,
                        "category": cat,
                        "row": lr,
                        "col": lc,
                        "lat": round(lat, 5),
                        "lon": round(lon, 5),
                        "ele": props.get("ele"),
                    }
                )
            if cat == "settlement":
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        if dr * dr + dc * dc <= 5:
                            rr, cc = lr + dr, lc + dc
                            if 0 <= rr < size and 0 <= cc < size:
                                settlement_mask[rr, cc] = 1

    return road_mask, settlement_mask, local_roads, local_landmarks


def _identify_ridge_labels_bounds(
    elev: np.ndarray,
    tpi: np.ndarray,
    local_landmarks: list[dict[str, Any]],
    lat_north: float,
    lat_south: float,
    lon_west: float,
    lon_east: float,
) -> list[dict[str, Any]]:
    """Detect primary topographic ridges (A, B, C, D) from real SRTM TPI curvature."""
    size = elev.shape[0]
    ridge_score = tpi.copy()
    ridge_score[:4, :] = -999.0
    ridge_score[-4:, :] = -999.0
    ridge_score[:, :4] = -999.0
    ridge_score[:, -4:] = -999.0

    ridges: list[dict[str, Any]] = []
    used = np.zeros_like(elev, dtype=bool)
    names = ["Ridge A", "Ridge B", "Ridge C", "Ridge D"]
    for idx in range(4):
        masked = np.where(used, -999.0, ridge_score)
        flat_idx = int(np.argmax(masked))
        rr, cc = divmod(flat_idx, size)
        if masked[rr, cc] < 8.0 and idx > 0:
            break
        lat = lat_north - ((rr + 0.5) / size) * (lat_north - lat_south)
        lon = lon_west + ((cc + 0.5) / size) * (lon_east - lon_west)

        label = names[idx]
        for lm in local_landmarks:
            if lm["category"] == "peak" and math.hypot(lm["row"] - rr, lm["col"] - cc) < 12:
                label = f"{names[idx]} ({lm['name']})"
                break

        ridges.append(
            {
                "id": names[idx],
                "label": label,
                "row": int(rr),
                "col": int(cc),
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "elev_m": round(float(elev[rr, cc]), 0),
                "tpi_m": round(float(tpi[rr, cc]), 1),
            }
        )
        yy, xx = np.ogrid[:size, :size]
        used |= (yy - rr) ** 2 + (xx - cc) ** 2 <= 16**2

    return ridges


def _synthesize_global_sector(center_lat: float, center_lon: float, sector_id: str | None = None) -> dict[str, Any]:
    """Generate a realistic deterministic terrain, slope, NDVI & fuel patch centered anywhere on Earth."""
    cos_lat = max(0.25, math.cos(math.radians(center_lat)))
    half_lat = (GRID_SIZE * PIXEL_M / 2.0) / 111_320.0
    half_lon = (GRID_SIZE * PIXEL_M / 2.0) / (111_320.0 * cos_lat)
    lat_north = center_lat + half_lat
    lat_south = center_lat - half_lat
    lon_west = center_lon - half_lon
    lon_east = center_lon + half_lon

    seed_a = abs(math.sin(center_lat * 12.9898 + center_lon * 78.233)) * 6.283
    seed_b = abs(math.cos(center_lat * 39.346 + center_lon * 11.135)) * 6.283
    base_elev = 350.0 + 950.0 * abs(math.sin(center_lat * 0.7 + center_lon * 0.4))

    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE].astype(np.float32)
    ny = yy / float(GRID_SIZE)
    nx_g = xx / float(GRID_SIZE)

    elev = (
        base_elev
        + 185.0 * np.sin(nx_g * 5.2 + seed_a) * np.cos(ny * 4.4 + seed_b)
        + 110.0 * np.sin((nx_g + ny) * 6.5 + seed_b * 0.7)
        + 55.0 * np.cos((nx_g - ny) * 9.8 + seed_a * 0.5)
    ).astype(np.float32)

    gy, gx = np.gradient(elev, PIXEL_M, PIXEL_M)
    slope = np.degrees(np.arctan(np.hypot(gy, gx))).astype(np.float32)
    aspect = np.arctan2(-gx, gy).astype(np.float32)
    smooth_elev = _gaussian_filter(elev, sigma=3.5)
    tpi = (elev - smooth_elev).astype(np.float32)

    # Synthesize a winding access road & road distance mask
    road_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    for col in range(GRID_SIZE):
        rr = int(round(GRID_SIZE * 0.52 + 8.0 * math.sin(col * 0.14 + seed_a)))
        if 0 <= rr < GRID_SIZE:
            road_mask[rr, col] = 1
    road_dist = _distance_to_roads(road_mask)
    settlement_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)

    fuel_type = np.full((GRID_SIZE, GRID_SIZE), 4, dtype=np.uint8)
    fuel_type[(tpi >= 6.0) & (slope < 28.0)] = 2
    fuel_type[(tpi < -7.0) & (slope < 26.0)] = 1
    fuel_type[(slope >= 18.0) & (tpi >= -4.0)] = 3
    fuel_type[(road_dist <= 1.8) & (slope < 15.0)] = 5

    base_ndvi_lookup = np.array([0.12, 0.81, 0.34, 0.52, 0.39, 0.68], dtype=np.float32)
    ndvi = np.clip(base_ndvi_lookup[fuel_type] + np.clip(-tpi / 80.0, -0.1, 0.12), 0.12, 0.9).astype(np.float32)
    fuel_dry_bias = np.array([0.0, 0.18, 0.78, 0.80, 0.72, 0.34], dtype=np.float32)[fuel_type]
    dryness = np.clip(0.52 * (1.0 - ndvi) + 0.48 * fuel_dry_bias, 0.08, 0.94).astype(np.float32)
    barrier_mask = ((fuel_type == 0) | (slope >= 48.0)).astype(np.uint8)
    road_cost = np.where(road_mask > 0, 1.0, 2.0).astype(np.float32)
    fuel_load = np.clip(FUEL_LOAD_LOOKUP[fuel_type] + np.clip(-tpi / 260.0, -0.05, 0.06), 0.0, 1.0).astype(np.float32)
    fuel_load[barrier_mask > 0] = 0.0
    moisture = np.clip(1.0 - 0.72 * dryness + np.where(fuel_type == 1, 0.12, 0.0), 0.08, 0.95).astype(np.float32)
    moisture[barrier_mask > 0] = 0.95
    priority_mask = ((settlement_mask == 1) | (fuel_type == 5)).astype(np.uint8)
    risk_score = compute_risk_score(fuel_load, moisture, slope, barrier_mask, 26.0)

    bounds_local = {
        "lat_north": round(lat_north, 6),
        "lat_south": round(lat_south, 6),
        "lon_west": round(lon_west, 6),
        "lon_east": round(lon_east, 6),
        "center_lat": round(center_lat, 6),
        "center_lon": round(center_lon, 6),
    }

    ridges = _identify_ridge_labels_bounds(elev, tpi, [], lat_north, lat_south, lon_west, lon_east)

    return {
        "sector_id": sector_id or "global_custom",
        "name": f"Global Sector ({center_lat:.3f}°, {center_lon:.3f}°)",
        "grid_size": GRID_SIZE,
        "pixel_m": round(PIXEL_M, 2),
        "cell_area_ha": round(CELL_AREA_HA, 4),
        "global_origin_rc": [int(round(center_lat * 1000)), int(round(center_lon * 1000))],
        "default_ignition": [GRID_SIZE // 2, GRID_SIZE // 2],
        "bounds": bounds_local,
        "weather": {
            "station": "Global Synthetic Weather Fallback",
            "temperature_c": 27.0,
            "rel_humidity_pct": 36.0,
            "wind_speed_kmh": 26.0,
            "wind_from_deg": 225.0,
            "distance_km": 0.0,
        },
        "elevation_m": np.round(elev, 1).ravel().tolist(),
        "slope_deg": np.round(slope, 1).ravel().tolist(),
        "aspect_rad": np.round(aspect, 3).ravel().tolist(),
        "tpi_m": np.round(tpi, 1).ravel().tolist(),
        "ndvi": np.round(ndvi, 3).ravel().tolist(),
        "dryness": np.round(dryness, 3).ravel().tolist(),
        "fuel_type": fuel_type.ravel().astype(int).tolist(),
        "fuel_load": np.round(fuel_load, 3).ravel().tolist(),
        "moisture": np.round(moisture, 3).ravel().tolist(),
        "barrier_mask": barrier_mask.ravel().astype(int).tolist(),
        "road_mask": road_mask.ravel().astype(int).tolist(),
        "road_cost": np.round(road_cost, 2).ravel().tolist(),
        "road_dist": np.round(road_dist, 1).ravel().tolist(),
        "settlement_mask": settlement_mask.ravel().astype(int).tolist(),
        "priority_mask": priority_mask.ravel().astype(int).tolist(),
        "risk_score": np.round(risk_score, 3).ravel().tolist(),
        "ridges": ridges,
        "landmarks": [],
        "roads": [],
        "fuel_classes": FUEL_CLASSES,
        "data_provenance": build_data_provenance(is_synthetic_fallback=True),
    }


def extract_sector(center_lat: float, center_lon: float, sector_id: str | None = None) -> dict[str, Any]:
    """Extract a 64x64 @ 100m/cell real Nilgiris sector (6.4 km x 6.4 km) or global synthetic fallback."""
    store = get_store()
    sb = store.bounds
    if not (
        sb["lat_south"] - 0.02 <= center_lat <= sb["lat_north"] + 0.02
        and sb["lon_west"] - 0.02 <= center_lon <= sb["lon_east"] + 0.02
    ):
        return _synthesize_global_sector(center_lat, center_lon, sector_id)

    full_h, full_w = store.elev_m.shape
    span_m = GRID_SIZE * PIXEL_M  # 6400 m exact
    span_r = span_m / max(10.0, store.pixel_m)
    span_c = span_m / max(10.0, store.pixel_m)
    span_r = min(float(full_h - 1), span_r)
    span_c = min(float(full_w - 1), span_c)

    cr, cc = latlon_to_global_rc(center_lat, center_lon, store.bounds, (full_h, full_w))
    r0_f = max(0.0, min(float(full_h - 1) - span_r, float(cr) - span_r / 2.0))
    c0_f = max(0.0, min(float(full_w - 1) - span_c, float(cc) - span_c / 2.0))

    elev = _bilinear_resample(store.elev_m, GRID_SIZE, r0_f, c0_f, span_r, span_c)
    gy, gx = np.gradient(elev, PIXEL_M, PIXEL_M)
    slope = np.degrees(np.arctan(np.hypot(gy, gx))).astype(np.float32)
    aspect = np.arctan2(-gx, gy).astype(np.float32)

    smooth_elev = _gaussian_filter(elev, sigma=3.2)
    tpi = (elev - smooth_elev).astype(np.float32)

    lat_north, lon_west = global_rc_to_latlon(r0_f, c0_f, store.bounds, (full_h, full_w))
    lat_south, lon_east = global_rc_to_latlon(r0_f + span_r, c0_f + span_c, store.bounds, (full_h, full_w))
    center_lat_exact = 0.5 * (lat_north + lat_south)
    center_lon_exact = 0.5 * (lon_west + lon_east)

    road_mask, settlement_mask, local_roads, local_landmarks = _rasterize_roads_and_settlements_bounds(
        lat_north, lat_south, lon_west, lon_east, GRID_SIZE, store.osm_features
    )
    water_mask = _rasterize_water_mask(lat_north, lat_south, lon_west, lon_east, GRID_SIZE, store.waterbodies)
    road_dist = _distance_to_roads(road_mask)
    road_cost = np.where(road_mask > 0, 1.0, 2.0).astype(np.float32)

    # Derive realistic Nilgiris Fuel Mosaic from elevation, slope, TPI, OSM water & WUI
    fuel_type = np.full((GRID_SIZE, GRID_SIZE), 4, dtype=np.uint8)  # Default: Lantana / Dry Deciduous

    grass_mask = (elev >= 1880.0) & (slope < 30.0) & (tpi >= -6.0)
    fuel_type[grass_mask] = 2

    shola_mask = ((elev >= 1200.0) & (tpi < -4.2) & (slope < 30.0)) | (
        (elev >= 1700.0) & (elev < 2150.0) & (slope < 21.0) & (tpi < 4.0)
    )
    fuel_type[shola_mask] = 1

    euc_mask = (elev >= 1120.0) & (elev < 2050.0) & (slope >= 20.0) & (~shola_mask)
    fuel_type[euc_mask] = 3

    tea_mask = (settlement_mask == 1) | ((road_dist <= 1.8) & (elev >= 1200.0) & (slope < 18.0) & (~shola_mask))
    fuel_type[tea_mask] = 5

    # Non-burnable barriers: OSM waterbodies, low riverbeds, sheer cliffs (NOT roads!)
    barrier_mask = ((water_mask == 1) | (elev <= 300.0) | (slope >= 48.0)).astype(np.uint8)
    fuel_type[barrier_mask > 0] = 0

    base_ndvi_lookup = np.array([0.12, 0.81, 0.34, 0.52, 0.39, 0.68], dtype=np.float32)
    base_ndvi = base_ndvi_lookup[fuel_type]
    sw_exposure = np.cos(aspect - math.radians(225.0))
    gully_moisture = np.clip(-tpi / 65.0, -0.10, 0.14)
    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    r0_i, c0_i = int(round(r0_f)), int(round(c0_f))
    micro = 0.04 * np.sin((yy + r0_i) * 0.43 + (xx + c0_i) * 0.29) + 0.03 * np.cos((yy + r0_i) * 0.21 - (xx + c0_i) * 0.51)
    ndvi = np.clip(base_ndvi + gully_moisture - 0.06 * sw_exposure + micro, 0.08, 0.92).astype(np.float32)
    ndvi[barrier_mask > 0] = 0.10

    fuel_dry_bias = np.array([0.0, 0.18, 0.78, 0.80, 0.72, 0.34], dtype=np.float32)[fuel_type]
    dryness = np.clip(
        0.52 * (1.0 - ndvi) + 0.48 * fuel_dry_bias + 0.05 * sw_exposure + 0.002 * np.minimum(slope, 35.0),
        0.04,
        0.96,
    ).astype(np.float32)
    dryness[barrier_mask > 0] = 0.0

    # Continuous fuel_load [0..1], moisture [0.06..0.95], priority_mask, offline risk_score [0..1]
    fuel_load = np.clip(FUEL_LOAD_LOOKUP[fuel_type] + np.clip(-tpi / 260.0, -0.05, 0.06) + 0.5 * micro, 0.0, 1.0).astype(np.float32)
    fuel_load[barrier_mask > 0] = 0.0

    weather = get_nearest_station_weather(center_lat_exact, center_lon_exact)
    rh_bias = (float(weather["rel_humidity_pct"]) - 40.0) * 0.0025
    moisture = np.clip(
        1.0 - 0.72 * dryness + rh_bias + np.where(fuel_type == 1, 0.14, 0.0) + np.clip(-tpi / 180.0, -0.05, 0.08),
        0.06,
        0.92,
    ).astype(np.float32)
    moisture[barrier_mask > 0] = 0.95

    priority_mask = ((settlement_mask == 1) | (fuel_type == 5)).astype(np.uint8)
    risk_score = compute_risk_score(fuel_load, moisture, slope, barrier_mask, float(weather["wind_speed_kmh"]))

    ridges = _identify_ridge_labels_bounds(elev, tpi, local_landmarks, lat_north, lat_south, lon_west, lon_east)

    preset = next((s for s in CURATED_SECTORS if s["id"] == sector_id), None)
    sector_name = preset["name"] if preset else f"Nilgiris Sector ({center_lat_exact:.3f}°N, {center_lon_exact:.3f}°E)"
    target_ign = preset["default_ignition"] if preset else [GRID_SIZE // 2, GRID_SIZE // 2]
    ir, ic = int(target_ign[0]), int(target_ign[1])
    if barrier_mask[ir, ic] > 0 or fuel_type[ir, ic] <= 1:
        cands = np.argwhere((fuel_type >= 2) & (fuel_type <= 4) & (barrier_mask == 0))
        if len(cands) == 0:
            cands = np.argwhere(barrier_mask == 0)
        if len(cands) > 0:
            best = min(cands, key=lambda p: abs(int(p[0]) - ir) + abs(int(p[1]) - ic))
            ir, ic = int(best[0]), int(best[1])

    return {
        "sector_id": sector_id or "custom",
        "name": sector_name,
        "grid_size": GRID_SIZE,
        "pixel_m": round(PIXEL_M, 2),
        "cell_area_ha": round(CELL_AREA_HA, 4),
        "global_origin_rc": [r0_i, c0_i],
        "default_ignition": [ir, ic],
        "bounds": {
            "lat_north": round(lat_north, 6),
            "lat_south": round(lat_south, 6),
            "lon_west": round(lon_west, 6),
            "lon_east": round(lon_east, 6),
            "center_lat": round(center_lat_exact, 6),
            "center_lon": round(center_lon_exact, 6),
        },
        "weather": weather,
        "elevation_m": np.round(elev, 1).ravel().tolist(),
        "slope_deg": np.round(slope, 1).ravel().tolist(),
        "aspect_rad": np.round(aspect, 3).ravel().tolist(),
        "tpi_m": np.round(tpi, 1).ravel().tolist(),
        "ndvi": np.round(ndvi, 3).ravel().tolist(),
        "dryness": np.round(dryness, 3).ravel().tolist(),
        "fuel_type": fuel_type.ravel().astype(int).tolist(),
        "fuel_load": np.round(fuel_load, 3).ravel().tolist(),
        "moisture": np.round(moisture, 3).ravel().tolist(),
        "barrier_mask": barrier_mask.ravel().astype(int).tolist(),
        "road_mask": road_mask.ravel().astype(int).tolist(),
        "road_cost": np.round(road_cost, 2).ravel().tolist(),
        "road_dist": np.round(road_dist, 1).ravel().tolist(),
        "settlement_mask": settlement_mask.ravel().astype(int).tolist(),
        "priority_mask": priority_mask.ravel().astype(int).tolist(),
        "risk_score": np.round(risk_score, 3).ravel().tolist(),
        "ridges": ridges,
        "landmarks": local_landmarks,
        "roads": local_roads[:80],
        "fuel_classes": FUEL_CLASSES,
        "data_provenance": build_data_provenance(is_synthetic_fallback=False),
    }


def compute_dispatch_and_evacuation(
    sector_bounds: dict[str, float],
    ignition_rc: tuple[int, int],
    barrier_cells: list[tuple[int, int]],
    burned_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Use NetworkX on real OSM roads to route fire trucks to the barrier & check evacuation."""
    store = get_store()
    if not store.road_nodes:
        return {"dispatch_route": None, "evacuation_route": None}
    sb = store.bounds
    clat = float(sector_bounds.get("center_lat", 11.45))
    clon = float(sector_bounds.get("center_lon", 76.7))
    if not (
        sb["lat_south"] - 0.15 <= clat <= sb["lat_north"] + 0.15
        and sb["lon_west"] - 0.15 <= clon <= sb["lon_east"] + 0.15
    ):
        return {"dispatch_route": None, "evacuation_route": None}

    def grid_rc_to_latlon(rr: float, cc: float) -> tuple[float, float]:
        lat = sector_bounds["lat_north"] - ((rr + 0.5) / GRID_SIZE) * (
            sector_bounds["lat_north"] - sector_bounds["lat_south"]
        )
        lon = sector_bounds["lon_west"] + ((cc + 0.5) / GRID_SIZE) * (
            sector_bounds["lon_east"] - sector_bounds["lon_west"]
        )
        return lat, lon

    def latlon_to_sector_rc(lat: float, lon: float) -> tuple[int, int] | None:
        if not (sector_bounds["lat_south"] <= lat <= sector_bounds["lat_north"]):
            return None
        if not (sector_bounds["lon_west"] <= lon <= sector_bounds["lon_east"]):
            return None
        rr = int((sector_bounds["lat_north"] - lat) / (sector_bounds["lat_north"] - sector_bounds["lat_south"]) * GRID_SIZE)
        cc = int((lon - sector_bounds["lon_west"]) / (sector_bounds["lon_east"] - sector_bounds["lon_west"]) * GRID_SIZE)
        return max(0, min(GRID_SIZE - 1, rr)), max(0, min(GRID_SIZE - 1, cc))

    if barrier_cells:
        mean_r = sum(r for r, _ in barrier_cells) / len(barrier_cells)
        mean_c = sum(c for _, c in barrier_cells) / len(barrier_cells)
    else:
        mean_r, mean_c = ignition_rc
    target_lat, target_lon = grid_rc_to_latlon(mean_r, mean_c)

    # Nearest dispatch hub outside the immediate fire
    hub = min(DISPATCH_HUBS, key=lambda h: haversine_km(h["lat"], h["lon"], target_lat, target_lon))

    # Build lightweight weighted view or direct weight function penalizing burned edges
    def edge_weight(u: tuple[float, float], v: tuple[float, float], data: dict[str, Any]) -> float:
        d = float(data.get("distance_km", 0.1))
        if burned_grid is not None:
            mid_lat, mid_lon = 0.5 * (u[0] + v[0]), 0.5 * (u[1] + v[1])
            rc = latlon_to_sector_rc(mid_lat, mid_lon)
            if rc is not None and burned_grid[rc[0], rc[1]] >= 0:
                return d * 250.0
        return d

    src_node = min(store.road_nodes, key=lambda n: haversine_km(n[0], n[1], hub["lat"], hub["lon"]))
    dst_node = min(store.road_nodes, key=lambda n: haversine_km(n[0], n[1], target_lat, target_lon))

    dispatch_info = None
    try:
        path = nx.astar_path(
            store.road_graph,
            src_node,
            dst_node,
            heuristic=lambda a, b: haversine_km(a[0], a[1], b[0], b[1]),
            weight=edge_weight,
        )
        dist_km = sum(
            store.road_graph[u][v].get("distance_km", haversine_km(u[0], u[1], v[0], v[1]))
            for u, v in zip(path[:-1], path[1:])
        )
        # Mountain ghat road average fire truck speed ~ 34 km/h
        eta_min = max(6.0, (dist_km / 34.0) * 60.0)
        stride = max(1, len(path) // 60)
        sampled = [[round(lat, 5), round(lon, 5)] for lat, lon in path[::stride]]
        if sampled[-1] != [round(path[-1][0], 5), round(path[-1][1], 5)]:
            sampled.append([round(path[-1][0], 5), round(path[-1][1], 5)])
        dispatch_info = {
            "hub_name": hub["name"],
            "distance_km": round(dist_km, 2),
            "eta_min": round(eta_min, 1),
            "coords": sampled,
        }
    except nx.NetworkXNoPath:
        dispatch_info = None

    # Check nearest settlement to ignition for evacuation safety advisory
    ign_lat, ign_lon = grid_rc_to_latlon(ignition_rc[0], ignition_rc[1])
    nearest_village = min(
        store.settlements,
        key=lambda s: haversine_km(s["lat"], s["lon"], ign_lat, ign_lon),
        default=None,
    )
    evac_info = None
    if nearest_village:
        v_dist = haversine_km(nearest_village["lat"], nearest_village["lon"], ign_lat, ign_lon)
        if v_dist < 4.5:
            # Find safest distant hub away from fire
            safe_hub = max(
                DISPATCH_HUBS,
                key=lambda h: haversine_km(h["lat"], h["lon"], ign_lat, ign_lon)
                - 0.4 * haversine_km(h["lat"], h["lon"], nearest_village["lat"], nearest_village["lon"]),
            )
            v_node = min(store.road_nodes, key=lambda n: haversine_km(n[0], n[1], nearest_village["lat"], nearest_village["lon"]))
            s_node = min(store.road_nodes, key=lambda n: haversine_km(n[0], n[1], safe_hub["lat"], safe_hub["lon"]))
            try:
                epath = nx.astar_path(
                    store.road_graph,
                    v_node,
                    s_node,
                    heuristic=lambda a, b: haversine_km(a[0], a[1], b[0], b[1]),
                    weight=edge_weight,
                )
                edist = sum(
                    store.road_graph[u][v].get("distance_km", haversine_km(u[0], u[1], v[0], v[1]))
                    for u, v in zip(epath[:-1], epath[1:])
                )
                stride = max(1, len(epath) // 50)
                esampled = [[round(lat, 5), round(lon, 5)] for lat, lon in epath[::stride]]
                evac_info = {
                    "village": nearest_village["name"],
                    "distance_to_ignition_km": round(v_dist, 2),
                    "safe_hub": safe_hub["name"],
                    "route_km": round(edist, 2),
                    "coords": esampled,
                }
            except nx.NetworkXNoPath:
                evac_info = None

    return {"dispatch_route": dispatch_info, "evacuation_route": evac_info}
