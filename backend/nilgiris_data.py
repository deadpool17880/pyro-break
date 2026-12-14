"""Real Nilgiris DEM, Sentinel-2 style NDVI/dryness, fuel mosaic, OSM landmarks, and NetworkX routing."""

from __future__ import annotations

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

GRID_SIZE = 56
PIXEL_M = 74.645
CELL_AREA_HA = (PIXEL_M * PIXEL_M) / 10_000.0  # ~0.5572 ha per cell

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
        "center_lat": 11.525,
        "center_lon": 76.645,
        "default_ignition": [33, 24],
        "station": "Masinagudi (Sigur)",
    },
    {
        "id": "doddabetta_ooty",
        "name": "Doddabetta–Ooty Shola Mosaic",
        "subtitle": "High-altitude frost-cured grasslands & Shola gullies",
        "center_lat": 11.401,
        "center_lon": 76.736,
        "default_ignition": [33, 24],
        "station": "Ooty (Udhagamandalam)",
    },
    {
        "id": "coonoor_ghat",
        "name": "Coonoor–Lamb's Rock Canyon",
        "subtitle": "Extreme ghat slopes, tea estates & rapid uphill spread",
        "center_lat": 11.335,
        "center_lon": 76.815,
        "default_ignition": [36, 32],
        "station": "Coonoor",
    },
    {
        "id": "mudumalai_corridor",
        "name": "Mudumalai–Theppakadu Corridor",
        "subtitle": "Dry deciduous forest & invasive Lantana elephant corridor",
        "center_lat": 11.580,
        "center_lon": 76.583,
        "default_ignition": [33, 24],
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
    )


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


def _rasterize_roads_and_settlements(
    r0: int,
    c0: int,
    size: int,
    bounds: dict[str, float],
    shape: tuple[int, int],
    features: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Rasterize OSM roads and settlements inside the local [r0:r0+size, c0:c0+size] patch."""
    road_mask = np.zeros((size, size), dtype=np.uint8)
    settlement_mask = np.zeros((size, size), dtype=np.uint8)
    local_roads: list[dict[str, Any]] = []
    local_landmarks: list[dict[str, Any]] = []

    lat_n, lon_w = global_rc_to_latlon(r0 - 1, c0 - 1, bounds, shape)
    lat_s, lon_e = global_rc_to_latlon(r0 + size, c0 + size, bounds, shape)

    h, w = shape
    for feat in features:
        props = feat.get("properties", {})
        cat = props.get("category")
        geom = feat.get("geometry", {})
        coords = geom.get("coordinates", [])

        if cat == "road" and geom.get("type") == "LineString":
            in_box = any(lon_w <= x <= lon_e and lat_s <= y <= lat_n for x, y in coords)
            if not in_box:
                continue
            pts_rc = []
            for lon, lat in coords:
                gr = (bounds["lat_north"] - lat) / (bounds["lat_north"] - bounds["lat_south"]) * (h - 1)
                gc = (lon - bounds["lon_west"]) / (bounds["lon_east"] - bounds["lon_west"]) * (w - 1)
                pts_rc.append((gr - r0, gc - c0))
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
            for lon, lat in coords[::max(1, len(coords) // 40)]:
                if lon_w - 0.02 <= lon <= lon_e + 0.02 and lat_s - 0.02 <= lat <= lat_n + 0.02:
                    sampled_latlon.append([round(lat, 5), round(lon, 5)])
            if len(sampled_latlon) >= 2:
                local_roads.append({"name": road_name, "highway": hw_type, "coords": sampled_latlon})

        elif cat in ("settlement", "peak") and geom.get("type") == "Point":
            lon, lat = float(coords[0]), float(coords[1])
            if not (lon_w <= lon <= lon_e and lat_s <= lat <= lat_n):
                continue
            gr = (bounds["lat_north"] - lat) / (bounds["lat_north"] - bounds["lat_south"]) * (h - 1)
            gc = (lon - bounds["lon_west"]) / (bounds["lon_east"] - bounds["lon_west"]) * (w - 1)
            lr, lc = int(round(gr - r0)), int(round(gc - c0))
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


def _identify_ridge_labels(
    elev: np.ndarray,
    tpi: np.ndarray,
    local_landmarks: list[dict[str, Any]],
    bounds: dict[str, float],
    r0: int,
    c0: int,
    full_shape: tuple[int, int],
) -> list[dict[str, Any]]:
    """Detect primary topographic ridges (A, B, C, D) from real SRTM TPI curvature."""
    size = elev.shape[0]
    # Mask border cells slightly so ridges sit inside operational bounds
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
        lat, lon = global_rc_to_latlon(r0 + rr, c0 + cc, bounds, full_shape)

        # Anchor ridge name to nearest named peak if within ~10 cells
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
        # Suppress 14-cell radius so ridges span distinct terrain spurs
        yy, xx = np.ogrid[:size, :size]
        used |= (yy - rr) ** 2 + (xx - cc) ** 2 <= 14**2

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

    bounds_local = {
        "lat_north": round(lat_north, 6),
        "lat_south": round(lat_south, 6),
        "lon_west": round(lon_west, 6),
        "lon_east": round(lon_east, 6),
        "center_lat": round(center_lat, 6),
        "center_lon": round(center_lon, 6),
    }

    # Global ridge coordinates relative to local box
    ridge_score = tpi.copy()
    ridge_score[:4, :] = -999.0
    ridge_score[-4:, :] = -999.0
    ridge_score[:, :4] = -999.0
    ridge_score[:, -4:] = -999.0
    ridges: list[dict[str, Any]] = []
    used = np.zeros_like(elev, dtype=bool)
    for idx, rname in enumerate(["Ridge A", "Ridge B", "Ridge C", "Ridge D"]):
        masked = np.where(used, -999.0, ridge_score)
        flat_idx = int(np.argmax(masked))
        rr, cc = divmod(flat_idx, GRID_SIZE)
        rlat = lat_north - ((rr + 0.5) / GRID_SIZE) * (lat_north - lat_south)
        rlon = lon_west + ((cc + 0.5) / GRID_SIZE) * (lon_east - lon_west)
        ridges.append(
            {
                "id": rname,
                "label": rname,
                "row": int(rr),
                "col": int(cc),
                "lat": round(rlat, 5),
                "lon": round(rlon, 5),
                "elev_m": round(float(elev[rr, cc]), 0),
                "tpi_m": round(float(tpi[rr, cc]), 1),
            }
        )
        used |= (yy - rr) ** 2 + (xx - cc) ** 2 <= 14**2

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
            "station": "Global Weather Model",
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
        "road_mask": road_mask.ravel().astype(int).tolist(),
        "road_dist": np.round(road_dist, 1).ravel().tolist(),
        "settlement_mask": settlement_mask.ravel().astype(int).tolist(),
        "ridges": ridges,
        "landmarks": [],
        "roads": [],
        "fuel_classes": FUEL_CLASSES,
    }


def extract_sector(center_lat: float, center_lon: float, sector_id: str | None = None) -> dict[str, Any]:
    """Extract a 56x56 real Nilgiris sector (when within bounds) or global synthetic terrain sector anywhere on Earth."""
    store = get_store()
    sb = store.bounds
    if not (
        sb["lat_south"] - 0.02 <= center_lat <= sb["lat_north"] + 0.02
        and sb["lon_west"] - 0.02 <= center_lon <= sb["lon_east"] + 0.02
    ):
        return _synthesize_global_sector(center_lat, center_lon, sector_id)

    full_h, full_w = store.elev_m.shape
    half = GRID_SIZE // 2

    cr, cc = latlon_to_global_rc(center_lat, center_lon, store.bounds, (full_h, full_w))
    r0 = max(0, min(full_h - GRID_SIZE, cr - half))
    c0 = max(0, min(full_w - GRID_SIZE, cc - half))

    elev = store.elev_m[r0 : r0 + GRID_SIZE, c0 : c0 + GRID_SIZE].copy()
    slope = store.slope_deg[r0 : r0 + GRID_SIZE, c0 : c0 + GRID_SIZE].copy()
    aspect = store.aspect_rad[r0 : r0 + GRID_SIZE, c0 : c0 + GRID_SIZE].copy()

    # Topographic Position Index (TPI) highlights ridges (+m) and moist gullies (-m)
    smooth_elev = _gaussian_filter(elev, sigma=3.5)
    tpi = (elev - smooth_elev).astype(np.float32)

    road_mask, settlement_mask, local_roads, local_landmarks = _rasterize_roads_and_settlements(
        r0, c0, GRID_SIZE, store.bounds, (full_h, full_w), store.osm_features
    )
    road_dist = _distance_to_roads(road_mask)

    # Derive realistic Nilgiris Fuel Mosaic from elevation, slope, TPI, and OSM WUI/roads
    fuel_type = np.full((GRID_SIZE, GRID_SIZE), 4, dtype=np.uint8)  # Default: Lantana / Dry Deciduous

    # Frost-cured montane grasslands on upper slopes & ridges
    grass_mask = (elev >= 1880.0) & (slope < 30.0) & (tpi >= -6.0)
    fuel_type[grass_mask] = 2

    # Native Montane Shola evergreen in sheltered moist gullies / upper valleys
    shola_mask = ((elev >= 1200.0) & (tpi < -4.2) & (slope < 30.0)) | (
        (elev >= 1700.0) & (elev < 2150.0) & (slope < 21.0) & (tpi < 4.0)
    )
    fuel_type[shola_mask] = 1

    # Invasive Eucalyptus / Black Wattle on steep mid-elevation ghat slopes
    euc_mask = (elev >= 1120.0) & (elev < 2050.0) & (slope >= 20.0) & (~shola_mask)
    fuel_type[euc_mask] = 3

    # Tea Estate / Village Interface near settlements or gentle mid-elevation road corridors
    tea_mask = (settlement_mask == 1) | ((road_dist <= 2.2) & (elev >= 1200.0) & (slope < 18.0) & (~shola_mask))
    fuel_type[tea_mask] = 5

    # Non-burnable: water/low riverbeds, sheer cliffs (roads act as damped partial fuelbreaks & access anchors)
    nonburn_mask = (elev <= 300.0) | (slope >= 48.0)
    fuel_type[nonburn_mask] = 0

    # Derive Sentinel-2 style NDVI & Dryness index from fuel class + gully moisture + SW solar exposure
    base_ndvi_lookup = np.array([0.12, 0.81, 0.34, 0.52, 0.39, 0.68], dtype=np.float32)
    base_ndvi = base_ndvi_lookup[fuel_type]
    # SW-facing slopes (aspect ~ 225 deg = -3*pi/4) are warmer/drier in Nilgiris winter
    sw_exposure = np.cos(aspect - math.radians(225.0))
    gully_moisture = np.clip(-tpi / 65.0, -0.10, 0.14)
    # Deterministic micro-variation tied to global grid coords
    yy, xx = np.mgrid[r0 : r0 + GRID_SIZE, c0 : c0 + GRID_SIZE]
    micro = 0.04 * np.sin(yy * 0.43 + xx * 0.29) + 0.03 * np.cos(yy * 0.21 - xx * 0.51)
    ndvi = np.clip(base_ndvi + gully_moisture - 0.06 * sw_exposure + micro, 0.08, 0.92).astype(np.float32)
    ndvi[fuel_type == 0] = 0.10

    # Dryness index: combines low NDVI + volatile fuel oil propensity (Eucalyptus/Grassland) + slope
    fuel_dry_bias = np.array([0.0, 0.18, 0.78, 0.80, 0.72, 0.34], dtype=np.float32)[fuel_type]
    dryness = np.clip(
        0.52 * (1.0 - ndvi) + 0.48 * fuel_dry_bias + 0.05 * sw_exposure + 0.002 * np.minimum(slope, 35.0),
        0.04,
        0.96,
    ).astype(np.float32)
    dryness[fuel_type == 0] = 0.0

    # Bounds of the exact 56x56 grid outer edges
    lat_north, lon_west = global_rc_to_latlon(r0 - 0.5, c0 - 0.5, store.bounds, (full_h, full_w))
    lat_south, lon_east = global_rc_to_latlon(r0 + GRID_SIZE - 0.5, c0 + GRID_SIZE - 0.5, store.bounds, (full_h, full_w))
    center_lat_exact, center_lon_exact = global_rc_to_latlon(
        r0 + (GRID_SIZE - 1) / 2.0, c0 + (GRID_SIZE - 1) / 2.0, store.bounds, (full_h, full_w)
    )

    ridges = _identify_ridge_labels(elev, tpi, local_landmarks, store.bounds, r0, c0, (full_h, full_w))
    weather = get_nearest_station_weather(center_lat_exact, center_lon_exact)

    # Identify sector metadata & safe default ignition
    preset = next((s for s in CURATED_SECTORS if s["id"] == sector_id), None)
    sector_name = preset["name"] if preset else f"Nilgiris Sector ({center_lat_exact:.3f}°N, {center_lon_exact:.3f}°E)"
    target_ign = preset["default_ignition"] if preset else [max(0, min(GRID_SIZE - 1, cr - r0)), max(0, min(GRID_SIZE - 1, cc - c0))]
    ir, ic = int(target_ign[0]), int(target_ign[1])
    if fuel_type[ir, ic] == 0 or fuel_type[ir, ic] == 1:
        cands = np.argwhere((fuel_type >= 2) & (fuel_type <= 4))
        if len(cands) == 0:
            cands = np.argwhere(fuel_type > 0)
        if len(cands) > 0:
            best = min(cands, key=lambda p: abs(int(p[0]) - ir) + abs(int(p[1]) - ic))
            ir, ic = int(best[0]), int(best[1])

    return {
        "sector_id": sector_id or "custom",
        "name": sector_name,
        "grid_size": GRID_SIZE,
        "pixel_m": round(PIXEL_M, 2),
        "cell_area_ha": round(CELL_AREA_HA, 4),
        "global_origin_rc": [int(r0), int(c0)],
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
        "road_mask": road_mask.ravel().astype(int).tolist(),
        "road_dist": np.round(road_dist, 1).ravel().tolist(),
        "settlement_mask": settlement_mask.ravel().astype(int).tolist(),
        "ridges": ridges,
        "landmarks": local_landmarks,
        "roads": local_roads[:80],
        "fuel_classes": FUEL_CLASSES,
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
