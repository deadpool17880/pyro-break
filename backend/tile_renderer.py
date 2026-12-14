"""Offline dark topographic relief + contour + OSM road XYZ tile renderer from real Nilgiris GIS data."""

from __future__ import annotations

import io
import math
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from backend.nilgiris_data import get_store

TILE_PX = 256


def _tile_xy_to_latlon_bounds(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return (lat_north, lat_south, lon_west, lon_east) for Web Mercator XYZ tile."""
    n = 2.0**z
    lon_w = x / n * 360.0 - 180.0
    lon_e = (x + 1) / n * 360.0 - 180.0
    lat_n = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    lat_s = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 1) / n))))
    return lat_n, lat_s, lon_w, lon_e


def _bilinear_sample_elev(
    elev: np.ndarray,
    bounds: dict[str, float],
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample elevation (256x256) and inside-DEM mask via fast bilinear interpolation."""
    h, w = elev.shape
    rn = (bounds["lat_north"] - lat_grid) / (bounds["lat_north"] - bounds["lat_south"]) * (h - 1)
    cn = (lon_grid - bounds["lon_west"]) / (bounds["lon_east"] - bounds["lon_west"]) * (w - 1)
    inside = (rn >= 0.0) & (rn <= h - 1.0) & (cn >= 0.0) & (cn <= w - 1.0)

    r_cl = np.clip(rn, 0.0, h - 1.001)
    c_cl = np.clip(cn, 0.0, w - 1.001)
    r0 = np.floor(r_cl).astype(np.int32)
    c0 = np.floor(c_cl).astype(np.int32)
    r1 = np.minimum(h - 1, r0 + 1)
    c1 = np.minimum(w - 1, c0 + 1)
    fr = r_cl - r0
    fc = c_cl - c0

    val = (
        elev[r0, c0] * (1.0 - fr) * (1.0 - fc)
        + elev[r0, c1] * (1.0 - fr) * fc
        + elev[r1, c0] * fr * (1.0 - fc)
        + elev[r1, c1] * fr * fc
    )
    return val, inside


@lru_cache(maxsize=1)
def _road_segments_indexed() -> list[tuple[float, float, float, float, str, list[tuple[float, float]]]]:
    """Pre-index OSM road polylines with bbox for instant per-tile clipping."""
    store = get_store()
    segs = []
    for feat in store.osm_features:
        props = feat.get("properties", {})
        if props.get("category") != "road":
            continue
        geom = feat.get("geometry", {})
        if geom.get("type") != "LineString":
            continue
        coords = geom.get("coordinates", [])
        if len(coords) < 2:
            continue
        lons = [float(p[0]) for p in coords]
        lats = [float(p[1]) for p in coords]
        hw = str(props.get("highway", "road"))
        pts = [(lat, lon) for lon, lat in coords]
        segs.append((min(lats), max(lats), min(lons), max(lons), hw, pts))
    return segs


@lru_cache(maxsize=512)
def render_topographic_tile(z: int, x: int, y: int) -> bytes:
    """Render a watermark-free dark tactical Nilgiris topographic + OSM road tile (256x256 PNG)."""
    store = get_store()
    elev_dem = store.elev_m
    bounds = store.bounds
    lat_n, lat_s, lon_w, lon_e = _tile_xy_to_latlon_bounds(z, x, y)

    # Generate Web-Mercator-accurate pixel latitude rows
    n = 2.0**z
    py = np.arange(TILE_PX, dtype=np.float64) + 0.5
    merc_y = (y + py / TILE_PX) / n
    lat_rows = np.degrees(np.arctan(np.sinh(math.pi * (1.0 - 2.0 * merc_y))))
    lon_cols = lon_w + (np.arange(TILE_PX, dtype=np.float64) + 0.5) / TILE_PX * (lon_e - lon_w)

    lat_grid = np.repeat(lat_rows[:, None], TILE_PX, axis=1)
    lon_grid = np.repeat(lon_cols[None, :], TILE_PX, axis=0)

    el, inside = _bilinear_sample_elev(elev_dem, bounds, lat_grid, lon_grid)
    el_smooth = gaussian_filter(el, sigma=1.15)

    # Directional hillshade from NW sun
    grad_y, grad_x = np.gradient(el_smooth, 2.0, 2.0)
    shade = np.clip(0.88 - 0.14 * grad_x - 0.14 * grad_y, 0.45, 1.38)

    # Dark tactical hypsometric elevation ramp:
    # ~200m valley teal-charcoal -> ~1100m pine forest dark green -> ~2300m cool mountain slate
    t_low = np.clip((el_smooth - 200.0) / 1000.0, 0.0, 1.0)
    t_high = np.clip((el_smooth - 1200.0) / 1300.0, 0.0, 1.0)

    base_r = np.where(el_smooth < 1200.0, 15.0 + 11.0 * t_low, 26.0 + 18.0 * t_high)
    base_g = np.where(el_smooth < 1200.0, 24.0 + 18.0 * t_low, 42.0 + 12.0 * t_high)
    base_b = np.where(el_smooth < 1200.0, 32.0 + 4.0 * t_low, 36.0 + 26.0 * t_high)

    # Crisp elevation contour lines (every 100m subtle, every 500m distinct)
    contour_100 = np.abs(((el_smooth + 5.0) % 100.0) - 5.0) < (2.5 if z >= 12 else 1.8)
    contour_500 = np.abs(((el_smooth + 7.0) % 500.0) - 7.0) < 3.5

    r_img = base_r * shade
    g_img = base_g * shade
    b_img = base_b * shade

    r_img = np.where(contour_100 & inside, r_img * 0.78 + 18.0, r_img)
    g_img = np.where(contour_100 & inside, g_img * 0.78 + 26.0, g_img)
    b_img = np.where(contour_100 & inside, b_img * 0.78 + 28.0, b_img)

    r_img = np.where(contour_500 & inside, r_img * 0.70 + 34.0, r_img)
    g_img = np.where(contour_500 & inside, g_img * 0.70 + 46.0, g_img)
    b_img = np.where(contour_500 & inside, b_img * 0.70 + 50.0, b_img)

    # Muted dark outer frame outside Nilgiris DEM coverage
    r_img = np.where(inside, r_img, 10.0)
    g_img = np.where(inside, g_img, 15.0)
    b_img = np.where(inside, b_img, 26.0)

    rgb = np.stack(
        [np.clip(r_img, 0, 255), np.clip(g_img, 0, 255), np.clip(b_img, 0, 255)],
        axis=-1,
    ).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Render OSM roads inside tile bounds using exact Mercator projection
    merc_y0 = y / n
    merc_y1 = (y + 1) / n
    pad_deg = 0.015

    def _to_px(lat: float, lon: float) -> tuple[float, float]:
        px_x = (lon - lon_w) / (lon_e - lon_w) * TILE_PX
        sin_lat = math.sin(math.radians(max(-85.0, min(85.0, lat))))
        my = 0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)
        px_y = (my - merc_y0) / (merc_y1 - merc_y0) * TILE_PX
        return px_x, px_y

    for rmin_lat, rmax_lat, rmin_lon, rmax_lon, hw, pts in _road_segments_indexed():
        if rmax_lat < lat_s - pad_deg or rmin_lat > lat_n + pad_deg:
            continue
        if rmax_lon < lon_w - pad_deg or rmin_lon > lon_e + pad_deg:
            continue
        px_pts = [_to_px(lat, lon) for lat, lon in pts]
        if len(px_pts) < 2:
            continue
        if hw in ("trunk", "primary", "secondary"):
            col = (148, 128, 86) if z >= 12 else (112, 98, 70)
            w_px = 2 if z >= 12 else 1
        elif hw in ("tertiary", "unclassified", "residential"):
            col = (78, 92, 112)
            w_px = 1
        else:
            if z < 12:
                continue
            col = (54, 66, 82)
            w_px = 1
        draw.line(px_pts, fill=col, width=w_px)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()
