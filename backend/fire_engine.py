"""Physics-informed Rothermel 2D Cellular Automata wildfire spread & containment simulator."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from backend.nilgiris_data import CELL_AREA_HA, FUEL_CLASSES, GRID_SIZE, PIXEL_M

BASE_ROS = np.array([f["base_ros"] for f in FUEL_CLASSES], dtype=np.float32)
INTENSITY_MW = np.array([f["intensity_mw"] for f in FUEL_CLASSES], dtype=np.float32)
MOISTURE_DAMPING = np.array([f["moisture_damping"] for f in FUEL_CLASSES], dtype=np.float32)
SPOTTING_PROB = np.array([f["spotting_prob"] for f in FUEL_CLASSES], dtype=np.float32)
WUI_WEIGHT = np.array([f["wui_weight"] for f in FUEL_CLASSES], dtype=np.float32)

# Action types
ACTION_NONE = 0
ACTION_FIREBREAK = 1
ACTION_WETLINE = 2
ACTION_BACKBURN = 3

ACTION_META = {
    ACTION_FIREBREAK: {
        "name": "Firebreak",
        "short": "Cleared Strip",
        "cost_per_cell": 1.0,
        "lead_offset_min": 0.0,
    },
    ACTION_WETLINE: {
        "name": "Wetline",
        "short": "Water / Retardant Drop",
        "cost_per_cell": 0.68,
        "lead_offset_min": -4.0,
    },
    ACTION_BACKBURN: {
        "name": "Backburn",
        "short": "Controlled Burnout",
        "cost_per_cell": 0.90,
        "lead_offset_min": 4.0,
    },
}

NEIGHBORS = (
    (-1, 0, 1.0, -1.0, 0.0, False),
    (1, 0, 1.0, 1.0, 0.0, False),
    (0, -1, 1.0, 0.0, -1.0, False),
    (0, 1, 1.0, 0.0, 1.0, False),
    (-1, -1, math.sqrt(2.0), -1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), True),
    (-1, 1, math.sqrt(2.0), -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), True),
    (1, -1, math.sqrt(2.0), 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), True),
    (1, 1, math.sqrt(2.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), True),
)


def supercover_line(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    """4-connected supercover rasterization so diagonal containment lines have zero corner leaks."""
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r1 > r0 else -1
    sc = 1 if c1 > c0 else -1

    r, c = r0, c0
    pts: list[tuple[int, int]] = [(r, c)]
    if dr == 0 and dc == 0:
        return pts

    err = dr - dc
    while r != r1 or c != c1:
        e2 = 2 * err
        step_r = e2 > -dc
        step_c = e2 < dr
        if step_r and step_c:
            # Step orthogonally first so path stays 4-connected (gap-free)
            if abs(e2 + dc) >= abs(e2 - dr):
                err -= dc
                r += sr
                pts.append((r, c))
                err += dr
                c += sc
            else:
                err += dr
                c += sc
                pts.append((r, c))
                err -= dc
                r += sr
        elif step_r:
            err -= dc
            r += sr
        elif step_c:
            err += dr
            c += sc
        pts.append((r, c))
    return pts


def compute_cell_deploy_time(
    r: int,
    c: int,
    action_type: int,
    base_lead_time_min: float,
    slope_deg: np.ndarray,
    road_dist: np.ndarray,
) -> float:
    """Compute realistic crew deployment + cut time (minutes) for a given cell."""
    if action_type == ACTION_NONE:
        return 0.0
    offset = ACTION_META[action_type]["lead_offset_min"]
    slope_pen = max(0.0, (float(slope_deg[r, c]) - 15.0) * 0.14)
    road_bonus = max(0.0, 2.5 - float(road_dist[r, c]) * 0.8) if action_type == ACTION_WETLINE else max(
        0.0, 1.5 - float(road_dist[r, c]) * 0.5
    )
    return max(10.0, base_lead_time_min + offset + slope_pen - road_bonus)


def simulate_fire(
    elev_m: np.ndarray,
    fuel_type: np.ndarray,
    dryness: np.ndarray,
    slope_deg: np.ndarray,
    road_dist: np.ndarray,
    ignition_rc: tuple[int, int],
    wind_speed_kmh: float,
    wind_from_deg: float,
    rel_humidity_pct: float,
    barrier_grid: np.ndarray | None = None,
    base_lead_time_min: float = 20.0,
    max_minutes: float = 360.0,
    dt_min: float = 10.0,
    road_mask: np.ndarray | None = None,
    ignition_points: list[tuple[int, int]] | None = None,
    temperature_c: float = 28.0,
    dryness_mult: float = 1.0,
    slope_mult: float = 1.0,
    spotting_mult: float = 1.0,
    wind_shift_step: int = 12,
    wind_veer_deg: float = 55.0,
    moisture_drop: float = 0.14,
) -> dict[str, Any]:
    """Run deterministic Rothermel-weighted 2D Cellular Automata wildfire spread (64x64, 100m, 10-min)."""
    h, w = elev_m.shape
    n = h * w

    elev_f = elev_m.reshape(-1)
    fuel_f = fuel_type.reshape(-1)
    dry_f = np.clip(dryness.reshape(-1) * dryness_mult, 0.0, 1.2)
    slope_f = slope_deg.reshape(-1)
    rdist_f = road_dist.reshape(-1)

    if barrier_grid is not None:
        bar_f = barrier_grid.reshape(-1)
    else:
        bar_f = np.zeros(n, dtype=np.uint8)

    # Precompute base wind components; dynamic shift veers wind & dries moisture at step >= wind_shift_step
    def _wind_vec(wdeg: float) -> tuple[float, float]:
        p_rad = math.radians((wdeg + 180.0) % 360.0)
        return -math.cos(p_rad), math.sin(p_rad)

    wind_dr, wind_dc = _wind_vec(wind_from_deg)
    shifted_wind_dr, shifted_wind_dc = _wind_vec((wind_from_deg + wind_veer_deg) % 360.0)
    wind_ms = max(0.0, wind_speed_kmh / 3.6)

    # Global humidity + temperature modifier combined with cell-level NDVI dryness
    rh_norm = max(0.0, min(1.0, (rel_humidity_pct - 15.0) / 70.0))
    shifted_rh = max(10.0, rel_humidity_pct - moisture_drop * 100.0)
    shifted_rh_norm = max(0.0, min(1.0, (shifted_rh - 15.0) / 70.0))
    temp_factor = max(0.65, min(1.45, 0.72 + (temperature_c - 15.0) * 0.016))

    def _build_cell_ros(cur_rh_norm: float, cur_rh_pct: float, dry_add: float) -> np.ndarray:
        eff_dry = np.clip(dry_f + dry_add, 0.0, 1.35)
        ros_arr = (
            BASE_ROS[fuel_f]
            * (1.0 - 0.52 * MOISTURE_DAMPING[fuel_f] * cur_rh_norm)
            * (0.65 + 0.75 * eff_dry)
            * temp_factor
        )
        # OSM roads affect crew travel cost and modestly damp surface fuel continuity (NOT automatic firebreaks)
        if road_mask is not None:
            rm_f = road_mask.reshape(-1) > 0
            ros_arr = np.where(rm_f, ros_arr * 0.78, ros_arr)
        if cur_rh_pct < 35.0:
            ros_arr = ros_arr * (1.0 + (35.0 - cur_rh_pct) * 0.015)
        return ros_arr

    cell_ros_pre = _build_cell_ros(rh_norm, rel_humidity_pct, 0.0)
    cell_ros_post = _build_cell_ros(shifted_rh_norm, shifted_rh, moisture_drop)

    deploy_time = np.zeros(n, dtype=np.float32)
    if barrier_grid is not None:
        bar_idxs = np.flatnonzero(bar_f > 0)
        for idx in bar_idxs:
            rr, cc = divmod(int(idx), w)
            deploy_time[idx] = compute_cell_deploy_time(
                rr, cc, int(bar_f[idx]), base_lead_time_min, slope_deg, road_dist
            )

    progress = np.zeros(n, dtype=np.float32)
    burned_at = np.full(n, -1.0, dtype=np.float32)
    overrun_count = 0

    seeds = ignition_points if ignition_points else [ignition_rc]
    active_list: list[int] = []
    seen_seeds = set()
    for sr_i, sc_i in seeds:
        rr = max(0, min(h - 1, int(sr_i)))
        cc = max(0, min(w - 1, int(sc_i)))
        idx = rr * w + cc
        if idx not in seen_seeds:
            seen_seeds.add(idx)
            progress[idx] = 1.0
            burned_at[idx] = 0.0
            active_list.append(idx)

    steps = int(round(max_minutes / dt_min))
    burn_curve: list[dict[str, float]] = [{"minute": 0.0, "burned_ha": round(len(active_list) * CELL_AREA_HA, 2)}]
    spot_fires = 0
    spot_fire_events: list[dict[str, Any]] = []
    backburn_escapes = 0
    backburn_escape_events: list[dict[str, Any]] = []

    for step in range(1, steps + 1):
        t_min = step * dt_min
        shifted = wind_shift_step > 0 and step >= wind_shift_step
        cur_wdr, cur_wdc = (shifted_wind_dr, shifted_wind_dc) if shifted else (wind_dr, wind_dc)
        cur_rh_pct = shifted_rh if shifted else rel_humidity_pct
        cell_ros = cell_ros_post if shifted else cell_ros_pre

        next_active: list[int] = []
        newly_burned: list[int] = []

        for idx in active_list:
            b_time = burned_at[idx]
            if t_min - b_time <= 40.0:
                next_active.append(idx)
            else:
                continue

            r, c = divmod(idx, w)
            src_fuel = int(fuel_f[idx])
            src_elev = float(elev_f[idx])

            for dr, dc, dist_mult, unit_dr, unit_dc, is_diag in NEIGHBORS:
                nr = r + dr
                nc = c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                nidx = nr * w + nc
                if progress[nidx] >= 1.0:
                    continue

                base = float(cell_ros[nidx])
                if base <= 0.0:
                    continue

                # Check barrier status at target cell (and corner blocking on diagonals)
                btype = int(bar_f[nidx])
                bar_mult = 1.0
                if btype > 0 and t_min >= float(deploy_time[nidx]):
                    if btype == ACTION_FIREBREAK:
                        continue
                    elif btype == ACTION_BACKBURN:
                        # Controlled burnout holds unless extreme wind + dry slope causes escape
                        if wind_speed_kmh >= 34.0 and cur_rh_pct < 32.0 and float(slope_f[nidx]) >= 18.0:
                            esc_hash = ((nr * 97 + nc * 53 + step * 29) % 100) / 100.0
                            if esc_hash < 0.22:
                                bar_mult = 0.25
                                backburn_escapes += 1
                                backburn_escape_events.append(
                                    {"step": step, "minute": float(t_min), "rc": [nr, nc], "reason": "high_wind_slope_breach"}
                                )
                            else:
                                continue
                        else:
                            continue
                    elif btype == ACTION_WETLINE:
                        if src_fuel == 3 and cur_rh_pct < 34.0 and wind_speed_kmh > 34.0:
                            bar_mult = 0.22
                        else:
                            bar_mult = 0.015

                if is_diag:
                    adj1 = (r + dr) * w + c
                    adj2 = r * w + (c + dc)
                    b1 = int(bar_f[adj1])
                    b2 = int(bar_f[adj2])
                    act1 = (b1 > 0 and t_min >= float(deploy_time[adj1])) or (fuel_f[adj1] == 0)
                    act2 = (b2 > 0 and t_min >= float(deploy_time[adj2])) or (fuel_f[adj2] == 0)
                    if act1 and act2:
                        if b1 in (ACTION_FIREBREAK, ACTION_BACKBURN) or b2 in (ACTION_FIREBREAK, ACTION_BACKBURN):
                            continue
                        if not (src_fuel == 3 and cur_rh_pct < 34.0 and wind_speed_kmh > 34.0):
                            continue
                        bar_mult *= 0.18

                wind_align = unit_dr * cur_wdr + unit_dc * cur_wdc
                if wind_align >= 0.0:
                    phi_wind = 1.0 + 0.11 * (wind_ms**1.35) * (wind_align**1.3)
                else:
                    phi_wind = max(0.16, 1.0 - 0.72 * min(1.0, wind_ms / 8.0) * (-wind_align))
                if abs(wind_align) < 0.35 and wind_ms > 2.0:
                    phi_wind *= 0.72

                dz = (float(elev_f[nidx]) - src_elev) * slope_mult
                slope_tan = dz / (PIXEL_M * dist_mult)
                if slope_tan >= 0.0:
                    phi_slope = min(4.8, 1.0 + 2.4 * slope_tan + 3.0 * (slope_tan * slope_tan))
                else:
                    phi_slope = max(0.50, 1.0 + 0.75 * slope_tan)

                ros = base * phi_wind * phi_slope * bar_mult * 0.62
                progress[nidx] += (ros * dt_min) / (PIXEL_M * dist_mult)
                if progress[nidx] >= 1.0:
                    burned_at[nidx] = t_min
                    newly_burned.append(nidx)
                    if btype > 0 and t_min < float(deploy_time[nidx]):
                        overrun_count += 1

            # Deterministic airborne ember spotting (1–3 cells downwind)
            if (
                spotting_mult > 0.0
                and wind_speed_kmh >= 24.0
                and src_fuel in (2, 3, 4)
                and abs(t_min - b_time - dt_min) < 0.1
            ):
                spot_score = float(SPOTTING_PROB[src_fuel]) * float(dry_f[idx]) * ((wind_speed_kmh - 20.0) / 38.0) * spotting_mult
                if cur_rh_pct < 40.0:
                    spot_score *= 1.25
                hash_val = ((r * 73 + c * 139 + step * 31) % 100) / 100.0
                if spot_score > 0.14 and hash_val < min(0.45, spot_score):
                    hop = 1 + ((r * 17 + c * 29 + step * 7) % 3)  # 1–3 cells downwind
                    sr_t = r + int(round(hop * cur_wdr))
                    sc_t = c + int(round(hop * cur_wdc))
                    mr = r + int(round(cur_wdr))
                    mc = c + int(round(cur_wdc))
                    if 0 <= sr_t < h and 0 <= sc_t < w and 0 <= mr < h and 0 <= mc < w:
                        midx = mr * w + mc
                        sidx = sr_t * w + sc_t
                        mid_b = int(bar_f[midx])
                        tgt_b = int(bar_f[sidx])
                        blocked_by_backburn = mid_b == ACTION_BACKBURN and t_min >= float(deploy_time[midx])
                        blocked_by_wet = mid_b == ACTION_WETLINE and t_min >= float(deploy_time[midx]) and wind_speed_kmh < 42.0
                        if (
                            not blocked_by_backburn
                            and not blocked_by_wet
                            and tgt_b not in (ACTION_FIREBREAK, ACTION_BACKBURN)
                            and progress[sidx] < 1.0
                            and cell_ros[sidx] > 0.0
                        ):
                            progress[sidx] = 1.0
                            burned_at[sidx] = t_min
                            newly_burned.append(sidx)
                            spot_fires += 1
                            spot_fire_events.append(
                                {"step": step, "minute": float(t_min), "from_rc": [r, c], "to_rc": [sr_t, sc_t], "dist_cells": hop}
                            )

        active_list = next_active + newly_burned
        if step % 3 == 0 or step == steps:
            burned_cells = int(np.sum(burned_at >= 0.0))
            burn_curve.append({"minute": float(t_min), "burned_ha": round(burned_cells * CELL_AREA_HA, 2)})

    burned_grid = burned_at.reshape((h, w))
    return {
        "burned_at": burned_grid,
        "burned_cells": int(np.sum(burned_grid >= 0.0)),
        "burned_ha": round(float(np.sum(burned_grid >= 0.0)) * CELL_AREA_HA, 2),
        "overrun_count": overrun_count,
        "spot_fires": spot_fires,
        "spot_fire_events": spot_fire_events[:60],
        "backburn_escapes": backburn_escapes,
        "backburn_escape_events": backburn_escape_events[:40],
        "burn_curve": burn_curve,
    }


def evaluate_metrics(
    fuel_type: np.ndarray,
    baseline_burned_at: np.ndarray,
    contained_burned_at: np.ndarray,
    barrier_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact forest/WUI counterfactual metrics between baseline and contained runs."""
    burnable_mask = fuel_type > 0
    total_burnable_cells = int(np.sum(burnable_mask))
    total_burnable_ha = total_burnable_cells * CELL_AREA_HA

    base_burned_mask = (baseline_burned_at >= 0.0) & burnable_mask
    cont_burned_mask = (contained_burned_at >= 0.0) & burnable_mask

    base_burned_cells = int(np.sum(base_burned_mask))
    cont_burned_cells = int(np.sum(cont_burned_mask))

    base_burned_ha = base_burned_cells * CELL_AREA_HA
    cont_burned_ha = cont_burned_cells * CELL_AREA_HA
    rescued_ha = max(0.0, base_burned_ha - cont_burned_ha)

    # Sector intact vs burned-prevented percentages
    base_intact_pct = 100.0 * max(0.0, total_burnable_cells - base_burned_cells) / max(1, total_burnable_cells)
    cont_intact_pct = 100.0 * max(0.0, total_burnable_cells - cont_burned_cells) / max(1, total_burnable_cells)
    corridor_saved_pct = 100.0 * rescued_ha / max(0.1, base_burned_ha)

    # Per-fuel breakdown
    by_fuel: list[dict[str, Any]] = []
    for fc in FUEL_CLASSES:
        fid = fc["id"]
        if fid == 0:
            continue
        fmask = fuel_type == fid
        b_lost = float(np.sum(base_burned_mask & fmask)) * CELL_AREA_HA
        c_lost = float(np.sum(cont_burned_mask & fmask)) * CELL_AREA_HA
        if b_lost > 0.1 or c_lost > 0.1:
            by_fuel.append(
                {
                    "id": fid,
                    "label": fc["label"],
                    "color": fc["color"],
                    "baseline_burned_ha": round(b_lost, 1),
                    "contained_burned_ha": round(c_lost, 1),
                    "saved_ha": round(max(0.0, b_lost - c_lost), 1),
                }
            )

    wui_map = WUI_WEIGHT[fuel_type]
    base_wui_loss = float(np.sum(wui_map[base_burned_mask]))
    cont_wui_loss = float(np.sum(wui_map[cont_burned_mask]))
    wui_saved_pct = 100.0 * max(0.0, base_wui_loss - cont_wui_loss) / max(0.1, base_wui_loss)

    action_counts = {
        "firebreak_cells": int(np.sum(barrier_grid == ACTION_FIREBREAK)) if barrier_grid is not None else 0,
        "wetline_cells": int(np.sum(barrier_grid == ACTION_WETLINE)) if barrier_grid is not None else 0,
        "backburn_cells": int(np.sum(barrier_grid == ACTION_BACKBURN)) if barrier_grid is not None else 0,
    }
    total_bar_cells = sum(action_counts.values())

    return {
        "total_burnable_ha": round(total_burnable_ha, 1),
        "baseline_burned_ha": round(base_burned_ha, 1),
        "contained_burned_ha": round(cont_burned_ha, 1),
        "rescued_ha": round(rescued_ha, 1),
        "baseline_intact_pct": round(base_intact_pct, 1),
        "contained_intact_pct": round(cont_intact_pct, 1),
        "corridor_saved_pct": round(corridor_saved_pct, 1),
        "wui_saved_pct": round(wui_saved_pct, 1),
        "barrier_length_m": int(round(total_bar_cells * PIXEL_M)),
        "firebreak_m": int(round(action_counts["firebreak_cells"] * PIXEL_M)),
        "wetline_m": int(round(action_counts["wetline_cells"] * PIXEL_M)),
        "backburn_m": int(round(action_counts["backburn_cells"] * PIXEL_M)),
        "ha_per_100m_line": round(rescued_ha / max(0.1, (total_bar_cells * PIXEL_M) / 100.0), 2),
        "by_fuel": by_fuel,
    }
