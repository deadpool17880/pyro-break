"""Gym-style 14x14 Macro-Action Maskable RL Environment for Nilgiris Multi-Truck Containment."""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from backend.fire_engine import (
    ACTION_BACKBURN,
    ACTION_FIREBREAK,
    ACTION_META,
    ACTION_WETLINE,
    BASE_ROS,
    compute_cell_deploy_time,
    simulate_fire,
    supercover_line,
)
from backend.nilgiris_data import CURATED_SECTORS, GRID_SIZE, extract_sector

MACRO_DIM = 14
BLOCK_SIZE = GRID_SIZE // MACRO_DIM  # 4x4 cells per macro-block (56 / 4 = 14)

_SECTOR_CACHE: list[dict[str, Any]] = []


def get_training_sectors() -> list[dict[str, Any]]:
    """Load curated sectors plus diverse Nilgiris DEM patches for RL training."""
    global _SECTOR_CACHE
    if _SECTOR_CACHE:
        return _SECTOR_CACHE

    coords = [(s["center_lat"], s["center_lon"], s["id"]) for s in CURATED_SECTORS] + [
        (11.465, 76.680, "kalhatti_mid"),
        (11.440, 76.620, "pykara_ridge"),
        (11.380, 76.830, "kotagiri_slope"),
        (11.500, 76.530, "gudalur_edge"),
    ]
    for lat, lon, sid in coords:
        sec = extract_sector(lat, lon, sid)
        _SECTOR_CACHE.append(
            {
                "id": sid,
                "elev": np.array(sec["elevation_m"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE),
                "slope": np.array(sec["slope_deg"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE),
                "tpi": np.array(sec["tpi_m"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE),
                "dry": np.array(sec["dryness"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE),
                "fuel": np.array(sec["fuel_type"], dtype=np.uint8).reshape(GRID_SIZE, GRID_SIZE),
                "rmask": np.array(sec["road_mask"], dtype=np.uint8).reshape(GRID_SIZE, GRID_SIZE),
                "rdist": np.array(sec["road_dist"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE),
                "default_ign": tuple(sec["default_ignition"]),
            }
        )
    return _SECTOR_CACHE


def build_state_tensor(
    sec: dict[str, Any],
    burned_at: np.ndarray,
    barrier_grid: np.ndarray,
    ignition_rc: tuple[int, int],
    wind_from_deg: float,
    wind_speed_kmh: float,
    rel_humidity_pct: float,
    tip_points: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Build (10, 56, 56) normalized observation tensor for Spatial Maskable PPO."""
    elev = sec["elev"]
    e_min = float(np.min(elev))
    e_span = max(250.0, float(np.max(elev)) - e_min)
    elev_norm = np.clip((elev - e_min) / e_span, 0.0, 1.0)

    slope_norm = np.clip(sec["slope"] / 45.0, 0.0, 1.0)
    tpi_norm = np.clip(sec["tpi"] / 50.0, -1.0, 1.0)
    fuel_ros_norm = BASE_ROS[sec["fuel"]] / 7.5
    dry_ch = np.clip(sec["dry"] * (1.15 - 0.005 * rel_humidity_pct), 0.0, 1.0)

    road_ch = sec["rmask"].astype(np.float32)
    anchor_ch = np.where((barrier_grid > 0) | (sec["fuel"] <= 1), 1.0, 0.0).astype(np.float32)

    early_fire = np.where((burned_at >= 0.0) & (burned_at <= 21.0), 1.0, 0.0).astype(np.float32)
    mid_fire = np.where((burned_at > 21.0) & (burned_at <= 120.0), 1.0, 0.0).astype(np.float32)

    push_rad = math.radians((wind_from_deg + 180.0) % 360.0)
    w_dr, w_dc = -math.cos(push_rad), math.sin(push_rad)
    yy, xx = np.mgrid[0:GRID_SIZE, 0:GRID_SIZE]
    dr = yy - ignition_rc[0]
    dc = xx - ignition_rc[1]
    dist = np.hypot(dr, dc) + 1e-4
    align = (dr * w_dr + dc * w_dc) / dist
    wind_mag = min(1.0, wind_speed_kmh / 50.0)
    wind_ch = (0.5 + 0.5 * align * wind_mag).astype(np.float32)

    # Mark active barrier endpoints slightly in anchor_ch if present
    if tip_points:
        for tr, tc in tip_points:
            if 0 <= tr < GRID_SIZE and 0 <= tc < GRID_SIZE:
                anchor_ch[tr, tc] = 1.0

    return np.stack(
        [
            elev_norm,
            slope_norm,
            tpi_norm,
            fuel_ros_norm,
            dry_ch,
            road_ch,
            anchor_ch,
            early_fire,
            mid_fire,
            wind_ch,
        ],
        axis=0,
    ).astype(np.float32)


def compute_macro_action_mask(
    sec: dict[str, Any],
    burned_at: np.ndarray,
    barrier_grid: np.ndarray,
    base_lead_time_min: float = 16.0,
) -> tuple[np.ndarray, dict[int, tuple[int, int]]]:
    """Compute (14, 14) valid macro-block mask and best anchor pixel inside each block."""
    mask = np.zeros((MACRO_DIM, MACRO_DIM), dtype=bool)
    block_best_cell: dict[int, tuple[int, int]] = {}
    fuel = sec["fuel"]
    tpi = sec["tpi"]
    rmask = sec["rmask"]
    slope = sec["slope"]
    rdist = sec["rdist"]

    min_safe = base_lead_time_min + 2.0
    for mr in range(MACRO_DIM):
        for mc in range(MACRO_DIM):
            r0, c0 = mr * BLOCK_SIZE, mc * BLOCK_SIZE
            # Do not re-select a macro-block that already contains a deployed barrier segment!
            if np.any(barrier_grid[r0 : r0 + BLOCK_SIZE, c0 : c0 + BLOCK_SIZE] > 0):
                continue
            best_pt = None
            best_sc = -1e9
            for rr in range(r0, r0 + BLOCK_SIZE):
                for cc in range(c0, c0 + BLOCK_SIZE):
                    if fuel[rr, cc] < 2 or barrier_grid[rr, cc] > 0:
                        continue
                    bt = float(burned_at[rr, cc])
                    if bt < min_safe or bt > 115.0:
                        continue
                    dt_req = compute_cell_deploy_time(rr, cc, ACTION_FIREBREAK, base_lead_time_min, slope, rdist)
                    if bt < dt_req:
                        continue
                    # Prefer ridge/road/early-interception cells inside this 4x4 block
                    sc = float(tpi[rr, cc]) * 0.04 + (1.5 if rmask[rr, cc] == 1 else 0.0) - 0.03 * bt
                    if sc > best_sc:
                        best_sc = sc
                        best_pt = (rr, cc)
            if best_pt is not None:
                mask[mr, mc] = True
                block_best_cell[mr * MACRO_DIM + mc] = best_pt

    if not np.any(mask):
        # Fallback: allow any burnable block not yet burned
        for mr in range(MACRO_DIM):
            for mc in range(MACRO_DIM):
                r0, c0 = mr * BLOCK_SIZE, mc * BLOCK_SIZE
                for rr in range(r0, r0 + BLOCK_SIZE):
                    for cc in range(c0, c0 + BLOCK_SIZE):
                        if fuel[rr, cc] > 0 and barrier_grid[rr, cc] == 0 and burned_at[rr, cc] < 0:
                            mask[mr, mc] = True
                            block_best_cell[mr * MACRO_DIM + mc] = (rr, cc)
                            break
                    if mask[mr, mc]:
                        break
    if not np.any(mask):
        mask[MACRO_DIM // 2, MACRO_DIM // 2] = True
        block_best_cell[(MACRO_DIM // 2) * MACRO_DIM + (MACRO_DIM // 2)] = (GRID_SIZE // 2, GRID_SIZE // 2)
    return mask, block_best_cell


def connect_or_seed_segment(
    sec: dict[str, Any],
    target_rc: tuple[int, int],
    action_type: int,
    ignition_rc: tuple[int, int],
    wind_from_deg: float,
    burned_at: np.ndarray,
    existing_tips: list[tuple[int, int]],
    base_lead_time_min: float = 16.0,
    truck_budget_units: float = 6.2,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Place a connected 4-adjacent truck barrier segment. Step 0 cuts perpendicular across target_rc;
    subsequent steps extend seamlessly from the nearest open barrier wing tip toward target_rc."""
    cost = ACTION_META[action_type]["cost_per_cell"]
    max_cells = max(5, min(11, int(round(truck_budget_units / cost))))
    fuel = sec["fuel"]
    slope = sec["slope"]
    rdist = sec["rdist"]

    def push_safe(rr: int, cc: int) -> tuple[int, int]:
        rr = max(0, min(GRID_SIZE - 1, rr))
        cc = max(0, min(GRID_SIZE - 1, cc))
        bt = float(burned_at[rr, cc])
        dt_req = compute_cell_deploy_time(rr, cc, action_type, base_lead_time_min, slope, rdist)
        if bt < 0.0 or bt >= dt_req:
            return rr, cc
        ray_r, ray_c = rr - ignition_rc[0], cc - ignition_rc[1]
        rn = math.hypot(ray_r, ray_c) + 1e-4
        for push in range(1, 7):
            nr = max(0, min(GRID_SIZE - 1, int(round(rr + push * ray_r / rn))))
            nc = max(0, min(GRID_SIZE - 1, int(round(cc + push * ray_c / rn))))
            nbt = float(burned_at[nr, nc])
            ndt = compute_cell_deploy_time(nr, nc, action_type, base_lead_time_min, slope, rdist)
            if fuel[nr, nc] > 0 and (nbt < 0.0 or nbt >= ndt):
                return nr, nc
        return rr, cc

    tr, tc = push_safe(target_rc[0], target_rc[1])

    if not existing_tips:
        # Primary head-fire ridge arc centered at (tr, tc)
        push_rad = math.radians((wind_from_deg + 180.0) % 360.0)
        w_dr, w_dc = -math.cos(push_rad), math.sin(push_rad)
        ir, ic = tr - ignition_rc[0], tc - ignition_rc[1]
        inorm = math.hypot(ir, ic) + 1e-4
        s_dr = 0.72 * (ir / inorm) + 0.28 * w_dr
        s_dc = 0.72 * (ic / inorm) + 0.28 * w_dc
        theta = math.atan2(s_dr, s_dc) + math.pi / 2.0
        half = max_cells / 2.0
        p0 = push_safe(int(round(tr - half * math.sin(theta))), int(round(tc - half * math.cos(theta))))
        p1 = push_safe(int(round(tr + half * math.sin(theta))), int(round(tc + half * math.cos(theta))))
        raw = supercover_line(p0[0], p0[1], tr, tc) + supercover_line(tr, tc, p1[0], p1[1])
        new_tips = [p0, p1]
    else:
        # Pick the existing barrier tip closest to target_rc and connect/extend smoothly along flank
        best_tip = min(existing_tips, key=lambda pt: math.hypot(pt[0] - tr, pt[1] - tc))
        other_tips = [pt for pt in existing_tips if pt != best_tip]
        dist_to_target = math.hypot(tr - best_tip[0], tc - best_tip[1])
        if dist_to_target < 1.5:
            # Wrap further sideways around perimeter from best_tip relative to ignition
            ang0 = math.atan2(best_tip[0] - ignition_rc[0], best_tip[1] - ignition_rc[1])
            ign_ang = math.atan2(
                other_tips[0][0] - ignition_rc[0], other_tips[0][1] - ignition_rc[1]
            ) if other_tips else ang0
            diff = (ang0 - ign_ang + math.pi) % (2 * math.pi) - math.pi
            step_dir = 0.42 if diff >= 0 else -0.42
            rad = max(4.0, math.hypot(best_tip[0] - ignition_rc[0], best_tip[1] - ignition_rc[1]))
            end_pt = push_safe(
                int(round(ignition_rc[0] + rad * math.sin(ang0 + step_dir))),
                int(round(ignition_rc[1] + rad * math.cos(ang0 + step_dir))),
            )
        else:
            scale = min(1.0, max_cells / max(1.0, dist_to_target))
            end_pt = push_safe(
                int(round(best_tip[0] + scale * (tr - best_tip[0]))),
                int(round(best_tip[1] + scale * (tc - best_tip[1]))),
            )
        raw = supercover_line(best_tip[0], best_tip[1], end_pt[0], end_pt[1])
        new_tips = other_tips + [end_pt]

    valid_cells: list[tuple[int, int]] = []
    seen = set()
    for rr, cc in raw:
        pr, pc = push_safe(rr, cc)
        if (pr, pc) in seen or fuel[pr, pc] <= 0:
            continue
        cbt = float(burned_at[pr, pc])
        cdt = compute_cell_deploy_time(pr, pc, action_type, base_lead_time_min, slope, rdist)
        if cbt < 0.0 or cbt >= cdt:
            seen.add((pr, pc))
            valid_cells.append((pr, pc))
        if len(valid_cells) >= max_cells + 2:
            break

    return valid_cells, new_tips


class NilgirisFirelineEnv:
    """3-step (3-truck) Maskable RL Environment over 14x14 tactical regions."""

    def __init__(self, n_trucks: int = 3, base_lead_time_min: float = 16.0, seed: int = 42) -> None:
        self.sectors = get_training_sectors()
        self.n_trucks = n_trucks
        self.base_lead_time_min = base_lead_time_min
        self.rng = random.Random(seed)
        self.sec: dict[str, Any] = self.sectors[0]
        self.ignition_rc = (33, 24)
        self.wind_speed_kmh = 26.0
        self.wind_from_deg = 225.0
        self.rel_humidity_pct = 38.0
        self.barrier_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        self.tips: list[tuple[int, int]] = []
        self.base_burned = 100
        self.cur_burned_at = np.full((GRID_SIZE, GRID_SIZE), -1.0, dtype=np.float32)
        self.cur_burned = 100
        self.block_best_cell: dict[int, tuple[int, int]] = {}
        self.step_idx = 0

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self.sec = self.rng.choice(self.sectors)
        fuel = self.sec["fuel"]
        cands = np.argwhere((fuel >= 2) & (fuel <= 4))
        interior = [(int(r), int(c)) for r, c in cands if 15 <= r <= 41 and 15 <= c <= 41]
        self.ignition_rc = self.rng.choice(interior) if interior else self.sec["default_ign"]
        self.wind_speed_kmh = self.rng.uniform(12.0, 44.0)
        self.wind_from_deg = self.rng.uniform(0.0, 360.0)
        self.rel_humidity_pct = self.rng.uniform(24.0, 58.0)
        self.barrier_grid.fill(0)
        self.tips = []
        self.step_idx = 0

        res = simulate_fire(
            self.sec["elev"],
            self.sec["fuel"],
            self.sec["dry"],
            self.sec["slope"],
            self.sec["rdist"],
            self.ignition_rc,
            self.wind_speed_kmh,
            self.wind_from_deg,
            self.rel_humidity_pct,
            barrier_grid=None,
            base_lead_time_min=self.base_lead_time_min,
            road_mask=self.sec["rmask"],
        )
        self.cur_burned_at = res["burned_at"]
        self.base_burned = max(10, res["burned_cells"])
        self.cur_burned = self.base_burned

        obs = build_state_tensor(
            self.sec,
            self.cur_burned_at,
            self.barrier_grid,
            self.ignition_rc,
            self.wind_from_deg,
            self.wind_speed_kmh,
            self.rel_humidity_pct,
            self.tips,
        )
        mask, self.block_best_cell = compute_macro_action_mask(
            self.sec, self.cur_burned_at, self.barrier_grid, self.base_lead_time_min
        )
        return obs, mask

    def step(self, macro_idx: int, action_type_idx: int) -> tuple[np.ndarray, np.ndarray, float, bool]:
        target_rc = self.block_best_cell.get(int(macro_idx), (GRID_SIZE // 2, GRID_SIZE // 2))
        action_type = [ACTION_FIREBREAK, ACTION_WETLINE, ACTION_BACKBURN][int(action_type_idx) % 3]

        cells, new_tips = connect_or_seed_segment(
            self.sec,
            target_rc,
            action_type,
            self.ignition_rc,
            self.wind_from_deg,
            self.cur_burned_at,
            self.tips,
            base_lead_time_min=self.base_lead_time_min,
            truck_budget_units=6.2,
        )
        self.tips = new_tips
        for pr, pc in cells:
            if action_type == ACTION_BACKBURN and self.sec["fuel"][pr, pc] == 5:
                self.barrier_grid[pr, pc] = ACTION_FIREBREAK
            else:
                self.barrier_grid[pr, pc] = action_type

        res = simulate_fire(
            self.sec["elev"],
            self.sec["fuel"],
            self.sec["dry"],
            self.sec["slope"],
            self.sec["rdist"],
            self.ignition_rc,
            self.wind_speed_kmh,
            self.wind_from_deg,
            self.rel_humidity_pct,
            barrier_grid=self.barrier_grid,
            base_lead_time_min=self.base_lead_time_min,
            road_mask=self.sec["rmask"],
        )
        prev_burned = self.cur_burned
        self.cur_burned_at = res["burned_at"]
        self.cur_burned = res["burned_cells"]

        delta_saved = (prev_burned - self.cur_burned) / float(self.base_burned)
        overrun_pen = 0.025 * float(res["overrun_count"])
        reward = float(delta_saved) - overrun_pen

        self.step_idx += 1
        done = self.step_idx >= self.n_trucks
        if done:
            total_saved = (self.base_burned - self.cur_burned) / float(self.base_burned)
            reward += 0.5 * total_saved

        obs = build_state_tensor(
            self.sec,
            self.cur_burned_at,
            self.barrier_grid,
            self.ignition_rc,
            self.wind_from_deg,
            self.wind_speed_kmh,
            self.rel_humidity_pct,
            self.tips,
        )
        mask, self.block_best_cell = compute_macro_action_mask(
            self.sec, self.cur_burned_at, self.barrier_grid, self.base_lead_time_min
        )
        return obs, mask, reward, done
