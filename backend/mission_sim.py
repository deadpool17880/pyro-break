"""Mission 01 Discrete 10-Min Multi-Agent Wildfire Simulator (64x64 @ 100m/cell).

Covers:
- 8-neighbor CA with wind alignment, uphill slope, fuel_load, moisture, barrier_mask
- Mid-run weather shifts (wind veering + moisture drying at wind_shift_step)
- Downwind ember spot-fire jumps (1-3 cells) tracked via spot_fires
- Fog occlusion hiding observations so pyro_break falls back to risk/physics priors
- Multi-agent crews with road-aware speed, capacity, cooldown, and hub refill/rotation loops
- Anchor-to-barrier fireline cutting (firebreak_m, ha_per_100m_line) + controlled backburn escapes
- Live Dispatch Rationale explainability log
- Identical-seed A/B/C benchmarking (none, naive, pyro_break) via Common Random Numbers
- Multi-seed Monte Carlo envelope (min, median, p90, max burn area ha)
- Crew 2 ridge pre-staging counterfactual replay
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from backend.nilgiris_data import CELL_AREA_HA, GRID_SIZE, PIXEL_M, compute_risk_score

DT_MIN = 10.0
MAX_STEPS = 36  # 360 minutes (6 hours)

STATE_UNBURNED = 0
STATE_BURNING = 1
STATE_BURNED = 2
STATE_FIREBREAK = 3
STATE_WETLINE = 4
STATE_BACKBURN = 5

NEIGHBORS_8: tuple[tuple[int, int, float, float, float], ...] = (
    (-1, 0, 1.0, -1.0, 0.0),
    (1, 0, 1.0, 1.0, 0.0),
    (0, -1, 1.0, 0.0, -1.0),
    (0, 1, 1.0, 0.0, 1.0),
    (-1, -1, math.sqrt(2.0), -1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0), -1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0), 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)),
)


def _wind_dir_vec(wind_from_deg: float) -> tuple[float, float]:
    """Return unit (dr, dc) vector pushing fire downwind."""
    rad = math.radians((wind_from_deg + 180.0) % 360.0)
    return -math.cos(rad), math.sin(rad)


def _build_fog_bank(step: int, ignition_rc: tuple[int, int], wind_from_deg: float, enabled: bool) -> np.ndarray:
    """Deterministic Nilgiri valley fog bank drifting over the active fire corridor."""
    mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    if not enabled:
        return mask
    wdr, wdc = _wind_dir_vec(wind_from_deg)
    drift = 0.22 * step
    cr = np.clip(ignition_rc[0] + wdr * (3.5 + drift), 8.0, GRID_SIZE - 9.0)
    cc = np.clip(ignition_rc[1] + wdc * (3.5 + drift), 8.0, GRID_SIZE - 9.0)
    yy, xx = np.ogrid[:GRID_SIZE, :GRID_SIZE]
    rx, ry = 16.5, 14.0
    ell = ((yy - cr) / ry) ** 2 + ((xx - cc) / rx) ** 2 <= 1.0
    mask[ell] = True
    return mask


def _find_hub_anchor(ignition_rc: tuple[int, int], road_mask: np.ndarray, barrier_mask: np.ndarray) -> tuple[int, int]:
    """Pick a road-accessible staging hub anchor inside interior bounds away from ignition."""
    ir, ic = ignition_rc
    roads = np.argwhere((road_mask > 0) & (barrier_mask == 0))
    if len(roads) > 0:
        interior = roads[
            (roads[:, 0] >= 5)
            & (roads[:, 0] <= GRID_SIZE - 6)
            & (roads[:, 1] >= 5)
            & (roads[:, 1] <= GRID_SIZE - 6)
        ]
        pool = interior if len(interior) > 0 else roads
        dists = np.hypot(pool[:, 0] - ir, pool[:, 1] - ic)
        far = pool[(dists >= 7.0) & (dists <= 24.0)]
        cand = far if len(far) > 0 else pool
        best = cand[int(np.argmin(np.hypot(cand[:, 0] - ir, cand[:, 1] - ic)))]
        return int(best[0]), int(best[1])
    return max(5, min(GRID_SIZE - 6, ir + 10)), max(5, min(GRID_SIZE - 6, ic - 10))


def _find_ridge_prestage(
    ignition_rc: tuple[int, int],
    tpi_m: np.ndarray,
    risk_score: np.ndarray,
    barrier_mask: np.ndarray,
    wind_from_deg: float,
) -> tuple[int, int]:
    """Select optimal downwind high-risk ridge anchor for Crew 2 pre-staging counterfactual."""
    ir, ic = ignition_rc
    wdr, wdc = _wind_dir_vec(wind_from_deg)
    best_pt = (max(2, min(GRID_SIZE - 3, int(round(ir + wdr * 8.0)))), max(2, min(GRID_SIZE - 3, int(round(ic + wdc * 8.0)))))
    best_sc = -1e9
    for r in range(3, GRID_SIZE - 3):
        for c in range(3, GRID_SIZE - 3):
            if barrier_mask[r, c] > 0:
                continue
            dr, dc = r - ir, c - ic
            dist = math.hypot(dr, dc)
            if dist < 4.5 or dist > 13.0:
                continue
            align = (dr * wdr + dc * wdc) / dist
            if align < 0.55:
                continue
            sc = align * 2.2 + float(risk_score[r, c]) * 1.6 + max(0.0, float(tpi_m[r, c]) / 25.0) * 0.9 - abs(dist - 6.5) * 0.12
            if sc > best_sc:
                best_sc = sc
                best_pt = (r, c)
    return best_pt


def _anchor_to_barrier_bonus(r: int, c: int, barrier_mask: np.ndarray, state: np.ndarray) -> float:
    """Reward cutting firelines adjacent to existing barriers or cleared strips (anchor-to-barrier)."""
    for dr, dc, _, _, _ in NEIGHBORS_8:
        nr, nc = r + dr, c + dc
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
            if barrier_mask[nr, nc] > 0 or state[nr, nc] in (STATE_FIREBREAK, STATE_WETLINE, STATE_BACKBURN):
                return 0.65
    return 0.0


def run_single_strategy(
    sector_data: dict[str, Any],
    strategy: str,
    seed: int = 42,
    ignition_rc: tuple[int, int] | None = None,
    wind_speed_kmh: float = 28.0,
    wind_from_deg: float = 225.0,
    rel_humidity_pct: float = 36.0,
    wind_shift_step: int = 12,
    wind_veer_deg: float = 55.0,
    moisture_drop: float = 0.14,
    spotting_mult: float = 1.0,
    fog_occlusion: bool = False,
    n_crews: int = 3,
    crew_capacity: int = 4,
    crew2_ridge_prestage: bool = False,
    enable_backburn: bool = True,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Execute one deterministic 36-step (360-min) 10-min CA run using Common Random Numbers."""
    elev = np.asarray(sector_data["elevation_m"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    slope = np.asarray(sector_data["slope_deg"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    tpi = np.asarray(sector_data["tpi_m"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    fuel_load = np.asarray(sector_data["fuel_load"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    base_moisture = np.asarray(sector_data["moisture"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    barrier_mask = np.asarray(sector_data["barrier_mask"], dtype=np.uint8).reshape(GRID_SIZE, GRID_SIZE)
    road_mask = np.asarray(sector_data["road_mask"], dtype=np.uint8).reshape(GRID_SIZE, GRID_SIZE)
    road_cost = np.asarray(sector_data["road_cost"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    priority_mask = np.asarray(sector_data["priority_mask"], dtype=np.uint8).reshape(GRID_SIZE, GRID_SIZE)

    rh_delta = (rel_humidity_pct - 40.0) * 0.0028
    moisture_cur = np.where(barrier_mask > 0, 0.95, np.clip(base_moisture + rh_delta, 0.05, 0.92)).astype(np.float32)
    risk_score = compute_risk_score(fuel_load, moisture_cur, slope, barrier_mask, wind_speed_kmh)

    ign = ignition_rc if ignition_rc is not None else tuple(sector_data["default_ignition"])
    ir, ic = max(0, min(GRID_SIZE - 1, int(ign[0]))), max(0, min(GRID_SIZE - 1, int(ign[1])))

    rng = np.random.default_rng(seed)
    # Common Random Numbers ensure identical ignition/ember draws across none / naive / pyro_break
    crn_ign = rng.random((MAX_STEPS + 1, GRID_SIZE, GRID_SIZE, 8), dtype=np.float32)
    crn_spot = rng.random((MAX_STEPS + 1, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    crn_hop = rng.integers(1, 4, size=(MAX_STEPS + 1, GRID_SIZE, GRID_SIZE), dtype=np.int16)
    crn_bb = rng.random((MAX_STEPS + 1, GRID_SIZE, GRID_SIZE), dtype=np.float32)

    state = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    burned_at = np.full((GRID_SIZE, GRID_SIZE), -1.0, dtype=np.float32)
    barrier_at = np.full((GRID_SIZE, GRID_SIZE), -1.0, dtype=np.float32)
    barrier_type = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    burn_age = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int16)
    state[ir, ic] = STATE_BURNING
    burned_at[ir, ic] = 0.0

    hub_rc = _find_hub_anchor((ir, ic), road_mask, barrier_mask)
    ridge_rc = _find_ridge_prestage((ir, ic), tpi, risk_score, barrier_mask, wind_from_deg)

    # Start with realistic 3-4 cell downwind flame front so reactive direct attack cannot unrealistically snuff s=1
    init_wdr, init_wdc = _wind_dir_vec(wind_from_deg)
    for dr, dc, _, udr, udc in NEIGHBORS_8:
        if udr * init_wdr + udc * init_wdc >= 0.0:
            nr, nc = ir + dr, ic + dc
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and barrier_mask[nr, nc] == 0:
                state[nr, nc] = STATE_BURNING
                burned_at[nr, nc] = 0.0

    crews: list[dict[str, Any]] = []
    active_n = 0 if strategy == "none" else max(0, min(6, int(n_crews)))
    for i in range(active_n):
        prestaged = strategy == "pyro_break" and crew2_ridge_prestage and i == 1
        sr, sc = ridge_rc if prestaged else hub_rc
        crews.append(
            {
                "id": i + 1,
                "r": sr,
                "c": sc,
                "cargo": crew_capacity,
                "capacity": crew_capacity,
                "cooldown": 0,
                "refill_timer": 0,
                "status": "pre_staged" if prestaged else "idle",
                "target_rc": [sr, sc],
                "travel_m": 0.0,
                "actions": 0,
                "refills": 0,
                "prestaged": prestaged,
            }
        )

    spot_fires = 0
    spot_fire_events: list[dict[str, Any]] = []
    backburn_escapes = 0
    backburn_escape_events: list[dict[str, Any]] = []
    firebreak_cells = 0
    wetline_cells = 0
    backburn_cells = 0
    containment_minutes: float | None = None
    curve: list[dict[str, float]] = [{"minute": 0.0, "burned_ha": CELL_AREA_HA}]
    crew_trace: list[dict[str, Any]] = []
    rationale_log: list[dict[str, Any]] = []

    for step in range(1, MAX_STEPS + 1):
        t_min = step * DT_MIN
        shifted = wind_shift_step > 0 and step >= wind_shift_step
        cur_wdeg = (wind_from_deg + wind_veer_deg) % 360.0 if shifted else wind_from_deg
        wdr, wdc = _wind_dir_vec(cur_wdeg)
        cur_rh = max(10.0, rel_humidity_pct - moisture_drop * 100.0) if shifted else rel_humidity_pct
        step_moisture = np.where(
            barrier_mask > 0, 0.95, np.clip(moisture_cur - (moisture_drop if shifted else 0.0), 0.04, 0.92)
        )
        wind_ms = max(0.0, wind_speed_kmh / 3.6)
        fog_mask = _build_fog_bank(step, (ir, ic), cur_wdeg, fog_occlusion)

        # Build crew observability mask (crews can see cells within radius 2 even inside fog)
        visible = ~fog_mask
        for crw in crews:
            yy, xx = np.ogrid[:GRID_SIZE, :GRID_SIZE]
            visible |= (yy - crw["r"]) ** 2 + (xx - crw["c"]) ** 2 <= 4

        # 1) Multi-agent dispatch & action step (deconflicted across crews)
        step_crews: list[dict[str, Any]] = []
        step_rationale: list[dict[str, Any]] = []
        reserved_targets: list[tuple[int, int]] = []

        burning_pts = np.argwhere(state == STATE_BURNING)
        for crw in crews:
            if crw["refill_timer"] > 0:
                crw["refill_timer"] -= 1
                crw["status"] = "refilling"
                if crw["refill_timer"] == 0:
                    crw["cargo"] = crw["capacity"]
                    crw["refills"] += 1
                    crw["status"] = "rotating"
                step_rationale.append(
                    {
                        "step": step,
                        "minute": t_min,
                        "crew_id": crw["id"],
                        "target_rc": [crw["r"], crw["c"]],
                        "risk_score": round(float(risk_score[crw["r"], crw["c"]]), 2),
                        "slope_deg": round(float(slope[crw["r"], crw["c"]]), 1),
                        "priority_flag": bool(priority_mask[crw["r"], crw["c"]]),
                        "fog_prior": False,
                        "action": "refill",
                        "status": crw["status"],
                        "reason": f"Hub refill/rotation at [{hub_rc[0]}, {hub_rc[1]}] ({crw['cargo']}/{crw['capacity']})",
                    }
                )
                if record_trace:
                    step_crews.append({**crw})
                continue

            if crw["cargo"] <= 0:
                # Route back to hub anchor for refill/rotation loop
                dr = hub_rc[0] - crw["r"]
                dc = hub_rc[1] - crw["c"]
                dist = math.hypot(dr, dc)
                speed_cells = 3.2 if road_cost[crw["r"], crw["c"]] <= 1.2 else 1.8
                if dist <= speed_cells:
                    crw["travel_m"] += dist * PIXEL_M
                    crw["r"], crw["c"] = hub_rc
                    crw["refill_timer"] = 1
                    crw["status"] = "refilling"
                else:
                    nr = max(0, min(GRID_SIZE - 1, int(round(crw["r"] + (dr / dist) * speed_cells))))
                    nc = max(0, min(GRID_SIZE - 1, int(round(crw["c"] + (dc / dist) * speed_cells))))
                    crw["travel_m"] += math.hypot(nr - crw["r"], nc - crw["c"]) * PIXEL_M
                    crw["r"], crw["c"] = nr, nc
                    crw["status"] = "returning"
                crw["target_rc"] = [hub_rc[0], hub_rc[1]]
                step_rationale.append(
                    {
                        "step": step,
                        "minute": t_min,
                        "crew_id": crw["id"],
                        "target_rc": [hub_rc[0], hub_rc[1]],
                        "risk_score": round(float(risk_score[hub_rc[0], hub_rc[1]]), 2),
                        "slope_deg": round(float(slope[hub_rc[0], hub_rc[1]]), 1),
                        "priority_flag": bool(priority_mask[hub_rc[0], hub_rc[1]]),
                        "fog_prior": False,
                        "action": "return_hub",
                        "status": crw["status"],
                        "reason": "Capacity depleted — rotating to road hub for water/crew refill",
                    }
                )
                if record_trace:
                    step_crews.append({**crw})
                continue

            if crw["cooldown"] > 0:
                crw["cooldown"] -= 1
                crw["status"] = "cooldown"
                step_rationale.append(
                    {
                        "step": step,
                        "minute": t_min,
                        "crew_id": crw["id"],
                        "target_rc": crw["target_rc"],
                        "risk_score": round(float(risk_score[crw["r"], crw["c"]]), 2),
                        "slope_deg": round(float(slope[crw["r"], crw["c"]]), 1),
                        "priority_flag": bool(priority_mask[crw["r"], crw["c"]]),
                        "fog_prior": False,
                        "action": "cooldown",
                        "status": "cooldown",
                        "reason": "Post-suppression line inspection & equipment cooldown",
                    }
                )
                if record_trace:
                    step_crews.append({**crw})
                continue

            # Select dispatch target
            target_rc: tuple[int, int] | None = None
            fog_prior = False
            action_kind = "firebreak"
            reason = ""

            if strategy == "naive":
                vis_burn = [tuple(map(int, pt)) for pt in burning_pts if visible[pt[0], pt[1]]]
                if vis_burn:
                    target_rc = min(
                        vis_burn,
                        key=lambda p: math.hypot(p[0] - crw["r"], p[1] - crw["c"])
                        + (5.5 if any(math.hypot(p[0] - rr, p[1] - cc) < 2.2 for rr, cc in reserved_targets) else 0.0),
                    )
                    reserved_targets.append(target_rc)
                    reason = "Direct attack on nearest visible flame cell"
                    action_kind = "wetline"
                else:
                    crw["status"] = "blinded_fog" if fog_occlusion else "patrol"
                    step_rationale.append(
                        {
                            "step": step,
                            "minute": t_min,
                            "crew_id": crw["id"],
                            "target_rc": crw["target_rc"],
                            "risk_score": round(float(risk_score[crw["r"], crw["c"]]), 2),
                            "slope_deg": round(float(slope[crw["r"], crw["c"]]), 1),
                            "priority_flag": False,
                            "fog_prior": False,
                            "action": "hold",
                            "status": crw["status"],
                            "reason": "No unoccluded fire visible under fog bank",
                        }
                    )
                    if record_trace:
                        step_crews.append({**crw})
                    continue
            else:
                # pyro_break: risk/slope/priority + anchor-to-barrier + fog-prior physics projection
                cand_scores: list[tuple[float, tuple[int, int], bool, str]] = []
                vis_burn = [tuple(map(int, pt)) for pt in burning_pts if visible[pt[0], pt[1]]]
                if vis_burn:
                    seen_front: set[tuple[int, int]] = set()
                    for br, bc in vis_burn:
                        for dr, dc, _, _, _ in NEIGHBORS_8:
                            nr, nc = br + dr, bc + dc
                            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and (nr, nc) not in seen_front:
                                if state[nr, nc] in (STATE_UNBURNED, STATE_BURNING) and barrier_mask[nr, nc] == 0:
                                    seen_front.add((nr, nc))
                                    dist = math.hypot(nr - crw["r"], nc - crw["c"])
                                    align = ((nr - ir) * wdr + (nc - ic) * wdc) / (math.hypot(nr - ir, nc - ic) + 1e-4)
                                    anchor_b = _anchor_to_barrier_bonus(nr, nc, barrier_mask, state)
                                    pri_b = 1.15 if priority_mask[nr, nc] else 0.0
                                    dup_pen = 6.5 if any(math.hypot(nr - rr, nc - cc) < 2.5 for rr, cc in reserved_targets) else 0.0
                                    sc = (
                                        float(risk_score[nr, nc]) * 2.3
                                        + max(0.0, float(slope[nr, nc]) / 45.0) * 0.7
                                        + max(0.0, align) * 2.4
                                        + (1.5 if state[nr, nc] == STATE_BURNING else 0.4)
                                        + anchor_b
                                        + pri_b
                                        - dist * 0.11
                                        - dup_pen
                                    )
                                    cand_scores.append((sc, (nr, nc), False, "visible_front"))
                else:
                    # Fog-occluded prior: project downwind sector front using offline risk_score & slope
                    fog_prior = True
                    proj_r = np.clip(ir + wdr * min(14.0, 2.0 + step * 0.45), 2.0, GRID_SIZE - 3.0)
                    proj_c = np.clip(ic + wdc * min(14.0, 2.0 + step * 0.45), 2.0, GRID_SIZE - 3.0)
                    for r in range(max(1, int(proj_r) - 7), min(GRID_SIZE - 1, int(proj_r) + 8)):
                        for c in range(max(1, int(proj_c) - 7), min(GRID_SIZE - 1, int(proj_c) + 8)):
                            if state[r, c] != STATE_UNBURNED or barrier_mask[r, c] > 0:
                                continue
                            dist = math.hypot(r - crw["r"], c - crw["c"])
                            anchor_b = _anchor_to_barrier_bonus(r, c, barrier_mask, state)
                            pri_b = 1.4 if priority_mask[r, c] else 0.0
                            dup_pen = 12.0 if any(math.hypot(r - rr, c - cc) < 3.2 for rr, cc in reserved_targets) else 0.0
                            sc = float(risk_score[r, c]) * 2.2 + anchor_b + pri_b - math.hypot(r - proj_r, c - proj_c) * 0.22 - dist * 0.04 - dup_pen
                            cand_scores.append((sc, (r, c), True, "fog_risk_prior"))

                if cand_scores:
                    cand_scores.sort(key=lambda x: x[0], reverse=True)
                    _, target_rc, fog_prior, src_tag = cand_scores[0]
                    reserved_targets.append(target_rc)
                    tr, tc = target_rc
                    has_anchor = _anchor_to_barrier_bonus(tr, tc, barrier_mask, state) > 0.0
                    t_align = ((tr - ir) * wdr + (tc - ic) * wdc) / (math.hypot(tr - ir, tc - ic) + 1e-4)
                    if (
                        not fog_prior
                        and enable_backburn
                        and not priority_mask[tr, tc]
                        and tpi[tr, tc] > 7.5
                        and t_align > 0.35
                        and road_cost[tr, tc] > 1.2
                        and 20.0 <= wind_speed_kmh <= 42.0
                        and slope[tr, tc] < 24.0
                    ):
                        action_kind = "backburn"
                    elif road_cost[tr, tc] <= 1.2:
                        action_kind = "wetline"
                    else:
                        action_kind = "firebreak"
                    reason = (
                        f"{'Fog-prior physics intercept' if src_tag == 'fog_risk_prior' else 'Head-fire intercept'}"
                        f"{' · anchored' if has_anchor else ''}"
                        f"{' · WUI priority' if priority_mask[tr, tc] else ''}"
                    )

            if target_rc is None:
                crw["status"] = "standby"
                if record_trace:
                    step_crews.append({**crw})
                continue

            tr, tc = target_rc
            crw["target_rc"] = [tr, tc]
            dr, dc = tr - crw["r"], tc - crw["c"]
            dist = math.hypot(dr, dc)
            speed_cells = 3.6 if road_cost[crw["r"], crw["c"]] <= 1.2 else 2.0
            if dist <= speed_cells:
                crw["travel_m"] += dist * PIXEL_M
                crw["r"], crw["c"] = tr, tc
                # Cut perpendicular 3-cell crew line segment for pyro_break (1 cell direct attack for naive)
                perp_dr, perp_dc = -wdc, wdr
                seg_offsets = (
                    [(0, 0)]
                    if strategy == "naive"
                    else [
                        (0, 0),
                        (int(round(perp_dr)), int(round(perp_dc))),
                        (-int(round(perp_dr)), -int(round(perp_dc))),
                    ]
                )
                placed_any = False
                for seg_i, (odr, odc) in enumerate(seg_offsets):
                    pr = max(0, min(GRID_SIZE - 1, tr + odr))
                    pc = max(0, min(GRID_SIZE - 1, tc + odc))
                    if state[pr, pc] not in (STATE_UNBURNED, STATE_BURNING) or barrier_mask[pr, pc] > 0:
                        continue
                    placed_any = True
                    if action_kind == "backburn":
                        state[pr, pc] = STATE_BACKBURN
                        barrier_at[pr, pc] = t_min
                        barrier_type[pr, pc] = 3
                        backburn_cells += 1
                        if seg_i == 0:
                            esc_p = 0.02 + (0.04 if wind_speed_kmh >= 30.0 else 0.0) + (0.04 if cur_rh < 35.0 else 0.0) + (0.04 if slope[pr, pc] >= 18.0 else 0.0)
                            if crn_bb[step, pr, pc] < esc_p:
                                for er, ec, _, _, _ in NEIGHBORS_8[:4]:
                                    nr, nc = pr + er, pc + ec
                                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and state[nr, nc] == STATE_UNBURNED and barrier_mask[nr, nc] == 0:
                                        state[nr, nc] = STATE_BURNING
                                        burned_at[nr, nc] = t_min
                                        backburn_escapes += 1
                                        backburn_escape_events.append(
                                            {"step": step, "minute": t_min, "rc": [nr, nc], "crew_id": crw["id"], "reason": "controlled_burnout_breach"}
                                        )
                                        break
                    elif action_kind == "wetline":
                        state[pr, pc] = STATE_WETLINE
                        barrier_at[pr, pc] = t_min
                        barrier_type[pr, pc] = 2
                        wetline_cells += 1
                    else:
                        state[pr, pc] = STATE_FIREBREAK
                        barrier_at[pr, pc] = t_min
                        barrier_type[pr, pc] = 1
                        firebreak_cells += 1
                if placed_any:
                    crw["cargo"] -= 1
                    crw["actions"] += 1
                    if strategy == "naive":
                        crw["cooldown"] = 1 if fuel_load[tr, tc] >= 0.72 else 0
                    else:
                        crw["cooldown"] = 1 if (action_kind == "backburn" or (action_kind == "firebreak" and slope[tr, tc] >= 28.0)) else 0
                    crw["status"] = "suppressing"
                else:
                    crw["status"] = "moving"
            else:
                nr = max(0, min(GRID_SIZE - 1, int(round(crw["r"] + (dr / dist) * speed_cells))))
                nc = max(0, min(GRID_SIZE - 1, int(round(crw["c"] + (dc / dist) * speed_cells))))
                crw["travel_m"] += math.hypot(nr - crw["r"], nc - crw["c"]) * PIXEL_M
                crw["r"], crw["c"] = nr, nc
                crw["status"] = "moving"

            step_rationale.append(
                {
                    "step": step,
                    "minute": t_min,
                    "crew_id": crw["id"],
                    "target_rc": [tr, tc],
                    "risk_score": round(float(risk_score[tr, tc]), 2),
                    "slope_deg": round(float(slope[tr, tc]), 1),
                    "priority_flag": bool(priority_mask[tr, tc]),
                    "fog_prior": fog_prior,
                    "action": action_kind,
                    "status": crw["status"],
                    "reason": reason,
                }
            )
            if record_trace:
                step_crews.append({**crw})

        # 2) Physics 8-neighbor CA spread + 1–3 cell downwind ember spotting
        cur_burning = np.argwhere(state == STATE_BURNING)
        newly_ignited: list[tuple[int, int]] = []
        for br, bc in cur_burning:
            r, c = int(br), int(bc)
            burn_age[r, c] += 1
            if burn_age[r, c] >= 3:
                state[r, c] = STATE_BURNED
            src_elev = float(elev[r, c])
            for ni, (dr, dc, dist_mult, udr, udc) in enumerate(NEIGHBORS_8):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                    continue
                if state[nr, nc] != STATE_UNBURNED or barrier_mask[nr, nc] > 0:
                    continue
                align = udr * wdr + udc * wdc
                phi_wind = (1.0 + 0.14 * (wind_ms ** 1.3) * max(0.0, align) ** 1.2) if align >= 0 else max(0.14, 1.0 + 0.72 * align)
                dz = float(elev[nr, nc]) - src_elev
                slope_tan = dz / (PIXEL_M * dist_mult)
                phi_slope = min(3.2, 1.0 + 2.1 * slope_tan + 1.6 * slope_tan * slope_tan) if slope_tan >= 0 else max(0.50, 1.0 + 0.65 * slope_tan)
                road_damp = 0.78 if road_mask[nr, nc] > 0 else 1.0
                p_ign = (
                    0.165
                    * float(fuel_load[nr, nc])
                    * (1.0 - 0.72 * float(step_moisture[nr, nc]))
                    * phi_wind
                    * phi_slope
                    * road_damp
                    / dist_mult
                )
                if cur_rh < 35.0:
                    p_ign *= 1.0 + (35.0 - cur_rh) * 0.014
                if crn_ign[step, r, c, ni] < min(0.92, p_ign):
                    newly_ignited.append((nr, nc))

            # Spot-fire ember jumps (1–3 cells downwind)
            if spotting_mult > 0.0 and wind_speed_kmh >= 20.0 and burn_age[r, c] == 1:
                p_spot = 0.042 * float(fuel_load[r, c]) * ((wind_speed_kmh - 16.0) / 26.0) * spotting_mult
                if cur_rh < 38.0:
                    p_spot *= 1.3
                if crn_spot[step, r, c] < min(0.28, p_spot):
                    hop = int(crn_hop[step, r, c])
                    sr = r + int(round(hop * wdr))
                    sc = c + int(round(hop * wdc))
                    if 0 <= sr < GRID_SIZE and 0 <= sc < GRID_SIZE:
                        if state[sr, sc] == STATE_UNBURNED and barrier_mask[sr, sc] == 0:
                            newly_ignited.append((sr, sc))
                            spot_fires += 1
                            spot_fire_events.append(
                                {"step": step, "minute": t_min, "from_rc": [r, c], "to_rc": [sr, sc], "dist_cells": hop}
                            )

        for nr, nc in newly_ignited:
            if state[nr, nc] == STATE_UNBURNED:
                state[nr, nc] = STATE_BURNING
                burned_at[nr, nc] = t_min

        burned_cells = int(np.sum(burned_at >= 0.0))
        curve.append({"minute": t_min, "burned_ha": round(burned_cells * CELL_AREA_HA, 1)})
        if containment_minutes is None and int(np.sum(state == STATE_BURNING)) == 0:
            containment_minutes = t_min
        if record_trace:
            crew_trace.append({"step": step, "minute": t_min, "crews": step_crews})
            rationale_log.extend(step_rationale)

    burned_ha = round(float(np.sum(burned_at >= 0.0)) * CELL_AREA_HA, 1)
    priority_burned_ha = round(float(np.sum((burned_at >= 0.0) & (priority_mask > 0))) * CELL_AREA_HA, 1)
    total_line_cells = firebreak_cells + wetline_cells + backburn_cells
    firebreak_m = int(round(total_line_cells * PIXEL_M))
    total_travel_m = int(round(sum(crw["travel_m"] for crw in crews)))
    resources_used = int(sum(crw["actions"] for crw in crews))
    refills = int(sum(crw["refills"] for crw in crews))

    return {
        "strategy": strategy,
        "seed": seed,
        "metrics": {
            "burned_ha": burned_ha,
            "containment_minutes": containment_minutes if containment_minutes is not None else MAX_STEPS * DT_MIN,
            "contained": containment_minutes is not None,
            "resources_used": resources_used,
            "total_travel_m": total_travel_m,
            "firebreak_m": firebreak_m,
            "pure_firebreak_m": int(round(firebreak_cells * PIXEL_M)),
            "wetline_m": int(round(wetline_cells * PIXEL_M)),
            "backburn_m": int(round(backburn_cells * PIXEL_M)),
            "spot_fires": spot_fires,
            "backburn_escapes": backburn_escapes,
            "refills": refills,
            "priority_burned_ha": priority_burned_ha,
            "ha_per_100m_line": 0.0,  # populated relative to `none` baseline in benchmark_mission()
        },
        "curve": curve,
        "spot_fire_events": spot_fire_events[:50],
        "backburn_escape_events": backburn_escape_events[:40],
        "crew_trace": crew_trace if record_trace else [],
        "rationale_log": rationale_log if record_trace else [],
        "burned_at": np.round(burned_at, 1).ravel().tolist() if record_trace else [],
        "barrier_at": np.round(barrier_at, 1).ravel().tolist() if record_trace else [],
        "barrier_type": barrier_type.ravel().astype(int).tolist() if record_trace else [],
        "hub_rc": [hub_rc[0], hub_rc[1]],
        "ridge_prestage_rc": [ridge_rc[0], ridge_rc[1]],
    }


def benchmark_mission(
    sector_data: dict[str, Any],
    seed: int = 42,
    mc_runs: int = 12,
    ignition_rc: tuple[int, int] | None = None,
    wind_speed_kmh: float = 28.0,
    wind_from_deg: float = 225.0,
    rel_humidity_pct: float = 36.0,
    wind_shift_step: int = 12,
    wind_veer_deg: float = 55.0,
    moisture_drop: float = 0.14,
    spotting_mult: float = 1.0,
    fog_occlusion: bool = False,
    n_crews: int = 3,
    crew_capacity: int = 4,
    crew2_ridge_prestage: bool = False,
    enable_backburn: bool = True,
) -> dict[str, Any]:
    """Run identical-seed none/naive/pyro_break A/B/C benchmark + Monte Carlo + Crew 2 counterfactual."""
    common = {
        "sector_data": sector_data,
        "ignition_rc": ignition_rc,
        "wind_speed_kmh": wind_speed_kmh,
        "wind_from_deg": wind_from_deg,
        "rel_humidity_pct": rel_humidity_pct,
        "wind_shift_step": wind_shift_step,
        "wind_veer_deg": wind_veer_deg,
        "moisture_drop": moisture_drop,
        "spotting_mult": spotting_mult,
        "fog_occlusion": fog_occlusion,
        "n_crews": n_crews,
        "crew_capacity": crew_capacity,
        "enable_backburn": enable_backburn,
    }
    res_none = run_single_strategy(**common, strategy="none", seed=seed, crew2_ridge_prestage=False, record_trace=True)
    res_naive = run_single_strategy(**common, strategy="naive", seed=seed, crew2_ridge_prestage=False, record_trace=True)
    res_pb = run_single_strategy(
        **common, strategy="pyro_break", seed=seed, crew2_ridge_prestage=crew2_ridge_prestage, record_trace=True
    )
    res_cf = run_single_strategy(
        **common, strategy="pyro_break", seed=seed, crew2_ridge_prestage=(not crew2_ridge_prestage), record_trace=False
    )

    base_ha = res_none["metrics"]["burned_ha"]
    for res in (res_naive, res_pb, res_cf):
        saved = max(0.0, base_ha - res["metrics"]["burned_ha"])
        line_100m = max(0.1, res["metrics"]["firebreak_m"] / 100.0)
        res["metrics"]["ha_per_100m_line"] = round(saved / line_100m, 2) if res["metrics"]["firebreak_m"] > 0 else 0.0

    # Multi-seed Monte Carlo envelope
    n_mc = max(4, min(30, int(mc_runs)))
    mc_none: list[float] = []
    mc_naive: list[float] = []
    mc_pb: list[float] = []
    for k in range(n_mc):
        s = seed + k * 17
        mc_none.append(run_single_strategy(**common, strategy="none", seed=s, crew2_ridge_prestage=False)["metrics"]["burned_ha"])
        mc_naive.append(run_single_strategy(**common, strategy="naive", seed=s, crew2_ridge_prestage=False)["metrics"]["burned_ha"])
        mc_pb.append(
            run_single_strategy(**common, strategy="pyro_break", seed=s, crew2_ridge_prestage=crew2_ridge_prestage)["metrics"]["burned_ha"]
        )

    def _stats(vals: list[float]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float32)
        return {
            "min": round(float(np.min(arr)), 1),
            "median": round(float(np.median(arr)), 1),
            "p90": round(float(np.percentile(arr, 90)), 1),
            "max": round(float(np.max(arr)), 1),
            "samples": [round(float(x), 1) for x in vals],
        }

    return {
        "params": {
            "seed": seed,
            "mc_runs": n_mc,
            "wind_speed_kmh": wind_speed_kmh,
            "wind_from_deg": wind_from_deg,
            "rel_humidity_pct": rel_humidity_pct,
            "wind_shift_step": wind_shift_step,
            "wind_veer_deg": wind_veer_deg,
            "moisture_drop": moisture_drop,
            "spotting_mult": spotting_mult,
            "fog_occlusion": fog_occlusion,
            "n_crews": n_crews,
            "crew_capacity": crew_capacity,
            "crew2_ridge_prestage": crew2_ridge_prestage,
            "enable_backburn": enable_backburn,
        },
        "strategies": {
            "none": res_none,
            "naive": res_naive,
            "pyro_break": res_pb,
        },
        "counterfactual": {
            "crew2_prestage_active": crew2_ridge_prestage,
            "alt_burned_ha": res_cf["metrics"]["burned_ha"],
            "delta_burned_ha": round(res_pb["metrics"]["burned_ha"] - res_cf["metrics"]["burned_ha"], 1),
            "delta_contain_min": round(
                res_pb["metrics"]["containment_minutes"] - res_cf["metrics"]["containment_minutes"], 1
            ),
            "delta_priority_ha": round(
                res_pb["metrics"]["priority_burned_ha"] - res_cf["metrics"]["priority_burned_ha"], 1
            ),
        },
        "monte_carlo": {
            "n_runs": n_mc,
            "none": _stats(mc_none),
            "naive": _stats(mc_naive),
            "pyro_break": _stats(mc_pb),
        },
        "data_provenance": sector_data.get("data_provenance"),
    }
