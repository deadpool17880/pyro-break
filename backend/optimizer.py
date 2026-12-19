"""Hybrid Maskable PPO + Guided Evolutionary Isochrone-Ridge Search Optimizer."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.fire_engine import (
    ACTION_BACKBURN,
    ACTION_FIREBREAK,
    ACTION_META,
    ACTION_WETLINE,
    WUI_WEIGHT,
    compute_cell_deploy_time,
    evaluate_metrics,
    simulate_fire,
)
from backend.fire_env import MACRO_DIM, build_state_tensor, compute_macro_action_mask
from backend.nilgiris_data import CELL_AREA_HA, GRID_SIZE, PIXEL_M

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "maskable_ppo.json"

_LOADED_LAYERS: dict[str, np.ndarray] | None = None
_LOADED_META: dict[str, Any] = {}

TRUCK_CAPACITY_UNITS = 6.2  # ~6 Firebreak cells (460m) or ~9 Wetline cells (680m) per truck crew


def get_ppo_model() -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Lazy-load trained Maskable PPO weights JSON into NumPy arrays (zero PyTorch runtime dep)."""
    global _LOADED_LAYERS, _LOADED_META
    if _LOADED_LAYERS is not None:
        return _LOADED_LAYERS, _LOADED_META
    if not WEIGHTS_PATH.exists():
        return None, {}
    payload = json.loads(WEIGHTS_PATH.read_text())
    _LOADED_LAYERS = {k: np.asarray(v, dtype=np.float32) for k, v in payload["layers"].items()}
    _LOADED_META = payload.get("training_metrics", {})
    return _LOADED_LAYERS, _LOADED_META


def _conv2d_relu(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int = 1) -> np.ndarray:
    """Fast pure-NumPy 3x3 Conv2d with symmetric dilation padding + ReLU."""
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    pad = dilation
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
    out = np.broadcast_to(bias[:, None, None], (c_out, h, w)).copy()
    for kr in range(3):
        r0 = kr * dilation
        for kc in range(3):
            c0 = kc * dilation
            patch = xp[:, r0 : r0 + h, c0 : c0 + w].reshape(c_in, h * w)
            out += (weight[:, :, kr, kc] @ patch).reshape(c_out, h, w)
    return np.maximum(0.0, out, out=out)


def infer_ppo_priors(
    sec_arrays: dict[str, np.ndarray],
    baseline_burned_at: np.ndarray,
    ignition_rc: tuple[int, int],
    wind_from_deg: float,
    wind_speed_kmh: float,
    rel_humidity_pct: float,
    base_lead_time_min: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run 1 fast pure-NumPy forward pass of Maskable PPO -> (64x64 policy heatmap, 3x16x16 type prefs, value)."""
    layers, _ = get_ppo_model()
    empty_bar = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    mask, _ = compute_macro_action_mask(sec_arrays, baseline_burned_at, empty_bar, base_lead_time_min)

    if layers is None:
        heat = np.where((baseline_burned_at >= base_lead_time_min) & (baseline_burned_at <= 60.0), 0.7, 0.05)
        tprefs = np.full((3, MACRO_DIM, MACRO_DIM), 1.0 / 3.0, dtype=np.float32)
        return heat.astype(np.float32), tprefs, 0.5

    obs = build_state_tensor(
        sec_arrays,
        baseline_burned_at,
        empty_bar,
        ignition_rc,
        wind_from_deg,
        wind_speed_kmh,
        rel_humidity_pct,
    )

    h1 = _conv2d_relu(obs, layers["conv1.weight"], layers["conv1.bias"], dilation=1)
    h2 = _conv2d_relu(h1, layers["conv2.weight"], layers["conv2.bias"], dilation=2)
    h3 = _conv2d_relu(h2, layers["conv3.weight"], layers["conv3.bias"], dilation=1)

    # AvgPool2d(kernel_size=4, stride=4) -> (12, 16, 16)
    hm = h3.reshape(h3.shape[0], MACRO_DIM, 4, MACRO_DIM, 4).mean(axis=(2, 4))
    hm_flat = hm.reshape(h3.shape[0], MACRO_DIM * MACRO_DIM)

    aw = layers["anchor_head.weight"][0, :, 0, 0]  # (12,)
    ab = float(layers["anchor_head.bias"][0])
    raw_anchor = (aw @ hm_flat) + ab
    flat_mask = mask.reshape(-1)
    masked_anchor = np.where(flat_mask, raw_anchor, -1e8)
    max_a = float(np.max(masked_anchor))
    exp_a = np.where(flat_mask, np.exp(masked_anchor - max_a), 0.0)
    a_sum = float(np.sum(exp_a))
    a_probs = (exp_a / a_sum if a_sum > 0.0 else exp_a).reshape(MACRO_DIM, MACRO_DIM)

    tw = layers["type_head.weight"][:, :, 0, 0]  # (3, 12)
    tb = layers["type_head.bias"][:, None]  # (3, 1)
    t_logits = (tw @ hm_flat + tb).reshape(3, MACRO_DIM, MACRO_DIM)
    t_shift = t_logits - np.max(t_logits, axis=0, keepdims=True)
    t_exp = np.exp(t_shift)
    t_probs = t_exp / np.sum(t_exp, axis=0, keepdims=True)

    pool_mean = h3.mean(axis=(1, 2))
    pool_max = h3.max(axis=(1, 2))
    critic_in = np.concatenate([pool_mean, pool_max], axis=0)
    fc1_out = np.maximum(0.0, layers["critic_fc1.weight"] @ critic_in + layers["critic_fc1.bias"])
    val_scalar = float((layers["critic_fc2.weight"][0] @ fc1_out) + layers["critic_fc2.bias"][0])

    heat = np.kron(a_probs, np.ones((4, 4), dtype=np.float32))
    max_h = float(np.max(heat))
    if max_h > 1e-8:
        heat = heat / max_h
    return heat.astype(np.float32), t_probs.astype(np.float32), val_scalar


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def construct_barrier_candidate(
    sec_arrays: dict[str, np.ndarray],
    base_burned_at: np.ndarray,
    ignition_rc: tuple[int, int],
    plume_th: float,
    t_iso: float,
    center_bias_deg: float,
    left_span_deg: float,
    right_span_deg: float,
    ridge_snap: float,
    truck_actions: list[int],
    base_lead_time_min: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Construct a zero-leak 4-connected isochrone-boundary barrier sized to exact truck capacity."""
    fuel = sec_arrays["fuel"]
    slope = sec_arrays["slope"]
    rdist = sec_arrays["rdist"]
    tpi = sec_arrays["tpi"]
    rmask = sec_arrays["rmask"]

    # Determine effective action lead time so zero barrier cells are overrun before completion
    dominant_action = max(set(truck_actions), key=truck_actions.count)
    safe_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            bt = float(base_burned_at[r, c])
            dt_req = compute_cell_deploy_time(r, c, dominant_action, base_lead_time_min, slope, rdist)
            if bt < 0.0 or bt >= dt_req:
                safe_mask[r, c] = True

    core = (base_burned_at >= 0.0) & ((base_burned_at <= t_iso) | (~safe_mask))
    core_coords = np.argwhere(core)
    if len(core_coords) == 0:
        core[ignition_rc[0], ignition_rc[1]] = True
        core_r, core_c = float(ignition_rc[0]), float(ignition_rc[1])
    else:
        core_r = float(np.mean(core_coords[:, 0]))
        core_c = float(np.mean(core_coords[:, 1]))

    # Optional ridge/road outward push on front edge when ridge_snap > 0.35
    if ridge_snap > 0.35:
        extra = np.zeros_like(core)
        for r in range(1, GRID_SIZE - 1):
            for c in range(1, GRID_SIZE - 1):
                if not core[r, c] and fuel[r, c] > 0 and safe_mask[r, c]:
                    if any(core[r + dr, c + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                        # If adjacent outside neighbor has significantly better ridge/road anchor, step core forward 1 cell
                        if float(tpi[r, c]) < -2.0 and rmask[r, c] == 0:
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                nr, nc = r + dr, c + dc
                                if not core[nr, nc] and safe_mask[nr, nc] and (float(tpi[nr, nc]) > 6.0 or rmask[nr, nc] == 1):
                                    extra[r, c] = True
                                    break
        core = core | extra

    center_th = plume_th + math.radians(center_bias_deg)
    left_rad = math.radians(left_span_deg)
    right_rad = math.radians(right_span_deg)

    candidates: list[tuple[float, int, int]] = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if core[r, c] or fuel[r, c] == 0:
                continue
            if any(
                0 <= r + dr < GRID_SIZE and 0 <= c + dc < GRID_SIZE and core[r + dr, c + dc]
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            ):
                ang = _wrap_angle(math.atan2(r - core_r, c - core_c) - center_th)
                if -left_rad <= ang <= right_rad:
                    candidates.append((ang, r, c))

    candidates.sort(key=lambda item: item[0])
    ordered_cells = [(r, c) for _, r, c in candidates]

    bar = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    segments: list[dict[str, Any]] = []
    if not ordered_cells:
        return bar, segments

    n_trucks = len(truck_actions)
    approx_cap = [max(2, int(round(TRUCK_CAPACITY_UNITS / ACTION_META[a]["cost_per_cell"]))) for a in truck_actions]
    sum_cap = max(1, sum(approx_cap))

    # Keep the portion centered closest to the primary head fire (ang = 0) if over budget
    if len(ordered_cells) > sum_cap:
        # Sort by |ang| to find center index closest to head fire, then keep contiguous window
        zero_idx = min(range(len(candidates)), key=lambda i: abs(candidates[i][0]))
        half_w = sum_cap // 2
        start_i = max(0, min(len(ordered_cells) - sum_cap, zero_idx - half_w))
        ordered_cells = ordered_cells[start_i : start_i + sum_cap]

    total_n = len(ordered_cells)
    cursor = 0
    for t_i, atype in enumerate(truck_actions):
        share = approx_cap[t_i] / sum_cap
        count = int(round(share * total_n)) if t_i < n_trucks - 1 else (total_n - cursor)
        seg_cells = ordered_cells[cursor : min(total_n, cursor + max(0, count))]
        cursor += len(seg_cells)
        placed: list[list[int]] = []
        for rr, cc in seg_cells:
            bt = float(base_burned_at[rr, cc])
            dt_req = compute_cell_deploy_time(rr, cc, atype, base_lead_time_min, slope, rdist)
            if 0.0 <= bt < dt_req:
                w_dt = compute_cell_deploy_time(rr, cc, ACTION_WETLINE, base_lead_time_min, slope, rdist)
                eff_type = ACTION_WETLINE if (bt < 0.0 or bt >= w_dt) else ACTION_FIREBREAK
            else:
                eff_type = ACTION_FIREBREAK if (atype == ACTION_BACKBURN and fuel[rr, cc] == 5) else atype
            bar[rr, cc] = eff_type
            placed.append([int(rr), int(cc)])
        if placed:
            counts_t = {a: sum(1 for pr, pc in placed if bar[pr, pc] == a) for a in (1, 2, 3)}
            dom_t = max(counts_t, key=lambda k: counts_t[k])
            segments.append(
                {
                    "truck_id": t_i + 1,
                    "action_type": int(dom_t),
                    "action_name": ACTION_META[dom_t]["name"],
                    "cells": placed,
                    "length_m": int(round(len(placed) * PIXEL_M)),
                }
            )
    return bar, segments


def optimize_containment(
    sector_data: dict[str, Any],
    ignition_rc: tuple[int, int],
    wind_speed_kmh: float,
    wind_from_deg: float,
    rel_humidity_pct: float,
    n_trucks: int = 3,
    base_lead_time_min: float = 18.0,
    action_mode: str = "auto",
    ignition_points: list[tuple[int, int]] | None = None,
    temperature_c: float = 28.0,
    dryness_mult: float = 1.0,
    slope_mult: float = 1.0,
    spotting_mult: float = 1.0,
    wind_shift_step: int = 12,
    wind_veer_deg: float = 55.0,
    moisture_drop: float = 0.14,
) -> dict[str, Any]:
    """Run Maskable PPO inference + Evolutionary Isochrone-Ridge Search in Python."""
    t0 = time.perf_counter()
    elev = np.array(sector_data["elevation_m"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    slope = np.array(sector_data["slope_deg"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    tpi = np.array(sector_data["tpi_m"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    dry = np.array(sector_data["dryness"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)
    fuel = np.array(sector_data["fuel_type"], dtype=np.uint8).reshape(GRID_SIZE, GRID_SIZE)
    rmask = np.array(sector_data["road_mask"], dtype=np.uint8).reshape(GRID_SIZE, GRID_SIZE)
    rdist = np.array(sector_data["road_dist"], dtype=np.float32).reshape(GRID_SIZE, GRID_SIZE)

    sec_arrays = {
        "elev": elev,
        "slope": slope,
        "tpi": tpi,
        "dry": dry,
        "fuel": fuel,
        "rmask": rmask,
        "rdist": rdist,
    }

    base_res = simulate_fire(
        elev,
        fuel,
        dry,
        slope,
        rdist,
        ignition_rc,
        wind_speed_kmh,
        wind_from_deg,
        rel_humidity_pct,
        barrier_grid=None,
        base_lead_time_min=base_lead_time_min,
        road_mask=rmask,
        ignition_points=ignition_points,
        temperature_c=temperature_c,
        dryness_mult=dryness_mult,
        slope_mult=slope_mult,
        spotting_mult=spotting_mult,
        wind_shift_step=wind_shift_step,
        wind_veer_deg=wind_veer_deg,
        moisture_drop=moisture_drop,
    )
    base_burned_at = base_res["burned_at"]

    ppo_heat, _type_prefs, ppo_val = infer_ppo_priors(
        sec_arrays, base_burned_at, ignition_rc, wind_from_deg, wind_speed_kmh, rel_humidity_pct, base_lead_time_min
    )

    if n_trucks <= 0 or action_mode == "manual":
        empty_bar = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
        metrics = evaluate_metrics(fuel, base_burned_at, base_burned_at, empty_bar)
        return {
            "metrics": metrics,
            "nearest_ridge": "Uncontained",
            "segments": [],
            "barrier_grid": empty_bar.ravel().astype(int).tolist(),
            "baseline_burned_at": np.round(base_burned_at, 1).ravel().tolist(),
            "contained_burned_at": np.round(base_burned_at, 1).ravel().tolist(),
            "baseline_curve": base_res["burn_curve"],
            "contained_curve": base_res["burn_curve"],
            "ppo_heatmap": np.round(ppo_heat, 3).ravel().tolist(),
            "ppo_value": round(ppo_val, 3),
            "strategies_evaluated": 1,
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    cone = np.argwhere((base_burned_at >= 10.0) & (base_burned_at <= 120.0))
    if len(cone) > 0:
        plume_th = math.atan2(float(np.mean(cone[:, 0] - ignition_rc[0])), float(np.mean(cone[:, 1] - ignition_rc[1])))
    else:
        push_rad = math.radians((wind_from_deg + 180.0) % 360.0)
        plume_th = math.atan2(-math.cos(push_rad), math.sin(push_rad))

    if action_mode == "firebreak":
        mixes = [[ACTION_FIREBREAK] * n_trucks]
    elif action_mode == "wetline":
        mixes = [[ACTION_WETLINE] * n_trucks]
    elif action_mode == "backburn":
        mixes = [[ACTION_BACKBURN] * n_trucks]
    else:
        mixes = [
            [ACTION_FIREBREAK] * n_trucks,
            [ACTION_WETLINE] * n_trucks,
            [ACTION_WETLINE if i != n_trucks // 2 else ACTION_FIREBREAK for i in range(n_trucks)],
            [ACTION_WETLINE if i != n_trucks // 2 else ACTION_BACKBURN for i in range(n_trucks)],
            [ACTION_BACKBURN] * n_trucks,
        ]

    rng = np.random.default_rng(12345)
    wui_map = WUI_WEIGHT[fuel]

    def score_candidate(bar: np.ndarray, res: dict[str, Any]) -> float:
        base_mask = base_burned_at >= 0.0
        cont_mask = res["burned_at"] >= 0.0
        rescued_wui = float(np.sum(wui_map[base_mask & (~cont_mask)])) * CELL_AREA_HA
        bar_cells = int(np.sum(bar > 0))
        return rescued_wui - 0.65 * bar_cells - 1.5 * res["overrun_count"]

    best_score = -1e9
    best_bar = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    best_segs: list[dict[str, Any]] = []
    best_res = base_res
    evals = 0

    candidates: list[tuple[float, float, float, float, float, list[int]]] = []
    for t_iso in [base_lead_time_min + 20.0, base_lead_time_min + 40.0, base_lead_time_min + 70.0, base_lead_time_min + 100.0]:
        for span in [95.0, 135.0, 180.0]:
            for mix in mixes[:3]:
                candidates.append((max(30.0, t_iso), 0.0, span, span, 0.2, mix))

    pool_scored: list[tuple[float, tuple[float, float, float, float, float, list[int]]]] = []
    for params in candidates:
        t_iso, bias, ls, rs, rsnap, mix = params
        bar, segs = construct_barrier_candidate(
            sec_arrays, base_burned_at, ignition_rc, plume_th, t_iso, bias, ls, rs, rsnap, mix, base_lead_time_min
        )
        if not segs:
            continue
        res = simulate_fire(
            elev,
            fuel,
            dry,
            slope,
            rdist,
            ignition_rc,
            wind_speed_kmh,
            wind_from_deg,
            rel_humidity_pct,
            barrier_grid=bar,
            base_lead_time_min=base_lead_time_min,
            road_mask=rmask,
            ignition_points=ignition_points,
            temperature_c=temperature_c,
            dryness_mult=dryness_mult,
            slope_mult=slope_mult,
            spotting_mult=spotting_mult,
            wind_shift_step=wind_shift_step,
            wind_veer_deg=wind_veer_deg,
            moisture_drop=moisture_drop,
        )
        evals += 1
        sc = score_candidate(bar, res)
        pool_scored.append((sc, params))
        if sc > best_score:
            best_score, best_bar, best_segs, best_res = sc, bar, segs, res

    pool_scored.sort(key=lambda x: x[0], reverse=True)
    elites = [p for _, p in pool_scored[:5]]
    for _gen in range(2):
        next_elites = []
        for parent in elites:
            for _ in range(5):
                t_iso, bias, ls, rs, rsnap, mix = parent
                nt = max(30.0, t_iso + float(rng.uniform(-10.0, 14.0)))
                nb = float(np.clip(bias + rng.uniform(-15.0, 15.0), -40.0, 40.0))
                nls = float(np.clip(ls + rng.uniform(-25.0, 25.0), 50.0, 180.0))
                nrs = float(np.clip(rs + rng.uniform(-25.0, 25.0), 50.0, 180.0))
                nrsnap = float(np.clip(rsnap + rng.uniform(-0.25, 0.3), 0.0, 1.0))
                nmix = mixes[int(rng.integers(0, len(mixes)))] if action_mode == "auto" and rng.random() < 0.4 else mix
                bar, segs = construct_barrier_candidate(
                    sec_arrays, base_burned_at, ignition_rc, plume_th, nt, nb, nls, nrs, nrsnap, nmix, base_lead_time_min
                )
                if not segs:
                    continue
                res = simulate_fire(
                    elev,
                    fuel,
                    dry,
                    slope,
                    rdist,
                    ignition_rc,
                    wind_speed_kmh,
                    wind_from_deg,
                    rel_humidity_pct,
                    barrier_grid=bar,
                    base_lead_time_min=base_lead_time_min,
                    road_mask=rmask,
                    ignition_points=ignition_points,
                    temperature_c=temperature_c,
                    dryness_mult=dryness_mult,
                    slope_mult=slope_mult,
                    spotting_mult=spotting_mult,
                    wind_shift_step=wind_shift_step,
                    wind_veer_deg=wind_veer_deg,
                    moisture_drop=moisture_drop,
                )
                evals += 1
                sc = score_candidate(bar, res)
                next_elites.append((sc, (nt, nb, nls, nrs, nrsnap, nmix)))
                if sc > best_score:
                    best_score, best_bar, best_segs, best_res = sc, bar, segs, res
        next_elites.sort(key=lambda x: x[0], reverse=True)
        if next_elites:
            elites = [p for _, p in next_elites[:5]]

    metrics = evaluate_metrics(fuel, base_burned_at, best_res["burned_at"], best_bar)
    bar_coords = np.argwhere(best_bar > 0)
    nearest_ridge = "Forward Ridge"
    if len(bar_coords) > 0:
        mr = float(np.mean(bar_coords[:, 0]))
        mc = float(np.mean(bar_coords[:, 1]))
        ridges = sector_data.get("ridges", [])
        if ridges:
            best_r = min(ridges, key=lambda rg: math.hypot(rg["row"] - mr, rg["col"] - mc))
            nearest_ridge = best_r["label"]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "metrics": metrics,
        "nearest_ridge": nearest_ridge,
        "segments": best_segs,
        "barrier_grid": best_bar.ravel().astype(int).tolist(),
        "baseline_burned_at": np.round(base_burned_at, 1).ravel().tolist(),
        "contained_burned_at": np.round(best_res["burned_at"], 1).ravel().tolist(),
        "baseline_curve": base_res["burn_curve"],
        "contained_curve": best_res["burn_curve"],
        "ppo_heatmap": np.round(ppo_heat, 3).ravel().tolist(),
        "ppo_value": round(ppo_val, 3),
        "strategies_evaluated": evals,
        "solve_ms": elapsed_ms,
        "spot_fires": int(best_res.get("spot_fires", 0)),
        "backburn_escapes": int(best_res.get("backburn_escapes", 0)),
    }
