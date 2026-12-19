import { BurnCurvePoint, FuelBreakdownItem, OptimizationMetrics } from '../types';

export const GRID_SIZE = 64;
export const CELL_COUNT = GRID_SIZE * GRID_SIZE;
export const PIXEL_M = 100.0;
export const CELL_AREA_HA = (PIXEL_M * PIXEL_M) / 10_000.0;
export const DT_MIN = 10.0;
export const MAX_STEPS = 36; // 360 minutes (6 hours)
export const MAX_MINUTES = MAX_STEPS * DT_MIN;

export const ACTION_NONE = 0;
export const ACTION_FIREBREAK = 1;
export const ACTION_WETLINE = 2;
export const ACTION_BACKBURN = 3;

export const BASE_ROS = new Float32Array([0.0, 0.65, 7.5, 5.8, 4.4, 1.4]);
export const MOISTURE_DAMPING = new Float32Array([1.0, 0.85, 0.35, 0.25, 0.30, 0.65]);
export const SPOTTING_PROB = new Float32Array([0.0, 0.02, 0.14, 0.42, 0.22, 0.05]);
export const WUI_WEIGHT = new Float32Array([0.0, 1.6, 1.0, 0.95, 1.0, 2.4]);

export const ACTION_META: Record<
  number,
  { name: string; short: string; costPerCell: number; leadOffsetMin: number; color: string }
> = {
  [ACTION_FIREBREAK]: {
    name: 'Firebreak',
    short: 'Cleared Strip',
    costPerCell: 1.0,
    leadOffsetMin: 0.0,
    color: '#10b981',
  },
  [ACTION_WETLINE]: {
    name: 'Wetline',
    short: 'Water / Retardant Drop',
    costPerCell: 0.68,
    leadOffsetMin: -4.0,
    color: '#38bdf8',
  },
  [ACTION_BACKBURN]: {
    name: 'Backburn',
    short: 'Controlled Burnout',
    costPerCell: 0.90,
    leadOffsetMin: 4.0,
    color: '#c084fc',
  },
};

export const FUEL_LABELS = [
  { id: 1, label: 'Native Shola Forest', color: '#16a34a' },
  { id: 2, label: 'Montane Grassland', color: '#eab308' },
  { id: 3, label: 'Invasive Eucalyptus / Wattle', color: '#f97316' },
  { id: 4, label: 'Dry Deciduous + Lantana', color: '#a16207' },
  { id: 5, label: 'Tea / Village WUI Buffer', color: '#14b8a6' },
];

const SQRT2 = Math.SQRT2;
const INV_SQRT2 = 1.0 / SQRT2;

const NEIGHBORS: [number, number, number, number, number, boolean][] = [
  [-1, 0, 1.0, -1.0, 0.0, false],
  [1, 0, 1.0, 1.0, 0.0, false],
  [0, -1, 1.0, 0.0, -1.0, false],
  [0, 1, 1.0, 0.0, 1.0, false],
  [-1, -1, SQRT2, -INV_SQRT2, -INV_SQRT2, true],
  [-1, 1, SQRT2, -INV_SQRT2, INV_SQRT2, true],
  [1, -1, SQRT2, INV_SQRT2, -INV_SQRT2, true],
  [1, 1, SQRT2, INV_SQRT2, INV_SQRT2, true],
];

const _progress = new Float32Array(CELL_COUNT);
const _deployTime = new Float32Array(CELL_COUNT);
const _cellRos = new Float32Array(CELL_COUNT);
const _activeA = new Int32Array(CELL_COUNT);
const _activeB = new Int32Array(CELL_COUNT);

export function computeCellDeployTime(
  idx: number,
  actionType: number,
  baseLeadTimeMin: number,
  slopeDeg: Float32Array,
  roadDist: Float32Array
): number {
  if (actionType === ACTION_NONE) return 0.0;
  const offset = ACTION_META[actionType].leadOffsetMin;
  const slopePen = Math.max(0.0, (slopeDeg[idx] - 15.0) * 0.14);
  const rd = roadDist[idx];
  const roadBonus =
    actionType === ACTION_WETLINE ? Math.max(0.0, 2.5 - rd * 0.8) : Math.max(0.0, 1.5 - rd * 0.5);
  return Math.max(4.0, baseLeadTimeMin + offset + slopePen - roadBonus);
}

export interface GridBuffers {
  elev: Float32Array;
  slope: Float32Array;
  tpi: Float32Array;
  dry: Float32Array;
  fuel: Uint8Array;
  rmask: Uint8Array;
  rdist: Float32Array;
}

export interface PhysicsElements {
  windSpeedKmh: number;
  windFromDeg: number;
  temperatureC: number;
  relHumidityPct: number;
  drynessMult: number;
  slopeMult: number;
  spottingMult: number;
}

export interface SimOutput {
  burnedAt: Float32Array;
  burnedCells: number;
  burnedHa: number;
  overrunCount: number;
  burnCurve: BurnCurvePoint[];
}

export function simulateFireFast(
  grid: GridBuffers,
  ignitionPoints: [number, number][],
  elements: PhysicsElements,
  barrierGrid: Uint8Array | null,
  manualBarrier: Uint8Array | null,
  baseLeadTimeMin: number,
  recordCurve = true,
  outBurnedAt?: Float32Array
): SimOutput {
  const { elev, slope, dry, fuel, rmask, rdist } = grid;
  const {
    windSpeedKmh,
    windFromDeg,
    temperatureC,
    relHumidityPct,
    drynessMult,
    slopeMult,
    spottingMult,
  } = elements;

  const burnedAt = outBurnedAt ?? new Float32Array(CELL_COUNT);
  burnedAt.fill(-1.0);
  _progress.fill(0.0);
  _deployTime.fill(0.0);

  const pushRad = (((windFromDeg + 180.0) % 360.0) * Math.PI) / 180.0;
  const windDr = -Math.cos(pushRad);
  const windDc = Math.sin(pushRad);
  const windMs = Math.max(0.0, windSpeedKmh / 3.6);
  const windFactorMag = 0.16 * Math.pow(windMs, 1.45);
  const backPenalty = 0.72 * Math.min(1.0, windMs / 8.0);
  const rhNorm = Math.max(0.0, Math.min(1.0, (relHumidityPct - 15.0) / 70.0));
  const droughtBoost = relHumidityPct < 35.0 ? 1.0 + (35.0 - relHumidityPct) * 0.015 : 1.0;
  const tempFactor = Math.max(0.65, Math.min(1.45, 0.72 + (temperatureC - 15.0) * 0.016));

  for (let i = 0; i < CELL_COUNT; i++) {
    const f = fuel[i];
    const effDry = Math.min(1.2, dry[i] * drynessMult);
    let ros =
      BASE_ROS[f] *
      (1.0 - 0.52 * MOISTURE_DAMPING[f] * rhNorm) *
      (0.65 + 0.75 * effDry) *
      droughtBoost *
      tempFactor;
    if (rmask[i] > 0) ros *= 0.78;
    _cellRos[i] = ros;

    const manB = manualBarrier ? manualBarrier[i] : 0;
    const aiB = barrierGrid ? barrierGrid[i] : 0;
    if (manB > 0) {
      // Manual user-painted barrier starts active immediately at T+2m
      _deployTime[i] = 2.0;
    } else if (aiB > 0) {
      _deployTime[i] = computeCellDeployTime(i, aiB, baseLeadTimeMin, slope, rdist);
    }
  }

  let active = _activeA;
  let nextBuf = _activeB;
  let activeLen = 0;
  let burnedCells = 0;
  let overrunCount = 0;

  const seeds = ignitionPoints.length > 0 ? ignitionPoints : [[32, 32]];
  for (const [sr, sc] of seeds) {
    const ir = Math.max(0, Math.min(GRID_SIZE - 1, sr | 0));
    const ic = Math.max(0, Math.min(GRID_SIZE - 1, sc | 0));
    const ignIdx = ir * GRID_SIZE + ic;
    if (burnedAt[ignIdx] < 0.0) {
      _progress[ignIdx] = 1.0;
      burnedAt[ignIdx] = 0.0;
      active[activeLen++] = ignIdx;
      burnedCells++;
    }
  }

  const dtMin = DT_MIN;
  const steps = MAX_STEPS; // 360 minutes
  const spotStepDr = Math.round(2.0 * windDr);
  const spotStepDc = Math.round(2.0 * windDc);
  const midSpotDr = Math.round(1.0 * windDr);
  const midSpotDc = Math.round(1.0 * windDc);

  const burnCurve: BurnCurvePoint[] = recordCurve
    ? [{ minute: 0, burned_ha: Math.round(burnedCells * CELL_AREA_HA * 100) / 100 }]
    : [];

  const getBarrierAt = (idx: number): number => {
    const man = manualBarrier ? manualBarrier[idx] : 0;
    if (man > 0) return man;
    return barrierGrid ? barrierGrid[idx] : 0;
  };

  for (let step = 1; step <= steps; step++) {
    const tMin = step * dtMin;
    let nextLen = 0;

    for (let ai = 0; ai < activeLen; ai++) {
      const idx = active[ai];
      const bTime = burnedAt[idx];
      if (tMin - bTime > 24.0) continue;
      nextBuf[nextLen++] = idx;

      const r = (idx / GRID_SIZE) | 0;
      const c = idx - r * GRID_SIZE;
      const srcFuel = fuel[idx];
      const srcElev = elev[idx];

      for (let ni = 0; ni < 8; ni++) {
        const [dr, dc, distMult, udr, udc, isDiag] = NEIGHBORS[ni];
        const nr = r + dr;
        const nc = c + dc;
        if (nr < 0 || nr >= GRID_SIZE || nc < 0 || nc >= GRID_SIZE) continue;
        const nidx = nr * GRID_SIZE + nc;
        if (_progress[nidx] >= 1.0) continue;
        const base = _cellRos[nidx];
        if (base <= 0.0) continue;

        let barMult = 1.0;
        const btype = getBarrierAt(nidx);
        const crownBreak = srcFuel === 3 && relHumidityPct < 34.0 && windSpeedKmh > 34.0;
        if (btype > 0 && tMin >= _deployTime[nidx]) {
          if (btype === ACTION_FIREBREAK || btype === ACTION_BACKBURN) continue;
          barMult = crownBreak ? 0.22 : 0.015;
        }

        if (isDiag && (barrierGrid || manualBarrier)) {
          const a1 = (r + dr) * GRID_SIZE + c;
          const a2 = r * GRID_SIZE + (c + dc);
          const b1 = getBarrierAt(a1);
          const b2 = getBarrierAt(a2);
          const act1 = (b1 > 0 && tMin >= _deployTime[a1]) || fuel[a1] === 0;
          const act2 = (b2 > 0 && tMin >= _deployTime[a2]) || fuel[a2] === 0;
          if (act1 && act2) {
            if (b1 === ACTION_FIREBREAK || b1 === ACTION_BACKBURN || b2 === ACTION_FIREBREAK || b2 === ACTION_BACKBURN || !crownBreak) {
              continue;
            }
            barMult *= 0.18;
          }
        }

        const align = udr * windDr + udc * windDc;
        let phiWind =
          align >= 0.0
            ? 1.0 + windFactorMag * Math.pow(align, 1.3)
            : Math.max(0.16, 1.0 - backPenalty * -align);
        if (Math.abs(align) < 0.35 && windMs > 2.0) phiWind *= 0.72;

        const dz = (elev[nidx] - srcElev) * slopeMult;
        const slopeTan = dz / (PIXEL_M * distMult);
        const phiSlope =
          slopeTan >= 0.0
            ? Math.min(5.5, 1.0 + 2.8 * slopeTan + 3.6 * slopeTan * slopeTan)
            : Math.max(0.5, 1.0 + 0.75 * slopeTan);

        const ros = base * phiWind * phiSlope * barMult;
        _progress[nidx] += (ros * dtMin) / (PIXEL_M * distMult);
        if (_progress[nidx] >= 1.0) {
          burnedAt[nidx] = tMin;
          burnedCells++;
          nextBuf[nextLen++] = nidx;
          if (btype > 0 && tMin < _deployTime[nidx] && !(manualBarrier && manualBarrier[nidx] > 0)) {
            overrunCount++;
          }
        }
      }

      if (
        spottingMult > 0.0 &&
        windSpeedKmh >= 28.0 &&
        (srcFuel === 3 || srcFuel === 4) &&
        (spotStepDr !== 0 || spotStepDc !== 0) &&
        Math.abs(tMin - bTime - dtMin) < 0.1
      ) {
        let spotScore =
          SPOTTING_PROB[srcFuel] *
          Math.min(1.2, dry[idx] * drynessMult) *
          ((windSpeedKmh - 24.0) / 36.0) *
          spottingMult;
        if (relHumidityPct < 40.0) spotScore *= 1.25;
        const hashVal = ((r * 73 + c * 139 + step * 31) % 100) / 100.0;
        if (spotScore > 0.14 && hashVal < Math.min(0.65, spotScore)) {
          const srT = r + spotStepDr;
          const scT = c + spotStepDc;
          const mr = r + midSpotDr;
          const mc = c + midSpotDc;
          if (srT >= 0 && srT < GRID_SIZE && scT >= 0 && scT < GRID_SIZE && mr >= 0 && mr < GRID_SIZE && mc >= 0 && mc < GRID_SIZE) {
            const midx = mr * GRID_SIZE + mc;
            const sidx = srT * GRID_SIZE + scT;
            const midB = getBarrierAt(midx);
            const tgtB = getBarrierAt(sidx);
            const blockedBackburn = midB === ACTION_BACKBURN && tMin >= _deployTime[midx];
            const blockedWet = midB === ACTION_WETLINE && tMin >= _deployTime[midx] && windSpeedKmh < 42.0;
            if (
              !blockedBackburn &&
              !blockedWet &&
              tgtB !== ACTION_FIREBREAK &&
              tgtB !== ACTION_BACKBURN &&
              _progress[sidx] < 1.0 &&
              _cellRos[sidx] > 0.0
            ) {
              _progress[sidx] = Math.max(_progress[sidx], 0.85);
              if (spotScore > 0.24 && windSpeedKmh >= 36.0) {
                _progress[sidx] = 1.0;
                burnedAt[sidx] = tMin;
                burnedCells++;
                nextBuf[nextLen++] = sidx;
              }
            }
          }
        }
      }
    }

    const tmp = active;
    active = nextBuf;
    nextBuf = tmp;
    activeLen = nextLen;

    if (recordCurve && (step % 5 === 0 || step === steps)) {
      burnCurve.push({
        minute: tMin,
        burned_ha: Math.round(burnedCells * CELL_AREA_HA * 100) / 100,
      });
    }
  }

  return {
    burnedAt,
    burnedCells,
    burnedHa: Math.round(burnedCells * CELL_AREA_HA * 100) / 100,
    overrunCount,
    burnCurve,
  };
}

export function evaluateMetricsFast(
  fuel: Uint8Array,
  baselineBurnedAt: Float32Array,
  containedBurnedAt: Float32Array,
  barrierGrid: Uint8Array
): OptimizationMetrics {
  let totalBurnable = 0;
  let baseBurned = 0;
  let contBurned = 0;
  let baseWui = 0;
  let contWui = 0;
  let fbCells = 0;
  let wlCells = 0;
  let bbCells = 0;

  const baseFuelCount = new Int32Array(6);
  const contFuelCount = new Int32Array(6);

  for (let i = 0; i < CELL_COUNT; i++) {
    const f = fuel[i];
    const bar = barrierGrid[i];
    if (bar === ACTION_FIREBREAK) fbCells++;
    else if (bar === ACTION_WETLINE) wlCells++;
    else if (bar === ACTION_BACKBURN) bbCells++;

    if (f <= 0) continue;
    totalBurnable++;
    const w = WUI_WEIGHT[f];
    if (baselineBurnedAt[i] >= 0.0) {
      baseBurned++;
      baseWui += w;
      baseFuelCount[f]++;
    }
    if (containedBurnedAt[i] >= 0.0) {
      contBurned++;
      contWui += w;
      contFuelCount[f]++;
    }
  }

  const totalBurnableHa = totalBurnable * CELL_AREA_HA;
  const baseHa = baseBurned * CELL_AREA_HA;
  const contHa = contBurned * CELL_AREA_HA;
  const rescuedHa = Math.max(0.0, baseHa - contHa);

  const byFuel: FuelBreakdownItem[] = [];
  for (const fc of FUEL_LABELS) {
    const bLost = baseFuelCount[fc.id] * CELL_AREA_HA;
    const cLost = contFuelCount[fc.id] * CELL_AREA_HA;
    if (bLost > 0.1 || cLost > 0.1) {
      byFuel.push({
        id: fc.id,
        label: fc.label,
        color: fc.color,
        baseline_burned_ha: Math.round(bLost * 10) / 10,
        contained_burned_ha: Math.round(cLost * 10) / 10,
        saved_ha: Math.round(Math.max(0.0, bLost - cLost) * 10) / 10,
      });
    }
  }

  const totalBar = fbCells + wlCells + bbCells;
  return {
    total_burnable_ha: Math.round(totalBurnableHa * 10) / 10,
    baseline_burned_ha: Math.round(baseHa * 10) / 10,
    contained_burned_ha: Math.round(contHa * 10) / 10,
    rescued_ha: Math.round(rescuedHa * 10) / 10,
    baseline_intact_pct: Math.round((1000.0 * Math.max(0, totalBurnable - baseBurned)) / Math.max(1, totalBurnable)) / 10,
    contained_intact_pct: Math.round((1000.0 * Math.max(0, totalBurnable - contBurned)) / Math.max(1, totalBurnable)) / 10,
    corridor_saved_pct: Math.round((1000.0 * rescuedHa) / Math.max(0.1, baseHa)) / 10,
    wui_saved_pct: Math.round((1000.0 * Math.max(0.0, baseWui - contWui)) / Math.max(0.1, baseWui)) / 10,
    barrier_length_m: Math.round(totalBar * PIXEL_M),
    firebreak_m: Math.round(fbCells * PIXEL_M),
    wetline_m: Math.round(wlCells * PIXEL_M),
    backburn_m: Math.round(bbCells * PIXEL_M),
    ha_per_100m_line: totalBar > 0 ? Math.round((rescuedHa / Math.max(0.1, (totalBar * PIXEL_M) / 100.0)) * 100) / 100 : 0,
    by_fuel: byFuel,
  };
}
