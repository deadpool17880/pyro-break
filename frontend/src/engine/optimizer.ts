import {
  OptimizationResult,
  PPOWeightsPayload,
  SectorData,
  SimElementParams,
  TruckSegment,
} from '../types';
import {
  ACTION_BACKBURN,
  ACTION_FIREBREAK,
  ACTION_META,
  ACTION_WETLINE,
  CELL_AREA_HA,
  CELL_COUNT,
  computeCellDeployTime,
  evaluateMetricsFast,
  GRID_SIZE,
  GridBuffers,
  PhysicsElements,
  PIXEL_M,
  simulateFireFast,
  WUI_WEIGHT,
} from './firePhysics';
import { inferMaskablePPO } from './ppoPolicy';

const BASE_TRUCK_CAPACITY = 6.2;

function wrapAngle(a: number): number {
  let x = (a + Math.PI) % (2.0 * Math.PI);
  if (x < 0) x += 2.0 * Math.PI;
  return x - Math.PI;
}

export function extractGridBuffers(sec: SectorData, fuelOverride?: number[] | null): GridBuffers {
  return {
    elev: new Float32Array(sec.elevation_m),
    slope: new Float32Array(sec.slope_deg),
    tpi: new Float32Array(sec.tpi_m),
    dry: new Float32Array(sec.dryness),
    fuel: new Uint8Array(fuelOverride ?? sec.fuel_type),
    rmask: new Uint8Array(sec.road_mask),
    rdist: new Float32Array(sec.road_dist),
  };
}

const _safeMask = new Uint8Array(CELL_COUNT);
const _core = new Uint8Array(CELL_COUNT);
const _extra = new Uint8Array(CELL_COUNT);

function constructBarrierCandidate(
  grid: GridBuffers,
  baseBurnedAt: Float32Array,
  anchorRc: [number, number],
  plumeTh: number,
  tIso: number,
  centerBiasDeg: number,
  leftSpanDeg: number,
  rightSpanDeg: number,
  ridgeSnap: number,
  truckActions: number[],
  baseLeadTimeMin: number,
  truckCapUnits: number
): { barrier: Uint8Array; segments: TruckSegment[] } {
  const { fuel, slope, rdist, tpi, rmask } = grid;

  const counts = [0, 0, 0, 0];
  for (const a of truckActions) counts[a]++;
  let domAct = ACTION_FIREBREAK;
  if (counts[ACTION_WETLINE] >= counts[ACTION_FIREBREAK] && counts[ACTION_WETLINE] >= counts[ACTION_BACKBURN]) {
    domAct = ACTION_WETLINE;
  } else if (counts[ACTION_BACKBURN] > counts[ACTION_FIREBREAK]) {
    domAct = ACTION_BACKBURN;
  }

  _safeMask.fill(0);
  _core.fill(0);
  let coreSumR = 0;
  let coreSumC = 0;
  let coreCount = 0;

  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const idx = r * GRID_SIZE + c;
      const bt = baseBurnedAt[idx];
      const dtReq = computeCellDeployTime(idx, domAct, baseLeadTimeMin, slope, rdist);
      const safe = bt < 0.0 || bt >= dtReq;
      _safeMask[idx] = safe ? 1 : 0;
      if (bt >= 0.0 && (bt <= tIso || !safe)) {
        _core[idx] = 1;
        coreSumR += r;
        coreSumC += c;
        coreCount++;
      }
    }
  }

  if (coreCount === 0) {
    const idx = anchorRc[0] * GRID_SIZE + anchorRc[1];
    _core[idx] = 1;
    coreSumR = anchorRc[0];
    coreSumC = anchorRc[1];
    coreCount = 1;
  }
  const coreR = coreSumR / coreCount;
  const coreC = coreSumC / coreCount;

  if (ridgeSnap > 0.35) {
    _extra.fill(0);
    for (let r = 1; r < GRID_SIZE - 1; r++) {
      for (let c = 1; c < GRID_SIZE - 1; c++) {
        const idx = r * GRID_SIZE + c;
        if (_core[idx] === 0 && fuel[idx] > 0 && _safeMask[idx] === 1) {
          if (
            _core[(r - 1) * GRID_SIZE + c] ||
            _core[(r + 1) * GRID_SIZE + c] ||
            _core[r * GRID_SIZE + (c - 1)] ||
            _core[r * GRID_SIZE + (c + 1)]
          ) {
            if (tpi[idx] < -2.0 && rmask[idx] === 0) {
              const adj = [
                (r - 1) * GRID_SIZE + c,
                (r + 1) * GRID_SIZE + c,
                r * GRID_SIZE + (c - 1),
                r * GRID_SIZE + (c + 1),
              ];
              for (const nidx of adj) {
                if (_core[nidx] === 0 && _safeMask[nidx] === 1 && (tpi[nidx] > 6.0 || rmask[nidx] === 1)) {
                  _extra[idx] = 1;
                  break;
                }
              }
            }
          }
        }
      }
    }
    for (let i = 0; i < CELL_COUNT; i++) {
      if (_extra[i]) _core[i] = 1;
    }
  }

  const centerTh = plumeTh + (centerBiasDeg * Math.PI) / 180.0;
  const leftRad = (leftSpanDeg * Math.PI) / 180.0;
  const rightRad = (rightSpanDeg * Math.PI) / 180.0;

  const candidates: { ang: number; r: number; c: number }[] = [];
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const idx = r * GRID_SIZE + c;
      if (_core[idx] || fuel[idx] === 0) continue;
      const touches =
        (r > 0 && _core[(r - 1) * GRID_SIZE + c]) ||
        (r < GRID_SIZE - 1 && _core[(r + 1) * GRID_SIZE + c]) ||
        (c > 0 && _core[r * GRID_SIZE + (c - 1)]) ||
        (c < GRID_SIZE - 1 && _core[r * GRID_SIZE + (c + 1)]);
      if (!touches) continue;
      const ang = wrapAngle(Math.atan2(r - coreR, c - coreC) - centerTh);
      if (ang >= -leftRad && ang <= rightRad) {
        candidates.push({ ang, r, c });
      }
    }
  }

  candidates.sort((a, b) => a.ang - b.ang);
  const barrier = new Uint8Array(CELL_COUNT);
  const segments: TruckSegment[] = [];
  if (candidates.length === 0) return { barrier, segments };

  const nTrucks = truckActions.length;
  const approxCap = truckActions.map((a) =>
    Math.max(2, Math.round(truckCapUnits / ACTION_META[a].costPerCell))
  );
  const sumCap = Math.max(
    1,
    approxCap.reduce((acc, v) => acc + v, 0)
  );

  let ordered = candidates;
  if (ordered.length > sumCap) {
    let zeroIdx = 0;
    let minAbs = 1e9;
    for (let i = 0; i < ordered.length; i++) {
      const ab = Math.abs(ordered[i].ang);
      if (ab < minAbs) {
        minAbs = ab;
        zeroIdx = i;
      }
    }
    const halfW = (sumCap / 2) | 0;
    const startI = Math.max(0, Math.min(ordered.length - sumCap, zeroIdx - halfW));
    ordered = ordered.slice(startI, startI + sumCap);
  }

  const totalN = ordered.length;
  let cursor = 0;
  for (let tI = 0; tI < nTrucks; tI++) {
    const atype = truckActions[tI];
    const share = approxCap[tI] / sumCap;
    const count = tI < nTrucks - 1 ? Math.round(share * totalN) : totalN - cursor;
    const endIdx = Math.min(totalN, cursor + Math.max(0, count));
    const slice = ordered.slice(cursor, endIdx);
    cursor = endIdx;

    const placed: [number, number][] = [];
    const typeCounts = [0, 0, 0, 0];
    for (const pt of slice) {
      const idx = pt.r * GRID_SIZE + pt.c;
      const bt = baseBurnedAt[idx];
      const dtReq = computeCellDeployTime(idx, atype, baseLeadTimeMin, slope, rdist);
      let effType = atype;
      if (bt >= 0.0 && bt < dtReq) {
        const wDt = computeCellDeployTime(idx, ACTION_WETLINE, baseLeadTimeMin, slope, rdist);
        effType = bt < 0.0 || bt >= wDt ? ACTION_WETLINE : ACTION_FIREBREAK;
      } else if (atype === ACTION_BACKBURN && fuel[idx] === 5) {
        effType = ACTION_FIREBREAK;
      }
      barrier[idx] = effType;
      typeCounts[effType]++;
      placed.push([pt.r, pt.c]);
    }
    if (placed.length > 0) {
      let domT = ACTION_FIREBREAK;
      if (typeCounts[ACTION_WETLINE] >= typeCounts[ACTION_FIREBREAK] && typeCounts[ACTION_WETLINE] >= typeCounts[ACTION_BACKBURN]) {
        domT = ACTION_WETLINE;
      } else if (typeCounts[ACTION_BACKBURN] > typeCounts[ACTION_FIREBREAK]) {
        domT = ACTION_BACKBURN;
      }
      segments.push({
        truck_id: tI + 1,
        action_type: domT,
        action_name: ACTION_META[domT].name,
        cells: placed,
        length_m: Math.round(placed.length * PIXEL_M),
      });
    }
  }

  return { barrier, segments };
}

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296.0;
  };
}

interface CandidateParams {
  tIso: number;
  bias: number;
  leftSpan: number;
  rightSpan: number;
  ridgeSnap: number;
  mix: number[];
}

export function runContainmentOptimization(
  sec: SectorData,
  grid: GridBuffers,
  ignitionPoints: [number, number][],
  params: SimElementParams,
  manualBarrier: Uint8Array | null,
  ppoWeights: PPOWeightsPayload | null,
  stage: 'instant' | 'refined'
): OptimizationResult {
  const t0 = performance.now();
  const anchorRc: [number, number] = ignitionPoints[0] ?? sec.default_ignition;
  const phys: PhysicsElements = {
    windSpeedKmh: params.windSpeedKmh,
    windFromDeg: params.windFromDeg,
    temperatureC: params.temperatureC,
    relHumidityPct: params.relHumidityPct,
    drynessMult: params.drynessMult,
    slopeMult: params.slopeMult,
    spottingMult: params.spottingMult,
  };

  // Counterfactual baseline without AI or manual intervention
  const baseRes = simulateFireFast(
    grid,
    ignitionPoints,
    phys,
    null,
    null,
    params.leadTimeMin,
    true
  );
  const baseBurnedAt = baseRes.burnedAt;

  const ppoPriors = inferMaskablePPO(
    grid,
    baseBurnedAt,
    anchorRc,
    params.windFromDeg,
    params.windSpeedKmh,
    params.relHumidityPct,
    params.leadTimeMin,
    ppoWeights
  );

  // If 0 trucks or manual-only mode, run simulation with ONLY user-drawn barriers
  if (params.nTrucks <= 0 || params.actionMode === 'manual') {
    const combinedBar = new Uint8Array(CELL_COUNT);
    const manCells: [number, number][] = [];
    if (manualBarrier) {
      for (let i = 0; i < CELL_COUNT; i++) {
        if (manualBarrier[i] > 0) {
          combinedBar[i] = manualBarrier[i];
          manCells.push([(i / GRID_SIZE) | 0, i % GRID_SIZE]);
        }
      }
    }
    const simMan = simulateFireFast(
      grid,
      ignitionPoints,
      phys,
      null,
      manualBarrier,
      params.leadTimeMin,
      true
    );
    const metrics = evaluateMetricsFast(grid.fuel, baseBurnedAt, simMan.burnedAt, combinedBar);
    const segs: TruckSegment[] =
      manCells.length > 0
        ? [
            {
              truck_id: 0,
              action_type: ACTION_FIREBREAK,
              action_name: 'Manual Line',
              cells: manCells,
              length_m: Math.round(manCells.length * PIXEL_M),
              manual: true,
            },
          ]
        : [];
    return {
      stage,
      metrics,
      nearest_ridge: manCells.length > 0 ? 'Manual Containment Line' : 'No Dispatch (Baseline)',
      segments: segs,
      barrier_grid: Array.from(combinedBar),
      baseline_burned_at: Array.from(baseBurnedAt, (v) => Math.round(v * 10) / 10),
      contained_burned_at: Array.from(simMan.burnedAt, (v) => Math.round(v * 10) / 10),
      baseline_curve: baseRes.burnCurve,
      contained_curve: simMan.burnCurve,
      ppo_heatmap: Array.from(ppoPriors.heatmap, (v) => Math.round(v * 1000) / 1000),
      ppo_value: Math.round(ppoPriors.valueEstimate * 1000) / 1000,
      strategies_evaluated: 1,
      solve_ms: Math.round((performance.now() - t0) * 10) / 10,
    };
  }

  let sumDr = 0;
  let sumDc = 0;
  let coneCnt = 0;
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const bt = baseBurnedAt[r * GRID_SIZE + c];
      if (bt >= 10.0 && bt <= 120.0) {
        sumDr += r - anchorRc[0];
        sumDc += c - anchorRc[1];
        coneCnt++;
      }
    }
  }
  let plumeTh: number;
  if (coneCnt > 0) {
    plumeTh = Math.atan2(sumDr / coneCnt, sumDc / coneCnt);
  } else {
    const pushRad = (((params.windFromDeg + 180.0) % 360.0) * Math.PI) / 180.0;
    plumeTh = Math.atan2(-Math.cos(pushRad), Math.sin(pushRad));
  }

  const nTrucks = params.nTrucks;
  const truckCapUnits = BASE_TRUCK_CAPACITY * params.budgetMult;
  let mixes: number[][];
  if (params.actionMode === 'firebreak') {
    mixes = [Array(nTrucks).fill(ACTION_FIREBREAK)];
  } else if (params.actionMode === 'wetline') {
    mixes = [Array(nTrucks).fill(ACTION_WETLINE)];
  } else if (params.actionMode === 'backburn') {
    mixes = [Array(nTrucks).fill(ACTION_BACKBURN)];
  } else {
    mixes = [
      Array(nTrucks).fill(ACTION_FIREBREAK),
      Array(nTrucks).fill(ACTION_WETLINE),
      Array.from({ length: nTrucks }, (_, i) => (i === (nTrucks >> 1) ? ACTION_FIREBREAK : ACTION_WETLINE)),
      Array.from({ length: nTrucks }, (_, i) => (i === (nTrucks >> 1) ? ACTION_BACKBURN : ACTION_WETLINE)),
      Array(nTrucks).fill(ACTION_BACKBURN),
    ];
  }

  const scoreCandidate = (barrier: Uint8Array, burnedAt: Float32Array, overrunCount: number): number => {
    let rescuedWui = 0;
    let barCells = 0;
    for (let i = 0; i < CELL_COUNT; i++) {
      if (barrier[i] > 0) barCells++;
      if (baseBurnedAt[i] >= 0.0 && burnedAt[i] < 0.0) {
        rescuedWui += WUI_WEIGHT[grid.fuel[i]];
      }
    }
    return rescuedWui * CELL_AREA_HA - 0.65 * barCells - 1.5 * overrunCount;
  };

  const tIsos =
    stage === 'instant'
      ? [Math.max(30, params.leadTimeMin + 20), params.leadTimeMin + 45, params.leadTimeMin + 80]
      : [Math.max(30, params.leadTimeMin + 15), params.leadTimeMin + 35, params.leadTimeMin + 60, params.leadTimeMin + 90, params.leadTimeMin + 120];
  const spans = stage === 'instant' ? [100, 145, 180] : [80, 115, 148, 180];
  const biases = stage === 'instant' ? [0] : [-16, 0, 16];
  const initialMixes = stage === 'instant' ? mixes.slice(0, 3) : mixes;

  const evalScratch = new Float32Array(CELL_COUNT);
  let bestScore = -1e9;
  let bestBarrier: Uint8Array = new Uint8Array(CELL_COUNT);
  let bestSegs: TruckSegment[] = [];
  let evals = 0;
  const pool: { score: number; params: CandidateParams }[] = [];

  for (const tIso of tIsos) {
    for (const span of spans) {
      for (const bias of biases) {
        for (const mix of initialMixes) {
          const { barrier, segments } = constructBarrierCandidate(
            grid,
            baseBurnedAt,
            anchorRc,
            plumeTh,
            tIso,
            bias,
            span,
            span,
            0.35,
            mix,
            params.leadTimeMin,
            truckCapUnits
          );
          if (segments.length === 0) continue;
          const sim = simulateFireFast(
            grid,
            ignitionPoints,
            phys,
            barrier,
            manualBarrier,
            params.leadTimeMin,
            false,
            evalScratch
          );
          evals++;
          const sc = scoreCandidate(barrier, sim.burnedAt, sim.overrunCount);
          const cp: CandidateParams = {
            tIso,
            bias,
            leftSpan: span,
            rightSpan: span,
            ridgeSnap: 0.35,
            mix,
          };
          pool.push({ score: sc, params: cp });
          if (sc > bestScore) {
            bestScore = sc;
            bestBarrier = barrier;
            bestSegs = segments;
          }
        }
      }
    }
  }

  if (stage === 'refined' && pool.length > 0) {
    const rng = createRng(
      Math.round(anchorRc[0] * 1000 + anchorRc[1] * 37 + params.windSpeedKmh * 13 + params.windFromDeg)
    );
    pool.sort((a, b) => b.score - a.score);
    let elites = pool.slice(0, 8).map((p) => p.params);

    for (let gen = 0; gen < 3; gen++) {
      const nextPool: { score: number; params: CandidateParams }[] = [];
      for (const parent of elites) {
        for (let m = 0; m < 10; m++) {
          const nt = Math.max(30.0, parent.tIso + (rng() * 22.0 - 10.0));
          const nb = Math.max(-45.0, Math.min(45.0, parent.bias + (rng() * 32.0 - 16.0)));
          const nls = Math.max(45.0, Math.min(180.0, parent.leftSpan + (rng() * 50.0 - 25.0)));
          const nrs = Math.max(45.0, Math.min(180.0, parent.rightSpan + (rng() * 50.0 - 25.0)));
          const nrsnap = Math.max(0.0, Math.min(1.0, parent.ridgeSnap + (rng() * 0.6 - 0.25)));
          const nmix =
            params.actionMode === 'auto' && rng() < 0.4
              ? mixes[Math.floor(rng() * mixes.length)]
              : parent.mix;

          const { barrier, segments } = constructBarrierCandidate(
            grid,
            baseBurnedAt,
            anchorRc,
            plumeTh,
            nt,
            nb,
            nls,
            nrs,
            nrsnap,
            nmix,
            params.leadTimeMin,
            truckCapUnits
          );
          if (segments.length === 0) continue;
          const sim = simulateFireFast(
            grid,
            ignitionPoints,
            phys,
            barrier,
            manualBarrier,
            params.leadTimeMin,
            false,
            evalScratch
          );
          evals++;
          const sc = scoreCandidate(barrier, sim.burnedAt, sim.overrunCount);
          const cp: CandidateParams = {
            tIso: nt,
            bias: nb,
            leftSpan: nls,
            rightSpan: nrs,
            ridgeSnap: nrsnap,
            mix: nmix,
          };
          nextPool.push({ score: sc, params: cp });
          if (sc > bestScore) {
            bestScore = sc;
            bestBarrier = barrier;
            bestSegs = segments;
          }
        }
      }
      if (nextPool.length > 0) {
        nextPool.sort((a, b) => b.score - a.score);
        elites = nextPool.slice(0, 8).map((p) => p.params);
      }
    }
  }

  const finalSim = simulateFireFast(
    grid,
    ignitionPoints,
    phys,
    bestBarrier,
    manualBarrier,
    params.leadTimeMin,
    true
  );

  // Merge manual barrier with AI barrier for total containment metrics
  const combinedBar = new Uint8Array(bestBarrier);
  if (manualBarrier) {
    for (let i = 0; i < CELL_COUNT; i++) {
      if (manualBarrier[i] > 0) combinedBar[i] = manualBarrier[i];
    }
  }

  const metrics = evaluateMetricsFast(grid.fuel, baseBurnedAt, finalSim.burnedAt, combinedBar);

  let sumR = 0;
  let sumC = 0;
  let barCnt = 0;
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      if (bestBarrier[r * GRID_SIZE + c] > 0) {
        sumR += r;
        sumC += c;
        barCnt++;
      }
    }
  }
  let nearestRidge = 'Forward Ridge';
  if (barCnt > 0 && sec.ridges.length > 0) {
    const mr = sumR / barCnt;
    const mc = sumC / barCnt;
    let bestD = 1e9;
    for (const rg of sec.ridges) {
      const d = Math.hypot(rg.row - mr, rg.col - mc);
      if (d < bestD) {
        bestD = d;
        nearestRidge = rg.label;
      }
    }
  }

  return {
    stage,
    metrics,
    nearest_ridge: nearestRidge,
    segments: bestSegs,
    barrier_grid: Array.from(combinedBar),
    baseline_burned_at: Array.from(baseBurnedAt, (v) => Math.round(v * 10) / 10),
    contained_burned_at: Array.from(finalSim.burnedAt, (v) => Math.round(v * 10) / 10),
    baseline_curve: baseRes.burnCurve,
    contained_curve: finalSim.burnCurve,
    ppo_heatmap: Array.from(ppoPriors.heatmap, (v) => Math.round(v * 1000) / 1000),
    ppo_value: Math.round(ppoPriors.valueEstimate * 1000) / 1000,
    strategies_evaluated: evals,
    solve_ms: Math.round((performance.now() - t0) * 10) / 10,
  };
}
