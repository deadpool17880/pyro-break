import {
  BackburnEscapeEvent,
  BurnCurvePoint,
  CrewSnapshot,
  DispatchRationaleItem,
  MissionBenchmarkResult,
  MissionStrategyId,
  MissionStrategyResult,
  MonteCarloBand,
  SectorData,
  SimElementParams,
  SpotFireEvent,
} from '../types';
import { CELL_AREA_HA, CELL_COUNT, DT_MIN, GRID_SIZE, MAX_STEPS, PIXEL_M } from './firePhysics';

const STATE_UNBURNED = 0;
const STATE_BURNING = 1;
const STATE_BURNED = 2;
const STATE_FIREBREAK = 3;
const STATE_WETLINE = 4;
const STATE_BACKBURN = 5;

const INV_SQRT2 = 1.0 / Math.SQRT2;
const NEIGHBORS_8: [number, number, number, number, number][] = [
  [-1, 0, 1.0, -1.0, 0.0],
  [1, 0, 1.0, 1.0, 0.0],
  [0, -1, 1.0, 0.0, -1.0],
  [0, 1, 1.0, 0.0, 1.0],
  [-1, -1, Math.SQRT2, -INV_SQRT2, -INV_SQRT2],
  [-1, 1, Math.SQRT2, -INV_SQRT2, INV_SQRT2],
  [1, -1, Math.SQRT2, INV_SQRT2, -INV_SQRT2],
  [1, 1, Math.SQRT2, INV_SQRT2, INV_SQRT2],
];

const FUEL_LOAD_LOOKUP = [0.0, 0.38, 0.72, 0.96, 0.84, 0.42];

function windDirVec(windFromDeg: number): [number, number] {
  const rad = (((windFromDeg + 180.0) % 360.0) * Math.PI) / 180.0;
  return [-Math.cos(rad), Math.sin(rad)];
}

/* Deterministic Mulberry32 PRNG for reproducible Common Random Numbers */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
  };
}

interface MissionBuffers {
  elev: Float32Array;
  slope: Float32Array;
  tpi: Float32Array;
  fuelLoad: Float32Array;
  baseMoisture: Float32Array;
  barrierMask: Uint8Array;
  roadMask: Uint8Array;
  roadCost: Float32Array;
  priorityMask: Uint8Array;
}

function buildMissionBuffers(
  sec: SectorData,
  fuelOverride: number[] | null,
  manualBarrier: Uint8Array | null,
  drynessMult: number
): MissionBuffers {
  const elev = new Float32Array(sec.elevation_m);
  const slope = new Float32Array(sec.slope_deg);
  const tpi = new Float32Array(sec.tpi_m);
  const roadMask = new Uint8Array(sec.road_mask);
  const roadCost =
    sec.road_cost?.length === CELL_COUNT ? new Float32Array(sec.road_cost) : new Float32Array(CELL_COUNT);
  if (!sec.road_cost || sec.road_cost.length !== CELL_COUNT) {
    for (let i = 0; i < CELL_COUNT; i++) roadCost[i] = roadMask[i] > 0 ? 1.0 : 2.0;
  }
  const priorityMask = new Uint8Array(sec.priority_mask?.length === CELL_COUNT ? sec.priority_mask : sec.settlement_mask);
  const barrierMask = new Uint8Array(CELL_COUNT);
  const fuelLoad = new Float32Array(CELL_COUNT);
  const baseMoisture = new Float32Array(CELL_COUNT);

  const fSrc = fuelOverride ?? sec.fuel_type;
  const flSrc = sec.fuel_load;
  const mSrc = sec.moisture;
  const bSrc = sec.barrier_mask;

  for (let i = 0; i < CELL_COUNT; i++) {
    const fVal = fSrc[i];
    const overridden = fuelOverride !== null && fuelOverride[i] !== sec.fuel_type[i];
    const isManBar = manualBarrier !== null && manualBarrier[i] > 0;
    const isNatBar = bSrc?.length === CELL_COUNT ? bSrc[i] > 0 : sec.fuel_type[i] === 0;
    const isBar = (overridden ? fVal === 0 : isNatBar) || isManBar;
    barrierMask[i] = isBar ? 1 : 0;

    let fl = flSrc?.length === CELL_COUNT && !overridden ? flSrc[i] : FUEL_LOAD_LOOKUP[fVal] ?? 0.5;
    fl = Math.min(1.0, Math.max(0.0, fl * (0.85 + 0.15 * drynessMult)));
    fuelLoad[i] = isBar ? 0.0 : fl;

    let mo = mSrc?.length === CELL_COUNT && !overridden ? mSrc[i] : Math.max(0.08, Math.min(0.92, 1.0 - 0.72 * sec.dryness[i]));
    if (overridden && fVal === 1) mo = Math.min(0.92, mo + 0.14);
    mo = Math.max(0.06, Math.min(0.92, mo / Math.max(0.5, drynessMult)));
    baseMoisture[i] = isBar ? 0.95 : mo;
  }

  return { elev, slope, tpi, fuelLoad, baseMoisture, barrierMask, roadMask, roadCost, priorityMask };
}

function computeRiskArray(buf: MissionBuffers, windSpeedKmh: number, rhPct: number): Float32Array {
  const windMs = Math.max(0, windSpeedKmh / 3.6);
  const rhDelta = (rhPct - 40.0) * 0.0028;
  const risk = new Float32Array(CELL_COUNT);
  for (let i = 0; i < CELL_COUNT; i++) {
    if (buf.barrierMask[i] > 0) {
      risk[i] = 0;
      continue;
    }
    const mo = Math.max(0.05, Math.min(0.92, buf.baseMoisture[i] + rhDelta));
    const s =
      0.4 * buf.fuelLoad[i] +
      0.3 * (1.0 - mo) +
      0.2 * Math.min(1.0, buf.slope[i] / 45.0) +
      0.1 * Math.min(1.0, windMs / 15.0);
    risk[i] = Math.max(0, Math.min(1, s));
  }
  return risk;
}

function findHubAnchor(ignRc: [number, number], buf: MissionBuffers): [number, number] {
  const [ir, ic] = ignRc;
  let intFarDist = 1e9;
  let intFarPt: [number, number] | null = null;
  let intAnyDist = 1e9;
  let intAnyPt: [number, number] | null = null;
  let anyDist = 1e9;
  let anyPt: [number, number] | null = null;
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const idx = r * GRID_SIZE + c;
      if (buf.roadMask[idx] === 0 || buf.barrierMask[idx] > 0) continue;
      const d = Math.hypot(r - ir, c - ic);
      const isInt = r >= 5 && r <= GRID_SIZE - 6 && c >= 5 && c <= GRID_SIZE - 6;
      if (isInt) {
        if (d >= 7.0 && d <= 24.0 && d < intFarDist) {
          intFarDist = d;
          intFarPt = [r, c];
        }
        if (d < intAnyDist) {
          intAnyDist = d;
          intAnyPt = [r, c];
        }
      }
      if (d < anyDist) {
        anyDist = d;
        anyPt = [r, c];
      }
    }
  }
  return (
    intFarPt ??
    intAnyPt ??
    anyPt ?? [
      Math.max(5, Math.min(GRID_SIZE - 6, ir + 10)),
      Math.max(5, Math.min(GRID_SIZE - 6, ic - 10)),
    ]
  );
}

function findRidgePrestage(
  ignRc: [number, number],
  buf: MissionBuffers,
  risk: Float32Array,
  windFromDeg: number
): [number, number] {
  const [ir, ic] = ignRc;
  const [wdr, wdc] = windDirVec(windFromDeg);
  let bestPt: [number, number] = [
    Math.max(2, Math.min(GRID_SIZE - 3, Math.round(ir + wdr * 8))),
    Math.max(2, Math.min(GRID_SIZE - 3, Math.round(ic + wdc * 8))),
  ];
  let bestSc = -1e9;
  for (let r = 3; r < GRID_SIZE - 3; r++) {
    for (let c = 3; c < GRID_SIZE - 3; c++) {
      const idx = r * GRID_SIZE + c;
      if (buf.barrierMask[idx] > 0) continue;
      const dr = r - ir;
      const dc = c - ic;
      const dist = Math.hypot(dr, dc);
      if (dist < 4.5 || dist > 13.0) continue;
      const align = (dr * wdr + dc * wdc) / dist;
      if (align < 0.55) continue;
      const sc =
        align * 2.2 +
        risk[idx] * 1.6 +
        Math.max(0, buf.tpi[idx] / 25.0) * 0.9 -
        Math.abs(dist - 6.5) * 0.12;
      if (sc > bestSc) {
        bestSc = sc;
        bestPt = [r, c];
      }
    }
  }
  return bestPt;
}

function fogCenterForStep(
  step: number,
  ignRc: [number, number],
  windFromDeg: number
): { step: number; cr: number; cc: number; rx: number; ry: number } {
  const [wdr, wdc] = windDirVec(windFromDeg);
  const drift = 0.22 * step;
  const cr = Math.max(8, Math.min(GRID_SIZE - 9, ignRc[0] + wdr * (3.5 + drift)));
  const cc = Math.max(8, Math.min(GRID_SIZE - 9, ignRc[1] + wdc * (3.5 + drift)));
  return { step, cr, cc, rx: 16.5, ry: 14.0 };
}

function anchorBonus(r: number, c: number, buf: MissionBuffers, state: Uint8Array): number {
  for (let i = 0; i < 8; i++) {
    const nr = r + NEIGHBORS_8[i][0];
    const nc = c + NEIGHBORS_8[i][1];
    if (nr >= 0 && nr < GRID_SIZE && nc >= 0 && nc < GRID_SIZE) {
      const nidx = nr * GRID_SIZE + nc;
      if (buf.barrierMask[nidx] > 0 || state[nidx] >= STATE_FIREBREAK) return 0.65;
    }
  }
  return 0.0;
}

interface CRNBundle {
  ign: Float32Array;
  spot: Float32Array;
  hop: Uint8Array;
  bb: Float32Array;
}

function buildCRN(seed: number): CRNBundle {
  const rng = mulberry32(seed);
  const total = (MAX_STEPS + 1) * CELL_COUNT;
  const ign = new Float32Array(total * 8);
  const spot = new Float32Array(total);
  const hop = new Uint8Array(total);
  const bb = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    spot[i] = rng();
    hop[i] = 1 + ((rng() * 3) | 0);
    bb[i] = rng();
    const base = i * 8;
    for (let k = 0; k < 8; k++) ign[base + k] = rng();
  }
  return { ign, spot, hop, bb };
}

function runStrategy(
  buf: MissionBuffers,
  strategy: MissionStrategyId,
  seed: number,
  crn: CRNBundle,
  ignitionPoints: [number, number][],
  params: SimElementParams,
  crew2Prestage: boolean,
  recordTrace: boolean,
  hubRc: [number, number],
  ridgeRc: [number, number],
  riskScore: Float32Array
): MissionStrategyResult {
  const primIgn: [number, number] = ignitionPoints[0] ?? [32, 32];
  const [ir, ic] = primIgn;
  const rhDelta = (params.relHumidityPct - 40.0) * 0.0028;

  const state = new Uint8Array(CELL_COUNT);
  const burnedAt = new Float32Array(CELL_COUNT);
  const barrierAt = new Float32Array(CELL_COUNT);
  const barrierType = new Uint8Array(CELL_COUNT);
  const burnAge = new Int16Array(CELL_COUNT);
  burnedAt.fill(-1.0);
  barrierAt.fill(-1.0);

  const [initWdr, initWdc] = windDirVec(params.windFromDeg);
  for (const [sr, sc] of ignitionPoints) {
    const rr = Math.max(0, Math.min(GRID_SIZE - 1, sr | 0));
    const cc = Math.max(0, Math.min(GRID_SIZE - 1, sc | 0));
    const idx = rr * GRID_SIZE + cc;
    state[idx] = STATE_BURNING;
    burnedAt[idx] = 0.0;
    for (let k = 0; k < 8; k++) {
      const [dr, dc, , udr, udc] = NEIGHBORS_8[k];
      if (udr * initWdr + udc * initWdc >= 0.0) {
        const nr = rr + dr;
        const nc = cc + dc;
        if (nr >= 0 && nr < GRID_SIZE && nc >= 0 && nc < GRID_SIZE) {
          const nidx = nr * GRID_SIZE + nc;
          if (buf.barrierMask[nidx] === 0) {
            state[nidx] = STATE_BURNING;
            burnedAt[nidx] = 0.0;
          }
        }
      }
    }
  }

  const activeN = strategy === 'none' ? 0 : Math.max(0, Math.min(6, params.nTrucks | 0));
  const crewCap = Math.max(2, params.crewCapacity | 0);
  const crews: CrewSnapshot[] = [];
  for (let i = 0; i < activeN; i++) {
    const prestaged = strategy === 'pyro_break' && crew2Prestage && i === 1;
    const [sr, sc] = prestaged ? ridgeRc : hubRc;
    crews.push({
      id: i + 1,
      r: sr,
      c: sc,
      cargo: crewCap,
      capacity: crewCap,
      cooldown: 0,
      refill_timer: 0,
      status: prestaged ? 'pre_staged' : 'idle',
      target_rc: [sr, sc],
      travel_m: 0,
      actions: 0,
      refills: 0,
      prestaged,
    });
  }

  let spotFires = 0;
  let backburnEscapes = 0;
  let fbCells = 0;
  let wlCells = 0;
  let bbCells = 0;
  let containmentMin: number | null = null;
  const spotEvents: SpotFireEvent[] = [];
  const bbEvents: BackburnEscapeEvent[] = [];
  const curve: BurnCurvePoint[] = [];
  const crewTrace: { step: number; minute: number; crews: CrewSnapshot[] }[] = [];
  const rationaleLog: DispatchRationaleItem[] = [];

  let initBurned = 0;
  for (let i = 0; i < CELL_COUNT; i++) if (burnedAt[i] >= 0) initBurned++;
  curve.push({ minute: 0, burned_ha: initBurned * CELL_AREA_HA });

  const fogArr = new Uint8Array(CELL_COUNT);
  const visArr = new Uint8Array(CELL_COUNT);

  for (let step = 1; step <= MAX_STEPS; step++) {
    const tMin = step * DT_MIN;
    const shifted = params.windShiftStep > 0 && step >= params.windShiftStep;
    const curWdeg = shifted ? (params.windFromDeg + params.windVeerDeg) % 360.0 : params.windFromDeg;
    const [wdr, wdc] = windDirVec(curWdeg);
    const windMs = Math.max(0.0, params.windSpeedKmh / 3.6);
    const curRh = shifted ? Math.max(10.0, params.relHumidityPct - params.moistureDrop * 100.0) : params.relHumidityPct;
    const moistureShift = shifted ? params.moistureDrop : 0.0;

    // Visibility & fog bank
    if (params.fogOcclusion) {
      const fc = fogCenterForStep(step, primIgn, curWdeg);
      for (let r = 0; r < GRID_SIZE; r++) {
        const dy = (r - fc.cr) / fc.ry;
        const dy2 = dy * dy;
        for (let c = 0; c < GRID_SIZE; c++) {
          const dx = (c - fc.cc) / fc.rx;
          const inFog = dy2 + dx * dx <= 1.0;
          const idx = r * GRID_SIZE + c;
          fogArr[idx] = inFog ? 1 : 0;
          visArr[idx] = inFog ? 0 : 1;
        }
      }
      for (const crw of crews) {
        for (let dr = -2; dr <= 2; dr++) {
          const rr = crw.r + dr;
          if (rr < 0 || rr >= GRID_SIZE) continue;
          for (let dc = -2; dc <= 2; dc++) {
            const cc = crw.c + dc;
            if (cc < 0 || cc >= GRID_SIZE || dr * dr + dc * dc > 4) continue;
            visArr[rr * GRID_SIZE + cc] = 1;
          }
        }
      }
    } else {
      fogArr.fill(0);
      visArr.fill(1);
    }

    // Collect burning cells
    const burningIdx: number[] = [];
    for (let i = 0; i < CELL_COUNT; i++) if (state[i] === STATE_BURNING) burningIdx.push(i);

    const stepCrews: CrewSnapshot[] = [];
    const reserved: [number, number][] = [];

    for (const crw of crews) {
      const selfIdx = crw.r * GRID_SIZE + crw.c;
      if (crw.refill_timer > 0) {
        crw.refill_timer--;
        crw.status = 'refilling';
        if (crw.refill_timer === 0) {
          crw.cargo = crw.capacity;
          crw.refills++;
          crw.status = 'rotating';
        }
        if (recordTrace) {
          rationaleLog.push({
            step,
            minute: tMin,
            crew_id: crw.id,
            target_rc: [crw.r, crw.c],
            risk_score: Math.round(riskScore[selfIdx] * 100) / 100,
            slope_deg: Math.round(buf.slope[selfIdx] * 10) / 10,
            priority_flag: buf.priorityMask[selfIdx] > 0,
            fog_prior: false,
            action: 'refill',
            status: crw.status,
            reason: `Hub refill/rotation at [${hubRc[0]}, ${hubRc[1]}] (${crw.cargo}/${crw.capacity})`,
          });
          stepCrews.push({ ...crw, target_rc: [...crw.target_rc] as [number, number] });
        }
        continue;
      }

      if (crw.cargo <= 0) {
        const dr = hubRc[0] - crw.r;
        const dc = hubRc[1] - crw.c;
        const dist = Math.hypot(dr, dc);
        const spd = buf.roadCost[selfIdx] <= 1.2 ? 3.6 : 2.0;
        if (dist <= spd) {
          crw.travel_m += dist * PIXEL_M;
          crw.r = hubRc[0];
          crw.c = hubRc[1];
          crw.refill_timer = 1;
          crw.status = 'refilling';
        } else {
          const nr = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(crw.r + (dr / dist) * spd)));
          const nc = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(crw.c + (dc / dist) * spd)));
          crw.travel_m += Math.hypot(nr - crw.r, nc - crw.c) * PIXEL_M;
          crw.r = nr;
          crw.c = nc;
          crw.status = 'returning';
        }
        crw.target_rc = [hubRc[0], hubRc[1]];
        if (recordTrace) {
          const hIdx = hubRc[0] * GRID_SIZE + hubRc[1];
          rationaleLog.push({
            step,
            minute: tMin,
            crew_id: crw.id,
            target_rc: [hubRc[0], hubRc[1]],
            risk_score: Math.round(riskScore[hIdx] * 100) / 100,
            slope_deg: Math.round(buf.slope[hIdx] * 10) / 10,
            priority_flag: buf.priorityMask[hIdx] > 0,
            fog_prior: false,
            action: 'return_hub',
            status: crw.status,
            reason: 'Capacity depleted — returning to road hub for refill',
          });
          stepCrews.push({ ...crw, target_rc: [...crw.target_rc] as [number, number] });
        }
        continue;
      }

      if (crw.cooldown > 0) {
        crw.cooldown--;
        crw.status = 'cooldown';
        if (recordTrace) {
          rationaleLog.push({
            step,
            minute: tMin,
            crew_id: crw.id,
            target_rc: [...crw.target_rc] as [number, number],
            risk_score: Math.round(riskScore[selfIdx] * 100) / 100,
            slope_deg: Math.round(buf.slope[selfIdx] * 10) / 10,
            priority_flag: buf.priorityMask[selfIdx] > 0,
            fog_prior: false,
            action: 'cooldown',
            status: 'cooldown',
            reason: 'Post-suppression line inspection & cooldown timer',
          });
          stepCrews.push({ ...crw, target_rc: [...crw.target_rc] as [number, number] });
        }
        continue;
      }

      let targetRc: [number, number] | null = null;
      let fogPrior = false;
      let actionKind: 'firebreak' | 'wetline' | 'backburn' = 'firebreak';
      let reason = '';

      if (strategy === 'naive') {
        let bestSc = 1e9;
        for (const bIdx of burningIdx) {
          if (visArr[bIdx] === 0) continue;
          const br = (bIdx / GRID_SIZE) | 0;
          const bc = bIdx - br * GRID_SIZE;
          let dupPen = 0;
          for (const [rr, cc] of reserved) if (Math.hypot(br - rr, bc - cc) < 2.2) dupPen = 5.5;
          const d = Math.hypot(br - crw.r, bc - crw.c) + dupPen;
          if (d < bestSc) {
            bestSc = d;
            targetRc = [br, bc];
          }
        }
        if (targetRc) {
          reserved.push(targetRc);
          actionKind = 'wetline';
          reason = 'Direct attack on nearest visible flame cell';
        } else {
          crw.status = params.fogOcclusion ? 'blinded_fog' : 'patrol';
          if (recordTrace) {
            rationaleLog.push({
              step,
              minute: tMin,
              crew_id: crw.id,
              target_rc: [...crw.target_rc] as [number, number],
              risk_score: Math.round(riskScore[selfIdx] * 100) / 100,
              slope_deg: Math.round(buf.slope[selfIdx] * 10) / 10,
              priority_flag: false,
              fog_prior: false,
              action: 'hold',
              status: crw.status,
              reason: 'No unoccluded fire visible under fog bank',
            });
            stepCrews.push({ ...crw, target_rc: [...crw.target_rc] as [number, number] });
          }
          continue;
        }
      } else {
        let visBurnCount = 0;
        let bestSc = -1e9;
        const seen = new Uint8Array(CELL_COUNT);
        for (const bIdx of burningIdx) {
          if (visArr[bIdx] === 0) continue;
          visBurnCount++;
          const br = (bIdx / GRID_SIZE) | 0;
          const bc = bIdx - br * GRID_SIZE;
          for (let k = 0; k < 8; k++) {
            const nr = br + NEIGHBORS_8[k][0];
            const nc = bc + NEIGHBORS_8[k][1];
            if (nr < 0 || nr >= GRID_SIZE || nc < 0 || nc >= GRID_SIZE) continue;
            const nidx = nr * GRID_SIZE + nc;
            if (seen[nidx] || (state[nidx] !== STATE_UNBURNED && state[nidx] !== STATE_BURNING) || buf.barrierMask[nidx] > 0) continue;
            seen[nidx] = 1;
            const dist = Math.hypot(nr - crw.r, nc - crw.c);
            const rDist = Math.hypot(nr - ir, nc - ic) + 1e-4;
            const align = ((nr - ir) * wdr + (nc - ic) * wdc) / rDist;
            const isBurning = state[nidx] === STATE_BURNING ? 1.5 : 0.4;
            let dupPen = 0;
            for (const [rr, cc] of reserved) if (Math.hypot(nr - rr, nc - cc) < 2.5) dupPen = 6.5;
            const sc =
              riskScore[nidx] * 2.3 +
              Math.max(0, buf.slope[nidx] / 45.0) * 0.7 +
              Math.max(0, align) * 2.4 +
              isBurning +
              anchorBonus(nr, nc, buf, state) +
              (buf.priorityMask[nidx] > 0 ? 1.15 : 0) -
              dist * 0.11 -
              dupPen;
            if (sc > bestSc) {
              bestSc = sc;
              targetRc = [nr, nc];
            }
          }
        }
        if (visBurnCount === 0) {
          fogPrior = true;
          const projR = Math.max(2, Math.min(GRID_SIZE - 3, ir + wdr * Math.min(14.0, 2.0 + step * 0.45)));
          const projC = Math.max(2, Math.min(GRID_SIZE - 3, ic + wdc * Math.min(14.0, 2.0 + step * 0.45)));
          const r0 = Math.max(1, (projR | 0) - 7);
          const r1 = Math.min(GRID_SIZE - 1, (projR | 0) + 8);
          const c0 = Math.max(1, (projC | 0) - 7);
          const c1 = Math.min(GRID_SIZE - 1, (projC | 0) + 8);
          for (let r = r0; r < r1; r++) {
            for (let c = c0; c < c1; c++) {
              const idx = r * GRID_SIZE + c;
              if (state[idx] !== STATE_UNBURNED || buf.barrierMask[idx] > 0) continue;
              const dist = Math.hypot(r - crw.r, c - crw.c);
              let dupPen = 0;
              for (const [rr, cc] of reserved) if (Math.hypot(r - rr, c - cc) < 3.2) dupPen = 12.0;
              const sc =
                riskScore[idx] * 2.2 +
                anchorBonus(r, c, buf, state) +
                (buf.priorityMask[idx] > 0 ? 1.4 : 0) -
                Math.hypot(r - projR, c - projC) * 0.22 -
                dist * 0.04 -
                dupPen;
              if (sc > bestSc) {
                bestSc = sc;
                targetRc = [r, c];
              }
            }
          }
        }
        if (targetRc) {
          reserved.push(targetRc);
          const [tr, tc] = targetRc;
          const tIdx = tr * GRID_SIZE + tc;
          const hasAnchor = anchorBonus(tr, tc, buf, state) > 0;
          const tAlign = ((tr - ir) * wdr + (tc - ic) * wdc) / (Math.hypot(tr - ir, tc - ic) + 1e-4);
          if (
            !fogPrior &&
            params.enableBackburn &&
            buf.priorityMask[tIdx] === 0 &&
            buf.tpi[tIdx] > 7.5 &&
            tAlign > 0.35 &&
            buf.roadCost[tIdx] > 1.2 &&
            params.windSpeedKmh >= 20.0 &&
            params.windSpeedKmh <= 42.0 &&
            buf.slope[tIdx] < 24.0
          ) {
            actionKind = 'backburn';
          } else if (buf.roadCost[tIdx] <= 1.2) {
            actionKind = 'wetline';
          } else {
            actionKind = 'firebreak';
          }
          reason = `${fogPrior ? 'Fog-prior physics intercept' : 'Head-fire intercept'}${hasAnchor ? ' · anchored' : ''}${
            buf.priorityMask[tIdx] > 0 ? ' · WUI priority' : ''
          }`;
        }
      }

      if (!targetRc) {
        crw.status = 'standby';
        if (recordTrace) stepCrews.push({ ...crw, target_rc: [...crw.target_rc] as [number, number] });
        continue;
      }

      const [tr, tc] = targetRc;
      crw.target_rc = [tr, tc];
      const dr = tr - crw.r;
      const dc = tc - crw.c;
      const dist = Math.hypot(dr, dc);
      const spd = buf.roadCost[selfIdx] <= 1.2 ? 3.6 : 2.0;

      if (dist <= spd) {
        crw.travel_m += dist * PIXEL_M;
        crw.r = tr;
        crw.c = tc;
        const pdr = Math.round(-wdc);
        const pdc = Math.round(wdr);
        const segOffsets: [number, number][] =
          strategy === 'naive'
            ? [[0, 0]]
            : [
                [0, 0],
                [pdr, pdc],
                [-pdr, -pdc],
              ];
        let placedAny = false;
        for (let segI = 0; segI < segOffsets.length; segI++) {
          const [odr, odc] = segOffsets[segI];
          const pr = Math.max(0, Math.min(GRID_SIZE - 1, tr + odr));
          const pc = Math.max(0, Math.min(GRID_SIZE - 1, tc + odc));
          const pidx = pr * GRID_SIZE + pc;
          if ((state[pidx] !== STATE_UNBURNED && state[pidx] !== STATE_BURNING) || buf.barrierMask[pidx] > 0) continue;
          placedAny = true;
          if (actionKind === 'backburn') {
            state[pidx] = STATE_BACKBURN;
            barrierAt[pidx] = tMin;
            barrierType[pidx] = 3;
            bbCells++;
            if (segI === 0) {
              const escP =
                0.02 +
                (params.windSpeedKmh >= 30 ? 0.04 : 0) +
                (curRh < 35 ? 0.04 : 0) +
                (buf.slope[pidx] >= 18 ? 0.04 : 0);
              if (crn.bb[step * CELL_COUNT + pidx] < escP) {
                for (let ek = 0; ek < 4; ek++) {
                  const nr = pr + NEIGHBORS_8[ek][0];
                  const nc = pc + NEIGHBORS_8[ek][1];
                  if (nr >= 0 && nr < GRID_SIZE && nc >= 0 && nc < GRID_SIZE) {
                    const nidx = nr * GRID_SIZE + nc;
                    if (state[nidx] === STATE_UNBURNED && buf.barrierMask[nidx] === 0) {
                      state[nidx] = STATE_BURNING;
                      burnedAt[nidx] = tMin;
                      backburnEscapes++;
                      if (bbEvents.length < 40) {
                        bbEvents.push({ step, minute: tMin, rc: [nr, nc], crew_id: crw.id, reason: 'controlled_burnout_breach' });
                      }
                      break;
                    }
                  }
                }
              }
            }
          } else if (actionKind === 'wetline') {
            state[pidx] = STATE_WETLINE;
            barrierAt[pidx] = tMin;
            barrierType[pidx] = 2;
            wlCells++;
          } else {
            state[pidx] = STATE_FIREBREAK;
            barrierAt[pidx] = tMin;
            barrierType[pidx] = 1;
            fbCells++;
          }
        }
        if (placedAny) {
          crw.cargo--;
          crw.actions++;
          const tIdx = tr * GRID_SIZE + tc;
          crw.cooldown =
            strategy === 'naive'
              ? buf.fuelLoad[tIdx] >= 0.72
                ? 1
                : 0
              : actionKind === 'backburn' || (actionKind === 'firebreak' && buf.slope[tIdx] >= 28)
              ? 1
              : 0;
          crw.status = 'suppressing';
        } else {
          crw.status = 'moving';
        }
      } else {
        const nr = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(crw.r + (dr / dist) * spd)));
        const nc = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(crw.c + (dc / dist) * spd)));
        crw.travel_m += Math.hypot(nr - crw.r, nc - crw.c) * PIXEL_M;
        crw.r = nr;
        crw.c = nc;
        crw.status = 'moving';
      }

      if (recordTrace) {
        const tIdx = tr * GRID_SIZE + tc;
        rationaleLog.push({
          step,
          minute: tMin,
          crew_id: crw.id,
          target_rc: [tr, tc],
          risk_score: Math.round(riskScore[tIdx] * 100) / 100,
          slope_deg: Math.round(buf.slope[tIdx] * 10) / 10,
          priority_flag: buf.priorityMask[tIdx] > 0,
          fog_prior: fogPrior,
          action: actionKind,
          status: crw.status,
          reason,
        });
        stepCrews.push({ ...crw, target_rc: [...crw.target_rc] as [number, number] });
      }
    }

    // 2) Fire spread CA + 1–3 cell downwind ember spotting
    const newIgn: number[] = [];
    for (let i = 0; i < CELL_COUNT; i++) {
      if (state[i] !== STATE_BURNING) continue;
      burnAge[i]++;
      if (burnAge[i] >= 3) state[i] = STATE_BURNED;
      const r = (i / GRID_SIZE) | 0;
      const c = i - r * GRID_SIZE;
      const srcElev = buf.elev[i];
      const crnBase = (step * CELL_COUNT + i) * 8;

      for (let ni = 0; ni < 8; ni++) {
        const [dr, dc, distMult, udr, udc] = NEIGHBORS_8[ni];
        const nr = r + dr;
        const nc = c + dc;
        if (nr < 0 || nr >= GRID_SIZE || nc < 0 || nc >= GRID_SIZE) continue;
        const nidx = nr * GRID_SIZE + nc;
        if (state[nidx] !== STATE_UNBURNED || buf.barrierMask[nidx] > 0) continue;

        const align = udr * wdr + udc * wdc;
        const phiWind =
          align >= 0
            ? 1.0 + 0.14 * Math.pow(windMs, 1.3) * Math.pow(align, 1.2)
            : Math.max(0.14, 1.0 + 0.72 * align);
        const dz = (buf.elev[nidx] - srcElev) * params.slopeMult;
        const slopeTan = dz / (PIXEL_M * distMult);
        const phiSlope =
          slopeTan >= 0
            ? Math.min(3.2, 1.0 + 2.1 * slopeTan + 1.6 * slopeTan * slopeTan)
            : Math.max(0.5, 1.0 + 0.65 * slopeTan);
        const roadDamp = buf.roadMask[nidx] > 0 ? 0.78 : 1.0;
        const stepMo = Math.max(0.04, Math.min(0.92, buf.baseMoisture[nidx] + rhDelta - moistureShift));
        let pIgn = (0.165 * buf.fuelLoad[nidx] * (1.0 - 0.72 * stepMo) * phiWind * phiSlope * roadDamp) / distMult;
        if (curRh < 35) pIgn *= 1.0 + (35 - curRh) * 0.014;
        if (crn.ign[crnBase + ni] < Math.min(0.92, pIgn)) newIgn.push(nidx);
      }

      if (params.spottingMult > 0 && params.windSpeedKmh >= 20 && burnAge[i] === 1) {
        let pSpot = 0.042 * buf.fuelLoad[i] * ((params.windSpeedKmh - 16) / 26) * params.spottingMult;
        if (curRh < 38) pSpot *= 1.3;
        if (crn.spot[step * CELL_COUNT + i] < Math.min(0.28, pSpot)) {
          const hop = crn.hop[step * CELL_COUNT + i];
          const sr = r + Math.round(hop * wdr);
          const sc = c + Math.round(hop * wdc);
          if (sr >= 0 && sr < GRID_SIZE && sc >= 0 && sc < GRID_SIZE) {
            const sidx = sr * GRID_SIZE + sc;
            if (state[sidx] === STATE_UNBURNED && buf.barrierMask[sidx] === 0) {
              newIgn.push(sidx);
              spotFires++;
              if (spotEvents.length < 50) {
                spotEvents.push({ step, minute: tMin, from_rc: [r, c], to_rc: [sr, sc], dist_cells: hop });
              }
            }
          }
        }
      }
    }

    for (const nidx of newIgn) {
      if (state[nidx] === STATE_UNBURNED) {
        state[nidx] = STATE_BURNING;
        burnedAt[nidx] = tMin;
      }
    }

    let burnedCells = 0;
    let stillBurning = 0;
    for (let i = 0; i < CELL_COUNT; i++) {
      if (burnedAt[i] >= 0) burnedCells++;
      if (state[i] === STATE_BURNING) stillBurning++;
    }
    curve.push({ minute: tMin, burned_ha: Math.round(burnedCells * CELL_AREA_HA * 10) / 10 });
    if (containmentMin === null && stillBurning === 0) containmentMin = tMin;
    if (recordTrace) crewTrace.push({ step, minute: tMin, crews: stepCrews });
  }

  let burnedCells = 0;
  let priBurned = 0;
  for (let i = 0; i < CELL_COUNT; i++) {
    if (burnedAt[i] >= 0) {
      burnedCells++;
      if (buf.priorityMask[i] > 0) priBurned++;
    }
  }
  const totalLine = fbCells + wlCells + bbCells;
  const totalTravelM = Math.round(crews.reduce((acc, c) => acc + c.travel_m, 0));
  const resourcesUsed = crews.reduce((acc, c) => acc + c.actions, 0);
  const refills = crews.reduce((acc, c) => acc + c.refills, 0);

  return {
    strategy,
    seed,
    metrics: {
      burned_ha: Math.round(burnedCells * CELL_AREA_HA * 10) / 10,
      containment_minutes: containmentMin ?? MAX_STEPS * DT_MIN,
      contained: containmentMin !== null,
      resources_used: resourcesUsed,
      total_travel_m: totalTravelM,
      firebreak_m: Math.round(totalLine * PIXEL_M),
      pure_firebreak_m: Math.round(fbCells * PIXEL_M),
      wetline_m: Math.round(wlCells * PIXEL_M),
      backburn_m: Math.round(bbCells * PIXEL_M),
      spot_fires: spotFires,
      backburn_escapes: backburnEscapes,
      refills,
      priority_burned_ha: Math.round(priBurned * CELL_AREA_HA * 10) / 10,
      ha_per_100m_line: 0,
    },
    curve,
    spot_fire_events: spotEvents,
    backburn_escape_events: bbEvents,
    crew_trace: recordTrace ? crewTrace : [],
    rationale_log: recordTrace ? rationaleLog : [],
    burned_at: recordTrace ? Array.from(burnedAt, (v) => Math.round(v * 10) / 10) : [],
    barrier_at: recordTrace ? Array.from(barrierAt, (v) => Math.round(v * 10) / 10) : [],
    barrier_type: recordTrace ? Array.from(barrierType) : [],
    hub_rc: hubRc,
    ridge_prestage_rc: ridgeRc,
  };
}

function summarizeMC(vals: number[]): MonteCarloBand {
  const sorted = [...vals].sort((a, b) => a - b);
  const n = sorted.length;
  const pct = (q: number) => {
    const pos = q * (n - 1);
    const lo = Math.floor(pos);
    const hi = Math.min(n - 1, lo + 1);
    const f = pos - lo;
    return Math.round((sorted[lo] * (1 - f) + sorted[hi] * f) * 10) / 10;
  };
  return {
    min: Math.round(sorted[0] * 10) / 10,
    median: pct(0.5),
    p90: pct(0.9),
    max: Math.round(sorted[n - 1] * 10) / 10,
    samples: vals.map((v) => Math.round(v * 10) / 10),
  };
}

export function runMissionBenchmark(
  sec: SectorData,
  fuelOverride: number[] | null,
  manualBarrier: Uint8Array | null,
  ignitionPoints: [number, number][],
  params: SimElementParams,
  stage: 'instant' | 'refined'
): MissionBenchmarkResult {
  const t0 = performance.now();
  const buf = buildMissionBuffers(sec, fuelOverride, manualBarrier, params.drynessMult);
  const risk = computeRiskArray(buf, params.windSpeedKmh, params.relHumidityPct);
  const primIgn: [number, number] = ignitionPoints[0] ?? sec.default_ignition;
  const hubRc = findHubAnchor(primIgn, buf);
  const ridgeRc = findRidgePrestage(primIgn, buf, risk, params.windFromDeg);

  const crnMain = buildCRN(params.seed);
  const resNone = runStrategy(buf, 'none', params.seed, crnMain, ignitionPoints, params, false, true, hubRc, ridgeRc, risk);
  const resNaive = runStrategy(buf, 'naive', params.seed, crnMain, ignitionPoints, params, false, true, hubRc, ridgeRc, risk);
  const resPB = runStrategy(
    buf,
    'pyro_break',
    params.seed,
    crnMain,
    ignitionPoints,
    params,
    params.crew2RidgePrestage,
    true,
    hubRc,
    ridgeRc,
    risk
  );
  const resCF = runStrategy(
    buf,
    'pyro_break',
    params.seed,
    crnMain,
    ignitionPoints,
    params,
    !params.crew2RidgePrestage,
    false,
    hubRc,
    ridgeRc,
    risk
  );

  const baseHa = resNone.metrics.burned_ha;
  for (const r of [resNaive, resPB, resCF]) {
    const saved = Math.max(0, baseHa - r.metrics.burned_ha);
    r.metrics.ha_per_100m_line =
      r.metrics.firebreak_m > 0 ? Math.round((saved / Math.max(0.1, r.metrics.firebreak_m / 100.0)) * 100) / 100 : 0;
  }

  // Fast instant stage runs 4 MC seeds; refined runs full params.mcRuns (up to 24)
  const nMC = stage === 'instant' ? Math.min(4, Math.max(4, params.mcRuns)) : Math.max(6, Math.min(24, params.mcRuns));
  const mcNone: number[] = [];
  const mcNaive: number[] = [];
  const mcPB: number[] = [];
  for (let k = 0; k < nMC; k++) {
    const s = params.seed + k * 17;
    const crn = k === 0 ? crnMain : buildCRN(s);
    mcNone.push(
      k === 0
        ? resNone.metrics.burned_ha
        : runStrategy(buf, 'none', s, crn, ignitionPoints, params, false, false, hubRc, ridgeRc, risk).metrics.burned_ha
    );
    mcNaive.push(
      k === 0
        ? resNaive.metrics.burned_ha
        : runStrategy(buf, 'naive', s, crn, ignitionPoints, params, false, false, hubRc, ridgeRc, risk).metrics.burned_ha
    );
    mcPB.push(
      k === 0
        ? resPB.metrics.burned_ha
        : runStrategy(buf, 'pyro_break', s, crn, ignitionPoints, params, params.crew2RidgePrestage, false, hubRc, ridgeRc, risk).metrics
            .burned_ha
    );
  }

  const fogCenters = [];
  for (let step = 0; step <= MAX_STEPS; step++) {
    const curW = params.windShiftStep > 0 && step >= params.windShiftStep
      ? (params.windFromDeg + params.windVeerDeg) % 360.0
      : params.windFromDeg;
    fogCenters.push(fogCenterForStep(step, primIgn, curW));
  }

  return {
    params: {
      seed: params.seed,
      mc_runs: nMC,
      wind_speed_kmh: params.windSpeedKmh,
      wind_from_deg: params.windFromDeg,
      rel_humidity_pct: params.relHumidityPct,
      wind_shift_step: params.windShiftStep,
      wind_veer_deg: params.windVeerDeg,
      moisture_drop: params.moistureDrop,
      spotting_mult: params.spottingMult,
      fog_occlusion: params.fogOcclusion,
      n_crews: params.nTrucks,
      crew_capacity: params.crewCapacity,
      crew2_ridge_prestage: params.crew2RidgePrestage,
      enable_backburn: params.enableBackburn,
    },
    strategies: {
      none: resNone,
      naive: resNaive,
      pyro_break: resPB,
    },
    counterfactual: {
      crew2_prestage_active: params.crew2RidgePrestage,
      alt_burned_ha: resCF.metrics.burned_ha,
      delta_burned_ha: Math.round((resPB.metrics.burned_ha - resCF.metrics.burned_ha) * 10) / 10,
      delta_contain_min: Math.round((resPB.metrics.containment_minutes - resCF.metrics.containment_minutes) * 10) / 10,
      delta_priority_ha: Math.round((resPB.metrics.priority_burned_ha - resCF.metrics.priority_burned_ha) * 10) / 10,
    },
    monte_carlo: {
      n_runs: nMC,
      none: summarizeMC(mcNone),
      naive: summarizeMC(mcNaive),
      pyro_break: summarizeMC(mcPB),
    },
    fog_centers: fogCenters,
    solve_ms: Math.round((performance.now() - t0) * 10) / 10,
  };
}
