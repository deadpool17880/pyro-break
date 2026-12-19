import { PPOWeightsPayload, SectorData, SimElementParams } from '../types';
import { GridBuffers } from './firePhysics';
import { runMissionBenchmark } from './missionEngine';
import { extractGridBuffers, runContainmentOptimization } from './optimizer';

interface WorkerRequest {
  reqId: number;
  sector: SectorData;
  fuelOverride: number[] | null;
  manualBarrier: number[] | null;
  ignitionPoints: [number, number][];
  params: SimElementParams;
  ppoWeights: PPOWeightsPayload | null;
}

let cachedSectorKey = '';
let cachedBuffers: GridBuffers | null = null;
let refineTimer: ReturnType<typeof setTimeout> | null = null;

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  const secKey = `${req.sector.sector_id}:${req.sector.global_origin_rc[0]}:${req.sector.global_origin_rc[1]}`;
  if (!cachedBuffers || cachedSectorKey !== secKey) {
    cachedBuffers = extractGridBuffers(req.sector, req.fuelOverride);
    cachedSectorKey = secKey;
  } else if (req.fuelOverride) {
    cachedBuffers.fuel.set(req.fuelOverride);
  } else {
    cachedBuffers.fuel.set(req.sector.fuel_type);
  }

  const manualArr = req.manualBarrier ? new Uint8Array(req.manualBarrier) : null;

  const instantResult = runContainmentOptimization(
    req.sector,
    cachedBuffers,
    req.ignitionPoints,
    req.params,
    manualArr,
    req.ppoWeights,
    'instant'
  );
  const instantBenchmark = runMissionBenchmark(
    req.sector,
    req.fuelOverride,
    manualArr,
    req.ignitionPoints,
    req.params,
    'instant'
  );
  self.postMessage({ reqId: req.reqId, result: instantResult, benchmark: instantBenchmark });

  if (refineTimer !== null) clearTimeout(refineTimer);
  refineTimer = setTimeout(() => {
    if (!cachedBuffers) return;
    const refinedResult = runContainmentOptimization(
      req.sector,
      cachedBuffers,
      req.ignitionPoints,
      req.params,
      manualArr,
      req.ppoWeights,
      'refined'
    );
    const refinedBenchmark = runMissionBenchmark(
      req.sector,
      req.fuelOverride,
      manualArr,
      req.ignitionPoints,
      req.params,
      'refined'
    );
    self.postMessage({ reqId: req.reqId, result: refinedResult, benchmark: refinedBenchmark });
  }, 55);
};
