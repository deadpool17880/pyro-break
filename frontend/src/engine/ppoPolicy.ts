import { PPOWeightsPayload } from '../types';
import { BASE_ROS, CELL_COUNT, GRID_SIZE, GridBuffers } from './firePhysics';

const MACRO_DIM = 14;
const BLOCK_SIZE = 4;

function conv2dRelu(
  input: Float32Array,
  inC: number,
  weights: number[][][][],
  bias: number[],
  dilation: number,
  applyRelu: boolean
): Float32Array {
  const outC = weights.length;
  const out = new Float32Array(outC * CELL_COUNT);
  const pad = dilation;

  for (let oc = 0; oc < outC; oc++) {
    const b = bias[oc];
    const wOut = weights[oc];
    const outOff = oc * CELL_COUNT;

    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        let sum = b;
        for (let ic = 0; ic < inC; ic++) {
          const wIn = wOut[ic];
          const inOff = ic * CELL_COUNT;
          for (let kr = 0; kr < 3; kr++) {
            const ir = r + (kr - 1) * dilation;
            if (ir < 0 || ir >= GRID_SIZE) continue;
            const wRow = wIn[kr];
            const rowOff = inOff + ir * GRID_SIZE;
            for (let kc = 0; kc < 3; kc++) {
              const icc = c + (kc - 1) * pad;
              if (icc < 0 || icc >= GRID_SIZE) continue;
              sum += input[rowOff + icc] * wRow[kc];
            }
          }
        }
        out[outOff + r * GRID_SIZE + c] = applyRelu ? (sum > 0 ? sum : 0) : sum;
      }
    }
  }
  return out;
}

export interface PPOPriors {
  heatmap: Float32Array; // 56x56 normalized [0..1]
  typePrefs: Float32Array; // 3 x 14 x 14 softmax prefs
  valueEstimate: number;
}

export function inferMaskablePPO(
  grid: GridBuffers,
  baseBurnedAt: Float32Array,
  ignitionRc: [number, number],
  windFromDeg: number,
  windSpeedKmh: number,
  relHumidityPct: number,
  baseLeadTimeMin: number,
  weightsPayload: PPOWeightsPayload | null
): PPOPriors {
  const heatmap = new Float32Array(CELL_COUNT);
  const typePrefs = new Float32Array(3 * MACRO_DIM * MACRO_DIM);

  if (!weightsPayload?.layers) {
    for (let i = 0; i < CELL_COUNT; i++) {
      const bt = baseBurnedAt[i];
      heatmap[i] = bt >= baseLeadTimeMin && bt <= 60 ? 0.75 : 0.08;
    }
    typePrefs.fill(1 / 3);
    return { heatmap, typePrefs, valueEstimate: 0.65 };
  }

  const { elev, slope, tpi, dry, fuel, rmask } = grid;
  let eMin = 1e9;
  let eMax = -1e9;
  for (let i = 0; i < CELL_COUNT; i++) {
    if (elev[i] < eMin) eMin = elev[i];
    if (elev[i] > eMax) eMax = elev[i];
  }
  const eSpan = Math.max(250.0, eMax - eMin);

  const pushRad = (((windFromDeg + 180.0) % 360.0) * Math.PI) / 180.0;
  const wDr = -Math.cos(pushRad);
  const wDc = Math.sin(pushRad);
  const windMag = Math.min(1.0, windSpeedKmh / 50.0);

  const x = new Float32Array(10 * CELL_COUNT);
  for (let r = 0; r < GRID_SIZE; r++) {
    for (let c = 0; c < GRID_SIZE; c++) {
      const i = r * GRID_SIZE + c;
      const bt = baseBurnedAt[i];
      x[0 * CELL_COUNT + i] = Math.max(0, Math.min(1, (elev[i] - eMin) / eSpan));
      x[1 * CELL_COUNT + i] = Math.max(0, Math.min(1, slope[i] / 45.0));
      x[2 * CELL_COUNT + i] = Math.max(-1, Math.min(1, tpi[i] / 50.0));
      x[3 * CELL_COUNT + i] = BASE_ROS[fuel[i]] / 7.5;
      x[4 * CELL_COUNT + i] = Math.max(0, Math.min(1, dry[i] * (1.15 - 0.005 * relHumidityPct)));
      x[5 * CELL_COUNT + i] = rmask[i] > 0 ? 1.0 : 0.0;
      x[6 * CELL_COUNT + i] = fuel[i] <= 1 ? 1.0 : 0.0;
      x[7 * CELL_COUNT + i] = bt >= 0.0 && bt <= 21.0 ? 1.0 : 0.0;
      x[8 * CELL_COUNT + i] = bt > 21.0 && bt <= 120.0 ? 1.0 : 0.0;

      const dr = r - ignitionRc[0];
      const dc = c - ignitionRc[1];
      const dist = Math.hypot(dr, dc) + 1e-4;
      const align = (dr * wDr + dc * wDc) / dist;
      x[9 * CELL_COUNT + i] = 0.5 + 0.5 * align * windMag;
    }
  }

  const L = weightsPayload.layers;
  const h1 = conv2dRelu(x, 10, L['conv1.weight'], L['conv1.bias'], 1, true);
  const h2 = conv2dRelu(h1, 12, L['conv2.weight'], L['conv2.bias'], 2, true);
  const h3 = conv2dRelu(h2, 16, L['conv3.weight'], L['conv3.bias'], 1, true);

  // AvgPool2d(4x4) -> 12 x 14 x 14
  const macroCells = MACRO_DIM * MACRO_DIM;
  const hm = new Float32Array(12 * macroCells);
  for (let ch = 0; ch < 12; ch++) {
    const chIn = ch * CELL_COUNT;
    const chOut = ch * macroCells;
    for (let mr = 0; mr < MACRO_DIM; mr++) {
      for (let mc = 0; mc < MACRO_DIM; mc++) {
        let sum = 0;
        for (let dr = 0; dr < BLOCK_SIZE; dr++) {
          const rowOff = chIn + (mr * BLOCK_SIZE + dr) * GRID_SIZE + mc * BLOCK_SIZE;
          for (let dc = 0; dc < BLOCK_SIZE; dc++) {
            sum += h3[rowOff + dc];
          }
        }
        hm[chOut + mr * MACRO_DIM + mc] = sum / 16.0;
      }
    }
  }

  // Action mask on 14x14 macro blocks
  const validMacro = new Uint8Array(macroCells);
  let anyValid = false;
  const minSafe = baseLeadTimeMin + 2.0;
  for (let mr = 0; mr < MACRO_DIM; mr++) {
    for (let mc = 0; mc < MACRO_DIM; mc++) {
      let ok = false;
      for (let dr = 0; dr < BLOCK_SIZE && !ok; dr++) {
        for (let dc = 0; dc < BLOCK_SIZE; dc++) {
          const idx = (mr * BLOCK_SIZE + dr) * GRID_SIZE + (mc * BLOCK_SIZE + dc);
          if (fuel[idx] >= 2 && baseBurnedAt[idx] >= minSafe && baseBurnedAt[idx] <= 115.0) {
            ok = true;
            break;
          }
        }
      }
      if (ok) {
        validMacro[mr * MACRO_DIM + mc] = 1;
        anyValid = true;
      }
    }
  }
  if (!anyValid) validMacro.fill(1);

  // Anchor head 1x1 conv + masked softmax
  const aw = L['anchor_head.weight'][0] as number[][][];
  const ab = L['anchor_head.bias'][0] as number;
  const logits = new Float32Array(macroCells);
  let maxLogit = -1e9;
  for (let m = 0; m < macroCells; m++) {
    if (!validMacro[m]) {
      logits[m] = -1e8;
      continue;
    }
    let s = ab;
    for (let ch = 0; ch < 12; ch++) {
      s += hm[ch * macroCells + m] * aw[ch][0][0];
    }
    logits[m] = s;
    if (s > maxLogit) maxLogit = s;
  }

  let expSum = 0;
  const macroProbs = new Float32Array(macroCells);
  for (let m = 0; m < macroCells; m++) {
    if (!validMacro[m]) continue;
    const e = Math.exp(logits[m] - maxLogit);
    macroProbs[m] = e;
    expSum += e;
  }

  let maxProb = 0;
  for (let m = 0; m < macroCells; m++) {
    macroProbs[m] = expSum > 0 ? macroProbs[m] / expSum : 0;
    if (macroProbs[m] > maxProb) maxProb = macroProbs[m];
  }

  for (let mr = 0; mr < MACRO_DIM; mr++) {
    for (let mc = 0; mc < MACRO_DIM; mc++) {
      const val = maxProb > 1e-8 ? macroProbs[mr * MACRO_DIM + mc] / maxProb : 0;
      for (let dr = 0; dr < BLOCK_SIZE; dr++) {
        for (let dc = 0; dc < BLOCK_SIZE; dc++) {
          heatmap[(mr * BLOCK_SIZE + dr) * GRID_SIZE + (mc * BLOCK_SIZE + dc)] = val;
        }
      }
    }
  }

  // Action type head 1x1 conv (3 classes)
  const tw = L['type_head.weight'] as number[][][][];
  const tb = L['type_head.bias'] as number[];
  for (let m = 0; m < macroCells; m++) {
    let mx = -1e9;
    const tLog = [0, 0, 0];
    for (let t = 0; t < 3; t++) {
      let s = tb[t];
      for (let ch = 0; ch < 12; ch++) s += hm[ch * macroCells + m] * tw[t][ch][0][0];
      tLog[t] = s;
      if (s > mx) mx = s;
    }
    const e0 = Math.exp(tLog[0] - mx);
    const e1 = Math.exp(tLog[1] - mx);
    const e2 = Math.exp(tLog[2] - mx);
    const es = e0 + e1 + e2;
    typePrefs[0 * macroCells + m] = e0 / es;
    typePrefs[1 * macroCells + m] = e1 / es;
    typePrefs[2 * macroCells + m] = e2 / es;
  }

  // Critic global pool (mean + max -> 24-dim -> fc1 -> relu -> fc2)
  const pooled = new Float32Array(24);
  for (let ch = 0; ch < 12; ch++) {
    let sum = 0;
    let mx = -1e9;
    const off = ch * CELL_COUNT;
    for (let i = 0; i < CELL_COUNT; i++) {
      const v = h3[off + i];
      sum += v;
      if (v > mx) mx = v;
    }
    pooled[ch] = sum / CELL_COUNT;
    pooled[12 + ch] = mx;
  }
  const fc1w = L['critic_fc1.weight'] as number[][];
  const fc1b = L['critic_fc1.bias'] as number[];
  const fc2w = L['critic_fc2.weight'][0] as number[];
  const fc2b = L['critic_fc2.bias'][0] as number;
  let vOut = fc2b;
  for (let j = 0; j < 16; j++) {
    let s = fc1b[j];
    for (let k = 0; k < 24; k++) s += pooled[k] * fc1w[j][k];
    if (s > 0) vOut += s * fc2w[j];
  }

  return { heatmap, typePrefs, valueEstimate: Math.max(0, Math.min(1, vOut)) };
}
