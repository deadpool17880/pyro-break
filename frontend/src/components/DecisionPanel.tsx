import React, { useMemo } from 'react';
import {
  AlertTriangle,
  BrainCircuit,
  CloudFog,
  Download,
  Flame,
  Route as RouteIcon,
  ShieldCheck,
  Sparkles,
  TrendingDown,
} from 'lucide-react';
import { MAX_MINUTES } from '../engine/firePhysics';
import {
  DataProvenance,
  MissionBenchmarkResult,
  MissionStrategyId,
  OptimizationResult,
  PPOWeightsPayload,
  RouteData,
  SectorData,
} from '../types';
import { ProgressButton, SkeletonBlock, VelocityTiltCard } from './MotionUI';

interface DecisionPanelProps {
  sector: SectorData;
  provenance?: DataProvenance;
  optimization: OptimizationResult | null;
  benchmark: MissionBenchmarkResult | null;
  activeStrategy: MissionStrategyId;
  currentMinute: number;
  routes: RouteData | null;
  nTrucks: number;
  ignitionPoints: [number, number][];
  ppoMeta: PPOWeightsPayload['training_metrics'] | null;
  isLoadingSector?: boolean;
  onTogglePrestage: () => void;
  onFocusCell?: (rc: [number, number]) => void;
}

export const DecisionPanel: React.FC<DecisionPanelProps> = ({
  sector,
  provenance,
  optimization,
  benchmark,
  activeStrategy,
  currentMinute,
  routes,
  nTrucks,
  ignitionPoints,
  ppoMeta,
  isLoadingSector = false,
  onTogglePrestage,
  onFocusCell,
}) => {
  const activeStep = Math.max(1, Math.min(36, Math.round(currentMinute / 10) || 1));

  const stepRationale = useMemo(() => {
    if (!benchmark) return { items: [], fallbackStep: null as number | null };
    const strat = benchmark.strategies[activeStrategy];
    const exact = strat.rationale_log.filter((item) => item.step === activeStep);
    const activeExact = exact.filter(
      (i) => i.action !== 'hold' && i.action !== 'return_hub' && i.action !== 'refill' && i.action !== 'cooldown'
    );
    if (activeExact.length > 0) return { items: exact, fallbackStep: null as number | null };
    const priorActive = strat.rationale_log.filter(
      (i) =>
        i.step <= activeStep &&
        i.action !== 'hold' &&
        i.action !== 'return_hub' &&
        i.action !== 'refill' &&
        i.action !== 'cooldown'
    );
    if (priorActive.length > 0) {
      const s = priorActive[priorActive.length - 1].step;
      return {
        items: strat.rationale_log.filter((i) => i.step === s),
        fallbackStep: s !== activeStep ? s : null,
      };
    }
    if (exact.length > 0) return { items: exact, fallbackStep: null as number | null };
    const prior = strat.rationale_log.filter((item) => item.step <= activeStep);
    if (prior.length === 0) return { items: strat.rationale_log.slice(0, 3), fallbackStep: null as number | null };
    const lastStep = prior[prior.length - 1].step;
    return {
      items: prior.filter((item) => item.step === lastStep),
      fallbackStep: lastStep !== activeStep ? lastStep : null,
    };
  }, [benchmark, activeStrategy, activeStep]);

  const handleExportBrief = () => {
    if (!benchmark) return;
    const payload = {
      generated_at: new Date().toISOString(),
      mission: 'Ooty Hacks 2026 — Mission 01: The Fireline (Pyro-Break)',
      sector: {
        id: sector.sector_id,
        name: sector.name,
        grid_spec: `${sector.grid_size}x${sector.grid_size} @ ${sector.pixel_m}m/cell (${sector.cell_area_ha} ha/cell)`,
        bounds: sector.bounds,
        ignition_points: ignitionPoints,
        weather_snapshot: sector.weather,
      },
      simulation_params: benchmark.params,
      benchmark_metrics: {
        none: benchmark.strategies.none.metrics,
        naive: benchmark.strategies.naive.metrics,
        pyro_break: benchmark.strategies.pyro_break.metrics,
      },
      counterfactual_crew2_prestage: benchmark.counterfactual,
      monte_carlo_envelope: benchmark.monte_carlo,
      spot_fire_events: benchmark.strategies[activeStrategy].spot_fire_events,
      backburn_escape_events: benchmark.strategies[activeStrategy].backburn_escape_events,
      dispatch_rationale_log: benchmark.strategies.pyro_break.rationale_log,
      routes: routes,
      data_provenance: provenance ?? sector.data_provenance ?? null,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'incident_brief.json';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  if (!benchmark || isLoadingSector) {
    return (
      <aside className="decision-panel" aria-busy="true" aria-label="Solving Mission 01 Simulation">
        <div className="panel-section">
          <SkeletonBlock height={16} />
          <SkeletonBlock height={48} />
        </div>
        <div className="kpi-grid">
          <div className="kpi-card"><SkeletonBlock height={54} /></div>
          <div className="kpi-card"><SkeletonBlock height={54} /></div>
        </div>
        <div className="panel-section"><SkeletonBlock height={105} /></div>
        <div className="panel-section"><SkeletonBlock height={90} /></div>
      </aside>
    );
  }

  const mNone = benchmark.strategies.none.metrics;
  const mNaive = benchmark.strategies.naive.metrics;
  const mPB = benchmark.strategies.pyro_break.metrics;
  const mActive = benchmark.strategies[activeStrategy].metrics;
  const savedVsNone = Math.max(0, Math.round((mNone.burned_ha - mPB.burned_ha) * 10) / 10);
  const savedPct = mNone.burned_ha > 0 ? Math.round((savedVsNone / mNone.burned_ha) * 1000) / 10 : 0;
  const cf = benchmark.counterfactual;

  const baseCurve = benchmark.strategies.none.curve;
  const naiveCurve = benchmark.strategies.naive.curve;
  const pbCurve = benchmark.strategies.pyro_break.curve;
  const maxHa = Math.max(20, ...baseCurve.map((p) => p.burned_ha), ...pbCurve.map((p) => p.burned_ha));
  const chartW = 300;
  const chartH = 84;
  const xForMin = (min: number) => 6 + (min / MAX_MINUTES) * (chartW - 14);
  const toPolyline = (pts: { minute: number; burned_ha: number }[]) =>
    pts
      .map((p) => {
        const x = xForMin(p.minute);
        const y = chartH - 14 - (p.burned_ha / maxHa) * (chartH - 24);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  const shiftMin = benchmark.params.wind_shift_step > 0 ? benchmark.params.wind_shift_step * 10 : -1;
  const mcMax = Math.max(
    10,
    benchmark.monte_carlo.none.max,
    benchmark.monte_carlo.naive.max,
    benchmark.monte_carlo.pyro_break.max
  );

  return (
    <aside className="decision-panel" aria-label="Mission 01 Decision Output, Benchmark and Rationale">
      <div className="decision-callout">
        <div className="callout-head-row">
          <div className="callout-badge">
            <ShieldCheck size={14} />
            <span>
              PYRO-BREAK BRIEFING {benchmark.params.fog_occlusion ? '· FOG TWIST' : ''}
            </span>
          </div>
          <ProgressButton
            className="export-brief-btn"
            busyLabel="Exporting…"
            doneLabel="Saved JSON"
            onClick={handleExportBrief}
            title="Download full incident_brief.json with metrics, Monte Carlo, rationale & caveats"
          >
            <Download size={11} />
            <span>Brief JSON</span>
          </ProgressButton>
        </div>
        <p className="callout-text">
          With <strong>{nTrucks} crews</strong> on seed <strong>#{benchmark.params.seed}</strong>,{' '}
          <strong className="accent-emerald">Pyro-Break</strong> limits burn to{' '}
          <strong>{mPB.burned_ha} ha</strong> (saving <strong className="accent-emerald">{savedVsNone} ha / {savedPct}%</strong> vs baseline{' '}
          <strong className="danger-text">{mNone.burned_ha} ha</strong>, beating naive{' '}
          <strong>{mNaive.burned_ha} ha</strong>). Efficiency:{' '}
          <strong className="accent-cyan">{mPB.ha_per_100m_line} ha/100m</strong>.
        </p>
        <div className="cf-bar">
          <span>
            <Sparkles size={11} className="icon-cyan" /> Crew 2 Ridge Pre-Stage:{' '}
            <strong>{cf.crew2_prestage_active ? 'ON' : 'OFF'}</strong> →{' '}
            <strong className={cf.delta_burned_ha <= 0 ? 'accent-emerald' : 'warn-text'}>
              {cf.delta_burned_ha <= 0 ? `${cf.delta_burned_ha} ha` : `+${cf.delta_burned_ha} ha`}
            </strong>{' '}
            vs {cf.crew2_prestage_active ? 'Hub' : 'Pre-Staged'} ({cf.alt_burned_ha} ha)
          </span>
          <button type="button" className="mini-ghost-btn" onClick={onTogglePrestage}>
            Flip
          </button>
        </div>
      </div>

      <div className="kpi-grid">
        <VelocityTiltCard className="kpi-card emerald">
          <span className="kpi-label">Active ({activeStrategy.replace('_', '-')}) Burn</span>
          <strong className="kpi-val">{mActive.burned_ha} ha</strong>
          <span className="kpi-sub">
            Line {mActive.firebreak_m}m · {mActive.ha_per_100m_line} ha/100m
          </span>
        </VelocityTiltCard>
        <VelocityTiltCard className="kpi-card rose">
          <span className="kpi-label">Spot Fires / Backburn Esc.</span>
          <strong className="kpi-val">
            {mActive.spot_fires} <span className="kpi-slash">/ {mActive.backburn_escapes} esc</span>
          </strong>
          <span className="kpi-sub">
            Refills: {mActive.refills} · Travel {(mActive.total_travel_m / 1000).toFixed(1)} km
          </span>
        </VelocityTiltCard>
      </div>

      {/* Side-by-Side A/B/C Benchmark Table */}
      <div className="panel-section">
        <div className="section-title-row">
          <div className="section-title">
            <TrendingDown size={13} className="icon-emerald" />
            <span>A/B/C Benchmark (Seed #{benchmark.params.seed})</span>
          </div>
          <span className="diag-mini">{benchmark.solve_ms} ms</span>
        </div>
        <div className="bench-table-wrap">
          <table className="bench-table" aria-label="Strategy comparison table">
            <thead>
              <tr>
                <th>Strat</th>
                <th>Burn</th>
                <th>End</th>
                <th>Line</th>
                <th>ha/100m</th>
                <th>Spot</th>
                <th>BB</th>
                <th>Ref</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ['none', 'Baseline', mNone],
                  ['naive', 'Naive', mNaive],
                  ['pyro_break', 'Pyro-Brk', mPB],
                ] as const
              ).map(([key, label, met]) => (
                <tr key={key} className={key === activeStrategy ? 'active-row' : ''}>
                  <td className={`strat-cell ${key}`}>{label}</td>
                  <td>{met.burned_ha}</td>
                  <td>{met.containment_minutes}m</td>
                  <td>{met.firebreak_m}m</td>
                  <td>{met.ha_per_100m_line}</td>
                  <td>{met.spot_fires}</td>
                  <td>{met.backburn_escapes}</td>
                  <td>{met.refills}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="bench-subfoot">
          <span>
            Travel: Base <strong>0km</strong> · Naive <strong>{(mNaive.total_travel_m / 1000).toFixed(1)}km</strong> · PB{' '}
            <strong className="accent-emerald">{(mPB.total_travel_m / 1000).toFixed(1)}km</strong>
          </span>
          <span>
            Cuts: Nv <strong>{mNaive.resources_used}</strong> · PB <strong>{mPB.resources_used}</strong>
          </span>
        </div>
      </div>

      {/* 360-Min Burn Trajectory with Wind Shift Marker */}
      <div className="panel-section">
        <div className="section-title-row">
          <div className="section-title">
            <Flame size={13} className="icon-amber" />
            <span>360-Min Trajectory (ha)</span>
          </div>
          <span className="chart-legend-mini">
            <span className="dot-rose">None</span>
            <span className="dot-amber">Naive</span>
            <span className="dot-emerald">PB</span>
          </span>
        </div>
        <svg viewBox={`0 0 ${chartW} ${chartH}`} className="burn-chart-svg" role="img" aria-label="Burned hectares over 360 minutes">
          <line x1="6" y1={chartH - 14} x2={chartW - 8} y2={chartH - 14} className="chart-axis" />
          <line x1="6" y1="8" x2="6" y2={chartH - 14} className="chart-axis" />
          {shiftMin > 0 && (
            <>
              <line
                x1={xForMin(shiftMin)}
                y1="8"
                x2={xForMin(shiftMin)}
                y2={chartH - 14}
                stroke="#22d3ee"
                strokeWidth="1"
                strokeDasharray="3 2"
                opacity="0.7"
              />
              <text x={xForMin(shiftMin) + 2} y="14" className="chart-tick cyan">
                Shift {shiftMin}m
              </text>
            </>
          )}
          <line
            x1={xForMin(currentMinute)}
            y1="8"
            x2={xForMin(currentMinute)}
            y2={chartH - 14}
            stroke="#e2e8f0"
            strokeWidth="1"
            opacity="0.35"
          />
          <polyline fill="none" stroke="#f43f5e" strokeWidth="1.8" strokeDasharray="4 3" points={toPolyline(baseCurve)} />
          <polyline fill="none" stroke="#f59e0b" strokeWidth="1.8" strokeDasharray="2 2" points={toPolyline(naiveCurve)} />
          <polyline fill="none" stroke="#10b981" strokeWidth="2.4" points={toPolyline(pbCurve)} />
          <text x="6" y={chartH - 2} className="chart-tick">0m</text>
          <text x={chartW / 2 - 12} y={chartH - 2} className="chart-tick">180m</text>
          <text x={chartW - 30} y={chartH - 2} className="chart-tick">360m</text>
          <text x="10" y="14" className="chart-tick">{Math.round(maxHa)} ha</text>
        </svg>
      </div>

      {/* Multi-Seed Monte Carlo Envelope */}
      <div className="panel-section">
        <div className="section-title-row">
          <div className="section-title">
            <BrainCircuit size={13} className="icon-cyan" />
            <span>Monte Carlo ({benchmark.monte_carlo.n_runs} seeds)</span>
          </div>
          <span className="diag-mini nowrap">min · med · p90 · max</span>
        </div>
        <div className="mc-list">
          {(
            [
              ['none', 'Baseline', benchmark.monte_carlo.none, '#f43f5e'],
              ['naive', 'Naive', benchmark.monte_carlo.naive, '#f59e0b'],
              ['pyro_break', 'Pyro-Break', benchmark.monte_carlo.pyro_break, '#10b981'],
            ] as const
          ).map(([k, label, band, color]) => {
            const leftPct = (band.min / mcMax) * 100;
            const widthPct = Math.max(2, ((band.max - band.min) / mcMax) * 100);
            const medPct = (band.median / mcMax) * 100;
            const p90Pct = (band.p90 / mcMax) * 100;
            return (
              <div key={k} className="mc-row">
                <div className="mc-head">
                  <span style={{ color }}>{label}</span>
                  <span>
                    {band.min} · <strong>{band.median}</strong> · {band.p90} · {band.max} ha
                  </span>
                </div>
                <div className="mc-track">
                  {band.samples.map((sv, sIdx) => (
                    <span
                      key={sIdx}
                      className="mc-sample-dot"
                      style={{ left: `${Math.min(99, (sv / mcMax) * 100)}%`, backgroundColor: color }}
                      title={`Run #${sIdx + 1}: ${sv} ha`}
                    />
                  ))}
                  <div
                    className="mc-range"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%`, backgroundColor: color }}
                  />
                  <div className="mc-tick-med" style={{ left: `${medPct}%` }} title={`Median: ${band.median} ha`} />
                  <div className="mc-tick-p90" style={{ left: `${p90Pct}%` }} title={`P90: ${band.p90} ha`} />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Live Dispatch Rationale */}
      <div className="panel-section">
        <div className="section-title-row">
          <div className="section-title">
            <CloudFog size={13} className="icon-cyan" />
            <span>
              Dispatch Rationale ({stepRationale.fallbackStep ? `Peak T+${stepRationale.fallbackStep * 10}m` : `T+${activeStep * 10}m`})
            </span>
          </div>
          <span className="diag-mini nowrap">{activeStrategy.replace('_', '-')}</span>
        </div>
        {stepRationale.items.length > 0 ? (
          <div className="rationale-list">
            {stepRationale.items.map((item, idx) => (
              <button
                key={`${item.crew_id}-${item.step}-${idx}`}
                type="button"
                className="rationale-card interactive"
                onClick={() => onFocusCell?.(item.target_rc)}
                title={`Click to locate Crew ${item.crew_id} target [${item.target_rc[0]}, ${item.target_rc[1]}] on map`}
              >
                <div className="rat-head">
                  <span className={`truck-badge status-${item.status}`}>C{item.crew_id}</span>
                  <span className="rat-target">
                    [{item.target_rc[0]}, {item.target_rc[1]}] · {item.action}
                  </span>
                  <span className="rat-status">{item.status.replace('_', ' ')}</span>
                </div>
                <div className="rat-metrics">
                  <span>Risk <strong>{item.risk_score.toFixed(2)}</strong></span>
                  <span>Slope <strong>{item.slope_deg}°</strong></span>
                  {item.priority_flag && <span className="badge-pri">WUI Priority</span>}
                  {item.fog_prior && <span className="badge-fog">Fog Prior</span>}
                </div>
                <div className="rat-reason">{item.reason}</div>
              </button>
            ))}
          </div>
        ) : (
          <div className="muted" style={{ fontSize: '0.72rem' }}>
            {activeStrategy === 'none'
              ? 'Baseline run has zero crews dispatched. Switch strategy to Pyro-Break or Naive to inspect crew rationales.'
              : 'All crews holding standby at this tick.'}
          </div>
        )}
      </div>

      {routes && (routes.dispatch_route || routes.evacuation_route) && (
        <div className="panel-section">
          <div className="section-title">
            <RouteIcon size={13} className="icon-cyan" />
            <span>OSM Dispatch &amp; WUI Evacuation</span>
          </div>
          {routes.dispatch_route && (
            <div className="route-card">
              <div>
                <strong>{routes.dispatch_route.hub_name}</strong> → Sector Access
              </div>
              <div className="muted">
                {routes.dispatch_route.distance_km} km · <span className="accent-cyan">ETA {routes.dispatch_route.eta_min} min</span>
              </div>
            </div>
          )}
          {routes.evacuation_route && (
            <div className="route-card evac">
              <div className="evac-head">
                <AlertTriangle size={12} />
                <span>
                  {routes.evacuation_route.village} ({routes.evacuation_route.distance_to_ignition_km} km)
                </span>
              </div>
              <div className="muted">
                Safe route → {routes.evacuation_route.safe_hub} ({routes.evacuation_route.route_km} km)
              </div>
            </div>
          )}
        </div>
      )}

      <div className="panel-section diagnostics-foot">
        <div className="diag-row">
          <span>Engine</span>
          <span>64×64 @ 100m · 10m CA ({benchmark.solve_ms}ms)</span>
        </div>
        {optimization && (
          <div className="diag-row">
            <span>RL Prior</span>
            <span>PPO + Evo ({optimization.strategies_evaluated} rollouts · {optimization.nearest_ridge})</span>
          </div>
        )}
        {ppoMeta && (
          <div className="diag-row">
            <span>PPO Benchmark</span>
            <span>Saved {ppoMeta.maskable_ppo_saved_pct}% vs Rand {ppoMeta.random_masked_saved_pct}%</span>
          </div>
        )}
      </div>
    </aside>
  );
};
