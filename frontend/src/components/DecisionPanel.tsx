import React from 'react';
import { ShieldCheck, Flame, Route as RouteIcon, BrainCircuit, AlertTriangle } from 'lucide-react';
import { ActionMode, OptimizationResult, PPOWeightsPayload, RouteData } from '../types';
import { SkeletonBlock, VelocityTiltCard } from './MotionUI';

interface DecisionPanelProps {
  optimization: OptimizationResult | null;
  routes: RouteData | null;
  nTrucks: number;
  actionMode: ActionMode;
  ignitionCount: number;
  ppoMeta: PPOWeightsPayload['training_metrics'] | null;
  isLoadingSector?: boolean;
}

export const DecisionPanel: React.FC<DecisionPanelProps> = ({
  optimization,
  routes,
  nTrucks,
  actionMode,
  ignitionCount,
  ppoMeta,
  isLoadingSector = false,
}) => {
  if (!optimization || isLoadingSector) {
    return (
      <aside className="decision-panel" aria-busy="true" aria-label="Solving PyroBreak RL Optimization">
        <div className="panel-section">
          <SkeletonBlock height={16} />
          <SkeletonBlock height={48} />
        </div>
        <div className="kpi-grid">
          <div className="kpi-card"><SkeletonBlock height={54} /></div>
          <div className="kpi-card"><SkeletonBlock height={54} /></div>
        </div>
        <div className="panel-section"><SkeletonBlock height={90} /></div>
        <div className="panel-section"><SkeletonBlock height={76} /></div>
      </aside>
    );
  }

  const m = optimization.metrics;
  const parts: string[] = [];
  if (m.firebreak_m > 0) parts.push(`${m.firebreak_m}m Firebreak`);
  if (m.wetline_m > 0) parts.push(`${m.wetline_m}m Wetline`);
  if (m.backburn_m > 0) parts.push(`${m.backburn_m}m Backburn`);
  const mixPhrase = parts.length > 0 ? parts.join(' + ') : 'no barrier placed';

  const baseCurve = optimization.baseline_curve;
  const contCurve = optimization.contained_curve;
  const maxHa = Math.max(20, ...baseCurve.map((p) => p.burned_ha));
  const chartW = 290;
  const chartH = 74;

  const toPolyline = (pts: { minute: number; burned_ha: number }[]) =>
    pts
      .map((p) => {
        const x = 6 + (p.minute / 120) * (chartW - 14);
        const y = chartH - 12 - (p.burned_ha / maxHa) * (chartH - 22);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

  const isManualOnly = nTrucks === 0 || actionMode === 'manual';

  return (
    <aside className="decision-panel" aria-label="AI Decision Output and Metrics">
      <div className="decision-callout">
        <div className="callout-badge">
          <ShieldCheck size={14} />
          <span>
            OPTIMAL CONTAINMENT BRIEFING
            {ignitionCount > 1 ? ` (${ignitionCount} FIRES)` : ''}
          </span>
        </div>
        <p className="callout-text">
          {isManualOnly ? (
            m.barrier_length_m > 0 ? (
              <>
                Manual barriers (
                <strong className="accent-emerald">{m.barrier_length_m}m line</strong> — {mixPhrase}) save{' '}
                <strong className="accent-emerald">{m.contained_intact_pct}%</strong> of sector forest (
                <strong>{m.rescued_ha} ha</strong> rescued) vs.{' '}
                <strong className="danger-text">{m.baseline_intact_pct}%</strong> intact without intervention.
              </>
            ) : (
              <>
                Uncontained simulation active ({ignitionCount} {ignitionCount === 1 ? 'ignition' : 'ignitions'}).{' '}
                <strong className="danger-text">{m.baseline_burned_ha} ha</strong> projected to burn (
                <strong className="danger-text">{m.baseline_intact_pct}%</strong> intact). Paint manual lines or add trucks!
              </>
            )
          ) : (
            <>
              With <strong>{nTrucks} {nTrucks === 1 ? 'fire truck' : 'fire trucks'}</strong>, cutting a{' '}
              <strong className="accent-emerald">{m.barrier_length_m}m line</strong> ({mixPhrase}) along{' '}
              <strong className="accent-cyan">{optimization.nearest_ridge}</strong> saves{' '}
              <strong className="accent-emerald">{m.contained_intact_pct}%</strong> of sector forest (
              <strong>{m.rescued_ha} ha</strong> rescued,{' '}
              <strong>{m.corridor_saved_pct}%</strong> of burn prevented) vs.{' '}
              <strong className="danger-text">{m.baseline_intact_pct}%</strong> intact without intervention.
            </>
          )}
        </p>
      </div>

      <div className="kpi-grid">
        <VelocityTiltCard className="kpi-card emerald">
          <span className="kpi-label">Forest Rescued</span>
          <strong className="kpi-val">{m.rescued_ha} ha</strong>
          <span className="kpi-sub">{m.corridor_saved_pct}% of burn stopped</span>
        </VelocityTiltCard>
        <VelocityTiltCard className="kpi-card rose">
          <span className="kpi-label">Contained vs Uncontained</span>
          <strong className="kpi-val">
            {m.contained_burned_ha} <span className="kpi-slash">/ {m.baseline_burned_ha} ha</span>
          </strong>
          <span className="kpi-sub">WUI Asset Saved: {m.wui_saved_pct}%</span>
        </VelocityTiltCard>
      </div>

      <div className="panel-section">
        <div className="section-title-row">
          <div className="section-title">
            <Flame size={14} className="icon-amber" />
            <span>120-Min Burn Trajectory (ha)</span>
          </div>
          <span className="chart-legend-mini">
            <span className="dot-rose">Uncontained</span>
            <span className="dot-emerald">PyroBreak RL</span>
          </span>
        </div>
        <svg viewBox={`0 0 ${chartW} ${chartH}`} className="burn-chart-svg" role="img" aria-label="Burned hectares over time">
          <line x1="6" y1={chartH - 12} x2={chartW - 8} y2={chartH - 12} className="chart-axis" />
          <line x1="6" y1="10" x2="6" y2={chartH - 12} className="chart-axis" />
          <polyline
            fill="none"
            stroke="#f43f5e"
            strokeWidth="2"
            strokeDasharray="4 3"
            points={toPolyline(baseCurve)}
          />
          <polyline
            fill="none"
            stroke="#10b981"
            strokeWidth="2.5"
            points={toPolyline(contCurve)}
          />
          <text x="6" y={chartH - 1} className="chart-tick">0m</text>
          <text x={chartW / 2 - 8} y={chartH - 1} className="chart-tick">60m</text>
          <text x={chartW - 28} y={chartH - 1} className="chart-tick">120m</text>
          <text x="10" y="13" className="chart-tick">{Math.round(maxHa)} ha</text>
        </svg>
      </div>

      <div className="panel-section">
        <div className="section-title">
          <BrainCircuit size={14} className="icon-cyan" />
          <span>Crew Unit Assignments ({optimization.segments.length}/{nTrucks})</span>
        </div>
        {optimization.segments.length > 0 ? (
          <div className="truck-list">
            {optimization.segments.map((seg, i) => (
              <div key={`${seg.truck_id}-${i}`} className="truck-row">
                <span className={`truck-badge type-${seg.action_type}`}>
                  {seg.manual ? 'MAN' : `T${seg.truck_id}`}
                </span>
                <span className="truck-action">{seg.action_name}</span>
                <span className="truck-len">{seg.length_m}m ({seg.cells.length} cells)</span>
              </div>
            ))}
          </div>
        ) : (
          <div className="muted" style={{ fontSize: '0.73rem' }}>
            No automated dispatch units active. Increase trucks or paint manual breaks on the map.
          </div>
        )}
      </div>

      <div className="panel-section">
        <div className="section-title">
          <span>Habitat &amp; Fuel Saved (ha)</span>
        </div>
        <div className="fuel-bars">
          {m.by_fuel.slice(0, 4).map((f) => {
            const pct = f.baseline_burned_ha > 0 ? Math.min(100, (f.saved_ha / f.baseline_burned_ha) * 100) : 0;
            return (
              <div key={f.id} className="fuel-bar-item">
                <div className="fuel-bar-head">
                  <span>{f.label}</span>
                  <span>
                    <strong>{f.saved_ha} ha</strong> saved / {f.baseline_burned_ha} ha risk
                  </span>
                </div>
                <div className="fuel-bar-track">
                  <div
                    className="fuel-bar-fill"
                    style={{ width: `${pct}%`, backgroundColor: f.color }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {routes && (routes.dispatch_route || routes.evacuation_route) && (
        <div className="panel-section">
          <div className="section-title">
            <RouteIcon size={14} className="icon-cyan" />
            <span>OSM Road Dispatch &amp; WUI Evacuation</span>
          </div>
          {routes.dispatch_route && (
            <div className="route-card">
              <div>
                <strong>{routes.dispatch_route.hub_name}</strong> → Barrier Access
              </div>
              <div className="muted">
                {routes.dispatch_route.distance_km} km via Nilgiris OSM ·{' '}
                <span className="accent-cyan">ETA {routes.dispatch_route.eta_min} min</span>
              </div>
            </div>
          )}
          {routes.evacuation_route && (
            <div className="route-card evac">
              <div className="evac-head">
                <AlertTriangle size={13} />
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
          <span>Optimizer</span>
          <span>Maskable PPO + EvoSearch ({optimization.strategies_evaluated} rollouts · {optimization.solve_ms}ms)</span>
        </div>
        {ppoMeta && (
          <div className="diag-row">
            <span>RL Model Benchmark</span>
            <span>PPO Eval {ppoMeta.maskable_ppo_saved_pct}% vs Random {ppoMeta.random_masked_saved_pct}%</span>
          </div>
        )}
      </div>
    </aside>
  );
};
