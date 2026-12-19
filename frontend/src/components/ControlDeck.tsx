import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, CloudFog, Flame, Globe, Info, Layers, RotateCcw, Sliders, Truck, Wind } from 'lucide-react';
import {
  ActionMode,
  BasemapMode,
  DataProvenance,
  MapLayerMode,
  MissionStrategyId,
  SectorData,
  SectorMeta,
  SimElementParams,
} from '../types';
import { WindCompass } from './WindCompass';
import { HoldConfirmButton, ProgressButton, TabPillGlide, ToggleSquash } from './MotionUI';

interface RangeControlProps {
  id: string;
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit: string;
  accent?: 'amber' | 'cyan' | 'emerald';
  onChange: (val: number) => void;
}

const RangeControl: React.FC<RangeControlProps> = ({
  id,
  label,
  value,
  min,
  max,
  step = 1,
  unit,
  accent = 'amber',
  onChange,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    const clamped = Math.max(min, Math.min(max, value));
    el.style.setProperty('--attr-min', String(min));
    el.style.setProperty('--attr-max', String(max));
    el.style.setProperty('--control-value', String(clamped));
  }, [value, min, max]);

  return (
    <div className={`range-field accent-${accent}`}>
      <div className="range-header">
        <label htmlFor={id}>{label}</label>
        <span className="range-value">{value}{unit}</span>
      </div>
      <input
        ref={inputRef}
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={`${value}${unit}`}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
};

interface ControlDeckProps {
  sectors: SectorMeta[];
  activeSector: SectorData;
  provenance?: DataProvenance;
  params: SimElementParams;
  basemapMode: BasemapMode;
  layerMode: MapLayerMode;
  overlayOpacity: number;
  ignitionCount: number;
  manualEditCount: number;
  showGhostPlume: boolean;
  showRoutes: boolean;
  showRidges: boolean;
  onSelectSector: (sec: SectorMeta) => void;
  onRelocateSector: (lat: number, lon: number, sectorId?: string) => void;
  onUpdateParam: <K extends keyof SimElementParams>(key: K, val: SimElementParams[K]) => void;
  onBasemapChange: (m: BasemapMode) => void;
  onLayerModeChange: (m: MapLayerMode) => void;
  onOverlayOpacityChange: (v: number) => void;
  onToggleGhost: () => void;
  onToggleRoutes: () => void;
  onToggleRidges: () => void;
  onSyncWeather: () => void;
  onResetDefaults: () => void;
  onClearExtraFires: () => void;
  onClearManualEdits: () => void;
}

const WORLD_QUICK_SPOTS = [
  { label: 'Bandipur', lat: 11.666, lon: 76.628 },
  { label: 'Wayanad', lat: 11.685, lon: 76.132 },
  { label: 'Sierra CA', lat: 39.812, lon: -121.438 },
];

export const ControlDeck: React.FC<ControlDeckProps> = ({
  sectors,
  activeSector,
  provenance,
  params,
  basemapMode,
  layerMode,
  overlayOpacity,
  ignitionCount,
  manualEditCount,
  showGhostPlume,
  showRoutes,
  showRidges,
  onSelectSector,
  onRelocateSector,
  onUpdateParam,
  onBasemapChange,
  onLayerModeChange,
  onOverlayOpacityChange,
  onToggleGhost,
  onToggleRoutes,
  onToggleRidges,
  onSyncWeather,
  onResetDefaults,
  onClearExtraFires,
  onClearManualEdits,
}) => {
  const [tab, setTab] = useState<'elements' | 'tactics' | 'layers'>('elements');
  const [showCaveats, setShowCaveats] = useState<boolean>(false);

  return (
    <aside className="control-deck" aria-label="Wildfire simulation and element controls">
      <div className="panel-section">
        <div className="section-title-row">
          <div className="section-title">
            <Flame size={14} className="icon-amber" />
            <span>Target Zone (Click Map Anywhere)</span>
          </div>
        </div>
        <div className="sector-grid">
          {sectors.map((sec) => {
            const isActive = activeSector.sector_id === sec.id;
            return (
              <button
                key={sec.id}
                type="button"
                className={`sector-btn ${isActive ? 'active' : ''}`}
                onClick={() => onSelectSector(sec)}
                title={sec.subtitle}
              >
                <span className="sector-btn-title">{sec.name.split('–')[0]}</span>
                <span className="sector-btn-sub">{sec.station.split(' ')[0]}</span>
              </button>
            );
          })}
        </div>
        <div className="world-jumps">
          <Globe size={12} className="icon-cyan" />
          {WORLD_QUICK_SPOTS.map((w) => (
            <button
              key={w.label}
              type="button"
              className="mini-chip-btn"
              onClick={() => onRelocateSector(w.lat, w.lon)}
              title={`Jump sector to ${w.label} (${w.lat}, ${w.lon})`}
            >
              {w.label}
            </button>
          ))}
        </div>
      </div>

      {/* Category Tabs with Measured Tab Pill Glide */}
      <TabPillGlide<'elements' | 'tactics' | 'layers'>
        className="deck-tabs"
        pillClassName="deck-tab-glide-pill"
        btnClassName="deck-tab"
        role="tablist"
        ariaLabel="Control categories"
        value={tab}
        onChange={setTab}
        items={[
          { id: 'elements', label: <><Sliders size={13} /><span>Elements</span></> },
          { id: 'tactics', label: <><Truck size={13} /><span>Tactics &amp; AI</span></> },
          { id: 'layers', label: <><Layers size={13} /><span>Layers</span></> },
        ]}
      />

      {tab === 'elements' && (
        <div className="panel-section handoff-fade">
          <div className="section-title-row">
            <div className="section-title">
              <span>Weather &amp; Terrain Physics</span>
            </div>
            <div className="btn-pair">
              <ProgressButton
                className="mini-ghost-btn"
                busyLabel="Syncing…"
                doneLabel="Synced"
                onClick={onSyncWeather}
                title={`Sync weather from ${activeSector.weather.station}`}
              >
                <RotateCcw size={11} />
                <span>Sync</span>
              </ProgressButton>
              <HoldConfirmButton
                className="mini-ghost-btn"
                holdMs={550}
                onConfirm={onResetDefaults}
                title="Hold 0.55s to reset physics multipliers to default"
              >
                <span>Hold Reset</span>
              </HoldConfirmButton>
            </div>
          </div>

          <WindCompass
            windFromDeg={params.windFromDeg}
            windSpeedKmh={params.windSpeedKmh}
            onChangeDeg={(deg) => onUpdateParam('windFromDeg', deg)}
          />

          <RangeControl
            id="wind-speed-slider"
            label="Wind Speed (10m)"
            value={params.windSpeedKmh}
            min={0}
            max={75}
            step={1}
            unit=" km/h"
            accent="cyan"
            onChange={(v) => onUpdateParam('windSpeedKmh', v)}
          />

          <RangeControl
            id="wind-dir-slider"
            label="Wind Bearing (From)"
            value={params.windFromDeg}
            min={0}
            max={355}
            step={5}
            unit="°"
            accent="cyan"
            onChange={(v) => onUpdateParam('windFromDeg', v)}
          />

          <RangeControl
            id="temp-slider"
            label="Air Temperature"
            value={params.temperatureC}
            min={10}
            max={46}
            step={1}
            unit="°C"
            accent="amber"
            onChange={(v) => onUpdateParam('temperatureC', v)}
          />

          <RangeControl
            id="humidity-slider"
            label="Relative Humidity"
            value={params.relHumidityPct}
            min={10}
            max={90}
            step={1}
            unit="%"
            accent="cyan"
            onChange={(v) => onUpdateParam('relHumidityPct', v)}
          />

          <RangeControl
            id="dryness-mult-slider"
            label="Fuel Dryness Multiplier"
            value={params.drynessMult}
            min={0.4}
            max={1.8}
            step={0.1}
            unit="×"
            accent="amber"
            onChange={(v) => onUpdateParam('drynessMult', v)}
          />

          <RangeControl
            id="slope-mult-slider"
            label="Terrain Slope Force"
            value={params.slopeMult}
            min={0}
            max={2.0}
            step={0.1}
            unit="×"
            accent="emerald"
            onChange={(v) => onUpdateParam('slopeMult', v)}
          />

          <RangeControl
            id="spotting-mult-slider"
            label="Ember Spot Jumps (1–3 cells)"
            value={params.spottingMult}
            min={0}
            max={2.0}
            step={0.2}
            unit="×"
            accent="amber"
            onChange={(v) => onUpdateParam('spottingMult', v)}
          />

          <div className="sub-divider">
            <Wind size={12} className="icon-cyan" />
            <span>Mid-Run Weather Shift</span>
          </div>

          <RangeControl
            id="wind-shift-step-slider"
            label="Shift Step (0 = off)"
            value={params.windShiftStep}
            min={0}
            max={30}
            step={1}
            unit={params.windShiftStep > 0 ? ` (${params.windShiftStep * 10}m)` : ' (off)'}
            accent="cyan"
            onChange={(v) => onUpdateParam('windShiftStep', v)}
          />

          <RangeControl
            id="wind-veer-slider"
            label="Wind Veer Angle"
            value={params.windVeerDeg}
            min={-90}
            max={120}
            step={5}
            unit="°"
            accent="cyan"
            onChange={(v) => onUpdateParam('windVeerDeg', v)}
          />

          <RangeControl
            id="moisture-drop-slider"
            label="Post-Shift Moisture Drop"
            value={Math.round(params.moistureDrop * 100)}
            min={0}
            max={35}
            step={1}
            unit="%"
            accent="amber"
            onChange={(v) => onUpdateParam('moistureDrop', v / 100)}
          />
        </div>
      )}

      {tab === 'tactics' && (
        <div className="panel-section handoff-fade">
          <div className="section-title">
            <Truck size={14} className="icon-emerald" />
            <span>Strategy, Crews &amp; Twists</span>
          </div>

          <div className="field-caption">Displayed Map Strategy (A/B/C)</div>
          <TabPillGlide<MissionStrategyId>
            className="mode-pills three-col"
            btnClassName="pill-btn"
            ariaLabel="Displayed simulation strategy"
            value={params.activeStrategy}
            onChange={(s) => onUpdateParam('activeStrategy', s)}
            items={[
              { id: 'pyro_break', label: 'Pyro-Break' },
              { id: 'naive', label: 'Naive' },
              { id: 'none', label: 'Baseline' },
            ]}
          />

          <div className="toggle-checks compact-card">
            <div className="sub-divider tight">
              <CloudFog size={12} className="icon-cyan" />
              <span>Scenario Twists &amp; Counterfactuals</span>
            </div>
            <ToggleSquash
              checked={params.fogOcclusion}
              onChange={() => onUpdateParam('fogOcclusion', !params.fogOcclusion)}
              label="Fog / Low-Visibility Twist (risk priors)"
            />
            <ToggleSquash
              checked={params.crew2RidgePrestage}
              onChange={() => onUpdateParam('crew2RidgePrestage', !params.crew2RidgePrestage)}
              label="Crew 2 Ridge Pre-Staging (counterfactual)"
            />
            <ToggleSquash
              checked={params.enableBackburn}
              onChange={() => onUpdateParam('enableBackburn', !params.enableBackburn)}
              label="Allow Ridge Backburn (escape risk)"
            />
          </div>

          <RangeControl
            id="trucks-slider"
            label="Active Ground Crews"
            value={params.nTrucks}
            min={0}
            max={6}
            step={1}
            unit={params.nTrucks === 1 ? ' Crew' : ' Crews'}
            accent="emerald"
            onChange={(v) => onUpdateParam('nTrucks', v)}
          />

          <RangeControl
            id="crew-cap-slider"
            label="Crew Capacity Before Refill"
            value={params.crewCapacity}
            min={2}
            max={8}
            step={1}
            unit=" cuts"
            accent="emerald"
            onChange={(v) => onUpdateParam('crewCapacity', v)}
          />

          <RangeControl
            id="seed-slider"
            label="Scenario Seed (CRN)"
            value={params.seed}
            min={1}
            max={99}
            step={1}
            unit=""
            accent="cyan"
            onChange={(v) => onUpdateParam('seed', v)}
          />

          <RangeControl
            id="mc-runs-slider"
            label="Monte Carlo Runs"
            value={params.mcRuns}
            min={6}
            max={24}
            step={2}
            unit=" seeds"
            accent="cyan"
            onChange={(v) => onUpdateParam('mcRuns', v)}
          />

          <div className="field-caption">RL Barrier Preference</div>
          <TabPillGlide<ActionMode>
            className="mode-pills"
            btnClassName="pill-btn"
            ariaLabel="AI Containment Strategy"
            value={params.actionMode}
            onChange={(mode) => onUpdateParam('actionMode', mode)}
            items={[
              { id: 'auto', label: 'Auto RL Mix' },
              { id: 'firebreak', label: 'Firebreak' },
              { id: 'wetline', label: 'Wetline' },
              { id: 'backburn', label: 'Backburn' },
              { id: 'manual', label: 'Manual Only' },
            ]}
          />

          <div className="edit-status-box">
            <span>
              <strong>{ignitionCount}</strong> {ignitionCount === 1 ? 'fire start' : 'fire starts'} ·{' '}
              <strong>{manualEditCount}</strong> painted cells
            </span>
            <div className="btn-pair">
              {ignitionCount > 1 && (
                <button type="button" className="mini-ghost-btn" onClick={onClearExtraFires}>
                  1 Fire
                </button>
              )}
              {manualEditCount > 0 && (
                <HoldConfirmButton className="mini-ghost-btn" holdMs={550} onConfirm={onClearManualEdits}>
                  Hold Clear Paint
                </HoldConfirmButton>
              )}
            </div>
          </div>
        </div>
      )}

      {tab === 'layers' && (
        <div className="panel-section handoff-fade">
          <div className="section-title">
            <Layers size={14} className="icon-cyan" />
            <span>Basemap &amp; Data Overlays</span>
          </div>

          <TabPillGlide<BasemapMode>
            className="mode-pills"
            btnClassName="pill-btn"
            ariaLabel="Map tile style"
            value={basemapMode}
            onChange={onBasemapChange}
            items={[
              { id: 'topo', label: 'Google Topo' },
              { id: 'osm', label: 'Google Street' },
              { id: 'satellite', label: 'NASA Worldview' },
              { id: 'relief', label: 'Offline Relief' },
            ]}
          />

          <TabPillGlide<MapLayerMode>
            className="mode-pills"
            btnClassName="pill-btn"
            ariaLabel="Grid data overlay"
            value={layerMode}
            onChange={onLayerModeChange}
            items={[
              { id: 'fuel', label: 'Fuel Mosaic' },
              { id: 'risk', label: 'Risk Prior' },
              { id: 'ndvi', label: 'NDVI Dryness' },
              { id: 'slope', label: 'SRTM Slope' },
              { id: 'ppo', label: 'PPO Policy' },
              { id: 'none', label: 'Raw Map' },
            ]}
          />

          <RangeControl
            id="overlay-opacity-slider"
            label="Overlay Opacity"
            value={Math.round(overlayOpacity * 100)}
            min={0}
            max={95}
            step={5}
            unit="%"
            accent="cyan"
            onChange={(v) => onOverlayOpacityChange(v / 100)}
          />

          <div className="toggle-checks">
            <ToggleSquash checked={showGhostPlume} onChange={onToggleGhost} label="Show Uncontained Ghost Plume" />
            <ToggleSquash checked={showRoutes} onChange={onToggleRoutes} label="Show OSM Dispatch & Evac Routes" />
            <ToggleSquash checked={showRidges} onChange={onToggleRidges} label="Show Topographic Ridge Labels" />
          </div>
        </div>
      )}

      {provenance && (
        <div className="panel-section provenance-card">
          <div className="section-title-row">
            <div className="section-title">
              <Info size={12} className="icon-cyan" />
              <span>Data &amp; Nilgiris Caveats</span>
            </div>
            <button
              type="button"
              className="mini-ghost-btn"
              onClick={() => setShowCaveats((v) => !v)}
              aria-expanded={showCaveats}
            >
              {showCaveats ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
              <span>{showCaveats ? 'Hide' : 'Details'}</span>
            </button>
          </div>
          <div className="prov-status">
            <span className="prov-pill">{provenance.status.replace(/_/g, ' ')}</span>
            <span>{provenance.grid_spec}</span>
          </div>
          <p className="prov-note">
            Proxy fuel classes do not isolate Shola vs. plantations; roads set crew cost (not auto firebreaks); ERA5/VIIRS remain regional forcing.
          </p>
          {showCaveats && (
            <div className="prov-details handoff-fade">
              {provenance.firms_validation && (
                <div className="prov-firms">
                  <strong>FIRMS Validation ({provenance.firms_validation.matched_hotspots} pts):</strong>{' '}
                  elev {provenance.firms_validation.mean_elev_m}m · slope {provenance.firms_validation.mean_slope_deg}° · proxy risk{' '}
                  {provenance.firms_validation.mean_risk_proxy}
                </div>
              )}
              <div className="prov-clean">
                Cleaning: {provenance.cleaning.firms_valid_rows}/{provenance.cleaning.firms_raw_rows} FIRMS valid ·{' '}
                {provenance.cleaning.firms_dropped_dupes} dupes removed · DEM {provenance.cleaning.dem_native_shape.join('×')}
              </div>
              <ul className="prov-caveat-list">
                {provenance.caveats.map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      <div className="panel-section legend-mini">
        <div className="legend-row"><span className="swatch fb" /> Firebreak (Cleared Strip)</div>
        <div className="legend-row"><span className="swatch wl" /> Wetline (Water / Retardant)</div>
        <div className="legend-row"><span className="swatch bb" /> Backburn (Escape Risk Tracked)</div>
        <div className="legend-row"><span className="swatch ghost" /> Uncontained Baseline Projection</div>
        <div className="legend-row"><span className="swatch spot" /> Ember Spot Jump (1–3 cells)</div>
      </div>
    </aside>
  );
};
