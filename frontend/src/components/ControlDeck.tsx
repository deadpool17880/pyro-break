import React, { useEffect, useRef, useState } from 'react';
import { Flame, Globe, Layers, RotateCcw, Sliders, Truck } from 'lucide-react';
import {
  ActionMode,
  BasemapMode,
  MapLayerMode,
  SectorData,
  SectorMeta,
  SimElementParams,
} from '../types';
import { WindCompass } from './WindCompass';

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
    el.style.setProperty('--attr-min', String(min));
    el.style.setProperty('--attr-max', String(max));
    el.style.setProperty('--control-value', String(value));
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
  onRelocateSector: (lat: number, lon: number) => void;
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

  return (
    <aside className="control-deck" aria-label="Wildfire simulation and element controls">
      {/* Sector Presets & Global Jump */}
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

      {/* Category Tabs */}
      <div className="deck-tabs" role="tablist" aria-label="Control categories">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'elements'}
          className={`deck-tab ${tab === 'elements' ? 'active' : ''}`}
          onClick={() => setTab('elements')}
        >
          <Sliders size={13} />
          <span>Elements</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'tactics'}
          className={`deck-tab ${tab === 'tactics' ? 'active' : ''}`}
          onClick={() => setTab('tactics')}
        >
          <Truck size={13} />
          <span>Tactics &amp; AI</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'layers'}
          className={`deck-tab ${tab === 'layers' ? 'active' : ''}`}
          onClick={() => setTab('layers')}
        >
          <Layers size={13} />
          <span>Map Layers</span>
        </button>
      </div>

      {tab === 'elements' && (
        <div className="panel-section">
          <div className="section-title-row">
            <div className="section-title">
              <span>Weather &amp; Terrain Physics</span>
            </div>
            <div className="btn-pair">
              <button
                type="button"
                className="mini-ghost-btn"
                onClick={onSyncWeather}
                title={`Sync weather from ${activeSector.weather.station}`}
              >
                <RotateCcw size={11} />
                <span>Sync</span>
              </button>
              <button
                type="button"
                className="mini-ghost-btn"
                onClick={onResetDefaults}
                title="Reset all physics multipliers & weather to active wildfire preset"
              >
                <span>Defaults</span>
              </button>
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
            label="Ember Crown Spotting"
            value={params.spottingMult}
            min={0}
            max={2.0}
            step={0.2}
            unit="×"
            accent="amber"
            onChange={(v) => onUpdateParam('spottingMult', v)}
          />
        </div>
      )}

      {tab === 'tactics' && (
        <div className="panel-section">
          <div className="section-title">
            <Truck size={14} className="icon-emerald" />
            <span>Crews, Budget &amp; Strategy</span>
          </div>

          <RangeControl
            id="trucks-slider"
            label="Fire Trucks / Crews"
            value={params.nTrucks}
            min={0}
            max={6}
            step={1}
            unit={params.nTrucks === 1 ? ' Truck' : ' Trucks'}
            accent="emerald"
            onChange={(v) => onUpdateParam('nTrucks', v)}
          />

          <RangeControl
            id="lead-time-slider"
            label="Crew Arrival Lead Time"
            value={params.leadTimeMin}
            min={5}
            max={40}
            step={1}
            unit=" min"
            accent="emerald"
            onChange={(v) => onUpdateParam('leadTimeMin', v)}
          />

          <RangeControl
            id="budget-mult-slider"
            label="Line Capacity Multiplier"
            value={params.budgetMult}
            min={0.5}
            max={2.0}
            step={0.1}
            unit="×"
            accent="cyan"
            onChange={(v) => onUpdateParam('budgetMult', v)}
          />

          <div className="mode-pills" role="group" aria-label="AI Containment Strategy">
            {(
              [
                ['auto', 'Auto RL Mix'],
                ['firebreak', 'Firebreak'],
                ['wetline', 'Wetline'],
                ['backburn', 'Backburn'],
                ['manual', 'Manual Only'],
              ] as [ActionMode, string][]
            ).map(([mode, lbl]) => (
              <button
                key={mode}
                type="button"
                className={`pill-btn ${params.actionMode === mode ? 'active' : ''}`}
                onClick={() => onUpdateParam('actionMode', mode)}
              >
                {lbl}
              </button>
            ))}
          </div>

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
                <button type="button" className="mini-ghost-btn" onClick={onClearManualEdits}>
                  Clear Paint
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {tab === 'layers' && (
        <div className="panel-section">
          <div className="section-title">
            <Layers size={14} className="icon-cyan" />
            <span>Basemap &amp; Data Overlays</span>
          </div>

          <div className="mode-pills" role="group" aria-label="Map tile style">
            {(
              [
                ['topo', 'World Topo'],
                ['osm', 'OSM Street'],
                ['satellite', 'Satellite'],
                ['relief', 'Dark Relief'],
              ] as [BasemapMode, string][]
            ).map(([mode, lbl]) => (
              <button
                key={mode}
                type="button"
                className={`pill-btn ${basemapMode === mode ? 'active' : ''}`}
                onClick={() => onBasemapChange(mode)}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="mode-pills" role="group" aria-label="Grid data overlay">
            {(
              [
                ['fuel', 'Fuel Mosaic'],
                ['ndvi', 'NDVI Dryness'],
                ['slope', 'SRTM Slope'],
                ['ppo', 'PPO Policy'],
                ['none', 'Raw Map'],
              ] as [MapLayerMode, string][]
            ).map(([mode, lbl]) => (
              <button
                key={mode}
                type="button"
                className={`pill-btn ${layerMode === mode ? 'active' : ''}`}
                onClick={() => onLayerModeChange(mode)}
              >
                {lbl}
              </button>
            ))}
          </div>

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
            <label className="check-row">
              <input type="checkbox" checked={showGhostPlume} onChange={onToggleGhost} />
              <span>Show Uncontained Ghost Plume</span>
            </label>
            <label className="check-row">
              <input type="checkbox" checked={showRoutes} onChange={onToggleRoutes} />
              <span>Show OSM Dispatch &amp; Evac Routes</span>
            </label>
            <label className="check-row">
              <input type="checkbox" checked={showRidges} onChange={onToggleRidges} />
              <span>Show Topographic Ridge Labels</span>
            </label>
          </div>
        </div>
      )}

      <div className="panel-section legend-mini">
        <div className="legend-row"><span className="swatch fb" /> Firebreak (Cleared Strip)</div>
        <div className="legend-row"><span className="swatch wl" /> Wetline (Water / Retardant)</div>
        <div className="legend-row"><span className="swatch bb" /> Backburn (Controlled Burnout)</div>
        <div className="legend-row"><span className="swatch ghost" /> Uncontained Burn Projection</div>
      </div>
    </aside>
  );
};
