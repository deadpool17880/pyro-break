import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Flame, Radio, Shield } from 'lucide-react';
import { ControlDeck } from './components/ControlDeck';
import { DecisionPanel } from './components/DecisionPanel';
import { SkeletonBlock } from './components/MotionUI';
import { NilgirisMap } from './components/NilgirisMap';
import { TimelineBar } from './components/TimelineBar';
import { CELL_COUNT, GRID_SIZE, MAX_MINUTES } from './engine/firePhysics';
import {
  BasemapMode,
  BootstrapPayload,
  BrushTool,
  MapLayerMode,
  MissionBenchmarkResult,
  OptimizationResult,
  RouteData,
  SectorData,
  SectorMeta,
  SimElementParams,
} from './types';

const DEFAULT_ELEMENTS: SimElementParams = {
  windSpeedKmh: 30,
  windFromDeg: 225,
  temperatureC: 28,
  relHumidityPct: 34,
  drynessMult: 1.0,
  slopeMult: 1.0,
  spottingMult: 1.0,
  nTrucks: 3,
  leadTimeMin: 20,
  budgetMult: 1.0,
  actionMode: 'auto',
  windShiftStep: 12,
  windVeerDeg: 55,
  moistureDrop: 0.14,
  fogOcclusion: false,
  crew2RidgePrestage: true,
  enableBackburn: true,
  crewCapacity: 4,
  seed: 42,
  mcRuns: 12,
  activeStrategy: 'pyro_break',
};

export function App() {
  const [bootstrap, setBootstrap] = useState<BootstrapPayload | null>(null);
  const [sector, setSector] = useState<SectorData | null>(null);
  const [fuelOverride, setFuelOverride] = useState<number[] | null>(null);
  const [manualBarrier, setManualBarrier] = useState<number[]>(() => new Array(CELL_COUNT).fill(0));
  const [ignitionPoints, setIgnitionPoints] = useState<[number, number][]>([[38, 28]]);

  const [params, setParams] = useState<SimElementParams>(DEFAULT_ELEMENTS);
  const [basemapMode, setBasemapMode] = useState<BasemapMode>('topo');
  const [layerMode, setLayerMode] = useState<MapLayerMode>('fuel');
  const [overlayOpacity, setOverlayOpacity] = useState<number>(0.48);
  const [brushTool, setBrushTool] = useState<BrushTool>('ignite');

  const [showGhostPlume, setShowGhostPlume] = useState<boolean>(true);
  const [showRoutes, setShowRoutes] = useState<boolean>(true);
  const [showRidges, setShowRidges] = useState<boolean>(true);

  const [optimization, setOptimization] = useState<OptimizationResult | null>(null);
  const [benchmark, setBenchmark] = useState<MissionBenchmarkResult | null>(null);
  const [routes, setRoutes] = useState<RouteData | null>(null);
  const [currentMinute, setCurrentMinute] = useState<number>(MAX_MINUTES);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isLoadingSector, setIsLoadingSector] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [focusedCell, setFocusedCell] = useState<[number, number] | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef<number>(0);

  // Initialize simulation Web Worker
  useEffect(() => {
    const worker = new Worker(new URL('./engine/simWorker.ts', import.meta.url), {
      type: 'module',
    });
    worker.onmessage = (
      event: MessageEvent<{ reqId: number; result: OptimizationResult; benchmark: MissionBenchmarkResult }>
    ) => {
      if (event.data.reqId !== reqIdRef.current) return;
      setOptimization(event.data.result);
      setBenchmark(event.data.benchmark);
    };
    workerRef.current = worker;
    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  // Load initial Nilgiris GIS bootstrap + Maskable PPO weights
  useEffect(() => {
    let active = true;
    fetch('/api/bootstrap')
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<BootstrapPayload>;
      })
      .then((payload) => {
        if (!active) return;
        setBootstrap(payload);
        setSector(payload.default_sector);
        setFuelOverride([...payload.default_sector.fuel_type]);
        setIgnitionPoints([payload.default_sector.default_ignition]);
        const w = payload.default_sector.weather;
        setParams((prev) => ({
          ...prev,
          windSpeedKmh: Math.max(30, Math.round(w.wind_speed_kmh)),
          windFromDeg: Math.round(w.wind_from_deg),
          temperatureC: Math.max(24, Math.round(w.temperature_c)),
          relHumidityPct: Math.min(34, Math.max(22, Math.round(w.rel_humidity_pct))),
        }));
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(`Unable to connect to PyroBreak RL API (${String(err)})`);
      });
    return () => {
      active = false;
    };
  }, []);

  const manualEditCount = useMemo(() => {
    let cnt = 0;
    for (let i = 0; i < manualBarrier.length; i++) {
      if (manualBarrier[i] > 0) cnt++;
    }
    if (sector && fuelOverride) {
      for (let i = 0; i < sector.fuel_type.length; i++) {
        if (fuelOverride[i] !== sector.fuel_type[i]) cnt++;
      }
    }
    return cnt;
  }, [manualBarrier, fuelOverride, sector]);

  // Trigger real-time worker re-optimization whenever any element changes
  useEffect(() => {
    if (!sector || !bootstrap || !workerRef.current) return;
    const reqId = ++reqIdRef.current;
    workerRef.current.postMessage({
      reqId,
      sector,
      fuelOverride,
      manualBarrier,
      ignitionPoints,
      params,
      ppoWeights: bootstrap.ppo_weights,
    });
  }, [bootstrap, sector, fuelOverride, manualBarrier, ignitionPoints, params]);

  // Debounced NetworkX OSM road dispatch & evacuation route update
  useEffect(() => {
    if (!sector || !optimization) return;
    if (optimization.stage === 'instant' && routes !== null) return;

    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      const barrierCells = optimization.segments.flatMap((s) => s.cells);
      fetch('/api/routes', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          sector_bounds: sector.bounds,
          ignition_rc: ignitionPoints[0] ?? sector.default_ignition,
          barrier_cells: barrierCells,
          burned_at: optimization.contained_burned_at,
        }),
      })
        .then((res) => (res.ok ? res.json() : null))
        .then((data: RouteData | null) => {
          if (data) setRoutes(data);
        })
        .catch(() => {
          // Ignore AbortError or transient network interruption
        });
    }, 220);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [sector, ignitionPoints, optimization]);

  // Fire progression playback loop (10-min intervals up to 360m)
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      setCurrentMinute((prev) => {
        if (prev >= MAX_MINUTES) {
          setIsPlaying(false);
          return MAX_MINUTES;
        }
        return Math.min(MAX_MINUTES, prev + 10);
      });
    }, 240);
    return () => window.clearInterval(id);
  }, [isPlaying]);

  const applySectorLoad = useCallback((data: SectorData) => {
    setSector(data);
    setFuelOverride([...data.fuel_type]);
    setManualBarrier(new Array(CELL_COUNT).fill(0));
    setIgnitionPoints([data.default_ignition]);
    setRoutes(null);
    setFocusedCell(null);
    setCurrentMinute(MAX_MINUTES);
    setIsPlaying(false);
    setIsLoadingSector(false);
  }, []);

  const handleSelectSector = useCallback(
    (meta: SectorMeta) => {
      setIsLoadingSector(true);
      fetch(
        `/api/sector?lat=${meta.center_lat}&lon=${meta.center_lon}&sector_id=${encodeURIComponent(meta.id)}`
      )
        .then((res) => res.json() as Promise<SectorData>)
        .then(applySectorLoad)
        .catch(() => setIsLoadingSector(false));
    },
    [applySectorLoad]
  );

  const handleRelocateSector = useCallback(
    (lat: number, lon: number, sectorId?: string) => {
      setIsLoadingSector(true);
      const q = sectorId
        ? `/api/sector?lat=${lat.toFixed(5)}&lon=${lon.toFixed(5)}&sector_id=${encodeURIComponent(sectorId)}`
        : `/api/sector?lat=${lat.toFixed(5)}&lon=${lon.toFixed(5)}`;
      fetch(q)
        .then((res) => res.json() as Promise<SectorData>)
        .then(applySectorLoad)
        .catch(() => setIsLoadingSector(false));
    },
    [applySectorLoad]
  );

  // Ignite literally ANY cell clicked inside grid (ensuring non-burnable cell becomes sparkable dry scrub)
  const handleIgniteLocal = useCallback(
    (row: number, col: number, append: boolean) => {
      if (!sector) return;
      const idx = row * GRID_SIZE + col;
      setFuelOverride((prev) => {
        const cur = prev ? [...prev] : [...sector.fuel_type];
        if (cur[idx] === 0) cur[idx] = 2;
        return cur;
      });
      setIgnitionPoints((prev) => {
        if (!append) return [[row, col]];
        if (prev.some(([r, c]) => r === row && c === col)) return prev;
        return [...prev, [row, col]];
      });
      setCurrentMinute(MAX_MINUTES);
      setIsPlaying(false);
    },
    [sector]
  );

  const handlePaintCell = useCallback(
    (row: number, col: number, tool: BrushTool) => {
      if (!sector) return;
      const idx = row * GRID_SIZE + col;

      if (tool === 'firebreak' || tool === 'wetline' || tool === 'backburn') {
        const barVal = tool === 'firebreak' ? 1 : tool === 'wetline' ? 2 : 3;
        setManualBarrier((prev) => {
          if (prev[idx] === barVal) return prev;
          const next = [...prev];
          next[idx] = barVal;
          return next;
        });
      } else if (tool === 'fuel_euc' || tool === 'fuel_shola' || tool === 'fuel_water') {
        const fVal = tool === 'fuel_euc' ? 3 : tool === 'fuel_shola' ? 1 : 0;
        setFuelOverride((prev) => {
          const base = prev ?? sector.fuel_type;
          if (base[idx] === fVal) return prev;
          const next = [...base];
          next[idx] = fVal;
          return next;
        });
      } else if (tool === 'erase') {
        setManualBarrier((prev) => {
          if (prev[idx] === 0) return prev;
          const next = [...prev];
          next[idx] = 0;
          return next;
        });
        setFuelOverride((prev) => {
          if (!prev || prev[idx] === sector.fuel_type[idx]) return prev;
          const next = [...prev];
          next[idx] = sector.fuel_type[idx];
          return next;
        });
      }
    },
    [sector]
  );

  const handleUpdateParam = useCallback(<K extends keyof SimElementParams>(key: K, val: SimElementParams[K]) => {
    setParams((prev) => ({ ...prev, [key]: val }));
  }, []);

  const handleBasemapChange = useCallback((mode: BasemapMode) => {
    setBasemapMode(mode);
    setOverlayOpacity((cur) => (mode === 'relief' && cur < 0.65 ? 0.74 : mode !== 'relief' && cur > 0.6 ? 0.48 : cur));
  }, []);

  const handleSyncWeather = useCallback(() => {
    if (!sector) return;
    setParams((prev) => ({
      ...prev,
      windSpeedKmh: Math.max(0, Math.min(75, Math.round(sector.weather.wind_speed_kmh))),
      windFromDeg: Math.round(sector.weather.wind_from_deg / 5) * 5,
      temperatureC: Math.max(10, Math.min(46, Math.round(sector.weather.temperature_c))),
      relHumidityPct: Math.max(10, Math.min(90, Math.round(sector.weather.rel_humidity_pct))),
    }));
  }, [sector]);

  const handleResetEdits = useCallback(() => {
    if (!sector) return;
    setFuelOverride([...sector.fuel_type]);
    setManualBarrier(new Array(CELL_COUNT).fill(0));
    setIgnitionPoints((prev) => [prev[0] ?? sector.default_ignition]);
  }, [sector]);

  const handleTogglePlay = useCallback(() => {
    setIsPlaying((playing) => {
      if (!playing && currentMinute >= MAX_MINUTES) {
        setCurrentMinute(0);
      }
      return !playing;
    });
  }, [currentMinute]);

  if (loadError) {
    return (
      <div className="boot-screen error">
        <Flame size={28} className="icon-amber" />
        <h1>PyroBreak RL — Connection Error</h1>
        <p>{loadError}</p>
      </div>
    );
  }

  if (!bootstrap || !sector) {
    return (
      <div className="app-shell">
        <header className="top-bar">
          <div className="brand-group">
            <div className="brand-mark" aria-hidden="true"><Shield size={18} /></div>
            <div>
              <div className="brand-title">
                <strong>PyroBreak RL</strong>
                <span className="mission-pill">Mission 01 · The Fireline</span>
              </div>
              <p className="brand-sub">Hydrating Nilgiris SRTM DEM, reserves &amp; Maskable PPO weights…</p>
            </div>
          </div>
        </header>
        <main className="workspace-grid">
          <aside className="control-deck">
            <div className="panel-section"><SkeletonBlock height={110} /></div>
            <div className="panel-section"><SkeletonBlock height={280} /></div>
          </aside>
          <section className="map-column" style={{ padding: '1rem' }}>
            <SkeletonBlock height="100%" />
          </section>
          <aside className="decision-panel">
            <div className="panel-section"><SkeletonBlock height={90} /></div>
            <div className="panel-section"><SkeletonBlock height={140} /></div>
          </aside>
        </main>
      </div>
    );
  }

  const primaryIgn = ignitionPoints[0] ?? sector.default_ignition;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand-group">
          <div className="brand-mark" aria-hidden="true">
            <Flame size={18} />
          </div>
          <div>
            <div className="brand-title">
              <strong>PyroBreak RL</strong>
              <span className="mission-pill">Mission 01 · The Fireline</span>
            </div>
            <p className="brand-sub">
              Real-Time Wildfire Containment &amp; Physics Control (Rothermel CA + Maskable PPO)
            </p>
          </div>
        </div>

        <div className="top-telemetry">
          <div className="telem-chip">
            <Radio size={13} className="icon-emerald" />
            <span>
              <strong>{sector.name}</strong> · {sector.grid_size}×{sector.grid_size}
            </span>
          </div>
          <div className="telem-chip">
            <span>
              Ignition <strong>[{primaryIgn[0]}, {primaryIgn[1]}]</strong>
              {ignitionPoints.length > 1 ? ` (+${ignitionPoints.length - 1})` : ''} · {params.temperatureC}°C · RH {params.relHumidityPct}%
            </span>
          </div>
        </div>
      </header>

      <main className="workspace-grid">
        <ControlDeck
          sectors={bootstrap.sectors}
          activeSector={sector}
          provenance={sector.data_provenance ?? bootstrap.data_provenance}
          params={params}
          basemapMode={basemapMode}
          layerMode={layerMode}
          overlayOpacity={overlayOpacity}
          ignitionCount={ignitionPoints.length}
          manualEditCount={manualEditCount}
          showGhostPlume={showGhostPlume}
          showRoutes={showRoutes}
          showRidges={showRidges}
          onSelectSector={handleSelectSector}
          onRelocateSector={handleRelocateSector}
          onUpdateParam={handleUpdateParam}
          onBasemapChange={handleBasemapChange}
          onLayerModeChange={setLayerMode}
          onOverlayOpacityChange={setOverlayOpacity}
          onToggleGhost={() => setShowGhostPlume((v) => !v)}
          onToggleRoutes={() => setShowRoutes((v) => !v)}
          onToggleRidges={() => setShowRidges((v) => !v)}
          onSyncWeather={handleSyncWeather}
          onResetDefaults={() => setParams(DEFAULT_ELEMENTS)}
          onClearExtraFires={() => setIgnitionPoints((prev) => [prev[0] ?? sector.default_ignition])}
          onClearManualEdits={handleResetEdits}
        />

        <section className="map-column" aria-label="Interactive Wildfire Tactical Map">
          <NilgirisMap
            bootstrap={bootstrap}
            sector={sector}
            fuelDisplay={fuelOverride ?? sector.fuel_type}
            manualBarrier={manualBarrier}
            ignitionPoints={ignitionPoints}
            optimization={optimization}
            benchmark={benchmark}
            activeStrategy={params.activeStrategy}
            fogOcclusion={params.fogOcclusion}
            windShiftStep={params.windShiftStep}
            windVeerDeg={params.windVeerDeg}
            routes={routes}
            focusedCell={focusedCell}
            currentMinute={currentMinute}
            basemapMode={basemapMode}
            layerMode={layerMode}
            overlayOpacity={overlayOpacity}
            brushTool={brushTool}
            showGhostPlume={showGhostPlume}
            showRoutes={showRoutes}
            showRidges={showRidges}
            windSpeedKmh={params.windSpeedKmh}
            windFromDeg={params.windFromDeg}
            relHumidityPct={params.relHumidityPct}
            onBasemapChange={handleBasemapChange}
            onBrushToolChange={setBrushTool}
            onIgniteLocal={handleIgniteLocal}
            onPaintCell={handlePaintCell}
            onRelocateSector={handleRelocateSector}
            onResetEdits={handleResetEdits}
            onToggleGhost={() => setShowGhostPlume((v) => !v)}
            onToggleRoutes={() => setShowRoutes((v) => !v)}
            onToggleRidges={() => setShowRidges((v) => !v)}
          />
          <TimelineBar
            currentMinute={currentMinute}
            windShiftStep={params.windShiftStep}
            windVeerDeg={params.windVeerDeg}
            isPlaying={isPlaying}
            onChangeMinute={(m) => {
              setIsPlaying(false);
              setCurrentMinute(m);
            }}
            onTogglePlay={handleTogglePlay}
            onReset={() => {
              setIsPlaying(false);
              setCurrentMinute(0);
            }}
          />
        </section>

        <DecisionPanel
          sector={sector}
          provenance={sector.data_provenance ?? bootstrap.data_provenance}
          optimization={optimization}
          benchmark={benchmark}
          activeStrategy={params.activeStrategy}
          currentMinute={currentMinute}
          routes={routes}
          nTrucks={params.nTrucks}
          ignitionPoints={ignitionPoints}
          ppoMeta={bootstrap.ppo_weights?.training_metrics ?? null}
          isLoadingSector={isLoadingSector}
          onTogglePrestage={() => handleUpdateParam('crew2RidgePrestage', !params.crew2RidgePrestage)}
          onFocusCell={(rc) => setFocusedCell(rc)}
        />
      </main>
    </div>
  );
}

export default App;
