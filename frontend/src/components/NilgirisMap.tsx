import React, { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  Crosshair,
  Droplets,
  Eraser,
  Flame,
  Layers,
  RotateCcw,
  Shield,
  Sparkles,
  Trees,
} from 'lucide-react';
import {
  BasemapMode,
  BootstrapPayload,
  BrushTool,
  MapLayerMode,
  MissionBenchmarkResult,
  MissionStrategyId,
  OptimizationResult,
  RouteData,
  SectorData,
} from '../types';
import { ACTION_META, GRID_SIZE } from '../engine/firePhysics';
import {
  ExpandSearch,
  HoldConfirmButton,
  MagneticButton,
  OriginMenu,
  SearchItemOption,
  TabPillGlide,
  ToggleSquash,
} from './MotionUI';

interface NilgirisMapProps {
  bootstrap: BootstrapPayload;
  sector: SectorData;
  fuelDisplay: number[];
  manualBarrier: number[];
  ignitionPoints: [number, number][];
  optimization: OptimizationResult | null;
  benchmark: MissionBenchmarkResult | null;
  activeStrategy: MissionStrategyId;
  fogOcclusion: boolean;
  windShiftStep: number;
  windVeerDeg: number;
  routes: RouteData | null;
  focusedCell?: [number, number] | null;
  currentMinute: number;
  basemapMode: BasemapMode;
  layerMode: MapLayerMode;
  overlayOpacity: number;
  brushTool: BrushTool;
  showGhostPlume: boolean;
  showRoutes: boolean;
  showRidges: boolean;
  windSpeedKmh: number;
  windFromDeg: number;
  relHumidityPct: number;
  onBasemapChange: (mode: BasemapMode) => void;
  onBrushToolChange: (tool: BrushTool) => void;
  onIgniteLocal: (row: number, col: number, append: boolean) => void;
  onPaintCell: (row: number, col: number, tool: BrushTool) => void;
  onRelocateSector: (lat: number, lon: number, sectorId?: string) => void;
  onResetEdits: () => void;
  onToggleGhost: () => void;
  onToggleRoutes: () => void;
  onToggleRidges: () => void;
}

const CANVAS_SCALE = 4;
const CANVAS_PX = GRID_SIZE * CANVAS_SCALE; // 224x224

const FUEL_RGB: [number, number, number][] = [
  [100, 116, 139], // 0 Road/Rock/Water
  [22, 163, 74],   // 1 Native Shola
  [234, 179, 8],   // 2 Grassland
  [249, 115, 22],  // 3 Eucalyptus
  [161, 98, 7],    // 4 Lantana
  [20, 184, 166],  // 5 Tea / WUI
];

/* Zero-encoding direct Leaflet Canvas layer (eliminates synchronous toDataURL PNG stalls) */
class DirectCanvasBoundsLayer extends L.Layer {
  private sourceCanvas: HTMLCanvasElement;
  private canvasEl: HTMLCanvasElement | null = null;
  private bounds: L.LatLngBounds;
  private opacity: number;

  constructor(sourceCanvas: HTMLCanvasElement, bounds: L.LatLngBounds, opacity = 1) {
    super();
    this.sourceCanvas = sourceCanvas;
    this.bounds = bounds;
    this.opacity = opacity;
  }

  onAdd(map: L.Map): this {
    const c = L.DomUtil.create('canvas', 'leaflet-layer leaflet-zoom-animated direct-raster-layer') as HTMLCanvasElement;
    c.style.pointerEvents = 'none';
    c.style.opacity = String(this.opacity);
    this.canvasEl = c;
    map.getPanes().overlayPane.appendChild(c);
    map.on('viewreset zoom move resize', this.syncPosition, this);
    this.syncPosition();
    return this;
  }

  onRemove(map: L.Map): this {
    map.off('viewreset zoom move resize', this.syncPosition, this);
    if (this.canvasEl) {
      L.DomUtil.remove(this.canvasEl);
      this.canvasEl = null;
    }
    return this;
  }

  setBounds(bounds: L.LatLngBounds) {
    this.bounds = bounds;
    this.syncPosition();
  }

  setOpacity(opacity: number) {
    this.opacity = opacity;
    if (this.canvasEl) this.canvasEl.style.opacity = String(opacity);
  }

  redrawPixels() {
    if (!this.canvasEl || !this._map) return;
    const ctx = this.canvasEl.getContext('2d');
    if (!ctx) return;
    const w = this.canvasEl.width;
    const h = this.canvasEl.height;
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.sourceCanvas, 0, 0, w, h);
  }

  private syncPosition = () => {
    const map = this._map;
    const c = this.canvasEl;
    if (!map || !c) return;
    const tl = map.latLngToLayerPoint(this.bounds.getNorthWest());
    const br = map.latLngToLayerPoint(this.bounds.getSouthEast());
    const w = Math.max(2, Math.round(br.x - tl.x));
    const h = Math.max(2, Math.round(br.y - tl.y));
    L.DomUtil.setPosition(c, tl);
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    c.style.width = `${w}px`;
    c.style.height = `${h}px`;
    this.redrawPixels();
  };
}

function lerpColor(
  c1: [number, number, number],
  c2: [number, number, number],
  t: number
): [number, number, number] {
  const k = Math.max(0, Math.min(1, t));
  return [
    Math.round(c1[0] + (c2[0] - c1[0]) * k),
    Math.round(c1[1] + (c2[1] - c1[1]) * k),
    Math.round(c1[2] + (c2[2] - c1[2]) * k),
  ];
}

function cellToLatLng(sector: SectorData, r: number, c: number): [number, number] {
  const b = sector.bounds;
  const lat = b.lat_north - ((r + 0.5) / GRID_SIZE) * (b.lat_north - b.lat_south);
  const lon = b.lon_west + ((c + 0.5) / GRID_SIZE) * (b.lon_east - b.lon_west);
  return [lat, lon];
}

function latLngToCell(sector: SectorData, lat: number, lon: number): { rr: number; cc: number; inside: boolean } {
  const sb = sector.bounds;
  const inside = lat >= sb.lat_south && lat <= sb.lat_north && lon >= sb.lon_west && lon <= sb.lon_east;
  const rr = Math.floor(((sb.lat_north - lat) / (sb.lat_north - sb.lat_south)) * GRID_SIZE);
  const cc = Math.floor(((lon - sb.lon_west) / (sb.lon_east - sb.lon_west)) * GRID_SIZE);
  return {
    rr: Math.max(0, Math.min(GRID_SIZE - 1, rr)),
    cc: Math.max(0, Math.min(GRID_SIZE - 1, cc)),
    inside,
  };
}

const BRUSH_OPTIONS: { id: BrushTool; label: string; title: string; icon: React.ReactNode }[] = [
  { id: 'ignite', label: 'Start Fire', title: 'Click anywhere on map to place/move ignition', icon: <Flame size={13} /> },
  { id: 'add_fire', label: '+ Spot', title: 'Add multiple simultaneous ignition spots', icon: <Sparkles size={13} /> },
  { id: 'firebreak', label: 'Firebreak', title: 'Drag across grid to cut cleared green firebreak', icon: <Shield size={13} /> },
  { id: 'wetline', label: 'Wetline', title: 'Drag across grid to drop water/retardant lines', icon: <Droplets size={13} /> },
  { id: 'fuel_euc', label: 'Eucalyptus', title: 'Paint volatile high-spread forest fuel', icon: <Trees size={13} /> },
  { id: 'fuel_shola', label: 'Shola', title: 'Paint dense moisture-rich native forest barrier', icon: <Trees size={13} /> },
  { id: 'fuel_water', label: 'Break/Rock', title: 'Paint non-burnable water, road, or rock line', icon: <Layers size={13} /> },
  { id: 'erase', label: 'Erase', title: 'Remove manual breaks or restore original cell', icon: <Eraser size={13} /> },
];

export const NilgirisMap: React.FC<NilgirisMapProps> = ({
  bootstrap,
  sector,
  fuelDisplay,
  manualBarrier,
  ignitionPoints,
  optimization,
  benchmark,
  activeStrategy,
  fogOcclusion,
  windShiftStep,
  windVeerDeg,
  routes,
  focusedCell,
  currentMinute,
  basemapMode,
  layerMode,
  overlayOpacity,
  brushTool,
  showGhostPlume,
  showRoutes,
  showRidges,
  windSpeedKmh,
  windFromDeg,
  relHumidityPct,
  onBasemapChange,
  onBrushToolChange,
  onIgniteLocal,
  onPaintCell,
  onRelocateSector,
  onResetEdits,
  onToggleGhost,
  onToggleRoutes,
  onToggleRidges,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const baseLayerGroupRef = useRef<L.LayerGroup | null>(null);
  const terrainLayerRef = useRef<DirectCanvasBoundsLayer | null>(null);
  const fireLayerRef = useRef<DirectCanvasBoundsLayer | null>(null);
  const geoRefGroupRef = useRef<L.LayerGroup | null>(null);
  const vectorGroupRef = useRef<L.LayerGroup | null>(null);
  const terrainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fireCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastBoundsKeyRef = useRef<string>('');
  const isPaintingRef = useRef<boolean>(false);

  const [showReserves, setShowReserves] = useState(true);
  const [showWater, setShowWater] = useState(true);
  const [showPriorityWui, setShowPriorityWui] = useState(true);
  const [showFirmsRef, setShowFirmsRef] = useState(true);
  const [hoverInfo, setHoverInfo] = useState<{
    elev: number;
    slope: number;
    fuelLabel: string;
    ndvi: number;
    arrivalMin: number;
  } | null>(null);

  const sectorRef = useRef(sector);
  const fuelRef = useRef(fuelDisplay);
  const optRef = useRef(optimization);
  const brushRef = useRef(brushTool);
  const onIgniteRef = useRef(onIgniteLocal);
  const onPaintRef = useRef(onPaintCell);
  const onRelocateRef = useRef(onRelocateSector);

  sectorRef.current = sector;
  fuelRef.current = fuelDisplay;
  optRef.current = optimization;
  brushRef.current = brushTool;
  onIgniteRef.current = onIgniteLocal;
  onPaintRef.current = onPaintCell;
  onRelocateRef.current = onRelocateSector;

  // Build searchable Nilgiris quick-jump items
  const searchItems: SearchItemOption[] = useMemo(() => {
    const list: SearchItemOption[] = [];
    for (const s of bootstrap.sectors) {
      list.push({ id: `sec:${s.id}`, label: s.name, kind: 'SECTOR', lat: s.center_lat, lon: s.center_lon, zoom: 13 });
    }
    for (const r of bootstrap.reserves || []) {
      const ring = r.rings?.[0];
      if (ring?.length) {
        const lat = ring.reduce((a, p) => a + p[0], 0) / ring.length;
        const lon = ring.reduce((a, p) => a + p[1], 0) / ring.length;
        list.push({ id: `res:${r.id}`, label: r.name, kind: 'RESERVE', lat, lon, zoom: 12 });
      }
    }
    for (const f of bootstrap.firms_hotspots || []) {
      list.push({ id: `firms:${f.id}`, label: `${f.id} (${f.frp} MW · ${f.bright_ti4} K)`, kind: 'NASA FIRMS', lat: f.lat, lon: f.lon, zoom: 13 });
    }
    for (const p of bootstrap.peaks) {
      list.push({ id: `pk:${p.name}`, label: p.ele ? `${p.name} (${p.ele}m)` : p.name, kind: 'PEAK', lat: p.lat, lon: p.lon, zoom: 13 });
    }
    for (const st of bootstrap.settlements) {
      list.push({ id: `st:${st.name}`, label: st.name, kind: st.place.toUpperCase(), lat: st.lat, lon: st.lon, zoom: 13 });
    }
    return list;
  }, [bootstrap]);

  // Initialize Leaflet map once
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [sector.bounds.center_lat, sector.bounds.center_lon],
      zoom: 13,
      minZoom: 3,
      maxZoom: 18,
      zoomControl: false,
      attributionControl: false,
    });

    L.control.zoom({ position: 'bottomright' }).addTo(map);

    const baseGroup = L.layerGroup().addTo(map);
    baseLayerGroupRef.current = baseGroup;

    const b = L.latLngBounds(
      [sector.bounds.lat_south, sector.bounds.lon_west],
      [sector.bounds.lat_north, sector.bounds.lon_east]
    );

    const tCanvas = document.createElement('canvas');
    tCanvas.width = CANVAS_PX;
    tCanvas.height = CANVAS_PX;
    terrainCanvasRef.current = tCanvas;

    const fCanvas = document.createElement('canvas');
    fCanvas.width = CANVAS_PX;
    fCanvas.height = CANVAS_PX;
    fireCanvasRef.current = fCanvas;

    const tLayer = new DirectCanvasBoundsLayer(tCanvas, b, overlayOpacity).addTo(map);
    const fLayer = new DirectCanvasBoundsLayer(fCanvas, b, 0.94).addTo(map);
    const gGroup = L.layerGroup().addTo(map);
    const vGroup = L.layerGroup().addTo(map);

    terrainLayerRef.current = tLayer;
    fireLayerRef.current = fLayer;
    geoRefGroupRef.current = gGroup;
    vectorGroupRef.current = vGroup;
    mapRef.current = map;

    map.on('mousedown', (e: L.LeafletMouseEvent) => {
      const tool = brushRef.current;
      if (tool === 'ignite' || tool === 'add_fire') return;
      const { rr, cc, inside } = latLngToCell(sectorRef.current, e.latlng.lat, e.latlng.lng);
      if (inside) {
        isPaintingRef.current = true;
        onPaintRef.current(rr, cc, tool);
      }
    });

    map.on('mouseup', () => {
      isPaintingRef.current = false;
    });

    map.on('click', (e: L.LeafletMouseEvent) => {
      const tool = brushRef.current;
      const { lat, lng } = e.latlng;
      const { rr, cc, inside } = latLngToCell(sectorRef.current, lat, lng);

      if (tool === 'ignite' || tool === 'add_fire') {
        if (inside) {
          onIgniteRef.current(rr, cc, tool === 'add_fire');
          return;
        }
        const clampedLat = Math.max(-80, Math.min(80, lat));
        const clampedLon = ((lng + 540) % 360) - 180;
        onRelocateRef.current(clampedLat, clampedLon);
        return;
      }

      if (inside) {
        onPaintRef.current(rr, cc, tool);
      }
    });

    map.on('mousemove', (e: L.LeafletMouseEvent) => {
      const curSec = sectorRef.current;
      const { rr, cc, inside } = latLngToCell(curSec, e.latlng.lat, e.latlng.lng);
      if (inside) {
        if (isPaintingRef.current && brushRef.current !== 'ignite' && brushRef.current !== 'add_fire') {
          onPaintRef.current(rr, cc, brushRef.current);
        }
        const idx = rr * GRID_SIZE + cc;
        const fid = fuelRef.current[idx] ?? curSec.fuel_type[idx];
        const fObj = curSec.fuel_classes.find((f) => f.id === fid);
        const bt = optRef.current?.baseline_burned_at[idx] ?? -1;
        setHoverInfo({
          elev: Math.round(curSec.elevation_m[idx]),
          slope: Math.round(curSec.slope_deg[idx] * 10) / 10,
          fuelLabel: fObj?.label ?? 'Forest',
          ndvi: Math.round(curSec.ndvi[idx] * 100) / 100,
          arrivalMin: bt,
        });
      } else {
        setHoverInfo(null);
      }
    });

    map.on('mouseout', () => {
      setHoverInfo(null);
      isPaintingRef.current = false;
    });

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (brushTool === 'ignite' || brushTool === 'add_fire') {
      map.dragging.enable();
    } else {
      map.dragging.disable();
    }
  }, [brushTool]);

  // Update active basemap tile source (Google Topo, Google Street, NASA Worldview + Satellite, Offline Relief)
  useEffect(() => {
    const baseGroup = baseLayerGroupRef.current;
    if (!baseGroup) return;
    baseGroup.clearLayers();

    if (basemapMode === 'topo') {
      L.tileLayer('https://mt{s}.google.com/vt/lyrs=p&x={x}&y={y}&z={z}', {
        subdomains: '0123',
        maxNativeZoom: 18,
        maxZoom: 18,
      }).addTo(baseGroup);
    } else if (basemapMode === 'osm') {
      L.tileLayer('https://mt{s}.google.com/vt/lyrs=m&x={x}&y={y}&z={z}', {
        subdomains: '0123',
        maxNativeZoom: 19,
        maxZoom: 19,
      }).addTo(baseGroup);
    } else if (basemapMode === 'satellite') {
      L.tileLayer(
        'https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/VIIRS_NOAA20_CorrectedReflectance_TrueColor/default/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg',
        { maxNativeZoom: 9, maxZoom: 18 }
      ).addTo(baseGroup);
      L.tileLayer('https://mt{s}.google.com/vt/lyrs=y&x={x}&y={y}&z={z}', {
        subdomains: '0123',
        minZoom: 11,
        maxNativeZoom: 18,
        maxZoom: 18,
        opacity: 0.78,
      }).addTo(baseGroup);
    } else {
      L.tileLayer('/tiles/{z}/{x}/{y}.png', {
        maxNativeZoom: 15,
        maxZoom: 18,
        className: 'nilgiris-base-tiles',
      }).addTo(baseGroup);
    }
  }, [basemapMode]);

  // Update overlay opacity & bounds when sector changes
  useEffect(() => {
    const map = mapRef.current;
    const tLayer = terrainLayerRef.current;
    const fLayer = fireLayerRef.current;
    if (!map || !tLayer || !fLayer) return;

    const boundsKey = `${sector.bounds.lat_north}:${sector.bounds.lon_west}`;
    const b = L.latLngBounds(
      [sector.bounds.lat_south, sector.bounds.lon_west],
      [sector.bounds.lat_north, sector.bounds.lon_east]
    );
    tLayer.setBounds(b);
    fLayer.setBounds(b);
    tLayer.setOpacity(layerMode === 'none' ? 0 : overlayOpacity);

    if (lastBoundsKeyRef.current !== boundsKey) {
      lastBoundsKeyRef.current = boundsKey;
      map.flyTo([sector.bounds.center_lat, sector.bounds.center_lon], 13, { duration: 0.55 });
    }
  }, [sector, layerMode, overlayOpacity]);

  // Render Static Reference Layers (Protected Reserves, Waterbodies, Landmarks, NASA FIRMS 375m Pixels)
  useEffect(() => {
    const gGroup = geoRefGroupRef.current;
    if (!gGroup) return;
    gGroup.clearLayers();

    if (showReserves && bootstrap.reserves?.length) {
      for (const res of bootstrap.reserves) {
        for (const ring of res.rings) {
          L.polygon(ring, {
            color: '#22c55e',
            weight: 1.5,
            dashArray: '6 4',
            fillColor: '#16a34a',
            fillOpacity: 0.08,
            interactive: false,
          }).addTo(gGroup);
        }
      }
    }

    if (showWater) {
      for (const wb of bootstrap.waterbodies || []) {
        for (const ring of wb.rings) {
          L.polygon(ring, {
            color: '#0284c7',
            weight: 1.2,
            fillColor: '#38bdf8',
            fillOpacity: 0.34,
          })
            .bindTooltip(wb.name, { direction: 'top' })
            .addTo(gGroup);
        }
      }
      for (const ww of bootstrap.waterways || []) {
        for (const line of ww.lines) {
          L.polyline(line, { color: '#38bdf8', weight: 2.2, opacity: 0.65 })
            .bindTooltip(ww.name, { sticky: true })
            .addTo(gGroup);
        }
      }
    }

    if (showFirmsRef && bootstrap.firms_hotspots?.length) {
      for (const hs of bootstrap.firms_hotspots) {
        const halfLat = (hs.track * 0.5) / 111.0;
        const halfLon = (hs.scan * 0.5) / (111.0 * Math.cos((hs.lat * Math.PI) / 180));
        L.rectangle(
          [
            [hs.lat - halfLat, hs.lon - halfLon],
            [hs.lat + halfLat, hs.lon + halfLon],
          ],
          {
            color: hs.confidence === 'h' ? '#ef4444' : '#f97316',
            weight: 1.5,
            fillColor: hs.bright_ti4 >= 340 ? '#fb923c' : '#f59e0b',
            fillOpacity: 0.38,
          }
        )
          .bindTooltip(
            `NASA VIIRS 375m (${hs.id}) · T4 ${hs.bright_ti4}K · FRP ${hs.frp}MW · ${hs.acq_date}`,
            { direction: 'top' }
          )
          .addTo(gGroup);
      }
    }

    for (const lm of sector.landmarks.slice(0, 12)) {
      L.circleMarker([lm.lat, lm.lon], {
        radius: lm.category === 'settlement' ? 4 : 3.5,
        color: lm.category === 'settlement' ? '#fef08a' : '#cbd5e1',
        fillColor: lm.category === 'settlement' ? '#f59e0b' : '#475569',
        fillOpacity: 0.9,
        weight: 1.5,
      })
        .bindTooltip(`${lm.name}${lm.ele ? ` (${lm.ele}m)` : ''}`, { direction: 'top' })
        .addTo(gGroup);
    }
  }, [bootstrap, sector.landmarks, showReserves, showWater, showFirmsRef]);

  // Render Terrain / Intelligence Raster Canvas (zero toDataURL!)
  useEffect(() => {
    const canvas = terrainCanvasRef.current;
    const layer = terrainLayerRef.current;
    if (!canvas || !layer) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (layerMode === 'none') {
      ctx.clearRect(0, 0, CANVAS_PX, CANVAS_PX);
      layer.redrawPixels();
      return;
    }

    const img = ctx.createImageData(CANVAS_PX, CANVAS_PX);
    const data = img.data;
    const elev = sector.elevation_m;
    const slope = sector.slope_deg;
    const fuel = fuelDisplay;
    const dry = sector.dryness;
    const risk = sector.risk_score;
    const ppo = optimization?.ppo_heatmap;
    const rhMod = 1.15 - 0.005 * relHumidityPct;

    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const idx = r * GRID_SIZE + c;
        const eL = elev[r * GRID_SIZE + Math.max(0, c - 1)];
        const eR = elev[r * GRID_SIZE + Math.min(GRID_SIZE - 1, c + 1)];
        const eU = elev[Math.max(0, r - 1) * GRID_SIZE + c];
        const eD = elev[Math.min(GRID_SIZE - 1, r + 1) * GRID_SIZE + c];
        const dx = (eR - eL) / 150.0;
        const dy = (eD - eU) / 150.0;
        const shade = Math.max(0.62, Math.min(1.2, 0.94 - dx * 0.42 - dy * 0.42));

        let rgb: [number, number, number];
        let alpha = 210;

        if (layerMode === 'fuel') {
          rgb = FUEL_RGB[fuel[idx]] ?? FUEL_RGB[4];
          if (fuel[idx] === 0 && sector.road_mask[idx] === 0) alpha = 155;
        } else if (layerMode === 'ndvi') {
          const effDry = Math.max(0, Math.min(1, dry[idx] * rhMod));
          if (fuel[idx] === 0) {
            rgb = [71, 85, 105];
            alpha = 140;
          } else if (effDry < 0.45) {
            rgb = lerpColor([16, 185, 129], [234, 179, 8], effDry / 0.45);
          } else {
            rgb = lerpColor([234, 179, 8], [225, 29, 72], (effDry - 0.45) / 0.55);
          }
        } else if (layerMode === 'slope') {
          const sNorm = Math.max(0, Math.min(1, slope[idx] / 42.0));
          rgb =
            sNorm < 0.5
              ? lerpColor([30, 64, 175], [245, 158, 11], sNorm * 2.0)
              : lerpColor([245, 158, 11], [236, 72, 153], (sNorm - 0.5) * 2.0);
        } else if (layerMode === 'risk') {
          const rv = risk?.length ? risk[idx] : dry[idx];
          if (fuel[idx] === 0) {
            rgb = [51, 65, 85];
            alpha = 150;
          } else if (rv < 0.45) {
            rgb = lerpColor([16, 185, 129], [245, 158, 11], rv / 0.45);
          } else {
            rgb = lerpColor([245, 158, 11], [225, 29, 72], (rv - 0.45) / 0.55);
          }
          alpha = Math.round(135 + rv * 105);
        } else {
          const pv = ppo ? ppo[idx] : 0.1;
          rgb = lerpColor([15, 23, 42], [6, 182, 212], Math.min(1, pv * 1.4));
          if (pv > 0.55) {
            rgb = lerpColor([6, 182, 212], [250, 204, 21], (pv - 0.55) / 0.45);
          }
          alpha = Math.round(95 + pv * 150);
        }

        const rr = Math.min(255, Math.round(rgb[0] * shade));
        const gg = Math.min(255, Math.round(rgb[1] * shade));
        const bb = Math.min(255, Math.round(rgb[2] * shade));

        for (let sr = 0; sr < CANVAS_SCALE; sr++) {
          const py = r * CANVAS_SCALE + sr;
          for (let sc = 0; sc < CANVAS_SCALE; sc++) {
            const px = c * CANVAS_SCALE + sc;
            const pIdx = (py * CANVAS_PX + px) * 4;
            data[pIdx] = rr;
            data[pIdx + 1] = gg;
            data[pIdx + 2] = bb;
            data[pIdx + 3] = alpha;
          }
        }
      }
    }
    ctx.putImageData(img, 0, 0);
    layer.redrawPixels();
  }, [sector, fuelDisplay, layerMode, relHumidityPct, optimization?.ppo_heatmap]);

  // Render Live Fire, Ghost Plume & Manual Painted Barriers (zero toDataURL!)
  useEffect(() => {
    const canvas = fireCanvasRef.current;
    const layer = fireLayerRef.current;
    if (!canvas || !layer) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(CANVAS_PX, CANVAS_PX);
    const data = img.data;
    const activeStrat = benchmark?.strategies[activeStrategy];
    const baseAt = benchmark?.strategies.none.burned_at ?? optimization?.baseline_burned_at;
    const contAt = activeStrat?.burned_at ?? optimization?.contained_burned_at;
    const barAt = activeStrat?.barrier_at;
    const barType = activeStrat?.barrier_type;

    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const idx = r * GRID_SIZE + c;
        const manBar = manualBarrier[idx] ?? 0;
        const bt = baseAt ? baseAt[idx] : -1;
        const ct = contAt ? contAt[idx] : -1;
        const bT = barAt ? barAt[idx] : -1;
        const bKind = barType ? barType[idx] : 0;
        const stratBarActive = bKind > 0 && bT >= 0 && bT <= currentMinute;
        const contActive = ct >= 0 && ct <= currentMinute;
        const baseActive = showGhostPlume && activeStrategy !== 'none' && bt >= 0 && bt <= currentMinute;

        if (!contActive && !baseActive && manBar === 0 && !stratBarActive) continue;

        let rr = 0, gg = 0, bb = 0, aa = 0;
        if (manBar > 0 || stratBarActive) {
          const kind = manBar > 0 ? manBar : bKind;
          if (kind === 1) { rr = 16; gg = 235; bb = 155; aa = 245; }
          else if (kind === 2) { rr = 56; gg = 210; bb = 255; aa = 245; }
          else { rr = 200; gg = 135; bb = 255; aa = 245; }
        } else if (contActive) {
          const age = currentMinute - ct;
          if (age <= 25) {
            const hot = 1.0 - age / 25.0;
            rr = 255;
            gg = Math.round(90 + 150 * hot);
            bb = Math.round(20 + 90 * hot * hot);
            aa = 238;
          } else {
            rr = 124; gg = 45; bb = 18; aa = 172;
          }
        } else if (baseActive) {
          const age = currentMinute - bt;
          if (age <= 20) { rr = 251; gg = 113; bb = 133; aa = 195; }
          else { rr = 225; gg = 29; bb = 72; aa = 148; }
        }

        for (let sr = 0; sr < CANVAS_SCALE; sr++) {
          const py = r * CANVAS_SCALE + sr;
          for (let sc = 0; sc < CANVAS_SCALE; sc++) {
            const px = c * CANVAS_SCALE + sc;
            if (manBar === 0 && !stratBarActive && !contActive && baseActive && ((px + py) % 4 === 0)) continue;
            const pIdx = (py * CANVAS_PX + px) * 4;
            data[pIdx] = rr;
            data[pIdx + 1] = gg;
            data[pIdx + 2] = bb;
            data[pIdx + 3] = aa;
          }
        }
      }
    }

    ctx.putImageData(img, 0, 0);
    layer.redrawPixels();
  }, [optimization, benchmark, activeStrategy, manualBarrier, currentMinute, showGhostPlume]);

  // Render Dynamic Tactical Vectors: Sector Frame, Routes, AI Barrier Segments, Ignitions
  useEffect(() => {
    const group = vectorGroupRef.current;
    if (!group) return;
    group.clearLayers();

    const sb = sector.bounds;
    L.rectangle(
      [
        [sb.lat_south, sb.lon_west],
        [sb.lat_north, sb.lon_east],
      ],
      {
        color: '#22d3ee',
        weight: 1.8,
        dashArray: '6 5',
        fill: false,
        opacity: 0.72,
        interactive: false,
      }
    ).addTo(group);

    const primaryIgn = ignitionPoints[0] ?? sector.default_ignition;
    const occupiedCoords: [number, number][] = [...ignitionPoints];
    // Render RL prior barrier segments only when explicitly inspected or under manual/RL edit mode;
    // when viewing Mission 01 strategies (pyro_break / naive / none), render the dynamic discrete crew barriers clearly.
    if (optimization && activeStrategy === 'pyro_break' && (!benchmark || manualBarrier.some((v) => v > 0))) {
      for (const seg of optimization.segments) {
        if (seg.cells.length > 0) {
          occupiedCoords.push(seg.cells[Math.floor(seg.cells.length / 2)]);
        }
      }
    }

    if (showRidges) {
      for (const rg of sector.ridges.slice(0, 3)) {
        const tooClose = occupiedCoords.some(([or, oc]) => Math.hypot(rg.row - or, rg.col - oc) < 5.5);
        if (tooClose) continue;
        L.marker([rg.lat, rg.lon], {
          interactive: false,
          icon: L.divIcon({
            className: 'ridge-badge-wrap',
            html: `<span class="ridge-badge">${rg.label} · ${rg.elev_m}m</span>`,
            iconSize: [0, 0],
          }),
        }).addTo(group);
      }
    }

    if (showRoutes && routes?.dispatch_route && routes.dispatch_route.coords.length >= 2) {
      L.polyline(routes.dispatch_route.coords, {
        color: '#22d3ee',
        weight: 3.2,
        dashArray: '8 6',
        opacity: 0.92,
      })
        .bindTooltip(
          `Dispatch: ${routes.dispatch_route.hub_name} (${routes.dispatch_route.distance_km} km · ETA ${routes.dispatch_route.eta_min}m)`
        )
        .addTo(group);
    }
    if (showRoutes && routes?.evacuation_route && routes.evacuation_route.coords.length >= 2) {
      L.polyline(routes.evacuation_route.coords, {
        color: '#fbbf24',
        weight: 2.5,
        dashArray: '5 5',
        opacity: 0.88,
      })
        .bindTooltip(
          `Evacuation Advisory: ${routes.evacuation_route.village} → ${routes.evacuation_route.safe_hub} (${routes.evacuation_route.route_km} km)`
        )
        .addTo(group);
    }

    // Render RL prior barrier segments only when explicitly inspected or under manual/RL edit mode;
    // when viewing Mission 01 strategies (pyro_break / naive / none), render the dynamic discrete crew barriers clearly.
    if (optimization && activeStrategy === 'pyro_break' && (!benchmark || manualBarrier.some((v) => v > 0))) {
      const placedTags: [number, number][] = [...ignitionPoints];
      for (const seg of optimization.segments) {
        if (seg.manual || seg.cells.length === 0) continue;
        const color = ACTION_META[seg.action_type]?.color ?? '#10b981';
        const latlngs = seg.cells.map(([r, c]) => cellToLatLng(sector, r, c));

        L.polyline(latlngs, {
          color: '#020617',
          weight: 9,
          opacity: 0.82,
          lineCap: 'round',
          lineJoin: 'round',
        }).addTo(group);

        const line = L.polyline(latlngs, {
          color,
          weight: 5,
          opacity: 0.98,
          lineCap: 'round',
          lineJoin: 'round',
          dashArray: seg.action_type === 2 ? '8 4' : undefined,
        }).addTo(group);

        line.bindTooltip(`Truck ${seg.truck_id}: ${seg.action_name} (${seg.length_m}m)`, { sticky: true });

        const midCell = seg.cells[Math.floor(seg.cells.length / 2)];
        const overlapsExisting = placedTags.some(([pr, pc]) => Math.hypot(midCell[0] - pr, midCell[1] - pc) < 3.8);
        if (!overlapsExisting) {
          placedTags.push(midCell);
          const dr = midCell[0] - primaryIgn[0];
          const dc = midCell[1] - primaryIgn[1];
          const dn = Math.hypot(dr, dc) || 1;
          const tagPt = cellToLatLng(sector, midCell[0] + (dr / dn) * 1.4, midCell[1] + (dc / dn) * 1.4);
          L.marker(tagPt, {
            interactive: false,
            icon: L.divIcon({
              className: 'truck-tag-wrap',
              html: `<span class="truck-tag" style="border-color:${color};color:${color}">T${seg.truck_id}·${seg.action_name[0]}</span>`,
              iconSize: [0, 0],
            }),
          }).addTo(group);
        }
      }
    }

    for (const [ir, ic] of ignitionPoints) {
      const ignLatLng = cellToLatLng(sector, ir, ic);
      L.marker(ignLatLng, {
        interactive: false,
        icon: L.divIcon({
          className: 'ignition-marker-wrap',
          html: `<div class="ignition-pulse"></div><div class="ignition-core"></div>`,
          iconSize: [22, 22],
          iconAnchor: [11, 11],
        }),
      }).addTo(group);
    }

    if (showPriorityWui && sector.priority_mask?.length) {
      for (let r = 0; r < GRID_SIZE; r++) {
        for (let c = 0; c < GRID_SIZE; c++) {
          if (sector.priority_mask[r * GRID_SIZE + c] > 0) {
            const cPt = cellToLatLng(sector, r, c);
            L.circleMarker(cPt, {
              radius: 2.2,
              color: '#fbbf24',
              weight: 0.8,
              fillColor: '#f59e0b',
              fillOpacity: 0.28,
              interactive: false,
            }).addTo(group);
          }
        }
      }
    }

    // Render Mission 01 Fog Bank, Spot-Fire Ember Arcs, Backburn Escapes, Hub & Animated Crews
    if (benchmark) {
      const activeStrat = benchmark.strategies[activeStrategy];
      const stepIdx = Math.max(0, Math.min(36, Math.round(currentMinute / 10)));

      if (fogOcclusion && benchmark.fog_centers[stepIdx]) {
        const fc = benchmark.fog_centers[stepIdx];
        const sw = cellToLatLng(sector, fc.cr + fc.ry, fc.cc - fc.rx);
        const ne = cellToLatLng(sector, fc.cr - fc.ry, fc.cc + fc.rx);
        L.rectangle([sw, ne], {
          color: '#94a3b8',
          weight: 1.4,
          dashArray: '5 5',
          fillColor: '#cbd5e1',
          fillOpacity: 0.22,
          interactive: false,
        }).addTo(group);
        const lblPt = cellToLatLng(sector, Math.max(2, fc.cr - fc.ry + 1), fc.cc);
        L.marker(lblPt, {
          interactive: false,
          icon: L.divIcon({
            className: 'ridge-badge-wrap',
            html: `<span class="fog-badge">FOG BANK · OBS OCCLUDED</span>`,
            iconSize: [0, 0],
          }),
        }).addTo(group);
      }

      for (const se of activeStrat.spot_fire_events) {
        if (se.minute > currentMinute) continue;
        const p0 = cellToLatLng(sector, se.from_rc[0], se.from_rc[1]);
        const p1 = cellToLatLng(sector, se.to_rc[0], se.to_rc[1]);
        L.polyline([p0, p1], {
          color: '#fb923c',
          weight: 2.0,
          dashArray: '3 4',
          opacity: 0.9,
        })
          .bindTooltip(`Ember jump (${se.dist_cells} cells) at T+${se.minute}m`, { sticky: true })
          .addTo(group);
        L.circleMarker(p1, {
          radius: 4.5,
          color: '#fef08a',
          fillColor: '#f97316',
          fillOpacity: 0.95,
          weight: 1.2,
        }).addTo(group);
      }

      for (const be of activeStrat.backburn_escape_events) {
        if (be.minute > currentMinute) continue;
        const pt = cellToLatLng(sector, be.rc[0], be.rc[1]);
        L.circleMarker(pt, {
          radius: 5.5,
          color: '#f43f5e',
          fillColor: '#a855f7',
          fillOpacity: 0.92,
          weight: 2,
        })
          .bindTooltip(`Backburn escape at T+${be.minute}m`, { direction: 'top' })
          .addTo(group);
      }

      const hubPt = cellToLatLng(sector, activeStrat.hub_rc[0], activeStrat.hub_rc[1]);
      L.marker(hubPt, {
        interactive: false,
        icon: L.divIcon({
          className: 'ridge-badge-wrap',
          html: `<span class="hub-badge">HUB</span>`,
          iconSize: [0, 0],
        }),
      }).addTo(group);

      if (activeStrategy === 'pyro_break' && benchmark.params.crew2_ridge_prestage) {
        const rgPt = cellToLatLng(sector, activeStrat.ridge_prestage_rc[0], activeStrat.ridge_prestage_rc[1]);
        L.marker(rgPt, {
          interactive: false,
          icon: L.divIcon({
            className: 'ridge-badge-wrap',
            html: `<span class="prestage-badge">C2 RIDGE</span>`,
            iconSize: [0, 0],
          }),
        }).addTo(group);
      }

      const traceEntry =
        activeStrat.crew_trace.find((t) => t.step === stepIdx) ??
        (stepIdx === 0 ? activeStrat.crew_trace[0] : activeStrat.crew_trace[activeStrat.crew_trace.length - 1]);
      if (traceEntry) {
        for (const crw of traceEntry.crews) {
          const cp = cellToLatLng(sector, crw.r, crw.c);
          const tp = cellToLatLng(sector, crw.target_rc[0], crw.target_rc[1]);
          if (Math.hypot(crw.target_rc[0] - crw.r, crw.target_rc[1] - crw.c) >= 1) {
            L.polyline([cp, tp], {
              color: crw.status === 'returning' ? '#f59e0b' : '#22d3ee',
              weight: 1.5,
              dashArray: '4 4',
              opacity: 0.72,
              interactive: false,
            }).addTo(group);
          }
          if (fogOcclusion) {
            L.circle(cp, {
              radius: 200,
              color: '#38bdf8',
              weight: 1,
              fillColor: '#38bdf8',
              fillOpacity: 0.08,
              interactive: false,
            }).addTo(group);
          }
          L.marker(cp, {
            interactive: true,
            icon: L.divIcon({
              className: 'truck-tag-wrap',
              html: `<span class="crew-pin status-${crw.status}">C${crw.id}</span>`,
              iconSize: [0, 0],
            }),
          })
            .bindTooltip(
              `Crew ${crw.id} · ${crw.status} · cargo ${crw.cargo}/${crw.capacity} · refills ${crw.refills}`,
              { direction: 'top' }
            )
            .addTo(group);
        }
      }
    }

    if (focusedCell) {
      const fPt = cellToLatLng(sector, focusedCell[0], focusedCell[1]);
      L.marker(fPt, {
        interactive: false,
        icon: L.divIcon({
          className: 'focus-ping-wrap',
          html: `<div class="focus-ping-ring"></div><span class="focus-ping-tag">[${focusedCell[0]},${focusedCell[1]}]</span>`,
          iconSize: [0, 0],
        }),
      }).addTo(group);
    }
  }, [sector, ignitionPoints, optimization, benchmark, activeStrategy, fogOcclusion, currentMinute, routes, showRoutes, showRidges, showPriorityWui, focusedCell]);

  // Smooth pan when clicking a Dispatch Rationale target cell
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !focusedCell) return;
    const fPt = cellToLatLng(sector, focusedCell[0], focusedCell[1]);
    map.panTo(fPt, { animate: true, duration: 0.35 });
  }, [focusedCell, sector]);

  const effectiveWindFrom =
    windShiftStep > 0 && currentMinute >= windShiftStep * 10
      ? (windFromDeg + windVeerDeg) % 360
      : windFromDeg;
  const pushDeg = (effectiveWindFrom + 180) % 360;
  const isWindVeered = windShiftStep > 0 && currentMinute >= windShiftStep * 10;
  const paintActive = brushTool !== 'ignite' && brushTool !== 'add_fire';

  return (
    <div className={`map-stage ${paintActive ? 'paint-cursor' : ''}`}>
      <div ref={containerRef} className="leaflet-canvas-host" />

      <div className="map-hud-top-bar">
        {/* Top-Left: Wind, Expanding Search & Basemap Tab Pill Glide */}
        <div className="map-hud-top-left">
          <div className="hud-row-inline">
            <div className="hud-chip">
              <span className="wind-mini-arrow" style={{ transform: `rotate(${pushDeg}deg)` }} aria-hidden="true">
                ↑
              </span>
              <span>
                <strong>{windSpeedKmh} km/h</strong> · {Math.round(pushDeg)}°{isWindVeered ? ' (VEERED)' : ''}
              </span>
            </div>

            <ExpandSearch
              items={searchItems}
              placeholder="Find sector, reserve, FIRMS or lat, lon…"
              onSelect={(item) => {
                const secId = item.id.startsWith('sec:') ? item.id.slice(4) : undefined;
                onRelocateSector(item.lat, item.lon, secId);
              }}
              onCoordsSubmit={(lat, lon) => onRelocateSector(lat, lon)}
            />
          </div>

          <TabPillGlide<BasemapMode>
            className="map-basemap-bar"
            pillClassName="basemap-glide-pill"
            btnClassName="basemap-btn"
            ariaLabel="Base map reference style"
            value={basemapMode}
            onChange={onBasemapChange}
            items={[
              { id: 'topo', label: 'Google Topo' },
              { id: 'osm', label: 'Google Street' },
              { id: 'satellite', label: 'NASA Worldview' },
              { id: 'relief', label: 'Offline Relief' },
            ]}
          />
        </div>

        {/* Top-Right: Origin-Aware Quick Layers + Paint Brushes */}
        <div className="map-hud-top-right">
          <div className="brush-toolbar" role="group" aria-label="Map click and paint tools">
            {BRUSH_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                type="button"
                className={`brush-btn ${brushTool === opt.id ? 'active' : ''}`}
                onClick={() => onBrushToolChange(opt.id)}
                title={opt.title}
              >
                {opt.icon}
                <span>{opt.label}</span>
              </button>
            ))}
            <HoldConfirmButton
              className="brush-btn reset"
              holdMs={580}
              onConfirm={onResetEdits}
              title="Hold 0.6s to clear manual barriers, fuel edits & extra fires"
            >
              <RotateCcw size={12} />
              <span>Hold Clear</span>
            </HoldConfirmButton>
          </div>

          <div className="hud-actions-right">
            <OriginMenu
              align="right"
              triggerClassName="coord-center-btn"
              triggerLabel={
                <>
                  <Layers size={12} />
                  <span>Overlays</span>
                </>
              }
            >
              {() => (
                <div className="origin-menu-list">
                  <div className="origin-menu-heading">Reference &amp; Vector Overlays</div>
                  <ToggleSquash checked={showReserves} onChange={() => setShowReserves((v) => !v)} label="Protected Reserves (OSM)" />
                  <ToggleSquash checked={showWater} onChange={() => setShowWater((v) => !v)} label="Reservoirs & Rivers" />
                  <ToggleSquash checked={showPriorityWui} onChange={() => setShowPriorityWui((v) => !v)} label="WUI Priority Zones" />
                  <ToggleSquash checked={showFirmsRef} onChange={() => setShowFirmsRef((v) => !v)} label="NASA FIRMS 375m Pixels" />
                  <ToggleSquash checked={showRoutes} onChange={onToggleRoutes} label="OSM Dispatch & Evac" />
                  <ToggleSquash checked={showRidges} onChange={onToggleRidges} label="Topographic Ridges" />
                  <ToggleSquash checked={showGhostPlume} onChange={onToggleGhost} label="Uncontained Ghost Plume" />
                </div>
              )}
            </OriginMenu>

            <MagneticButton
              type="button"
              className="coord-center-btn"
              onClick={() => mapRef.current?.flyTo([sector.bounds.center_lat, sector.bounds.center_lon], 13, { duration: 0.4 })}
              title="Re-center on active fireline sector"
            >
              <Crosshair size={12} />
              <span>Center</span>
            </MagneticButton>
          </div>
        </div>
      </div>

      {/* Bottom-Left Cell Telemetry & Mode Indicator */}
      <div className="map-hover-hud">
        <span className="hud-mode-badge">
          {brushTool === 'ignite'
            ? 'Click map anywhere to ignite'
            : brushTool === 'add_fire'
            ? 'Click grid for spot fire'
            : `Paint (${brushTool.replace('fuel_', '')}): drag cells`}
        </span>
        {hoverInfo && (
          <>
            <span>Elev <strong>{hoverInfo.elev}m</strong></span>
            <span>Slope <strong>{hoverInfo.slope}°</strong></span>
            <span>NDVI <strong>{hoverInfo.ndvi}</strong></span>
            <span>{hoverInfo.fuelLabel}</span>
            {hoverInfo.arrivalMin >= 0 && (
              <span className="warn-text">ETA <strong>T+{Math.round(hoverInfo.arrivalMin)}m</strong></span>
            )}
          </>
        )}
      </div>
    </div>
  );
};
