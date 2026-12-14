import React, { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  Crosshair,
  Droplets,
  Eraser,
  Flame,
  Layers,
  MapPin,
  RotateCcw,
  Shield,
  Sparkles,
  Trees,
} from 'lucide-react';
import {
  BasemapMode,
  BrushTool,
  MapLayerMode,
  OptimizationResult,
  RouteData,
  SectorData,
} from '../types';
import { ACTION_META, GRID_SIZE } from '../engine/firePhysics';

interface NilgirisMapProps {
  sector: SectorData;
  fuelDisplay: number[];
  manualBarrier: number[];
  ignitionPoints: [number, number][];
  optimization: OptimizationResult | null;
  routes: RouteData | null;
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
  onRelocateSector: (lat: number, lon: number) => void;
  onResetEdits: () => void;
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
  { id: 'add_fire', label: '+ Spot Fire', title: 'Add multiple simultaneous ignition spots', icon: <Sparkles size={13} /> },
  { id: 'firebreak', label: 'Firebreak', title: 'Drag across grid to cut cleared green firebreak', icon: <Shield size={13} /> },
  { id: 'wetline', label: 'Wetline', title: 'Drag across grid to drop water/retardant lines', icon: <Droplets size={13} /> },
  { id: 'fuel_euc', label: 'Eucalyptus', title: 'Paint volatile high-spread forest fuel', icon: <Trees size={13} /> },
  { id: 'fuel_shola', label: 'Shola Wet', title: 'Paint dense moisture-rich native forest barrier', icon: <Trees size={13} /> },
  { id: 'fuel_water', label: 'Break/Rock', title: 'Paint non-burnable water, road, or rock line', icon: <Layers size={13} /> },
  { id: 'erase', label: 'Erase', title: 'Remove manual breaks or restore original cell', icon: <Eraser size={13} /> },
];

export const NilgirisMap: React.FC<NilgirisMapProps> = ({
  sector,
  fuelDisplay,
  manualBarrier,
  ignitionPoints,
  optimization,
  routes,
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
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const baseLayerGroupRef = useRef<L.LayerGroup | null>(null);
  const terrainOverlayRef = useRef<L.ImageOverlay | null>(null);
  const fireOverlayRef = useRef<L.ImageOverlay | null>(null);
  const vectorGroupRef = useRef<L.LayerGroup | null>(null);
  const terrainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fireCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastBoundsKeyRef = useRef<string>('');
  const isPaintingRef = useRef<boolean>(false);

  const [hoverInfo, setHoverInfo] = useState<{
    elev: number;
    slope: number;
    fuelLabel: string;
    ndvi: number;
    arrivalMin: number;
  } | null>(null);
  const [jumpInput, setJumpInput] = useState<string>('');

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

  // Initialize Leaflet map once (worldwide zoom enabled)
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [sector.bounds.center_lat, sector.bounds.center_lon],
      zoom: 13,
      minZoom: 3,
      maxZoom: 17,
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

    const tOverlay = L.imageOverlay(tCanvas.toDataURL(), b, { opacity: overlayOpacity, interactive: false }).addTo(map);
    const fOverlay = L.imageOverlay(fCanvas.toDataURL(), b, { opacity: 0.94, interactive: false }).addTo(map);
    const vGroup = L.layerGroup().addTo(map);

    terrainOverlayRef.current = tOverlay;
    fireOverlayRef.current = fOverlay;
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
        // Clicked outside tactical zone anywhere on Earth -> relocate & ignite at exact point!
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

  // Enable/disable map dragging cleanly depending on whether user is igniting (pan allowed) vs painting strokes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (brushTool === 'ignite' || brushTool === 'add_fire') {
      map.dragging.enable();
    } else {
      map.dragging.disable();
    }
  }, [brushTool]);

  // Update active basemap tile source
  useEffect(() => {
    const baseGroup = baseLayerGroupRef.current;
    if (!baseGroup) return;
    baseGroup.clearLayers();

    if (basemapMode === 'topo') {
      L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
        { maxNativeZoom: 17, maxZoom: 18 }
      ).addTo(baseGroup);
    } else if (basemapMode === 'osm') {
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxNativeZoom: 19,
        maxZoom: 19,
      }).addTo(baseGroup);
    } else if (basemapMode === 'satellite') {
      L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        { maxNativeZoom: 17, maxZoom: 18 }
      ).addTo(baseGroup);
      L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}',
        { maxNativeZoom: 17, maxZoom: 18, opacity: 0.85 }
      ).addTo(baseGroup);
    } else {
      L.tileLayer('/tiles/{z}/{x}/{y}.png', {
        maxNativeZoom: 15,
        maxZoom: 17,
        className: 'nilgiris-base-tiles',
      }).addTo(baseGroup);
    }
  }, [basemapMode]);

  // Update overlay opacity & bounds when sector changes
  useEffect(() => {
    const map = mapRef.current;
    const tOverlay = terrainOverlayRef.current;
    const fOverlay = fireOverlayRef.current;
    if (!map || !tOverlay || !fOverlay) return;

    const boundsKey = `${sector.bounds.lat_north}:${sector.bounds.lon_west}`;
    const b = L.latLngBounds(
      [sector.bounds.lat_south, sector.bounds.lon_west],
      [sector.bounds.lat_north, sector.bounds.lon_east]
    );
    tOverlay.setBounds(b);
    fOverlay.setBounds(b);
    tOverlay.setOpacity(layerMode === 'none' ? 0 : overlayOpacity);

    if (lastBoundsKeyRef.current !== boundsKey) {
      lastBoundsKeyRef.current = boundsKey;
      map.flyTo([sector.bounds.center_lat, sector.bounds.center_lon], 13, { duration: 0.55 });
    }
  }, [sector, layerMode, overlayOpacity]);

  // Render Terrain / Intelligence Raster Canvas
  useEffect(() => {
    const canvas = terrainCanvasRef.current;
    const overlay = terrainOverlayRef.current;
    if (!canvas || !overlay) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (layerMode === 'none') {
      ctx.clearRect(0, 0, CANVAS_PX, CANVAS_PX);
      overlay.setUrl(canvas.toDataURL());
      return;
    }

    const img = ctx.createImageData(CANVAS_PX, CANVAS_PX);
    const data = img.data;
    const elev = sector.elevation_m;
    const slope = sector.slope_deg;
    const fuel = fuelDisplay;
    const dry = sector.dryness;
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
    overlay.setUrl(canvas.toDataURL());
  }, [sector, fuelDisplay, layerMode, relHumidityPct, optimization?.ppo_heatmap]);

  // Render Live Fire, Uncontained Ghost Plume & Manual Painted Barriers Canvas
  useEffect(() => {
    const canvas = fireCanvasRef.current;
    const overlay = fireOverlayRef.current;
    if (!canvas || !overlay) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(CANVAS_PX, CANVAS_PX);
    const data = img.data;
    const baseAt = optimization?.baseline_burned_at;
    const contAt = optimization?.contained_burned_at;

    for (let r = 0; r < GRID_SIZE; r++) {
      for (let c = 0; c < GRID_SIZE; c++) {
        const idx = r * GRID_SIZE + c;
        const manBar = manualBarrier[idx] ?? 0;
        const bt = baseAt ? baseAt[idx] : -1;
        const ct = contAt ? contAt[idx] : -1;
        const contActive = ct >= 0 && ct <= currentMinute;
        const baseActive = showGhostPlume && bt >= 0 && bt <= currentMinute;

        if (!contActive && !baseActive && manBar === 0) continue;

        let rr = 0;
        let gg = 0;
        let bb = 0;
        let aa = 0;

        if (manBar > 0) {
          // User-drawn barriers rendered crisp & vivid right on top
          if (manBar === 1) {
            rr = 16;
            gg = 235;
            bb = 155;
            aa = 245;
          } else if (manBar === 2) {
            rr = 56;
            gg = 210;
            bb = 255;
            aa = 245;
          } else {
            rr = 200;
            gg = 135;
            bb = 255;
            aa = 245;
          }
        } else if (contActive) {
          const age = currentMinute - ct;
          if (age <= 12) {
            const hot = 1.0 - age / 12.0;
            rr = 255;
            gg = Math.round(90 + 150 * hot);
            bb = Math.round(20 + 90 * hot * hot);
            aa = 238;
          } else {
            rr = 124;
            gg = 45;
            bb = 18;
            aa = 168;
          }
        } else if (baseActive) {
          const age = currentMinute - bt;
          if (age <= 9) {
            rr = 251;
            gg = 113;
            bb = 133;
            aa = 200;
          } else {
            rr = 225;
            gg = 29;
            bb = 72;
            aa = 155;
          }
        }

        for (let sr = 0; sr < CANVAS_SCALE; sr++) {
          const py = r * CANVAS_SCALE + sr;
          for (let sc = 0; sc < CANVAS_SCALE; sc++) {
            const px = c * CANVAS_SCALE + sc;
            if (manBar === 0 && !contActive && baseActive && ((px + py) % 4 === 0)) {
              continue;
            }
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
    overlay.setUrl(canvas.toDataURL());
  }, [optimization, manualBarrier, currentMinute, showGhostPlume]);

  // Render Leaflet Vector Overlays: Sector Box, Ridges, OSM Routes, AI Barrier Segments, Multiple Ignitions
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
        weight: 2,
        dashArray: '6 5',
        fill: false,
        opacity: 0.78,
        interactive: false,
      }
    ).addTo(group);

    const primaryIgn = ignitionPoints[0] ?? sector.default_ignition;
    const occupiedCoords: [number, number][] = [...ignitionPoints];
    if (optimization) {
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

    for (const lm of sector.landmarks.slice(0, 12)) {
      L.circleMarker([lm.lat, lm.lon], {
        radius: lm.category === 'settlement' ? 4 : 3.5,
        color: lm.category === 'settlement' ? '#fef08a' : '#cbd5e1',
        fillColor: lm.category === 'settlement' ? '#f59e0b' : '#475569',
        fillOpacity: 0.9,
        weight: 1.5,
      })
        .bindTooltip(`${lm.name}${lm.ele ? ` (${lm.ele}m)` : ''}`, { direction: 'top' })
        .addTo(group);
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

    if (optimization) {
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

    // Multiple Ignition Markers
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
  }, [sector, ignitionPoints, optimization, routes, showRoutes, showRidges]);

  const handleJumpSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const parts = jumpInput.trim().split(/[\s,]+/);
    if (parts.length === 2) {
      const lat = Number(parts[0]);
      const lon = Number(parts[1]);
      if (Number.isFinite(lat) && Number.isFinite(lon) && lat >= -82 && lat <= 82 && lon >= -180 && lon <= 180) {
        onRelocateSector(lat, lon);
        setJumpInput('');
      }
    }
  };

  const pushDeg = (windFromDeg + 180) % 360;
  const paintActive = brushTool !== 'ignite' && brushTool !== 'add_fire';

  return (
    <div className={`map-stage ${paintActive ? 'paint-cursor' : ''}`}>
      <div ref={containerRef} className="leaflet-canvas-host" />

      {/* Top-Left Live Wind & Basemap Switcher */}
      <div className="map-hud-top-left">
        <div className="hud-chip">
          <span
            className="wind-mini-arrow"
            style={{ transform: `rotate(${pushDeg}deg)` }}
            aria-hidden="true"
          >
            ↑
          </span>
          <span>
            <strong>{windSpeedKmh} km/h</strong> · Pushing {Math.round(pushDeg)}°
          </span>
        </div>

        <div className="map-basemap-bar" role="group" aria-label="Base map selector">
          {(
            [
              ['topo', 'Topo Map'],
              ['osm', 'Street Map'],
              ['satellite', 'Satellite'],
              ['relief', 'Dark Relief'],
            ] as [BasemapMode, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`basemap-btn ${basemapMode === id ? 'active' : ''}`}
              onClick={() => onBasemapChange(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Top-Right Interactive Fire & Landscape Brush Toolbar */}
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
          <button
            type="button"
            className="brush-btn reset"
            onClick={onResetEdits}
            title="Clear manual barriers, painted fuel edits & extra fires"
          >
            <RotateCcw size={13} />
            <span>Clear</span>
          </button>
        </div>

        <div className="map-coord-bar">
          <form onSubmit={handleJumpSubmit} className="coord-form">
            <MapPin size={12} className="icon-cyan" />
            <input
              type="text"
              value={jumpInput}
              onChange={(e) => setJumpInput(e.target.value)}
              placeholder="Jump lat, lon (e.g. 11.66, 76.62)"
              aria-label="Jump to latitude and longitude anywhere on map"
            />
            <button type="submit" className="coord-go-btn">Go</button>
          </form>
          <button
            type="button"
            className="coord-center-btn"
            onClick={() => mapRef.current?.flyTo([sector.bounds.center_lat, sector.bounds.center_lon], 13, { duration: 0.4 })}
            title="Re-center on active fireline sector"
          >
            <Crosshair size={12} />
            <span>Center</span>
          </button>
        </div>
      </div>

      {/* Bottom-Left Cell Telemetry & Mode Indicator */}
      <div className="map-hover-hud">
        <span className="hud-mode-badge">
          {brushTool === 'ignite'
            ? 'Click anywhere (inside grid or anywhere on Earth) to ignite'
            : brushTool === 'add_fire'
            ? 'Click inside grid to drop extra simultaneous fire spot'
            : `Paint Active (${brushTool.replace('fuel_', '')}): Drag across grid cells`}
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
