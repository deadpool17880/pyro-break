export interface FuelClass {
  id: number;
  key: string;
  label: string;
  base_ros: number;
  intensity_mw: number;
  moisture_damping: number;
  spotting_prob: number;
  wui_weight: number;
  color: string;
}

export interface SectorMeta {
  id: string;
  name: string;
  subtitle: string;
  center_lat: number;
  center_lon: number;
  default_ignition: [number, number];
  station: string;
}

export interface RidgeInfo {
  id: string;
  label: string;
  row: number;
  col: number;
  lat: number;
  lon: number;
  elev_m: number;
  tpi_m: number;
}

export interface LandmarkInfo {
  name: string;
  category: 'peak' | 'settlement';
  row: number;
  col: number;
  lat: number;
  lon: number;
  ele?: string;
}

export interface RoadSegment {
  name: string;
  highway: string;
  coords: [number, number][];
}

export interface WeatherInfo {
  station: string;
  temperature_c: number;
  rel_humidity_pct: number;
  wind_speed_kmh: number;
  wind_from_deg: number;
  distance_km: number;
}

export interface SectorBounds {
  lat_north: number;
  lat_south: number;
  lon_west: number;
  lon_east: number;
  center_lat: number;
  center_lon: number;
}

export interface SectorData {
  sector_id: string;
  name: string;
  grid_size: number;
  pixel_m: number;
  cell_area_ha: number;
  global_origin_rc: [number, number];
  default_ignition: [number, number];
  bounds: SectorBounds;
  weather: WeatherInfo;
  elevation_m: number[];
  slope_deg: number[];
  aspect_rad: number[];
  tpi_m: number[];
  ndvi: number[];
  dryness: number[];
  fuel_type: number[];
  road_mask: number[];
  road_dist: number[];
  settlement_mask: number[];
  ridges: RidgeInfo[];
  landmarks: LandmarkInfo[];
  roads: RoadSegment[];
  fuel_classes: FuelClass[];
}

export interface PPOWeightsPayload {
  architecture: string;
  grid_size: number;
  macro_dim: number;
  in_channels: number;
  training_metrics: {
    random_masked_saved_pct: number;
    warmstart_saved_pct: number;
    maskable_ppo_saved_pct: number;
    ppo_updates: number;
    training_seconds: number;
    rollout_curve_pct: number[];
  };
  layers: Record<string, any>;
}

export interface GeoPolygonFeature {
  id: string;
  name: string;
  kind: string;
  color?: string;
  rings: [number, number][][];
}

export interface GeoLineFeature {
  id: string;
  name: string;
  lines: [number, number][][];
}

export interface FirmsHotspot {
  id: string;
  lat: number;
  lon: number;
  bright_ti4: number;
  scan: number;
  track: number;
  frp: number;
  acq_date: string;
  acq_time: string;
  confidence: string;
}

export interface BootstrapPayload {
  nilgiris_bounds: SectorBounds;
  sectors: SectorMeta[];
  dispatch_hubs: { name: string; lat: number; lon: number }[];
  peaks: { name: string; lat: number; lon: number; ele?: string }[];
  settlements: { name: string; lat: number; lon: number; place: string }[];
  reserves?: GeoPolygonFeature[];
  waterbodies?: GeoPolygonFeature[];
  waterways?: GeoLineFeature[];
  firms_hotspots?: FirmsHotspot[];
  default_sector: SectorData;
  ppo_weights: PPOWeightsPayload | null;
}

export interface TruckSegment {
  truck_id: number;
  action_type: number; // 1=Firebreak, 2=Wetline, 3=Backburn
  action_name: string;
  cells: [number, number][];
  length_m: number;
  manual?: boolean;
}

export interface FuelBreakdownItem {
  id: number;
  label: string;
  color: string;
  baseline_burned_ha: number;
  contained_burned_ha: number;
  saved_ha: number;
}

export interface BurnCurvePoint {
  minute: number;
  burned_ha: number;
}

export interface OptimizationMetrics {
  total_burnable_ha: number;
  baseline_burned_ha: number;
  contained_burned_ha: number;
  rescued_ha: number;
  baseline_intact_pct: number;
  contained_intact_pct: number;
  corridor_saved_pct: number;
  wui_saved_pct: number;
  barrier_length_m: number;
  firebreak_m: number;
  wetline_m: number;
  backburn_m: number;
  by_fuel: FuelBreakdownItem[];
}

export interface OptimizationResult {
  stage: 'instant' | 'refined';
  metrics: OptimizationMetrics;
  nearest_ridge: string;
  segments: TruckSegment[];
  barrier_grid: number[];
  baseline_burned_at: number[];
  contained_burned_at: number[];
  baseline_curve: BurnCurvePoint[];
  contained_curve: BurnCurvePoint[];
  ppo_heatmap: number[];
  ppo_value: number;
  strategies_evaluated: number;
  solve_ms: number;
}

export interface RouteData {
  dispatch_route: {
    hub_name: string;
    distance_km: number;
    eta_min: number;
    coords: [number, number][];
  } | null;
  evacuation_route: {
    village: string;
    distance_to_ignition_km: number;
    safe_hub: string;
    route_km: number;
    coords: [number, number][];
  } | null;
}

export type BasemapMode = 'topo' | 'osm' | 'satellite' | 'relief';
export type MapLayerMode = 'none' | 'fuel' | 'ndvi' | 'slope' | 'ppo';
export type ActionMode = 'auto' | 'firebreak' | 'wetline' | 'backburn' | 'manual';
export type BrushTool =
  | 'ignite'
  | 'add_fire'
  | 'firebreak'
  | 'wetline'
  | 'backburn'
  | 'fuel_euc'
  | 'fuel_shola'
  | 'fuel_water'
  | 'erase';

export interface SimElementParams {
  windSpeedKmh: number;
  windFromDeg: number;
  temperatureC: number;
  relHumidityPct: number;
  drynessMult: number;
  slopeMult: number;
  spottingMult: number;
  nTrucks: number;
  leadTimeMin: number;
  budgetMult: number;
  actionMode: ActionMode;
}
