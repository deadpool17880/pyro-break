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

export interface DataProvenance {
  status: string;
  grid_spec: string;
  timestep: string;
  sources: Record<string, string>;
  raw_files_detected: Record<string, string[]>;
  cleaning: {
    firms_raw_rows: number;
    firms_valid_rows: number;
    firms_dropped_dupes: number;
    firms_dropped_invalid: number;
    dem_native_shape: number[];
  };
  firms_validation?: {
    matched_hotspots: number;
    mean_slope_deg: number;
    mean_elev_m: number;
    mean_risk_proxy: number;
    note?: string;
  };
  caveats: string[];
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
  fuel_load: number[];
  moisture: number[];
  barrier_mask: number[];
  road_mask: number[];
  road_cost: number[];
  road_dist: number[];
  settlement_mask: number[];
  priority_mask: number[];
  risk_score: number[];
  ridges: RidgeInfo[];
  landmarks: LandmarkInfo[];
  roads: RoadSegment[];
  fuel_classes: FuelClass[];
  data_provenance?: DataProvenance;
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
  data_provenance?: DataProvenance;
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
  ha_per_100m_line?: number;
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
export type MapLayerMode = 'none' | 'fuel' | 'ndvi' | 'slope' | 'risk' | 'ppo';
export type ActionMode = 'auto' | 'firebreak' | 'wetline' | 'backburn' | 'manual';
export type MissionStrategyId = 'none' | 'naive' | 'pyro_break';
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
  // Mission 01 parameters
  windShiftStep: number;
  windVeerDeg: number;
  moistureDrop: number;
  fogOcclusion: boolean;
  crew2RidgePrestage: boolean;
  enableBackburn: boolean;
  crewCapacity: number;
  seed: number;
  mcRuns: number;
  activeStrategy: MissionStrategyId;
}

export interface CrewSnapshot {
  id: number;
  r: number;
  c: number;
  cargo: number;
  capacity: number;
  cooldown: number;
  refill_timer: number;
  status: string;
  target_rc: [number, number];
  travel_m: number;
  actions: number;
  refills: number;
  prestaged: boolean;
}

export interface DispatchRationaleItem {
  step: number;
  minute: number;
  crew_id: number;
  target_rc: [number, number];
  risk_score: number;
  slope_deg: number;
  priority_flag: boolean;
  fog_prior: boolean;
  action: string;
  status: string;
  reason: string;
}

export interface SpotFireEvent {
  step: number;
  minute: number;
  from_rc: [number, number];
  to_rc: [number, number];
  dist_cells: number;
}

export interface BackburnEscapeEvent {
  step: number;
  minute: number;
  rc: [number, number];
  crew_id?: number;
  reason: string;
}

export interface MissionStrategyMetrics {
  burned_ha: number;
  containment_minutes: number;
  contained: boolean;
  resources_used: number;
  total_travel_m: number;
  firebreak_m: number;
  pure_firebreak_m: number;
  wetline_m: number;
  backburn_m: number;
  spot_fires: number;
  backburn_escapes: number;
  refills: number;
  priority_burned_ha: number;
  ha_per_100m_line: number;
}

export interface MissionStrategyResult {
  strategy: MissionStrategyId;
  seed: number;
  metrics: MissionStrategyMetrics;
  curve: BurnCurvePoint[];
  spot_fire_events: SpotFireEvent[];
  backburn_escape_events: BackburnEscapeEvent[];
  crew_trace: { step: number; minute: number; crews: CrewSnapshot[] }[];
  rationale_log: DispatchRationaleItem[];
  burned_at: number[];
  barrier_at: number[];
  barrier_type: number[];
  hub_rc: [number, number];
  ridge_prestage_rc: [number, number];
}

export interface MonteCarloBand {
  min: number;
  median: number;
  p90: number;
  max: number;
  samples: number[];
}

export interface MissionBenchmarkResult {
  params: {
    seed: number;
    mc_runs: number;
    wind_speed_kmh: number;
    wind_from_deg: number;
    rel_humidity_pct: number;
    wind_shift_step: number;
    wind_veer_deg: number;
    moisture_drop: number;
    spotting_mult: number;
    fog_occlusion: boolean;
    n_crews: number;
    crew_capacity: number;
    crew2_ridge_prestage: boolean;
    enable_backburn: boolean;
  };
  strategies: {
    none: MissionStrategyResult;
    naive: MissionStrategyResult;
    pyro_break: MissionStrategyResult;
  };
  counterfactual: {
    crew2_prestage_active: boolean;
    alt_burned_ha: number;
    delta_burned_ha: number;
    delta_contain_min: number;
    delta_priority_ha: number;
  };
  monte_carlo: {
    n_runs: number;
    none: MonteCarloBand;
    naive: MonteCarloBand;
    pyro_break: MonteCarloBand;
  };
  fog_centers: { step: number; cr: number; cc: number; rx: number; ry: number }[];
  solve_ms: number;
}
