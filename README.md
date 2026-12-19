# PyroBreak RL — Mission 01: The Fireline (Nilgiris Biosphere)

Offline-first, physics-informed wildfire containment simulator and multi-agent dispatch benchmark tailored to the **Nilgiris Biosphere Reserve** (`64×64` grid at `100 m/cell` = `1.0 ha/cell`, discrete `10-min` steps across a `360-min` horizon). Combines an **8-neighbor Rothermel Cellular Automata engine**, **multi-crew road-aware suppression & refill loops**, **Pure-NumPy Spatial Maskable PPO** priors, **NetworkX OSM evacuation/dispatch routing**, and real-time browser Web Worker visualization.

---

## Core Architecture & Capabilities

1. **Physics-Based Spread (`64×64 @ 100 m/cell`, `10-min` steps)**
   - Bilinear-resampled **SRTM / Mapzen Terrarium DEM** elevation, slope gradients, Topographic Position Index (`tpi_m`), SW solar exposure, continuous `fuel_load`, and `moisture`.
   - 8-neighbor spread factoring downwind cosine alignment, non-linear uphill slope surge, drought amplification (`RH < 35%`), and road damping (`road_cost = 1.0` on OSM road vs `2.0` off-road).
2. **Fuel Differentiation, Non-Burnable Barriers & Nilgiris Caveats**
   - Distinguishes flammable mosaics (`Shola`, `Montane Grassland`, `Eucalyptus/Wattle`, `Dry Deciduous + Lantana`, `Tea/WUI Buffer`) from `barrier_mask` cells (OSM reservoirs/waterways, low riverbeds, extreme cliffs `≥48°`, and crew-cleared breaks).
   - **Documented Caveats (`/api/data/provenance` & UI Details):**
     - DEM/WorldCover proxies do not separate native Shola evergreen patches from Eucalyptus/Wattle plantations without field ground-truth.
     - OSM roads set crew `road_cost` and do **not** act as automatic firebreaks unless actively held/cleared.
     - Bundled Open-Meteo/ERA5 weather (~25 km) and NASA VIIRS/MODIS hotspots (375 m–1 km) provide regional forcing/validation only — not native `100 m` satellite fuel precision.
     - Checks `./raw/` and `./data/raw/` for optional user overrides before cleanly falling back to bundled offline Nilgiris data.
3. **Mid-Run Weather Shifts & Downwind Spot-Fire Ember Jumps**
   - Dynamic wind veering (`wind_veer_deg`) and fuel moisture drop (`moisture_drop`) trigger at configurable `wind_shift_step` (interactive **Shift** jump marker on both the timeline and 360-min trajectory chart).
   - Stochastic 1–3 cell downwind ember hops tracked via `spot_fires` and rendered as trajectory arcs on the tactical map.
4. **Predictive Risk Scoring & Fog / Low-Visibility Twist**
   - Offline composite `risk_score` layer (`Risk Prior` overlay) combining `fuel_load`, dryness `(1 - moisture)`, slope, and wind exposure, cross-validated against bundled NASA FIRMS VIIRS hotspots (`firms_validation`).
   - **Fog Twist (`fog_occlusion`):** Simulates a drifting Nilgiri valley fog bank hiding unreconnoitered flame observations (`blinded_fog`), forcing `pyro_break` dispatch to rely on risk & physics priors (`fog_prior: true`).
5. **Explainable Multi-Agent Dispatch, Refill Loops & Backburn Risk**
   - Simulated ground crews feature road-aware movement speeds, cut capacity (`crew_capacity`), steep-slope/burnout cooldown timers, and **hub refill/rotation loops** (`returning` → `refilling` → `rotating`).
   - **Anchor-to-Barrier Cutting:** Rewards tying containment lines into existing water/rock barriers (`firebreak_m`, `ha_per_100m_line`) and tracks controlled burnout breaches (`backburn_escapes`).
   - **Interactive Dispatch Rationale:** Every 10-min tick logs per-crew target `[r, c]`, `risk_score`, `slope_deg`, `WUI Priority` flag, and `FOG PRIOR` badge — click any card to pan/ping directly on the map.
6. **A/B/C Benchmark, Monte Carlo Envelope, Counterfactuals & Export**
   - Identical-seed **Common Random Numbers (CRN)** comparison across `none` (baseline), `naive` (nearest visible wetline attack), and `pyro_break`.
   - Multi-seed **Monte Carlo Envelope** computing `min`, `median`, `p90`, and `max` burned area across configurable seeds (`6–24` runs) with per-run distribution markers.
   - **Crew 2 Ridge Pre-Staging Counterfactual** toggle (`Flip` inline or in `Tactics & AI`) + one-click **`incident_brief.json` download** (via UI or `POST /api/mission/brief`).

---

## Project Layout

```text
pyrobreak-rl/
├── main.py                      # FastAPI server: /api/health, /api/bootstrap, /api/sector,
│                                # /api/data/provenance, /api/routes, /api/optimize,
│                                # /api/mission/benchmark, /api/mission/brief, /tiles/{z}/{x}/{y}.png
├── backend/
│   ├── nilgiris_data.py         # 64x64 @ 100m bilinear DEM extractor, OSM road/water rasterizer, caveats
│   ├── mission_sim.py           # Discrete 10-min multi-crew CA engine, CRN A/B/C benchmark & Monte Carlo
│   ├── fire_engine.py           # Rothermel 2D CA simulator with wind shift, ember hops & backburn risk
│   ├── fire_env.py              # 16x16 macro-action RL environment wrapper
│   ├── optimizer.py             # Pure-NumPy Maskable PPO inference + evolutionary ridge search
│   ├── tile_renderer.py         # Offline contour/hillshade XYZ PNG tile renderer
│   └── weights/maskable_ppo.json
├── data/nilgiris/               # Bundled offline SRTM DEM, OSM GeoJSON/water, Open-Meteo & FIRMS CSV
├── tests/
│   └── test_mission01.py        # Unit & API tests covering grid physics, fog twist, MC & endpoints
└── frontend/                    # React + TypeScript + Vite + Leaflet UI + Web Worker simulator
    └── dist/                    # Pre-built production assets served directly by FastAPI
```

---

## Quickstart & Testing

### 1. Backend API & Tests (Python 3.11+ / `uv`)
```bash
uv sync
# Run automated Mission 01 unit & API verification tests
.venv/bin/python -m unittest discover -s tests -v

# Start local API + built UI on http://127.0.0.1:8000
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Development / Build (React + Vite)
```bash
cd frontend
npm install
npm run dev    # Dev server with Vite proxy -> :8000
npm run build  # Outputs production bundle to frontend/dist/
```

---

## API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Runtime health + loaded Maskable PPO readiness & eval metrics |
| `GET` | `/api/bootstrap` | Bounds, 4 Nilgiris sectors, dispatch hubs, reserves/water, FIRMS hotspots, weights & provenance |
| `GET` | `/api/data/provenance` | Dataset ingestion (`./raw/` vs `./data/raw/` vs bundled fallback), FIRMS validation & 4 caveats |
| `GET` | `/api/sector?lat=..&lon=..` | Extract `64×64 @ 100 m` real Nilgiris sector or global synthetic fallback |
| `POST` | `/api/mission/benchmark` | Full identical-seed `none`/`naive`/`pyro_break` trajectories, Monte Carlo stats & counterfactual |
| `POST` | `/api/mission/brief` | Generate downloadable `incident_brief.json` with metrics, MC stats, events, rationales & caveats |
| `POST` | `/api/routes` | NetworkX OSM truck dispatch & settlement evacuation routing |
| `POST` | `/api/optimize` | Pure-NumPy Maskable PPO prior + evolutionary isochrone ridge barrier solver |
