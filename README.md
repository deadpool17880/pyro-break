# PyroBreak RL — Mission 01: The Fireline

Interactive, physics-informed wildfire tactical containment optimizer powered by **Rothermel Cellular Automata**, a **Spatial Maskable PPO** reinforcement learning policy, and real-time **Evolutionary Isochrone-Ridge Search** running inside browser Web Workers.

## Key Capabilities

1. **Multi-Mode Interactive Map & Global "Start Fire Anywhere"**
   - Switch basemaps on the fly: **World Topo**, **OpenStreetMap Street**, **Satellite + Labels**, or **Offline Dark Relief** rendered locally from Nilgiris SRTM DEM & OSM vectors.
   - **Click anywhere inside the tactical sector** to start/move ignition (or switch to **+ Spot Fire** to drop multiple simultaneous fire fronts), or **click anywhere outside / anywhere on Earth** (or jump by `lat, lon` coordinates) to relocate the active `56×56` grid dynamically—using real Nilgiris SRTM/OSM data inside the Biosphere and procedural multi-ridge terrain synthesis globally.
2. **Full Control Over All Simulation & Terrain Elements**
   - **Atmosphere & Physics**: Wind Speed (`0–75 km/h`), interactive 360° Wind Compass & Bearing, Air Temperature (`10–46 °C`), Relative Humidity (`10–90%`), Fuel Dryness Multiplier (`0.4×–1.8×`), Terrain Slope Force (`0.0×–2.0×`), and Ember Crown Spotting Intensity (`0.0×–2.0×`).
   - **Tactical Dispatch & AI**: Truck count (`0–6`), Crew Arrival Lead Time (`5–40 min`), Line Capacity Multiplier (`0.5×–2.0×`), and Strategy Mode (`Auto RL Mix`, `Firebreak`, `Wetline`, `Backburn`, `Manual Only`).
   - **Direct Map Brush Painting**: Draw manual Firebreaks, Wetlines, volatile Eucalyptus zones, wet Shola belts, or non-burnable rock/water breaks directly across grid cells alongside AI barriers.
3. **Maskable PPO + Evolutionary Containment Metrics**
   - Real-time counterfactual comparison (`Uncontained Ghost Plume` vs. `PyroBreak RL` containment), 120-minute burn curve, fuel/habitat savings breakdown, and NetworkX OpenStreetMap truck dispatch & village evacuation routing.

## Quickstart

### 1. Backend & RL Weights (Python + `uv`)
```bash
uv sync
# Optional: re-train Maskable PPO weights (requires torch & scipy train extra)
uv sync --extra train
.venv/bin/python -m backend.rl_train
# Start FastAPI server (port 8000)
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Development / Production Build (React + Vite + Leaflet)
```bash
cd frontend
npm install
# Dev server with /api & /tiles proxy to :8000:
npm run dev
# Or build static assets served directly by FastAPI on :8000:
npm run build
```

## Datasets & Attribution

- **Elevation & Contours**: SRTM / Mapzen Terrarium DEM (~74.6 m/px Nilgiris crop).
- **Maps & Vector Features**: OpenStreetMap, Esri World Topo & Imagery, NetworkX OSM road graph.
- **Weather Snapshots**: Open-Meteo Nilgiris station snapshots.
- **Libraries**: PyTorch, NumPy, SciPy, NetworkX, FastAPI, React, Vite, Leaflet, Lucide Icons.
