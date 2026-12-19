"""Unit & integration tests for PyroBreak RL — Mission 01: The Fireline."""

from __future__ import annotations

import json
import unittest

from backend.mission_sim import benchmark_mission, run_single_strategy
from backend.nilgiris_data import (
    CELL_AREA_HA,
    CURATED_SECTORS,
    GRID_SIZE,
    PIXEL_M,
    build_data_provenance,
    extract_sector,
)
from backend.optimizer import optimize_containment
from main import MissionBenchmarkRequest, bootstrap, export_mission_brief, get_data_provenance, health, run_mission_benchmark


class Mission01BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sigur = extract_sector(
            CURATED_SECTORS[0]["center_lat"],
            CURATED_SECTORS[0]["center_lon"],
            CURATED_SECTORS[0]["id"],
        )

    def test_grid_scale_and_masks(self) -> None:
        self.assertEqual(GRID_SIZE, 64)
        self.assertEqual(PIXEL_M, 100.0)
        self.assertAlmostEqual(CELL_AREA_HA, 1.0, places=3)
        for key in (
            "elevation_m",
            "slope_deg",
            "fuel_load",
            "moisture",
            "barrier_mask",
            "road_mask",
            "road_cost",
            "priority_mask",
            "risk_score",
        ):
            self.assertEqual(len(self.sigur[key]), 4096, f"Unexpected length for {key}")
        # Roads govern travel cost without forcing every road cell into barrier_mask
        road_idx = [i for i, v in enumerate(self.sigur["road_mask"]) if v > 0]
        self.assertGreater(len(road_idx), 10)
        self.assertTrue(any(self.sigur["barrier_mask"][i] == 0 for i in road_idx))
        self.assertTrue(all(self.sigur["road_cost"][i] == 1.0 for i in road_idx))
        # WUI priority cells present in Sigur (Mavanalla/Masinagudi)
        self.assertGreater(sum(self.sigur["priority_mask"]), 0)

    def test_provenance_caveats_and_firms_validation(self) -> None:
        prov = build_data_provenance(is_synthetic_fallback=False)
        self.assertGreaterEqual(len(prov["caveats"]), 4)
        self.assertIn("firms_validation", prov)
        self.assertGreaterEqual(prov["firms_validation"]["matched_hotspots"], 1)
        joined = " ".join(prov["caveats"]).lower()
        self.assertIn("shola", joined)
        self.assertIn("road_cost", joined)
        self.assertIn("100 m", joined)

    def test_mid_run_wind_shift_changes_trajectory(self) -> None:
        static_res = run_single_strategy(
            self.sigur,
            strategy="none",
            seed=42,
            wind_shift_step=0,
            wind_veer_deg=0.0,
            moisture_drop=0.0,
            wind_speed_kmh=30.0,
            rel_humidity_pct=34.0,
            record_trace=True,
        )
        shifted_res = run_single_strategy(
            self.sigur,
            strategy="none",
            seed=42,
            wind_shift_step=10,
            wind_veer_deg=80.0,
            moisture_drop=0.22,
            wind_speed_kmh=30.0,
            rel_humidity_pct=34.0,
            record_trace=True,
        )
        self.assertGreater(shifted_res["metrics"]["burned_ha"], static_res["metrics"]["burned_ha"])

    def test_fog_occlusion_triggers_fog_prior_and_beating_baselines(self) -> None:
        bm = benchmark_mission(
            self.sigur,
            seed=42,
            mc_runs=6,
            fog_occlusion=True,
            crew2_ridge_prestage=True,
            wind_speed_kmh=30.0,
            rel_humidity_pct=34.0,
        )
        m_none = bm["strategies"]["none"]["metrics"]
        m_naive = bm["strategies"]["naive"]["metrics"]
        m_pb = bm["strategies"]["pyro_break"]["metrics"]
        self.assertLess(m_pb["burned_ha"], m_naive["burned_ha"])
        self.assertLessEqual(m_naive["burned_ha"], m_none["burned_ha"])
        self.assertGreater(m_pb["ha_per_100m_line"], 0.0)
        self.assertGreater(m_pb["firebreak_m"], 0)
        self.assertGreaterEqual(m_pb["spot_fires"], 1)
        self.assertGreaterEqual(m_pb["refills"], 1)

        rationales = bm["strategies"]["pyro_break"]["rationale_log"]
        self.assertTrue(any(r["fog_prior"] for r in rationales), "Expected fog_prior rationale under fog occlusion")
        for r in rationales[:10]:
            self.assertIn("risk_score", r)
            self.assertIn("slope_deg", r)
            self.assertIn("priority_flag", r)
            self.assertIn("fog_prior", r)

    def test_monte_carlo_envelope_ordering_and_counterfactual(self) -> None:
        bm = benchmark_mission(self.sigur, seed=7, mc_runs=8, fog_occlusion=False, crew2_ridge_prestage=True)
        for key in ("none", "naive", "pyro_break"):
            mc = bm["monte_carlo"][key]
            self.assertLessEqual(mc["min"], mc["median"])
            self.assertLessEqual(mc["median"], mc["p90"])
            self.assertLessEqual(mc["p90"], mc["max"])
        self.assertIn("delta_burned_ha", bm["counterfactual"])

    def test_ppo_optimizer_and_api_handlers(self) -> None:
        opt = optimize_containment(self.sigur, tuple(self.sigur["default_ignition"]), 30.0, 225.0, 34.0, 3, 20.0, "auto")
        self.assertEqual(len(opt["ppo_heatmap"]), 4096)
        self.assertEqual(len(opt["contained_burned_at"]), 4096)

        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["ppo_ready"])

        boot = bootstrap()
        self.assertEqual(boot["default_sector"]["grid_size"], 64)
        self.assertGreaterEqual(len(boot["firms_hotspots"]), 1)

        prov = get_data_provenance()
        self.assertEqual(prov["status"], "bundled_nilgiris_offline")

        req = MissionBenchmarkRequest(
            center_lat=11.542,
            center_lon=76.652,
            sector_id="sigur_kalhatti",
            seed=42,
            mc_runs=6,
            fog_occlusion=True,
            crew2_ridge_prestage=True,
        )
        bm_resp = run_mission_benchmark(req)
        self.assertIn("pyro_break", bm_resp["strategies"])

        brief_resp = export_mission_brief(req)
        brief_json = json.loads(brief_resp.body.decode("utf-8"))
        self.assertIn("benchmark_metrics", brief_json)
        self.assertIn("monte_carlo_envelope", brief_json)
        self.assertIn("data_provenance", brief_json)
        self.assertIn("incident_brief.json", brief_resp.headers.get("content-disposition", ""))


if __name__ == "__main__":
    unittest.main()
