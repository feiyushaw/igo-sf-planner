"""Comprehensive verification suite for the 1:1 Python Workbench reproduction."""

import json
import unittest

from igo_demo.specs import ALL_PRESETS, CONTROLLERS, PARAMS_DEF
from igo_demo.workbench import WorkbenchEngine
from igo_demo.workbench_server import WorkbenchServerState, dispatch_request


class TestWorkbenchParity(unittest.TestCase):
    def test_metadata_counts(self) -> None:
        self.assertEqual(len(CONTROLLERS), 4)
        self.assertEqual(len(ALL_PRESETS), 36)
        self.assertEqual(len(PARAMS_DEF), 75)

    def test_all_four_controllers(self) -> None:
        for ctrl in ("multi_sat_fwd", "ilqr_satfwd", "ilqr_hardclip", "satfwd_cbf"):
            eng = WorkbenchEngine(preset_index=0)
            eng.select_controller(ctrl)
            eng.step_many(120)  # 0.6s
            st = eng.serialize_state(include_meta=False, since_seq=-1)
            encoded = json.dumps(st, allow_nan=False)
            self.assertGreater(len(encoded), 200)
            self.assertEqual(st["ctrl"], ctrl)
            self.assertEqual(st["obsState"]["collisions"], 0, f"{ctrl} collided early on preset 0")
            if ctrl == "satfwd_cbf":
                self.assertIsNotNone(st["cbfRefPts"])
            else:
                self.assertIsNotNone(st["plan"])
                self.assertGreater(len(st["plan"]["best"]["X"]), 1)

    def test_roadblock_aeb_stop(self) -> None:
        eng = WorkbenchEngine(preset_index=1)  # roadblock
        eng.step_many(450)  # 2.25s -> full AEB stop before wall
        st = eng.serialize_state()
        last = st["recs"][-1]
        self.assertEqual(st["obsState"]["collisions"], 0)
        self.assertLess(last["s"][2], 1.5, "Vehicle should brake nearly to a stop before 3-lane roadblock")
        self.assertEqual(st["plan"]["best"]["branchId"], "BRAKE")

    def test_sudden_obstacle_avoidance(self) -> None:
        eng = WorkbenchEngine(preset_index=0)  # sudden
        eng.step_many(600)  # 3.0s
        st = eng.serialize_state()
        self.assertEqual(st["obsState"]["collisions"], 0)
        self.assertGreaterEqual(st["obsState"]["avoided"], 1, "Ego should safely pass the first sudden obstacle")

    def test_v1_through_v5_signature_presets(self) -> None:
        # #29 V2 solid delay, #30 V3 weave 360, #31 V4 route seq, #32 V5 guidance bay
        expected_present = {
            29: ("focus", "DELAY_LC"),
            30: ("weave", "WEAVE"),
            31: ("route", None),
            32: ("guidance", "BAY_BYPASS"),
        }
        for idx, (diag_key, expected_branch) in expected_present.items():
            eng = WorkbenchEngine(preset_index=idx)
            eng.step_many(80)  # 0.4s
            st = eng.serialize_state()
            json.dumps(st, allow_nan=False)
            self.assertEqual(st["obsState"]["collisions"], 0, f"Preset #{idx} collided")
            rec = st["recs"][-1]
            self.assertIsNotNone(rec[diag_key], f"Preset #{idx} missing {diag_key} diagnostics")
            if expected_branch is not None:
                self.assertEqual(st["plan"]["best"]["branchId"], expected_branch, f"Preset #{idx} branch mismatch")

    def test_local_reblock_dynamic_event(self) -> None:
        eng = WorkbenchEngine(preset_index=26)  # local_reblock (nav_s=120)
        self.assertEqual(eng.ad_obs_state["mode"], "local_reblock")
        self.assertIsNotNone(eng.ad_obs_state["demoCar"])
        # Move ego near nav_s - 63 (trigger car removal)
        eng.rt["s"][0] = float(eng.params["nav_s"]) - 63.0
        eng.step_realtime_once()
        self.assertIsNone(eng.ad_obs_state["demoCar"])
        n_before = len(eng.ad_obs_state["list"])
        # Move ego near nav_s - 38 (trigger slanted reblock addition)
        eng.rt["s"][0] = float(eng.params["nav_s"]) - 38.0
        eng.step_realtime_once()
        self.assertEqual(eng.ad_obs_state["demoCar"], -999)
        self.assertEqual(len(eng.ad_obs_state["list"]), n_before + 1)

    def test_all_33_presets_load_and_step(self) -> None:
        eng = WorkbenchEngine(preset_index=0)
        for idx in range(len(ALL_PRESETS)):
            eng.load_preset(idx)
            eng.step_many(30)  # 0.15s
            st = eng.serialize_state()
            json.dumps(st, allow_nan=False)
            self.assertEqual(st["presetIdx"], idx)
            self.assertEqual(st["obsState"]["collisions"], 0, f"Preset #{idx} collided")

    def test_http_server_full_api(self) -> None:
        state = WorkbenchServerState(preset_index=0)

        def get_raw(path: str) -> bytes:
            status, _, data = dispatch_request(state, "GET", path, {})
            self.assertEqual(status, 200, f"GET {path} failed with {status}: {data[:200]!r}")
            return data

        def post_json(path: str, payload: dict) -> dict:
            status, _, data = dispatch_request(state, "POST", path, payload)
            self.assertEqual(status, 200, f"POST {path} failed with {status}: {data[:200]!r}")
            return json.loads(data.decode("utf-8"))

        html = get_raw("/").decode("utf-8")
        self.assertIn("自动驾驶避障试验台", html)
        self.assertIn("/workbench_client.js", html)

        js = get_raw("/workbench_client.js").decode("utf-8")
        self.assertIn("drawSampleSteeringWheelGauge", js)

        orig_html = get_raw("/original").decode("utf-8")
        self.assertIn("切回 Python 增强版", orig_html)

        init_data = json.loads(get_raw("/api/init").decode("utf-8"))
        self.assertEqual(len(init_data["presets"]), 36)
        self.assertEqual(len(init_data["controllers"]), 4)
        self.assertEqual(len(init_data["paramsDef"]), 75)
        seq0 = init_data["recs"][-1]["seq"]
        self.assertIn("snapshot", init_data["recs"][-1])

        # Plan packet endpoint (Route 1 + Route 2)
        pkt = json.loads(get_raw("/api/plan_packet").decode("utf-8"))
        self.assertIn("egoTraj", pkt)
        self.assertIn("interactiveAgents", pkt)
        self.assertIn("terminalDiag", pkt)

        # Route-2 terminal mode switch via API (0 -> 3)
        st_m3 = post_json("/api/param", {"key": "igo_terminal_mode", "val": 3, "reset": True})
        self.assertTrue(st_m3["didReset"])
        self.assertEqual(st_m3["params"]["igo_terminal_mode"], 3)
        pkt3 = json.loads(get_raw("/api/plan_packet").decode("utf-8"))
        self.assertEqual(pkt3["terminalDiag"]["mode"], 3)
        self.assertGreater(len(pkt3["terminalDiag"]["terminalTail"]), 1)
        # Switch back to mode 0 for fast remaining API checks
        post_json("/api/param", {"key": "igo_terminal_mode", "val": 0, "reset": True})
        seq0 = state.engine._rec_seq

        # Incremental step with external force
        step_data = post_json(
            "/api/step",
            {"steps": 8, "sinceSeq": seq0, "extForce": {"fx": 0.0, "fy": -2.5, "mag": 2.5, "angle": 1.57}},
        )
        self.assertTrue(step_data["incremental"])
        self.assertGreater(len(step_data["recs"]), 0)

        # Click add & right-click delete obstacle
        n_obs0 = len(step_data["obsState"]["list"])
        added = post_json("/api/obs/click", {"wx": 30.0, "wy": 0.0, "yawDeg": 12.0, "len": 4.6, "wid": 2.0})
        self.assertEqual(len(added["obsState"]["list"]), n_obs0 + 1)
        deleted = post_json("/api/obs/delete", {"wx": 30.0, "wy": 0.0, "maxDist": 4.2})
        self.assertEqual(len(deleted["obsState"]["list"]), n_obs0)

        # Quick buttons: sudden, roadblock, random, clear, auto, margin
        post_json("/api/obs/clear", {})
        st_clr = post_json("/api/obs/sudden", {})
        self.assertEqual(len(st_clr["obsState"]["list"]), 1)
        st_rb = post_json("/api/obs/roadblock", {})
        self.assertEqual(len(st_rb["obsState"]["list"]), 4)
        st_rnd = post_json("/api/obs/random", {})
        self.assertEqual(len(st_rnd["obsState"]["list"]), 5)
        st_auto = post_json("/api/obs/auto", {"autoSpawn": False})
        self.assertFalse(st_auto["obsState"]["autoSpawn"])
        st_mgn = post_json("/api/obs/margin", {"margin": 0.85})
        self.assertAlmostEqual(st_mgn["obsState"]["safeMargin"], 0.85, places=3)

        # Controller switch, param edit, road switch, V5 mode switch, preset switch, kick, reset
        st_ilqr = post_json("/api/ctrl", {"ctrl": "ilqr_satfwd"})
        self.assertEqual(st_ilqr["ctrl"], "ilqr_satfwd")
        st_cbf = post_json("/api/ctrl", {"ctrl": "satfwd_cbf"})
        self.assertEqual(st_cbf["ctrl"], "satfwd_cbf")
        st_rd = post_json("/api/road", {"roadType": "s_curve"})
        self.assertEqual(st_rd["obsState"]["roadType"], "s_curve")
        st_p = post_json("/api/param", {"key": "v_cruise", "val": 12.0})
        self.assertAlmostEqual(st_p["params"]["v_cruise"], 12.0, places=3)
        st_kick = post_json("/api/kick", {})
        self.assertIn("recs", st_kick)
        st_pr = post_json("/api/preset", {"index": 32})
        self.assertEqual(st_pr["presetIdx"], 32)
        self.assertEqual(st_pr["obsState"]["mode"], "local_guidance_bay")
        st_v5 = post_json("/api/param", {"key": "igo_bay_use", "val": 0, "reset": True})
        self.assertTrue(st_v5["didReset"])
        self.assertEqual(st_v5["params"]["igo_bay_use"], 0)
        st_rst = post_json("/api/reset", {"preserveAuto": True})
        self.assertAlmostEqual(st_rst["t"], 0.0, places=4)


    def test_native_c_accelerator_parity(self) -> None:
        from igo_demo import fast_accel
        from igo_demo.multi_sat import risk

        if not fast_accel.is_native_available():
            self.skipTest("Native C accelerator not available")
        for preset in (0, 2, 3, 8, 13):
            eng = WorkbenchEngine(preset_index=preset)
            eng.step_many(10)
            sol = eng.ad_multi_sat
            best = eng.ad_planner["lastPlan"]["best"]
            env = best["env"]
            init = sol.predict(eng.rt["obs"], env["p"], eng.rt["step"], eng.ad_planner, True)
            saved = fast_accel._LIB
            fast_accel._LIB = None
            try:
                r_py = sol.rollout(init, env, fast_mode=True)
            finally:
                fast_accel._LIB = saved
            r_c = fast_accel.run_native_fast_rollout(sol, init, env, 0, risk)
            self.assertEqual(r_py["valid"], r_c["valid"], f"Preset #{preset} valid mismatch")
            self.assertEqual(len(r_py["X"]), len(r_c["X"]), f"Preset #{preset} step count mismatch")
            self.assertLess(abs(r_py["branchScore"] - r_c["branchScore"]), 1e-9, f"Preset #{preset} score mismatch")
            self.assertLess(abs(r_py["minGap"] - r_c["minGap"]), 1e-9, f"Preset #{preset} minGap mismatch")


if __name__ == "__main__":
    unittest.main()
