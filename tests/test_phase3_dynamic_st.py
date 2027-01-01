"""Phase 3 tests: Multi-dynamic vehicles, C/Python moving-obstacle parity, residual feedback, and ST API."""

import json
import unittest

from igo_demo import fast_accel
from igo_demo.multi_sat import risk
from igo_demo.workbench import WorkbenchEngine
from igo_demo.workbench_server import WorkbenchServerState, dispatch_request


class TestPhase3DynamicAndFeedback(unittest.TestCase):
    def test_dynamic_presets_33_and_34_motion_and_publication(self) -> None:
        for idx, expected_mode in ((33, "dyn_cutin"), (34, "dyn_convoy")):
            eng = WorkbenchEngine(preset_index=idx)
            self.assertEqual(eng.ad_obs_state["mode"], expected_mode)
            init_obs_s = [o["s"] for o in eng.ad_obs_state["list"]]
            self.assertGreaterEqual(len(init_obs_s), 3)

            eng.step_many(400)  # 2.0 s closed-loop
            st = eng.serialize_state(include_meta=False, since_seq=-1)
            json.dumps(st, allow_nan=False)
            self.assertEqual(st["obsState"]["collisions"], 0, f"Preset #{idx} collided!")

            # Verify dynamic obstacles actually moved forward
            moved_any = any(
                o["s"] > s0 + 2.0
                for o, s0 in zip(eng.ad_obs_state["list"], init_obs_s)
            )
            self.assertTrue(moved_any, f"Preset #{idx} dynamic obstacles did not advance")

            # Verify dynamic obstacles are published in interactiveAgents
            agents = st.get("interactiveAgents") or []
            self.assertGreaterEqual(len(agents), 1, f"Preset #{idx} should publish dynamic agents")
            self.assertTrue(any(str(a.get("mode", "")).startswith("dynamic_") for a in agents))
            for a in agents:
                self.assertGreater(len(a["expectedStates"]), 5)
                self.assertEqual(len(a["expectedStates"]), len(a["tGrid"]))

    def test_moving_obstacle_c_vs_python_exact_parity(self) -> None:
        if not fast_accel.is_native_available():
            self.skipTest("Native C accelerator not built")
        eng = WorkbenchEngine(preset_index=33)
        eng.step_many(40)  # 0.2s so cut-in car has non-zero vx and vy
        ctrl = eng.ad_multi_sat
        env = eng.ad_planner["lastPlan"]["best"]["env"]
        initial = {
            "x": list(eng.rt["s"]),
            "w": float(eng.rt["cmdVal"][1]),
            "b": list(eng.rt["actState"]),
            "lf": float(eng.rt["s"][1]),
        }
        for fm in (True, False):
            rc = fast_accel.run_native_rollout(ctrl, initial, env, 2, risk, fast_mode=fm)
            orig = fast_accel._LIB
            fast_accel._LIB = None
            try:
                rp = ctrl.rollout(initial, env, fast_mode=fm)
            finally:
                fast_accel._LIB = orig
            self.assertEqual(rc["valid"], rp["valid"])
            self.assertLess(abs(rc["branchScore"] - rp["branchScore"]), 1e-8)

    def test_closed_loop_residual_reexpansion_and_conflict_seeds(self) -> None:
        eng = WorkbenchEngine(preset_index=33)
        eng.step_many(20)
        # Inject synthetic high prediction residual + conflict window into memo
        eng.ad_planner["interactiveFeedback"] = {
            "predResidual": 0.62,
            "conflictWindow": (0.8, 1.9),
        }
        obs_meas = eng.ad_obs_state["list"]
        plan = eng.ad_multi_sat.plan(eng.rt["obs"], obs_meas, eng.params, eng.rt["step"], eng.ad_planner)
        ch = plan["best"]["channels"]
        self.assertTrue(ch["residualExpanded"])
        self.assertAlmostEqual(ch["predResidual"], 0.62, places=2)
        self.assertTrue(plan["best"]["valid"])

    def test_http_api_add_dynamic_cutin_car(self) -> None:
        state = WorkbenchServerState(preset_index=0)
        before_n = len(state.engine.ad_obs_state["list"])
        status, _, raw = dispatch_request(state, "POST", "/api/obs/dynamic", {})
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(data["obsState"]["list"]), before_n + 1)
        last_o = state.engine.ad_obs_state["list"][-1]
        self.assertEqual(last_o["dynMode"], "cut_in")
        self.assertGreater(last_o["vx"], 5.0)


if __name__ == "__main__":
    unittest.main()
