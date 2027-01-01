"""Stage B tests: Multi-Agent Coupled Stackelberg Game, Bayesian Intent Inference, and C/Python parity."""

import unittest

from igo_demo import fast_accel
from igo_demo.coupled_game import MultiAgentIntentTracker, step_coupled_follower
from igo_demo.multi_sat import risk
from igo_demo.workbench import WorkbenchEngine


class TestCoupledGame(unittest.TestCase):
    def test_polite_vs_assertive_cutin_follower_divergence(self) -> None:
        # Ego claims center lane right alongside cutting-in car (s_ego=22, s_o=21, l_ego=0, l_o=1.8 -> 0)
        _, l_pol, _, vy_pol, _, soc_pol = step_coupled_follower(
            21.0, 1.8, 6.5, 6.5, 2.45, 0.0, True, 0.85, 22.0, 0.0, 11.0, 0.1
        )
        _, l_ass, _, vy_ass, _, _ = step_coupled_follower(
            21.0, 1.8, 6.5, 6.5, 2.45, 0.0, True, 0.05, 22.0, 0.0, 11.0, 0.1
        )
        # Polite car yields back toward origin lane (+2.45), assertive car presses into center (0.0)
        self.assertGreater(vy_pol, 0.1)
        self.assertLess(vy_ass, -0.5)
        self.assertGreater(l_pol, 1.8)
        self.assertLess(l_ass, 1.8)
        self.assertGreater(soc_pol, 0.0)

    def test_bayesian_intent_tracker_distinguishes_polite_and_assertive(self) -> None:
        tracker = MultiAgentIntentTracker()
        # Simulate two cars simultaneously under Ego claiming center lane
        polite_car = {"id": 1, "s": 21.0, "l": 2.0, "vx": 6.5, "vDes": 6.5, "originL": 2.45, "targetL": 0.0, "dynMode": "cut_in"}
        assert_car = {"id": 2, "s": 22.0, "l": 2.0, "vx": 6.5, "vDes": 6.5, "originL": 2.45, "targetL": 0.0, "dynMode": "cut_in"}
        ego = [20.5, 0.0, 10.5, 0.0, 0.0, 0.0]
        t = 0.0
        tracker.update_and_annotate([polite_car, assert_car], ego, t)
        for _ in range(12):
            dt = 0.05
            for car, true_pol in ((polite_car, 0.85), (assert_car, 0.05)):
                sn, ln, vxn, vyn, _, _ = step_coupled_follower(
                    car["s"], car["l"], car["vx"], 6.5, 2.45, 0.0, True, true_pol, ego[0], ego[1], ego[2], dt
                )
                car["s"], car["l"], car["vx"], car["vy"] = sn, ln, vxn, vyn
            ego[0] += ego[2] * dt
            t += dt
            tracker.update_and_annotate([polite_car, assert_car], ego, t)
        # Tracker should infer higher politeness for polite_car than assert_car!
        self.assertGreater(polite_car["politeness"], assert_car["politeness"] + 0.30)
        self.assertEqual(polite_car["intentId"], "yield")
        self.assertEqual(assert_car["intentId"], "assert")

    def test_coupled_game_c_vs_python_exact_parity(self) -> None:
        if not fast_accel.is_native_available():
            self.skipTest("Native C accelerator not available")
        eng = WorkbenchEngine(preset_index=36)
        eng.step_many(40)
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

    def test_preset_36_multi_car_coupled_game_and_gmm_closed_loop(self) -> None:
        eng = WorkbenchEngine(preset_index=36)
        self.assertEqual(eng.ad_obs_state["mode"], "game_multi_cutin")
        self.assertEqual(eng.params["igo_gmm_mode"], 1)
        self.assertEqual(eng.params["igo_game_mode"], 1)
        eng.step_many(700)  # 3.5 s closed-loop negotiation
        st = eng.serialize_state(include_meta=False, since_seq=-1)
        self.assertEqual(st["obsState"]["collisions"], 0)
        agents = st.get("interactiveAgents") or []
        self.assertGreaterEqual(len(agents), 1)
        self.assertTrue(any(str(a.get("mode", "")).startswith("coupled_") for a in agents))
        self.assertTrue(all("politeness" in a and "intentLabel" in a for a in agents))


if __name__ == "__main__":
    unittest.main()
