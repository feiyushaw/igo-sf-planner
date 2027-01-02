"""Stage B+ tests: Belief-Space Risk-Sensitive Multi-Agent Coupled Stackelberg Game & C/Python parity."""

import unittest

from igo_sf import fast_accel
from igo_sf.coupled_game import MultiAgentIntentTracker, step_coupled_follower
from igo_sf.multi_sat import risk
from igo_sf.workbench import WorkbenchEngine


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

    def test_inter_agent_idm_convoy_braking(self) -> None:
        # Follower at s=20, v=9.0 behind a slower car at s=28, v=4.0 in the same lane brakes smoothly
        _, _, vx_free, _, a_free, _ = step_coupled_follower(
            20.0, 2.45, 9.0, 9.0, 2.45, 2.45, False, 0.5, 0.0, 0.0, 10.0, 0.1, other_agents=[]
        )
        _, _, vx_convoy, _, a_convoy, _ = step_coupled_follower(
            20.0, 2.45, 9.0, 9.0, 2.45, 2.45, False, 0.5, 0.0, 0.0, 10.0, 0.1,
            other_agents=[(28.0, 2.45, 4.0, 4.5)],
        )
        self.assertLess(a_convoy, a_free - 1.5)
        self.assertLess(vx_convoy, vx_free)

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
        # Tracker should infer higher politeness & wYield for polite_car than assert_car!
        self.assertGreater(polite_car["politeness"], assert_car["politeness"] + 0.30)
        self.assertGreater(polite_car["wYield"], 0.70)
        self.assertGreater(assert_car["wAssert"], 0.70)
        self.assertEqual(polite_car["intentId"], "yield")
        self.assertEqual(assert_car["intentId"], "assert")

    def test_belief_space_avoids_certainty_equivalence_trap(self) -> None:
        """Under 50/50 uncertain belief, Ego protects against Assertive cut-in; once polite belief
        converges (wAssert < 0.15), Ego cleanly accepts the gap."""
        eng = WorkbenchEngine(preset_index=36)
        ctrl = eng.ad_multi_sat
        env_base = eng.ad_planner["lastPlan"]["best"]["env"]
        initial = {"x": [10.0, 0.0, 10.5, 0.0, 0.0, 0.0], "w": 0.0, "b": [0.0, 0.0], "lf": 0.0}
        rg = ctrl.build_road_speed_grid(10.0, 56.0, env_base["p"])
        pol_straight = ctrl.make_policy(0, [0.0] * 6, [1.0] * 6, list(env_base["pol"]["cArr"]), rg, env_base["p"]["v_cruise"])

        # Cut-in vehicle ahead in left lane inside Ego's gap-claim window (rel_s = -4.0 -> +2.5)
        obs_uncertain = {
            "id": 99, "s": 14.0, "l": 2.10, "wx": 14.0, "wy": 2.10, "bx": 1.0, "by": 0.0,
            "len": 4.5, "wid": 1.9, "vx": 8.0, "vy": 0.0, "vDes": 8.0,
            "originL": 2.45, "targetL": 0.0, "dynMode": "cut_in",
            "politeness": 0.45, "wYield": 0.50, "wAssert": 0.50,
            "aabbS": 2.25, "aabbL": 0.95, "rBound": 2.44,
        }
        obs_polite = {**obs_uncertain, "politeness": 0.80, "wYield": 0.92, "wAssert": 0.08}

        env_unc = {**env_base, "obs": [obs_uncertain], "end": 52.0, "pol": pol_straight, "brake": False}
        env_pol = {**env_base, "obs": [obs_polite], "end": 52.0, "pol": pol_straight, "brake": False}

        res_unc = ctrl.rollout(initial, env_unc, fast_mode=False)
        res_pol = ctrl.rollout(initial, env_pol, fast_mode=False)
        # Uncertain belief (wAssert=0.50 >= 0.15) MUST reject the assertive cut-in conflict,
        # whereas converged polite belief (wAssert=0.08 < 0.15) cleanly accepts the gap!
        self.assertTrue(res_pol["valid"])
        self.assertFalse(res_unc["valid"])
        self.assertLess(res_unc["minGap"], res_pol["minGap"] - 0.15)
        self.assertGreater(res_unc["branchScore"], res_pol["branchScore"] + 500.0)

    def test_terminal_continues_dual_branch_belief_interaction(self) -> None:
        """Layer-1 Braking Feasibility Gate & Layer-2 Nominal Tail MUST continue the evolved
        dual Yield/Assert branches from the main rollout rather than reverting to open-loop."""
        eng = WorkbenchEngine(preset_index=36)
        eng.set_param("igo_terminal_mode", 3)
        ctrl = eng.ad_multi_sat
        env_base = eng.ad_planner["lastPlan"]["best"]["env"]
        initial = {"x": [10.0, 0.0, 10.5, 0.0, 0.0, 0.0], "w": 0.0, "b": [0.0, 0.0], "lf": 0.0}
        # Place a dynamic cut-in vehicle near the horizon end (s_end = 36m) so the conflict happens
        # inside Layer-1 Braking Gate & Layer-2 Nominal Tail (t > t_main)!
        rg = ctrl.build_road_speed_grid(10.0, 42.0, env_base["p"])
        pol_straight = ctrl.make_policy(0, [0.0] * 6, [1.0] * 6, list(env_base["pol"]["cArr"]), rg, env_base["p"]["v_cruise"])
        obs_unc = {
            "id": 98, "s": 24.5, "l": 2.10, "wx": 24.5, "wy": 2.10, "bx": 1.0, "by": 0.0,
            "len": 4.5, "wid": 1.9, "vx": 7.5, "vy": 0.0, "vDes": 7.5,
            "originL": 2.45, "targetL": 0.0, "dynMode": "cut_in",
            "politeness": 0.45, "wYield": 0.50, "wAssert": 0.50,
            "aabbS": 2.25, "aabbL": 0.95, "rBound": 2.44,
        }
        obs_pol = {**obs_unc, "politeness": 0.80, "wYield": 0.92, "wAssert": 0.08}
        env_unc = {**env_base, "obs": [obs_unc], "end": 30.0, "pol": pol_straight, "brake": False}
        env_pol = {**env_base, "obs": [obs_pol], "end": 30.0, "pol": pol_straight, "brake": False}

        res_unc = ctrl.rollout(initial, env_unc, fast_mode=False)
        res_pol = ctrl.rollout(initial, env_pol, fast_mode=False)
        # Because Layer-1/2 continue the dual belief branches, uncertain belief sees a tighter
        # terminal tail gap & higher terminalCost than converged polite belief!
        td_unc = res_unc["terminalDiag"]
        td_pol = res_pol["terminalDiag"]
        self.assertLess(td_unc["tailMinGap"], td_pol["tailMinGap"] - 0.15)
        self.assertGreater(td_unc["terminalCost"], td_pol["terminalCost"])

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
        for tm in (2, 3):
            env_tm = {**env, "p": {**env["p"], "igo_terminal_mode": tm}}
            for fm in (True, False):
                rc = fast_accel.run_native_rollout(ctrl, initial, env_tm, tm, risk, fast_mode=fm)
                orig = fast_accel._LIB
                fast_accel._LIB = None
                try:
                    rp = ctrl.rollout(initial, env_tm, fast_mode=fm)
                finally:
                    fast_accel._LIB = orig
                self.assertEqual(rc["valid"], rp["valid"], f"tm={tm} fm={fm}")
                self.assertEqual(rc["terminalDiag"]["brakeSafe"], rp["terminalDiag"]["brakeSafe"], f"tm={tm} fm={fm}")
                self.assertLess(abs(rc["branchScore"] - rp["branchScore"]), 1e-8, f"tm={tm} fm={fm}")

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
        self.assertTrue(all("politeness" in a and "intentLabel" in a and "wYield" in a and "wAssert" in a for a in agents))
        # Belief-space publisher emits dual modal branches [Yield, Assert]
        self.assertTrue(all(len(a.get("modalPaths") or []) == 2 for a in agents))


if __name__ == "__main__":
    unittest.main()
