"""Unit tests for Route 1: Interactive Other-Vehicle Trajectory Publishing & Plan Snapshots."""

import json
import math
import unittest

from igo_demo.interactive_pub import (
    CONFLICT_GAP_THRESHOLD,
    RESPONSE_MODE_LABELS,
    AgentTrajectoryOut,
    PlanSnapshot,
    build_plan_snapshot,
    interpolate_traj_at_tau,
    publish_interactive_agents,
)
from igo_demo.pair import RESPONSE_MODES
from igo_demo.road import RoadRefCache
from igo_demo.workbench import WorkbenchEngine


class TestRoute1InteractivePub(unittest.TestCase):
    def test_response_mode_labels_match_modes(self) -> None:
        self.assertEqual(len(RESPONSE_MODE_LABELS), len(RESPONSE_MODES))
        for label in RESPONSE_MODE_LABELS:
            self.assertIsInstance(label, str)
            self.assertGreater(len(label.strip()), 0)

    def test_interpolate_traj_at_tau(self) -> None:
        # Empty / invalid inputs
        self.assertIsNone(interpolate_traj_at_tau([], [], 0.5))
        self.assertIsNone(interpolate_traj_at_tau([[0.0, 1.0]], [], 0.0))
        self.assertIsNone(interpolate_traj_at_tau([[0.0, 1.0]], [0.0], float("nan")))
        self.assertIsNone(interpolate_traj_at_tau([[0.0, 1.0]], [0.0], float("inf")))

        # Single point
        pt = interpolate_traj_at_tau([[1.0, 2.0, 3.0]], [0.5], 1.2)
        self.assertEqual(pt, [1.0, 2.0, 3.0])

        # Non-uniform grid interpolation & clamping
        X = [
            [0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
            [10.0, 1.0, 12.0, 2.0, 0.1, 0.01],
            [30.0, 2.5, 8.0, -2.0, -0.1, -0.01],
        ]
        t_grid = [0.0, 1.0, 3.0]

        # Clamp before start and after end
        self.assertEqual(interpolate_traj_at_tau(X, t_grid, -0.5), X[0])
        self.assertEqual(interpolate_traj_at_tau(X, t_grid, 0.0), X[0])
        self.assertEqual(interpolate_traj_at_tau(X, t_grid, 5.0), X[-1])

        # Exact midpoint of first segment (tau = 0.5)
        mid0 = interpolate_traj_at_tau(X, t_grid, 0.5)
        self.assertIsNotNone(mid0)
        assert mid0 is not None
        self.assertAlmostEqual(mid0[0], 5.0, places=6)
        self.assertAlmostEqual(mid0[1], 0.5, places=6)
        self.assertAlmostEqual(mid0[2], 11.0, places=6)
        self.assertAlmostEqual(mid0[4], 0.05, places=6)

        # Quarter way through second segment (tau = 1.5 -> u = 0.25)
        q1 = interpolate_traj_at_tau(X, t_grid, 1.5)
        self.assertIsNotNone(q1)
        assert q1 is not None
        self.assertAlmostEqual(q1[0], 15.0, places=6)
        self.assertAlmostEqual(q1[1], 1.375, places=6)
        self.assertAlmostEqual(q1[2], 11.0, places=6)
        self.assertAlmostEqual(q1[3], 1.0, places=6)

    def test_single_car_mode_returns_empty(self) -> None:
        eng = WorkbenchEngine(preset_index=0)
        eng.step_many(40)
        self.assertIsNone(eng.pair)
        best = eng.ad_planner["lastPlan"]["best"]
        agents = publish_interactive_agents(
            ego_plan_best=best,
            pair_state=eng.pair,
            ad_planner_peer=eng.ad_planner.get("peer"),
            params=eng.params,
            ego_road=eng.ego_road(),
        )
        self.assertEqual(agents, [])
        # Also returns [] when ego_plan_best is None
        self.assertEqual(
            publish_interactive_agents(None, {"car": {"s": [0] * 6}}, None, eng.params, eng.ego_road()),
            [],
        )

    def test_cooperative_pair_mode_preset_8(self) -> None:
        eng = WorkbenchEngine(preset_index=8)  # merge_pair (cooperative dual-IGO)
        self.assertIsNotNone(eng.pair)
        assert eng.pair is not None
        self.assertNotIn("drivers", eng.pair)

        eng.step_many(40)  # 0.2s
        best0 = eng.ad_planner["lastPlan"]["best"]
        pub0 = publish_interactive_agents(
            ego_plan_best=best0,
            pair_state=eng.pair,
            ad_planner_peer=eng.ad_planner.get("peer"),
            params=eng.params,
            ego_road=eng.ego_road(),
        )
        encoded0 = json.dumps(pub0, allow_nan=False)
        self.assertGreater(len(encoded0), 100)
        self.assertEqual(len(pub0), 1)

        a0 = pub0[0]
        self.assertEqual(a0["agentId"], 1)
        self.assertEqual(a0["mode"], "cooperative")
        self.assertIn(a0["role"], ("yield", "assert", "follow"))
        self.assertGreaterEqual(a0["yieldProb"], 0.0)
        self.assertLessEqual(a0["yieldProb"], 1.0)
        self.assertGreater(len(a0["tGrid"]), 5)
        self.assertEqual(a0["tGrid"][0], 0.0)
        self.assertLessEqual(a0["tGrid"][-1], 3.5 + 1e-6)
        self.assertEqual(len(a0["expectedStates"]), len(a0["tGrid"]))
        self.assertEqual(len(a0["expectedStates"][0]), 6)
        self.assertEqual(len(a0["freeFlowStates"]), len(a0["tGrid"]))
        self.assertEqual(len(a0["freeFlowStates"][0]), 4)
        self.assertEqual(len(a0["modalPaths"]), 1)
        self.assertEqual(len(a0["modalPaths"][0]), len(a0["tGrid"]))
        self.assertEqual(len(a0["modalPaths"][0][0]), 4)
        self.assertEqual(a0["modeWeights"], [1.0])
        self.assertTrue(math.isfinite(a0["minObbGap"]))
        self.assertGreaterEqual(a0["interactionCost"], 0.0)
        self.assertIsNone(a0["predResidual"])

        if a0["conflictWindow"] is not None:
            self.assertEqual(len(a0["conflictWindow"]), 2)
            self.assertLessEqual(a0["conflictWindow"][0], a0["conflictWindow"][1])

        # Step forward 0.1s (20 steps) and verify prediction residual computation
        eng.step_many(20)
        best1 = eng.ad_planner["lastPlan"]["best"]
        pub1 = publish_interactive_agents(
            ego_plan_best=best1,
            pair_state=eng.pair,
            ad_planner_peer=eng.ad_planner.get("peer"),
            params=eng.params,
            ego_road=eng.ego_road(),
            prev_published=pub0,
            dt_since_prev=0.1,
        )
        json.dumps(pub1, allow_nan=False)
        self.assertIsNotNone(pub1[0]["predResidual"])
        self.assertGreaterEqual(pub1[0]["predResidual"], 0.0)
        self.assertLess(pub1[0]["predResidual"], 2.0)

    def test_non_cooperative_pair_mode_preset_13(self) -> None:
        eng = WorkbenchEngine(preset_index=13)  # local_merge (non-cooperative)
        self.assertIsNotNone(eng.pair)
        assert eng.pair is not None
        self.assertIn("drivers", eng.pair)

        eng.step_many(40)  # 0.2s
        best0 = eng.ad_planner["lastPlan"]["best"]
        pub0 = publish_interactive_agents(
            ego_plan_best=best0,
            pair_state=eng.pair,
            ad_planner_peer=eng.ad_planner.get("peer"),
            params=eng.params,
            ego_road=eng.ego_road(),
            act_delay_sec=0.02,
        )
        json.dumps(pub0, allow_nan=False)
        self.assertEqual(len(pub0), 1)

        a0 = pub0[0]
        self.assertEqual(a0["agentId"], 1)
        self.assertEqual(a0["mode"], "non_cooperative")
        self.assertIn(a0["role"], ("yield", "assert", "follow"))
        self.assertGreaterEqual(a0["yieldProb"], 0.0)
        self.assertLessEqual(a0["yieldProb"], 1.0)
        self.assertEqual(len(a0["modalPaths"]), 6)
        self.assertEqual(len(a0["modeWeights"]), 6)
        self.assertEqual(a0["modeLabels"], list(RESPONSE_MODE_LABELS))
        self.assertAlmostEqual(sum(a0["modeWeights"]), 1.0, places=3)

        n_t = len(a0["tGrid"])
        self.assertGreater(n_t, 5)
        self.assertEqual(a0["tGrid"][0], 0.0)
        self.assertLessEqual(a0["tGrid"][-1], 3.5 + 1e-6)
        self.assertEqual(len(a0["expectedStates"]), n_t)
        self.assertEqual(len(a0["freeFlowStates"]), n_t)
        for m in range(6):
            self.assertEqual(len(a0["modalPaths"][m]), n_t)
            self.assertEqual(len(a0["modalPaths"][m][0]), 4)

        # Verify expectedStates [s, l, v, epsi] matches weighted average of modalPaths
        for k in (0, n_t // 2, n_t - 1):
            ws = sum(a0["modeWeights"][m] * a0["modalPaths"][m][k][0] for m in range(6))
            wl = sum(a0["modeWeights"][m] * a0["modalPaths"][m][k][1] for m in range(6))
            wv = sum(a0["modeWeights"][m] * a0["modalPaths"][m][k][2] for m in range(6))
            self.assertAlmostEqual(a0["expectedStates"][k][0], ws, delta=0.05)
            self.assertAlmostEqual(a0["expectedStates"][k][1], wl, delta=0.05)
            self.assertAlmostEqual(a0["expectedStates"][k][2], wv, delta=0.05)
            self.assertEqual(len(a0["expectedStates"][k]), 6)
            self.assertEqual(a0["expectedStates"][k][5], 0.0)

        self.assertTrue(math.isfinite(a0["minObbGap"]))
        self.assertGreaterEqual(a0["interactionCost"], 0.0)
        self.assertIsNone(a0["predResidual"])

        # Step forward 0.1s and verify predResidual
        eng.step_many(20)
        best1 = eng.ad_planner["lastPlan"]["best"]
        pub1 = publish_interactive_agents(
            ego_plan_best=best1,
            pair_state=eng.pair,
            ad_planner_peer=eng.ad_planner.get("peer"),
            params=eng.params,
            ego_road=eng.ego_road(),
            prev_published=pub0,
            dt_since_prev=0.1,
        )
        json.dumps(pub1, allow_nan=False)
        self.assertIsNotNone(pub1[0]["predResidual"])
        self.assertGreaterEqual(pub1[0]["predResidual"], 0.0)
        self.assertLess(pub1[0]["predResidual"], 2.0)

    def test_non_cooperative_follow_mode_preset_15(self) -> None:
        eng = WorkbenchEngine(preset_index=15)  # local_follow (peer 10m ahead on straight road)
        self.assertIsNotNone(eng.pair)
        eng.step_many(20)  # 0.1s
        peer = eng.ad_planner.get("peer")
        self.assertIsNotNone(peer)
        assert peer is not None
        self.assertTrue(peer.get("straight"))
        self.assertFalse(peer.get("first"))

        pub = publish_interactive_agents(
            ego_plan_best=eng.ad_planner["lastPlan"]["best"],
            pair_state=eng.pair,
            ad_planner_peer=peer,
            params=eng.params,
            ego_road=eng.ego_road(),
        )
        json.dumps(pub, allow_nan=False)
        self.assertEqual(len(pub), 1)
        self.assertEqual(pub[0]["role"], "follow")
        self.assertEqual(len(pub[0]["modalPaths"]), 6)
        self.assertGreaterEqual(pub[0]["yieldProb"], 0.0)
        self.assertLessEqual(pub[0]["yieldProb"], 1.0)

    def test_conflict_window_detection(self) -> None:
        road = RoadRefCache()
        road.ensure("straight", 0.0, 0.0)

        # Case 1: Close parallel pass -> conflictWindow must be detected (< 1.5 m gap)
        ego_best = {
            "tGrid": [0.0, 1.0, 2.0],
            "X": [
                [0.0, 0.0, 10.0, 0.0, 0.0, 0.0],
                [10.0, 0.0, 10.0, 0.0, 0.0, 0.0],
                [20.0, 0.0, 10.0, 0.0, 0.0, 0.0],
            ],
        }
        close_pair = {
            "car": {"s": [0.0, 2.0, 10.0, 0.0, 0.0, 0.0]},
            "memo": {
                "lastPlan": {
                    "best": {
                        "tGrid": [0.0, 1.0, 2.0],
                        "X": [
                            [0.0, 2.0, 10.0, 0.0, 0.0, 0.0],
                            [10.0, 2.0, 10.0, 0.0, 0.0, 0.0],
                            [20.0, 2.0, 10.0, 0.0, 0.0, 0.0],
                        ],
                    }
                }
            },
        }
        pub_close = publish_interactive_agents(
            ego_plan_best=ego_best,
            pair_state=close_pair,
            ad_planner_peer={"first": True, "belief": {"mean": 0.4, "radius": 0.1}},
            params={"v_cruise": 10.0},
            ego_road=road,
        )
        self.assertLess(pub_close[0]["minObbGap"], CONFLICT_GAP_THRESHOLD)
        self.assertIsNotNone(pub_close[0]["conflictWindow"])
        self.assertEqual(pub_close[0]["conflictWindow"], [0.0, 2.0])
        self.assertEqual(pub_close[0]["role"], "yield")

        # Case 2: Far away peer (40m ahead) -> conflictWindow must be None
        far_pair = {
            "car": {"s": [40.0, 0.0, 10.0, 0.0, 0.0, 0.0]},
            "memo": {
                "lastPlan": {
                    "best": {
                        "tGrid": [0.0, 1.0, 2.0],
                        "X": [
                            [40.0, 0.0, 10.0, 0.0, 0.0, 0.0],
                            [50.0, 0.0, 10.0, 0.0, 0.0, 0.0],
                            [60.0, 0.0, 10.0, 0.0, 0.0, 0.0],
                        ],
                    }
                }
            },
        }
        pub_far = publish_interactive_agents(
            ego_plan_best=ego_best,
            pair_state=far_pair,
            ad_planner_peer={"first": False, "belief": {"mean": 0.6, "radius": 0.1}},
            params={"v_cruise": 10.0},
            ego_road=road,
        )
        self.assertGreater(pub_far[0]["minObbGap"], 20.0)
        self.assertIsNone(pub_far[0]["conflictWindow"])
        self.assertEqual(pub_far[0]["role"], "assert")

    def test_snapshot_immutability_and_strict_json(self) -> None:
        eng = WorkbenchEngine(preset_index=13)
        eng.set_ext_force(0.5, -1.2, 1.3, -1.176)
        eng.step_many(40)

        live_ego = eng.rt["s"]
        live_obs = eng.ad_obs_state["list"]
        live_ext = eng.ext_force
        live_plan = eng.serialize_plan_for_ui()
        live_agents = publish_interactive_agents(
            ego_plan_best=eng.ad_planner["lastPlan"]["best"],
            pair_state=eng.pair,
            ad_planner_peer=eng.ad_planner.get("peer"),
            params=eng.params,
            ego_road=eng.ego_road(),
        )
        live_terms = dict(eng.ad_planner["lastPlan"]["best"].get("terms") or {})
        live_terms["nanTerm"] = float("nan")
        live_terms["infTerm"] = float("inf")
        live_term_diag = {
            "terminalTail": [[10.0, 0.1, 9.5, 0.0, 0.0, 0.0], [15.0, 0.0, 10.0, 0.0, 0.0, 0.0]],
            "brakeCertTraj": [[10.0, 0.1, 9.5, -5.0, 0.0, 0.0], [12.0, 0.1, 0.0, 0.0, 0.0, 0.0]],
            "brakeSafe": True,
            "vRes": 0.1234,
            "badMetric": float("nan"),
        }

        snap = build_plan_snapshot(
            frame_id=eng.rt["step"],
            sim_time=eng.rt["t"],
            ego_state=live_ego,
            obs_list=live_obs,
            ext_force=live_ext,
            serialized_plan=live_plan,
            interactive_agents=live_agents,
            cost_terms=live_terms,
            terminal_diag=live_term_diag,
        )
        before_json = json.dumps(snap, allow_nan=False, sort_keys=True)

        # Verify NaN/Inf were stripped/sanitized and key fields exist
        self.assertNotIn("nanTerm", snap["costTerms"])
        self.assertNotIn("infTerm", snap["costTerms"])
        self.assertIsNone(snap["terminalDiag"]["badMetric"])
        self.assertEqual(len(snap["terminalTail"]), 2)
        self.assertEqual(len(snap["brakeCertTraj"]), 2)
        self.assertEqual(len(snap["interactiveAgents"]), 1)
        self.assertGreater(len(snap["egoTraj"]), 1)
        self.assertEqual(len(snap["egoTGrid"]), len(snap["egoTraj"]))
        self.assertGreater(len(snap["obstacles"]), 0)

        # Aggressively mutate ALL live source structures
        live_ego[0] = 9999.0
        live_obs[0]["s"] = -500.0
        live_obs.append({"id": 999, "s": 1.0, "l": 1.0, "yawDeg": 0.0, "len": 4.0, "wid": 2.0, "kind": "car", "collided": True})
        assert live_ext is not None
        live_ext["fx"] = 999.0
        assert live_plan is not None
        live_plan["best"]["X"][0][0] = -999.0
        live_plan["candidates"].clear()
        live_agents[0]["expectedStates"][0][0] = -777.0
        live_terms["duration"] = -12345.0
        live_term_diag["terminalTail"][0][0] = -888.0
        live_term_diag["brakeSafe"] = False

        # Snapshot must remain 100% frozen and unchanged
        after_json = json.dumps(snap, allow_nan=False, sort_keys=True)
        self.assertEqual(before_json, after_json)

    def test_dataclasses_direct_to_dict_strict_json(self) -> None:
        agent = AgentTrajectoryOut(
            agent_id=2,
            role="yield",
            yield_prob=1.5,  # intentionally out of range -> should clamp to 1.0
            t_grid=[0.0, 0.1],
            expected_states=[[1.0, 0.0, 10.0, 0.0, 0.0, 0.0], [2.0, 0.0, 10.0, float("nan"), 0.0, 0.0]],
            mode_weights=[0.5, 0.5],
            modal_paths=[[[1.0, 0.0, 10.0, 0.0], [2.0, 0.0, 10.0, 0.0]]] * 2,
            min_obb_gap=float("inf"),
            conflict_window=(0.0, 0.1),
            interaction_cost=-0.5,  # clamped >= 0.0
            mode_labels=["M0", "M1"],
            pred_residual=float("nan"),
        )
        ad = agent.to_dict()
        json.dumps(ad, allow_nan=False)
        self.assertEqual(ad["yieldProb"], 1.0)
        self.assertEqual(ad["minObbGap"], 99.0)
        self.assertEqual(ad["interactionCost"], 0.0)
        self.assertIsNone(ad["predResidual"])

        snap_obj = PlanSnapshot(
            frame_id=7,
            sim_time=0.35,
            ego_state=[1.0, 0.0, 10.0, 0.0, 0.0, 0.0],
            obstacles=[],
            ext_force=(1.0, -2.0),
            ego_traj=[[1.0, 0.0, 10.0]],
            ego_t_grid=[0.0],
            ego_controls=[[0.0, 0.0]],
            interactive_agents=[agent],
            cost_terms={"stage": 1.25, "bad": float("inf")},
            manifold_summary={"solveMs": 3.5},
        )
        sd = snap_obj.to_dict()
        json.dumps(sd, allow_nan=False)
        self.assertEqual(sd["frameId"], 7)
        self.assertEqual(sd["extForce"], [1.0, -2.0])
        self.assertEqual(len(sd["interactiveAgents"]), 1)
        self.assertNotIn("bad", sd["costTerms"])

    def test_snapshot_without_plan_cbf_mode(self) -> None:
        eng = WorkbenchEngine(preset_index=0)
        eng.select_controller("satfwd_cbf")
        eng.step_many(20)
        self.assertIsNone(eng.serialize_plan_for_ui())
        snap = build_plan_snapshot(
            frame_id=eng.rt["step"],
            sim_time=eng.rt["t"],
            ego_state=eng.rt["s"],
            obs_list=eng.ad_obs_state["list"],
            ext_force=None,
            serialized_plan=eng.serialize_plan_for_ui(),
            interactive_agents=[],
        )
        json.dumps(snap, allow_nan=False)
        self.assertEqual(snap["egoTraj"], [])
        self.assertEqual(snap["egoTGrid"], [])
        self.assertEqual(snap["interactiveAgents"], [])


if __name__ == "__main__":
    unittest.main()
