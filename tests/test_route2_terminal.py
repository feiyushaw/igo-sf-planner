"""Unit tests for Route 2: 3-Layer Terminal Rollout + Forwarding-Coordinate Residual Lyapunov."""

import json
import math
import unittest

from benchmarks.run_ablation import format_markdown_tables, run_single_trial, summarize_by_mode
from igo_sf.geometry import prep_world_obs
from igo_sf.multi_sat import risk_model
from igo_sf.specs import SAMPLE_SPEC, curvature_limit
from igo_sf.terminal_eval import (
    LYAP_C_SAT,
    NOMINAL_C,
    TERMINAL_MODES,
    compute_forwarding_residual_lyapunov,
    compute_manual_quadratic_terminal,
    evaluate_terminal,
    get_terminal_mode,
    run_braking_invariant_gate,
    run_nominal_terminal_rollout,
    solve_closed_loop_lyapunov_lat,
    solve_closed_loop_lyapunov_lon,
)
from igo_sf.workbench import WorkbenchEngine


def _make_straight_solver_and_env(obs_raw=None, v_cruise=12.0):
    eng = WorkbenchEngine(preset_index=0)
    eng.clear_obstacles()
    eng.set_road_type("straight")
    eng.params["v_cruise"] = v_cruise
    eng.params["v_0"] = v_cruise
    eng.ad_road.ensure("straight", 0.0, 200.0)
    solver = eng.ad_multi_sat
    p = dict(eng.params)
    m = risk_model(p, eng.obs_safe_margin)
    obs_world = prep_world_obs(obs_raw or [], eng.ad_road)
    rg = solver.build_road_speed_grid(0.0, 120.0, p)
    pol = solver.make_policy(0, [0.0] * 10, [1.0] * 10, NOMINAL_C, rg, v_cruise)
    env = {
        "p": p,
        "obs": obs_world,
        "peer": None,
        "m": m,
        "end": 100.0,
        "kLim": curvature_limit(p),
        "lastVisRefObsS": -1e9,
        "approach": False,
        "robust": False,
        "predictNoise": False,
        "pol": pol,
        "brake": False,
    }
    return eng, solver, env


class TestRoute2TerminalEval(unittest.TestCase):
    def test_constants_and_get_terminal_mode(self) -> None:
        self.assertEqual(len(TERMINAL_MODES), 4)
        self.assertEqual([m[0] for m in TERMINAL_MODES], [0, 1, 2, 3])
        self.assertEqual(
            [m[1] for m in TERMINAL_MODES],
            ["baseline", "manual_qf", "rollout_lyap", "full_3layer"],
        )
        self.assertEqual(
            NOMINAL_C,
            (0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25),
        )
        self.assertIsInstance(NOMINAL_C, tuple)

        self.assertEqual(get_terminal_mode(None), 0)
        self.assertEqual(get_terminal_mode({}), 0)
        self.assertEqual(get_terminal_mode({"igo_terminal_mode": -5}), 0)
        self.assertEqual(get_terminal_mode({"igo_terminal_mode": 0}), 0)
        self.assertEqual(get_terminal_mode({"igo_terminal_mode": 1}), 1)
        self.assertEqual(get_terminal_mode({"igo_terminal_mode": 2.0}), 2)
        self.assertEqual(get_terminal_mode({"igo_terminal_mode": 3}), 3)
        self.assertEqual(get_terminal_mode({"igo_terminal_mode": 99}), 3)
        self.assertEqual(get_terminal_mode({"igo_terminal_mode": "bad"}), 0)

    def test_mode0_baseline_identity(self) -> None:
        _, solver, env = _make_straight_solver_and_env()
        for l_end in (0.0, 0.75, -1.4, 2.3):
            for end_clear in (0.05, 1.0):
                x_n = [50.0, l_end, 10.0, 0.2, 0.08, 0.02]
                res = evaluate_terminal(
                    0, x_n, 0.0, [0.0, 0.0], l_end, 4.0, end_clear, env, solver, fast_mode=False
                )
                expected = 0.58 * end_clear * (l_end ** 2)
                self.assertEqual(res["mode"], 0)
                self.assertAlmostEqual(res["terminal_cost"], expected, places=10)
                self.assertEqual(res["j_tail"], 0.0)
                self.assertEqual(res["v_res"], 0.0)
                self.assertEqual(res["b_brake"], 0.0)
                self.assertTrue(res["brake_safe"])
                self.assertEqual(res["terminal_tail"], [])
                self.assertEqual(res["brake_cert_traj"], [])
                json.dumps(res, allow_nan=False)

    def test_mode1_manual_quadratic_growth(self) -> None:
        # Zero at equilibrium (both straight and curved).
        c_eq_str = compute_manual_quadratic_terminal([40.0, 0.0, 10.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0, 1.0)
        self.assertAlmostEqual(c_eq_str, 0.0, places=12)

        k_road = 0.022
        l_nom = 0.5
        k_eq = k_road / (1.0 - k_road * l_nom)
        c_eq_crv = compute_manual_quadratic_terminal([40.0, l_nom, 10.0, 0.0, 0.0, k_eq], l_nom, 10.0, k_road, 1.0)
        self.assertAlmostEqual(c_eq_crv, 0.0, places=12)

        # Quadratic scaling: doubling lateral/heading/curvature errors quadruples cost.
        c1 = compute_manual_quadratic_terminal([40.0, 0.5, 10.0, 0.0, 0.05, 0.01], 0.0, 10.0, 0.0, 1.0)
        c2 = compute_manual_quadratic_terminal([40.0, 1.0, 10.0, 0.0, 0.10, 0.02], 0.0, 10.0, 0.0, 1.0)
        self.assertGreater(c1, 0.0)
        self.assertAlmostEqual(c2 / c1, 4.0, places=10)

        # Monotonic in speed deficit and acceleration.
        c_slow = compute_manual_quadratic_terminal([40.0, 0.0, 6.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0, 1.0)
        c_slower = compute_manual_quadratic_terminal([40.0, 0.0, 2.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0, 1.0)
        self.assertGreater(c_slower, c_slow)
        self.assertGreater(c_slow, 0.0)

        c_acc = compute_manual_quadratic_terminal([40.0, 0.0, 10.0, -3.0, 0.0, 0.0], 0.0, 10.0, 0.0, 1.0)
        self.assertGreater(c_acc, 0.0)

        # Mode 1 dispatch matches compute_manual_quadratic_terminal.
        _, solver, env = _make_straight_solver_and_env(v_cruise=10.0)
        x_n = [50.0, 1.2, 8.0, -1.0, 0.12, 0.03]
        res1 = evaluate_terminal(1, x_n, 0.0, [0.0, 0.0], 1.2, 3.0, 1.0, env, solver, fast_mode=False)
        expected1 = compute_manual_quadratic_terminal(x_n, 0.0, 10.0, 0.0, 1.0)
        self.assertEqual(res1["mode"], 1)
        self.assertAlmostEqual(res1["terminal_cost"], expected1, places=10)
        json.dumps(res1, allow_nan=False)

    def test_layer3_lyapunov_equilibrium_positivity_and_bounded_gradient(self) -> None:
        # 1. Equilibrium on straight road and curved road.
        ly_str = compute_forwarding_residual_lyapunov([30.0, 0.0, 10.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0)
        for key in ("v_res", "y1", "y2", "y3", "v_lat", "v_lon"):
            self.assertAlmostEqual(ly_str[key], 0.0, places=12)

        k_road = 0.025
        l_nom = -0.4
        k_eq = k_road / (1.0 - k_road * l_nom)
        ly_crv = compute_forwarding_residual_lyapunov([30.0, l_nom, 10.0, 0.0, 0.0, k_eq], l_nom, 10.0, k_road)
        self.assertAlmostEqual(ly_crv["v_res"], 0.0, places=12)
        self.assertAlmostEqual(ly_crv["v_lat"], 0.0, places=12)
        self.assertAlmostEqual(ly_crv["v_lon"], 0.0, places=12)

        # Strict positive-definiteness for overspeed (v = 12 > v_road = 10, a = 0) as well as underspeed
        ly_over = compute_forwarding_residual_lyapunov([30.0, l_nom, 12.0, 0.0, 0.0, k_eq], l_nom, 10.0, k_road)
        self.assertAlmostEqual(ly_over["v_lat"], 0.0, places=12)
        self.assertGreater(ly_over["v_lon"], 0.0)
        self.assertGreater(ly_over["v_res"], 0.0)

        # 2. Exact coordinate check and strict positivity under perturbations.
        # 2. Exact algebraic Lyapunov equation residual A^T P + P A + Q = 0 across speeds
        for v_test in (2.0, 6.0, 10.0, 15.0):
            Pl = solve_closed_loop_lyapunov_lat(v_test, v_cruise=10.0, lam0=1.65, ay_max=4.5)
            v_ratio = min(1.0, max(0.15, v_test / 10.0))
            r = (0.20 + 0.08 * (1.0 - v_ratio)) * NOMINAL_C[3]
            lam = (4.2 + 0.8 * (1.0 - v_ratio)) * (0.85 + 0.15 * NOMINAL_C[3])
            A_lat = [[0.0, v_test, 0.0], [0.0, 0.0, v_test], [-lam * r * r, -1.73 * lam * r, -lam]]
            Q_lat = [[0.24, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.35 * (v_test ** 4) / (4.5 * 4.5)]]
            max_res_lat = max(
                abs(Q_lat[i][j] + sum(A_lat[k][i] * Pl[k][j] + Pl[i][k] * A_lat[k][j] for k in range(3)))
                for i in range(3) for j in range(3)
            )
            self.assertLess(max_res_lat, 1e-12, f"Lateral Lyapunov residual too large at v={v_test}")
            # Positive definiteness via Sylvester minors
            self.assertGreater(Pl[0][0], 0.0)
            self.assertGreater(Pl[0][0] * Pl[1][1] - Pl[0][1] ** 2, 0.0)

            Po = solve_closed_loop_lyapunov_lon(v_test, v_road=10.0, v_cruise=10.0)
            gv = 2.1 + 1.6 * (1.0 - v_ratio)
            A_lon = [[0.0, 1.0], [-4.6 * gv, -4.6]]
            Q_lon = [[2.4 / 100.0, 0.0], [0.0, 0.08]]
            max_res_lon = max(
                abs(Q_lon[i][j] + sum(A_lon[k][i] * Po[k][j] + Po[i][k] * A_lon[k][j] for k in range(2)))
                for i in range(2) for j in range(2)
            )
            self.assertLess(max_res_lon, 1e-13, f"Longitudinal Lyapunov residual too large at v={v_test}")

        for pert in (
            [30.0, 0.1, 10.0, 0.0, 0.0, 0.0],
            [30.0, 0.0, 10.0, 0.0, 0.05, 0.0],
            [30.0, 0.0, 10.0, 0.0, 0.0, 0.02],
            [30.0, 0.0, 8.0, 0.0, 0.0, 0.0],
            [30.0, 0.0, 10.0, 1.0, 0.0, 0.0],
        ):
            self.assertGreater(
                compute_forwarding_residual_lyapunov(pert, 0.0, 10.0, 0.0)["v_res"],
                0.0,
            )

        # 3. Bounded gradient in lateral error dl vs unbounded quadratic gradient.
        eps = 1e-4

        def lyap_grad_l(dl_val: float) -> float:
            vp = compute_forwarding_residual_lyapunov([30.0, dl_val + eps, 10.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0)["v_res"]
            vm = compute_forwarding_residual_lyapunov([30.0, dl_val - eps, 10.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0)["v_res"]
            return (vp - vm) / (2.0 * eps)

        def quad_grad_l(dl_val: float) -> float:
            qp = compute_manual_quadratic_terminal([30.0, dl_val + eps, 10.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0, 1.0)
            qm = compute_manual_quadratic_terminal([30.0, dl_val - eps, 10.0, 0.0, 0.0, 0.0], 0.0, 10.0, 0.0, 1.0)
            return (qp - qm) / (2.0 * eps)

        # Exact peak gradient of c * ln(1 + p00 * dl^2 / c) is sqrt(c * p00)
        p00 = solve_closed_loop_lyapunov_lat(10.0)[0][0]
        max_grad_bound = math.sqrt(LYAP_C_SAT * p00)
        g_lyap_2 = lyap_grad_l(2.0)
        g_lyap_8 = lyap_grad_l(8.0)
        g_lyap_20 = lyap_grad_l(20.0)
        self.assertLessEqual(g_lyap_2, max_grad_bound + 1e-3)
        self.assertLess(g_lyap_8, g_lyap_2)
        self.assertLess(g_lyap_20, g_lyap_8)

        g_quad_2 = quad_grad_l(2.0)
        g_quad_20 = quad_grad_l(20.0)
        self.assertAlmostEqual(g_quad_20 / g_quad_2, 10.0, places=3)
        self.assertGreater(g_quad_20, 40.0 * g_lyap_20)

    def test_layer1_braking_gate_open_road_pass(self) -> None:
        _, solver, env = _make_straight_solver_and_env(obs_raw=[], v_cruise=10.0)
        x_n = [40.0, 0.0, 10.0, 0.0, 0.0, 0.0]

        # Fast mode should fast-pass analytically with zero cert trajectory.
        g_fast = run_braking_invariant_gate(x_n, 0.0, [0.0, 0.0], env, solver, fast_mode=True)
        self.assertTrue(g_fast["brake_safe"])
        self.assertTrue(g_fast["fast_passed"])
        self.assertEqual(g_fast["b_brake"], 0.0)
        self.assertEqual(g_fast["brake_cert_traj"], [])
        self.assertGreater(g_fast["brake_stop_s"], x_n[0])

        # Exact mode should run full closed-loop braking to v = 0.
        g_exact = run_braking_invariant_gate(x_n, 0.0, [0.0, 0.0], env, solver, fast_mode=False)
        self.assertTrue(g_exact["brake_safe"])
        self.assertFalse(g_exact["fast_passed"])
        self.assertEqual(g_exact["b_brake"], 0.0)
        self.assertGreater(len(g_exact["brake_cert_traj"]), 5)
        self.assertLessEqual(g_exact["brake_cert_traj"][-1][2], 0.1)
        self.assertGreater(g_exact["brake_min_curb"], env["m"]["hard"])

    def test_layer1_braking_gate_cliff_obstacle_fail(self) -> None:
        # Obstacle whose front face is 2.0 m ahead of ego's front bumper at s_n = 40 m, v = 12 m/s.
        s_n = 40.0
        obs_len = 4.6
        obs_s = s_n + SAMPLE_SPEC.front_reach + 2.0 + 0.5 * obs_len
        obs_raw = [{"id": 1, "s": obs_s, "l": 0.0, "yawDeg": 0.0, "len": obs_len, "wid": 2.0, "kind": "truck"}]
        _, solver, env = _make_straight_solver_and_env(obs_raw=obs_raw, v_cruise=12.0)
        x_n = [s_n, 0.0, 12.0, 0.0, 0.0, 0.0]

        for fast_mode in (True, False):
            g = run_braking_invariant_gate(x_n, 0.0, [0.0, 0.0], env, solver, fast_mode=fast_mode)
            self.assertFalse(g["fast_passed"], f"fast_mode={fast_mode} must NOT fast-pass cliff obstacle")
            self.assertFalse(g["brake_safe"], f"fast_mode={fast_mode} must fail braking gate")
            self.assertEqual(g["b_brake"], 0.0, "Lexicographic gate must NOT inject magic additive penalty")
            self.assertGreater(g["brake_violation"], 0.0)
            self.assertLessEqual(g["brake_min_gap"], env["m"]["hard"])
            if fast_mode:
                self.assertEqual(g["brake_cert_traj"], [])
            else:
                self.assertGreater(len(g["brake_cert_traj"]), 1)

    def test_layer1_braking_gate_curb_violation_fail(self) -> None:
        # Vehicle headed sharply into the right curb at 10 m/s.
        _, solver, env = _make_straight_solver_and_env(obs_raw=[], v_cruise=10.0)
        x_n = [40.0, -2.5, 10.0, 0.0, -0.45, -0.04]
        g = run_braking_invariant_gate(x_n, 0.0, [0.0, 0.0], env, solver, fast_mode=False)
        self.assertFalse(g["brake_safe"])
        self.assertEqual(g["b_brake"], 0.0)
        self.assertGreater(g["brake_violation"], 0.0)
        self.assertLessEqual(g["brake_min_curb"], env["m"]["hard"])

    def test_layers_2_3_and_full_3layer_on_real_presets(self) -> None:
        required_keys = {
            "mode", "terminal_cost", "j_tail", "v_res", "b_brake",
            "brake_safe", "brake_min_gap", "tail_min_gap",
            "terminal_tail", "tail_t_grid", "brake_cert_traj", "lyap",
        }
        for preset_idx in (0, 2, 3):
            eng = WorkbenchEngine(preset_index=preset_idx)
            eng.step_many(40)  # 0.20s real closed-loop steps
            lp = eng.ad_planner["lastPlan"]
            self.assertIsNotNone(lp)
            best = lp["best"]
            env = best["env"]
            solver = eng.ad_multi_sat

            x_n = list(best["X"][-1])
            u_last = best["U"][-1] if best["U"] else [0.0, 0.0]
            w_n = float(u_last[1])
            b_n = [float(u_last[0]), float(u_last[1])]
            lf_n = float(x_n[1])
            elapsed_n = float(best["elapsed"])
            end_clear = 1.0 if x_n[0] >= env["lastVisRefObsS"] else 0.05

            # Snapshot solver.muC to verify frozen NOMINAL_C never mutates IGO state.
            mu_c_before = list(solver.muC)

            # Direct Layer 2 check (exact & fast).
            tail_exact = run_nominal_terminal_rollout(
                x_n, w_n, b_n, lf_n, elapsed_n, env, solver, fast_mode=False
            )
            self.assertEqual(solver.muC, mu_c_before)
            self.assertGreaterEqual(tail_exact["j_tail"], 0.0)
            self.assertEqual(len(tail_exact["x_end"]), 6)
            self.assertTrue(all(math.isfinite(v) for v in tail_exact["x_end"]))
            self.assertAlmostEqual(tail_exact["tail_elapsed"], 2.0, places=2)
            self.assertGreater(len(tail_exact["terminal_tail"]), 10)
            self.assertEqual(len(tail_exact["terminal_tail"]), len(tail_exact["tail_t_grid"]))
            self.assertEqual(
                set(tail_exact["tail_terms"].keys()),
                {"obstacle", "edge", "hard", "ay", "speed", "steering", "centering", "turnUse", "response"},
            )

            tail_fast = run_nominal_terminal_rollout(
                x_n, w_n, b_n, lf_n, elapsed_n, env, solver, fast_mode=True
            )
            self.assertGreaterEqual(tail_fast["j_tail"], 0.0)
            self.assertEqual(tail_fast["terminal_tail"], [])
            self.assertEqual(tail_fast["tail_t_grid"], [])

            # All 4 modes via evaluate_terminal.
            for mode in (0, 1, 2, 3):
                out = evaluate_terminal(
                    mode, x_n, w_n, b_n, lf_n, elapsed_n, end_clear, env, solver, fast_mode=False
                )
                self.assertTrue(required_keys.issubset(out.keys()), f"Preset {preset_idx} mode {mode} missing keys")
                self.assertEqual(out["mode"], mode)
                self.assertTrue(math.isfinite(out["terminal_cost"]))
                self.assertGreaterEqual(out["terminal_cost"], 0.0)
                json.dumps(out, allow_nan=False)

                if mode == 2:
                    self.assertAlmostEqual(out["terminal_cost"], out["j_tail"] + out["v_res"], places=10)
                    self.assertIsNotNone(out["lyap"])
                    self.assertIsNotNone(out["tail_min_gap"])
                    self.assertGreater(len(out["terminal_tail"]), 10)
                elif mode == 3:
                    self.assertAlmostEqual(
                        out["terminal_cost"],
                        out["j_tail"] + out["v_res"] + out["b_brake"],
                        places=10,
                    )
                    self.assertIsNotNone(out["lyap"])
                    self.assertIsNotNone(out["brake_min_gap"])
                    self.assertGreater(len(out["brake_cert_traj"]), 0)

            self.assertEqual(solver.muC, mu_c_before)

    def test_terminal_cost_penalizes_perturbed_state_over_equilibrium(self) -> None:
        _, solver, env = _make_straight_solver_and_env(obs_raw=[], v_cruise=10.0)
        x_eq = [40.0, 0.0, 10.0, 0.0, 0.0, 0.0]
        x_bad = [40.0, 1.8, 7.0, -1.0, 0.18, 0.05]

        for mode in (2, 3):
            r_eq = evaluate_terminal(mode, x_eq, 0.0, [0.0, 0.0], 0.0, 4.0, 1.0, env, solver, fast_mode=False)
            r_bad = evaluate_terminal(mode, x_bad, 0.0, [0.0, 0.0], 1.8, 4.0, 1.0, env, solver, fast_mode=False)
            self.assertLess(r_eq["terminal_cost"], 0.05)
            self.assertGreater(r_bad["terminal_cost"], r_eq["terminal_cost"] + 0.5)

    def test_ablation_benchmark_smoke(self) -> None:
        res0 = run_single_trial(preset_idx=0, mode=0, duration=0.15)
        res3 = run_single_trial(preset_idx=0, mode=3, duration=0.15)
        expected_kpi_keys = {
            "collisions", "min_obb_gap", "min_curb_margin",
            "terminal_brake_safe_rate", "forced_aeb_rate",
            "peak_ay", "steer_tv", "rms_jerk",
            "avg_speed", "plan_consistency", "solve_ms",
        }
        for res in (res0, res3):
            self.assertEqual(set(res["kpis"].keys()), expected_kpi_keys)
            json.dumps(res, allow_nan=False)
        summary = summarize_by_mode([res0, res3], [0, 3])
        md = format_markdown_tables([res0, res3], summary)
        self.assertIn("Route 2 Terminal Ablation Results", md)
        self.assertIn("Aggregated Summary by Terminal Mode", md)

    def test_phase2_adaptive_nominal_lane_and_fixed_time_horizon(self) -> None:
        from igo_sf.terminal_eval import _nominal_l_target
        # Geometry-derived nearest straight lane center (split strictly by physical divider l = 1.25)
        env_open = {"p": {"v_cruise": 10.0}, "obs": [], "peer": None}
        self.assertAlmostEqual(_nominal_l_target(env_open, [40.0, 2.2, 10.0, 0.0, 0.0, 0.0]), 2.5)
        self.assertAlmostEqual(_nominal_l_target(env_open, [40.0, 0.8, 10.0, 0.0, 0.0, 0.0]), 0.0)

        # Fixed-time horizon mode (igo_horizon_mode=1, T_plan=3.5s) stops cleanly without HORIZON fail
        eng = WorkbenchEngine(preset_index=2)
        eng.set_param("igo_terminal_mode", 3)
        eng.set_param("igo_horizon_mode", 1)
        eng.set_param("term_plan_sec", 3.5)
        eng.step_many(100)
        lp = eng.ad_planner["lastPlan"]
        self.assertIsNotNone(lp)
        best = lp["best"]
        self.assertTrue(best["valid"])
        self.assertLessEqual(best["elapsed"], 3.7)
        self.assertTrue(best["terminalDiag"]["brakeSafe"])
        self.assertGreater(len(best["terminalDiag"]["terminalTail"]), 10)


if __name__ == "__main__":
    unittest.main()
