"""Phase 3 tests: CEM, MPPI, Sep-CMA-ES baseline optimizers and statistical benchmark smoke test."""

import unittest

from igo_sf.baselines import (
    OPT_MODE_CEM,
    OPT_MODE_CMAES,
    OPT_MODE_IGO,
    OPT_MODE_MPPI,
    SepCMAESState,
    update_cem,
    update_mppi,
)
from igo_sf.workbench import WorkbenchEngine


class TestPhase3Baselines(unittest.TestCase):
    def test_cem_mppi_cmaes_update_toward_optimum(self) -> None:
        M, C_DIM = 4, 9
        target_l = 1.6
        target_v = 0.72
        # Build synthetic population centered around 0.0 with better scores near (target_l, target_v)
        pop = []
        for dl in (-1.0, 0.0, 0.8, 1.4, 1.6, 1.8):
            for dv in (0.55, 0.72, 0.95):
                score = (dl - target_l) ** 2 + 4.0 * (dv - target_v) ** 2
                pop.append({
                    "lA": [dl] * M,
                    "vA": [dv] * M,
                    "cA": [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25],
                    "res": {"valid": True, "branchScore": score},
                })
        pop.sort(key=lambda c: c["res"]["branchScore"])

        for name, fn in (
            ("cem", lambda ml, sl, mv, sv, mc, sc: update_cem(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, 1.5, lambda d, s: d)),
            ("mppi", lambda ml, sl, mv, sv, mc, sc: update_mppi(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, 1.5, lambda d, s: d)),
            ("cmaes", lambda ml, sl, mv, sv, mc, sc: SepCMAESState().update(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, 1.5, lambda d, s: d)),
        ):
            ml, sl = [0.0] * M, [0.9] * M
            mv, sv = [0.9] * M, [0.2] * M
            mc = [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25]
            sc = [0.5] * C_DIM
            mu = fn(ml, sl, mv, sv, mc, sc)
            self.assertGreaterEqual(mu, 1, name)
            # Mean MUST move strictly closer to (target_l=1.6, target_v=0.72)
            self.assertGreater(ml[0], 0.5, f"{name} failed to shift ml toward optimum")
            self.assertLess(mv[0], 0.85, f"{name} failed to shift mv toward optimum")

    def test_single_feasible_candidate_edge_case(self) -> None:
        """All baseline updaters MUST handle len(feas) == 1 without IndexError."""
        M, C_DIM = 4, 9
        pop = [
            {"lA": [1.2] * M, "vA": [0.8] * M, "cA": [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25], "res": {"valid": True, "branchScore": 12.0}},
            {"lA": [0.0] * M, "vA": [0.9] * M, "cA": [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25], "res": {"valid": False, "branchScore": 1500.0}},
        ]
        for fn in (
            lambda ml, sl, mv, sv, mc, sc: update_cem(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, 1.5, lambda d, s: d),
            lambda ml, sl, mv, sv, mc, sc: update_mppi(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, 1.5, lambda d, s: d),
            lambda ml, sl, mv, sv, mc, sc: SepCMAESState().update(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, 1.5, lambda d, s: d),
        ):
            ml, sl, mv, sv = [0.0] * M, [0.9] * M, [0.9] * M, [0.2] * M
            mc, sc = [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25], [0.5] * C_DIM
            self.assertEqual(fn(ml, sl, mv, sv, mc, sc), 1)

    def test_all_sampling_baselines_run_closed_loop_cleanly(self) -> None:
        for opt_mode in (OPT_MODE_IGO, OPT_MODE_CEM, OPT_MODE_MPPI, OPT_MODE_CMAES):
            eng = WorkbenchEngine(preset_index=0)
            eng.params["igo_opt_mode"] = opt_mode
            eng.params["igo_terminal_mode"] = 2
            eng.ad_planner["dirty"] = True
            eng.step_many(200)  # 1.0 s closed-loop
            st = eng.serialize_state(include_meta=False, since_seq=-1)
            self.assertEqual(st["obsState"]["collisions"], 0, f"opt_mode={opt_mode} collided on preset #0")
            self.assertGreater(st["recs"][-1]["s"][0], 5.0)

    def test_phase3_statistical_suite_smoke(self) -> None:
        from benchmarks.run_phase3_statistical_eval import METHODS, SCENARIOS, run_suite

        report = run_suite(
            n_seeds=1,
            duration=1.0,
            workers=1,
            scenarios=SCENARIOS[:1],
            methods=METHODS,
        )
        self.assertEqual(report["config"]["n_trials"], len(METHODS))
        self.assertEqual(len(report["summary"]["overall"]), len(METHODS))
        for m_name, st in report["summary"]["overall"].items():
            self.assertEqual(st["n_trials"], 1, m_name)
            self.assertGreater(st["avg_speed_mean"], 0.0, m_name)


if __name__ == "__main__":
    unittest.main()
