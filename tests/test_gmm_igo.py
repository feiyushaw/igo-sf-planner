"""Stage A tests: True Joint (l, v) Soft-EM Multi-Modal Gaussian Mixture IGO (GMM-IGO)."""

import unittest

from igo_sf.gmm_igo import GMMState, GMM_K, _normalized_component_distance
from igo_sf.workbench import WorkbenchEngine


class TestGmmIgo(unittest.TestCase):
    def test_modal_update_never_averages_left_and_right_into_center(self) -> None:
        gmm = GMMState()
        ml_k, sl_k, mv_k, sv_k, mc_k, sc_k = gmm.extract_window(0, 6, 0.0, False, 1.5)
        # Construct symmetric left (+2.3) and right (-2.3) feasible elites with identical costs
        pop = [
            {"lA": [2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 12.0}},
            {"lA": [2.25] * 6, "vA": [0.92] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 12.4}},
            {"lA": [-2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[2]), "res": {"valid": True, "branchScore": 12.0}},
            {"lA": [-2.25] * 6, "vA": [0.92] * 6, "cA": list(mc_k[2]), "res": {"valid": True, "branchScore": 12.4}},
            {"lA": [0.0] * 6, "vA": [0.90] * 6, "cA": list(mc_k[1]), "res": {"valid": False, "branchScore": 1500.0}},
        ]
        upd = gmm.update_from_population(
            pop, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 0.0, lambda d, s: d,
        )
        # Left mode stays strongly positive, right mode stays strongly negative (zero center collapse!)
        self.assertGreater(ml_k[0][2], 1.5)
        self.assertLess(ml_k[2][2], -1.5)
        self.assertEqual(set(upd["validModes"]), {0, 2})
        self.assertAlmostEqual(sum(gmm.weights), 1.0, places=5)

    def test_same_lane_longitudinal_bimodal_emergence(self) -> None:
        """Soft-EM in joint (l, v) space separates fast-assert vs slow-yield in the SAME lane!"""
        gmm = GMMState()
        ml_k, sl_k, mv_k, sv_k, mc_k, sc_k = gmm.extract_window(0, 6, 0.0, False, 1.5)
        # Place component 0 (fast) and component 1 (yield) in the same center lane with distinct speed regimes
        ml_k[0] = [0.05] * 6
        mv_k[0] = [0.94] * 6
        sl_k[0] = [0.35] * 6
        sv_k[0] = [0.10] * 6
        ml_k[1] = [0.00] * 6
        mv_k[1] = [0.46] * 6
        sl_k[1] = [0.35] * 6
        sv_k[1] = [0.10] * 6

        pop = [
            {"lA": [0.04] * 6, "vA": [0.96] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 10.5}},
            {"lA": [0.06] * 6, "vA": [0.92] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 10.9}},
            {"lA": [-0.02] * 6, "vA": [0.44] * 6, "cA": list(mc_k[1]), "res": {"valid": True, "branchScore": 10.8}},
            {"lA": [0.02] * 6, "vA": [0.48] * 6, "cA": list(mc_k[1]), "res": {"valid": True, "branchScore": 11.1}},
            {"lA": [0.0] * 6, "vA": [0.70] * 6, "cA": list(mc_k[1]), "res": {"valid": False, "branchScore": 1500.0}},
        ]
        upd = gmm.update_from_population(
            pop, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 0.0, lambda d, s: d,
        )
        # Both components remain in the center lane, cleanly separated in speed without collapsing to v=0.70
        self.assertLess(abs(ml_k[0][2]), 0.3)
        self.assertLess(abs(ml_k[1][2]), 0.3)
        self.assertGreater(mv_k[0][2] - mv_k[1][2], 0.35)
        self.assertIn(0, upd["validModes"])
        self.assertIn(1, upd["validModes"])

    def test_mode_collapse_repulsion_separates_duplicate_components(self) -> None:
        gmm = GMMState()
        ml_k, sl_k, mv_k, sv_k, mc_k, sc_k = gmm.extract_window(0, 6, 0.0, False, 1.5)
        # Force component 0 and component 1 to be identical (collapsed)
        ml_k[1] = list(ml_k[0])
        mv_k[1] = list(mv_k[0])
        pop = [
            {"lA": list(ml_k[0]), "vA": list(mv_k[0]), "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 10.0}},
            {"lA": [-2.2] * 6, "vA": [0.55] * 6, "cA": list(mc_k[2]), "res": {"valid": True, "branchScore": 13.0}},
        ]
        gmm.update_from_population(
            pop, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 0.0, lambda d, s: d,
        )
        dist01 = _normalized_component_distance(ml_k[0], mv_k[0], ml_k[1], mv_k[1], 6)
        self.assertGreater(dist01, 0.30)

    def test_hysteresis_holds_incumbent_mode_against_small_noise(self) -> None:
        gmm = GMMState()
        gmm.active_mode = 0  # currently locked on Left
        ml_k, sl_k, mv_k, sv_k, mc_k, sc_k = gmm.extract_window(0, 6, 0.0, False, 1.5)
        # Right mode beats Left by only ~2% (< hyst_rel=0.04) -> hysteresis MUST hold Mode 0!
        pop = [
            {"lA": [2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 12.25}},
            {"lA": [-2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[2]), "res": {"valid": True, "branchScore": 12.00}},
        ]
        upd = gmm.update_from_population(
            pop, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 0.0, lambda d, s: d, hyst_rel=0.04,
        )
        self.assertEqual(upd["chosenMode"], 0)
        self.assertTrue(upd["hystHeld"])

        # Right mode beats Left by ~14% (> hyst_rel=0.04) -> SHOULD switch cleanly to Mode 2!
        pop2 = [
            {"lA": [2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 14.00}},
            {"lA": [-2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[2]), "res": {"valid": True, "branchScore": 12.00}},
        ]
        upd2 = gmm.update_from_population(
            pop2, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 0.0, lambda d, s: d, hyst_rel=0.04,
        )
        self.assertEqual(upd2["chosenMode"], 2)
        self.assertFalse(upd2["hystHeld"])

    def test_preset_35_gmm_symmetric_closed_loop(self) -> None:
        eng = WorkbenchEngine(preset_index=35)
        self.assertEqual(eng.ad_obs_state["mode"], "gmm_symmetric")
        self.assertEqual(eng.params["igo_gmm_mode"], 1)
        eng.step_many(600)  # 3.0s closed-loop
        st = eng.serialize_state(include_meta=False, since_seq=-1)
        self.assertEqual(st["obsState"]["collisions"], 0)
        self.assertGreaterEqual(st["obsState"]["avoided"], 1)
        gmm = st["plan"]["best"]["channels"].get("gmm")
        self.assertIsNotNone(gmm)
        self.assertTrue(gmm["enabled"])
        self.assertTrue(gmm.get("softEM"))
        self.assertEqual(len(gmm["weights"]), GMM_K)
        self.assertEqual(len(gmm["modeLabels"]), GMM_K)
        self.assertAlmostEqual(sum(gmm["weights"]), 1.0, delta=0.01)
        self.assertLessEqual(gmm["switches"], 6, "Hysteresis should keep mode switches low")

    def test_infeasible_population_descends_gradient_instead_of_freezing(self) -> None:
        """When all samples are infeasible (newly blocked far corridor), active mode must
        descend the least-infeasible gradient and widen std rather than freezing in place."""
        gmm = GMMState()
        gmm.active_mode = 0
        ml_k, sl_k, mv_k, sv_k, mc_k, sc_k = gmm.extract_window(0, 6, 2.4, False, 1.5)
        ml_k[0] = [2.45] * 6
        pop = [
            {"lA": [2.45, 2.45, 2.45, 2.45, 2.45, 2.45], "vA": [0.95] * 6, "cA": list(mc_k[0]), "res": {"valid": False, "branchScore": 2200.0}},
            {"lA": [2.40, 2.40, 2.40, 2.20, 1.40, -0.90], "vA": [0.90] * 6, "cA": list(mc_k[0]), "res": {"valid": False, "branchScore": 1150.0}},
            {"lA": [2.35, 2.35, 2.35, 2.10, 1.10, -1.10], "vA": [0.88] * 6, "cA": list(mc_k[0]), "res": {"valid": False, "branchScore": 1100.0}},
        ]
        upd = gmm.update_from_population(
            pop, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 2.4, lambda d, s: d,
        )
        self.assertEqual(upd["validModes"], [])
        self.assertLess(ml_k[0][5], 1.0)
        self.assertGreaterEqual(sl_k[0][5], 1.45)


if __name__ == "__main__":
    unittest.main()
