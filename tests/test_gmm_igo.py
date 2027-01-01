"""Stage A tests: Multi-Modal Gaussian Mixture IGO (GMM-IGO) homotopy preservation & hysteresis."""

import unittest

from igo_demo.gmm_igo import GMMState, GMM_K, classify_homotopy_mode
from igo_demo.workbench import WorkbenchEngine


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

    def test_hysteresis_holds_incumbent_mode_against_small_noise(self) -> None:
        gmm = GMMState()
        gmm.active_mode = 0  # currently locked on Left
        ml_k, sl_k, mv_k, sv_k, mc_k, sc_k = gmm.extract_window(0, 6, 0.0, False, 1.5)
        # Right mode beats Left by only 0.25 (< hyst_margin=0.85) -> hysteresis MUST hold Mode 0!
        pop = [
            {"lA": [2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 12.25}},
            {"lA": [-2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[2]), "res": {"valid": True, "branchScore": 12.00}},
        ]
        upd = gmm.update_from_population(
            pop, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 0.0, lambda d, s: d, hyst_margin=0.85,
        )
        self.assertEqual(upd["chosenMode"], 0)
        self.assertTrue(upd["hystHeld"])

        # Right mode beats Left by 2.0 (> hyst_margin=0.85) -> SHOULD switch cleanly to Mode 2!
        pop2 = [
            {"lA": [2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[0]), "res": {"valid": True, "branchScore": 14.00}},
            {"lA": [-2.35] * 6, "vA": [0.95] * 6, "cA": list(mc_k[2]), "res": {"valid": True, "branchScore": 12.00}},
        ]
        upd2 = gmm.update_from_population(
            pop2, ml_k, sl_k, mv_k, sv_k, mc_k, sc_k,
            6, 9, 0.72, 0.38, 0.48, 0.30, 1.5, 0.0, lambda d, s: d, hyst_margin=0.85,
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
        self.assertEqual(len(gmm["weights"]), GMM_K)
        self.assertAlmostEqual(sum(gmm["weights"]), 1.0, delta=0.01)
        self.assertLessEqual(gmm["switches"], 6, "Hysteresis should keep mode switches low")


if __name__ == "__main__":
    unittest.main()
