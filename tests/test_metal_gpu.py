"""Phase 4 tests: Apple Metal GPU backend compilation, fallback safety, and live parity (when GPU accessible)."""

import sys
import unittest

from igo_sf import fast_accel, metal_accel
from igo_sf.multi_sat import risk
from igo_sf.workbench import WorkbenchEngine


class TestMetalGpuBackend(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "Apple Metal.framework requires macOS")
    def test_metal_dylib_compiles_and_loads(self) -> None:
        lib = metal_accel._load_metal_lib()
        self.assertIsNotNone(lib, "libmetal_rollout.dylib should compile and load on macOS")
        dev_name = metal_accel.get_metal_device_name()
        self.assertIsInstance(dev_name, str)
        self.assertGreater(len(dev_name), 0)

    def test_metal_unavailable_clean_fallback_on_non_macos(self) -> None:
        if sys.platform == "darwin":
            return
        self.assertFalse(metal_accel.is_metal_available())
        self.assertEqual(metal_accel.get_metal_device_name(), "Unavailable")

    def test_compute_backend_switch_and_batch_samples(self) -> None:
        eng = WorkbenchEngine(preset_index=2)
        eng.set_param("igo_terminal_mode", 2)
        eng.set_param("igo_compute_backend", 1)  # Metal GPU (falls back cleanly to CPU-C if unavailable)
        eng.set_param("igo_batch_samples", 64)
        eng.step_many(40)
        st = eng.serialize_state(include_meta=False, since_seq=-1)
        self.assertEqual(st["obsState"]["collisions"], 0)
        self.assertTrue(eng.ad_planner["lastPlan"]["best"]["valid"])

    def test_metal_vs_cpu_c_parity_when_gpu_available(self) -> None:
        if not metal_accel.is_metal_available():
            self.skipTest("Metal GPU device not exposed inside sandbox")
        for preset_idx in (0, 2, 33, 36):
            eng = WorkbenchEngine(preset_index=preset_idx)
            eng.set_param("igo_terminal_mode", 2)
            eng.step_many(20)
            ctrl = eng.ad_multi_sat
            env = eng.ad_planner["lastPlan"]["best"]["env"]
            initial = {
                "x": list(eng.rt["s"]),
                "w": float(eng.rt["cmdVal"][1]),
                "b": list(eng.rt["actState"]),
                "lf": float(eng.rt["s"][1]),
            }
            pol0 = env["pol"]
            pols = [
                ctrl.make_policy(
                    pol0["k0"],
                    [v + 0.15 * (k - 7) for v in pol0["lArr"]],
                    pol0["vRatioArr"],
                    pol0["cArr"],
                    pol0["rg"],
                    env["p"]["v_cruise"],
                )
                for k in range(16)
            ]
            rc = fast_accel.run_native_batch_rollout(ctrl, initial, env, pols, 2, risk)
            rg = metal_accel.run_metal_batch_rollout(ctrl, initial, env, pols, 2, risk)
            valid_match = sum(1 for a, b in zip(rc, rg) if a["valid"] == b["valid"])
            self.assertGreaterEqual(valid_match, 15, f"Preset #{preset_idx} valid mismatch between CPU-C and Metal GPU")
            for a, b in zip(rc, rg):
                if a["valid"] and b["valid"]:
                    rel = abs(a["branchScore"] - b["branchScore"]) / max(1.0, abs(a["branchScore"]))
                    self.assertLess(rel, 0.03, f"Preset #{preset_idx} fp32 GPU vs fp64 CPU score drift too high: {rel}")


if __name__ == "__main__":
    unittest.main()
