#!/usr/bin/env python3
"""Phase 4 Benchmark: CPU-Python vs CPU-C (12-core GCD) vs Apple Silicon Metal GPU across N = 18..2048."""

import argparse
from pathlib import Path
import sys
import time
from typing import List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from igo_demo import fast_accel, metal_accel
from igo_demo.multi_sat import risk
from igo_demo.workbench import WorkbenchEngine


def make_batch_policies(ctrl, env_base, n: int):
    pol0 = env_base["pol"]
    M = pol0["M"]
    v_c = float(env_base["p"]["v_cruise"])
    pols = []
    for k in range(n):
        phase = (k / max(1, n - 1)) * 2.0 - 1.0
        l_arr = [max(-2.6, min(2.6, pol0["lArr"][i] + 1.4 * phase)) for i in range(M)]
        v_arr = [max(0.25, min(1.0, pol0["vRatioArr"][i] - 0.15 * abs(phase))) for i in range(M)]
        pols.append(ctrl.make_policy(pol0["k0"], l_arr, v_arr, pol0["cArr"], pol0["rg"], v_c))
    return pols


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CPU-Python vs CPU-C (GCD) vs Apple Metal GPU.")
    parser.add_argument("--preset", type=int, default=2, help="Preset index (default 2 = S-curve slalom)")
    parser.add_argument("--mode", type=int, default=2, help="Terminal mode (0, 2, or 3)")
    parser.add_argument("--sizes", type=str, default="18,64,128,256,512,1024,2048")
    args = parser.parse_args()

    eng = WorkbenchEngine(preset_index=args.preset)
    eng.set_param("igo_terminal_mode", args.mode)
    eng.step_many(10)
    ctrl = eng.ad_multi_sat
    env = eng.ad_planner["lastPlan"]["best"]["env"]
    initial = {
        "x": list(eng.rt["s"]),
        "w": float(eng.rt["cmdVal"][1]),
        "b": list(eng.rt["actState"]),
        "lf": float(eng.rt["s"][1]),
    }

    sizes: List[int] = [int(s) for s in args.sizes.split(",") if s.strip()]
    c_ok = fast_accel.is_native_available()
    gpu_ok = metal_accel.is_metal_available()
    print(f"Preset #{args.preset} ({eng.ad_obs_state['mode']}, road={eng.ad_obs_state['roadType']}), Terminal Mode={args.mode}")
    print(f"CPU-C (12-core GCD): {'AVAILABLE' if c_ok else 'UNAVAILABLE'}")
    print(f"Apple Metal GPU    : {'AVAILABLE (' + metal_accel.get_metal_device_name() + ')' if gpu_ok else 'UNAVAILABLE (' + metal_accel.get_metal_device_name() + ')'}\n")

    # Warmup
    warm_pols = make_batch_policies(ctrl, env, 32)
    if c_ok:
        fast_accel.run_native_batch_rollout(ctrl, initial, env, warm_pols, args.mode, risk)
    if gpu_ok:
        metal_accel.run_metal_batch_rollout(ctrl, initial, env, warm_pols, args.mode, risk)

    # Accuracy check between CPU-C (fp64) and Metal GPU (fp32)
    if c_ok and gpu_ok:
        rc = fast_accel.run_native_batch_rollout(ctrl, initial, env, warm_pols, args.mode, risk)
        rg = metal_accel.run_metal_batch_rollout(ctrl, initial, env, warm_pols, args.mode, risk)
        valid_match = sum(1 for a, b in zip(rc, rg) if a["valid"] == b["valid"])
        rel_diffs = [
            abs(a["branchScore"] - b["branchScore"]) / max(1.0, abs(a["branchScore"]))
            for a, b in zip(rc, rg)
            if a["valid"] and b["valid"]
        ]
        max_rel = max(rel_diffs) if rel_diffs else 0.0
        print(f"Parity check (N=32, fp64 CPU-C vs fp32 Metal): valid_match={valid_match}/32, max_rel_score_diff={max_rel:.3e}\n")

    print("| Batch N | CPU-Python (ms) | CPU-C Single (ms) | CPU-C 12-Core GCD (ms) | Apple Metal GPU (ms) | GPU vs GCD Speedup |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for n in sizes:
        pols = make_batch_policies(ctrl, env, n)

        # Pure Python (only run for N <= 64, extrapolate for larger N to keep benchmark fast)
        if n <= 64:
            orig = fast_accel._LIB
            fast_accel._LIB = None
            t0 = time.perf_counter()
            for pol in pols:
                ctrl.rollout(initial, {**env, "pol": pol, "brake": False}, fast_mode=True)
            py_ms = (time.perf_counter() - t0) * 1000.0
            fast_accel._LIB = orig
            py_str = f"{py_ms:.2f}"
        else:
            py_str = f"~{py_ms * (n / 64.0):.0f}"

        # CPU-C single-threaded loop
        if c_ok and n <= 256:
            t0 = time.perf_counter()
            for pol in pols:
                fast_accel.run_native_rollout(ctrl, initial, {**env, "pol": pol, "brake": False}, args.mode, risk, fast_mode=True)
            c1_ms = (time.perf_counter() - t0) * 1000.0
            c1_str = f"{c1_ms:.2f}"
        elif c_ok:
            c1_str = f"~{c1_ms * (n / 256.0):.1f}"
        else:
            c1_str = "N/A"

        # CPU-C 12-core GCD batch
        if c_ok:
            reps = 5 if n <= 256 else 3
            t0 = time.perf_counter()
            for _ in range(reps):
                fast_accel.run_native_batch_rollout(ctrl, initial, env, pols, args.mode, risk)
            cgcd_ms = ((time.perf_counter() - t0) * 1000.0) / reps
            cgcd_str = f"{cgcd_ms:.2f}"
        else:
            cgcd_ms = 0.0
            cgcd_str = "N/A"

        # Metal GPU batch
        if gpu_ok:
            reps = 5 if n <= 256 else 3
            t0 = time.perf_counter()
            for _ in range(reps):
                metal_accel.run_metal_batch_rollout(ctrl, initial, env, pols, args.mode, risk)
            gpu_ms = ((time.perf_counter() - t0) * 1000.0) / reps
            gpu_str = f"{gpu_ms:.2f}"
            spd_str = f"{cgcd_ms / max(1e-6, gpu_ms):.2f}x" if c_ok else "N/A"
        else:
            gpu_str = "N/A (sandbox)"
            spd_str = "-"

        print(f"| {n} | {py_str} | {c1_str} | {cgcd_str} | {gpu_str} | {spd_str} |")


if __name__ == "__main__":
    main()
