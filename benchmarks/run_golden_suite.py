#!/usr/bin/env python3
"""Phase 4 Golden Regression Suite: 11 signature scenarios x Modes 0, 2, 3 with safety gates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.run_ablation import run_single_trial, summarize_by_mode

DEFAULT_GOLDEN_PRESETS = [0, 1, 2, 3, 4, 8, 13, 29, 30, 32, 33]
DEFAULT_MODES = [0, 2, 3]


def _run_job(job: Tuple[int, int, float]) -> Dict[str, Any]:
    pidx, mode, dur = job
    return run_single_trial(preset_idx=pidx, mode=mode, duration=dur)


def run_golden_suite(
    presets: List[int],
    modes: List[int],
    duration: float = 3.0,
    workers: int = 0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    jobs = [(pidx, mode, duration) for pidx in presets for mode in modes]
    n_workers = workers if workers > 0 else min(len(jobs), max(1, (os.cpu_count() or 4) // 2))

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_run_job, jobs))
    else:
        results = [_run_job(j) for j in jobs]

    failures: List[str] = []
    for res in results:
        pidx = res["preset_idx"]
        mode = res["mode"]
        k = res["kpis"]
        if k["collisions"] > 0:
            failures.append(f"Preset #{pidx} ({res['preset_name']}) Mode {mode}: collisions={k['collisions']}")
        if mode == 3 and pidx != 1 and k["terminal_brake_safe_rate"] < 95.0:
            failures.append(
                f"Preset #{pidx} ({res['preset_name']}) Mode 3: BrakeSafe={k['terminal_brake_safe_rate']:.1f}% < 95%"
            )

    summary = summarize_by_mode(results, modes)
    elapsed = time.perf_counter() - t0
    return {
        "presets": presets,
        "modes": modes,
        "duration_sec": duration,
        "elapsed_sec": round(elapsed, 2),
        "passed": len(failures) == 0,
        "failures": failures,
        "summary": summary,
        "results": results,
    }


def print_report(report: Dict[str, Any]) -> None:
    print(f"\n# Golden Regression Suite ({len(report['presets'])} presets x {len(report['modes'])} modes, {report['duration_sec']}s each, wall={report['elapsed_sec']}s)\n")
    print("| Preset | Mode | Coll | MinGap(m) | MinCurb(m) | BrakeSafe(%) | AvgV(m/s) | Consist(m) | Solve(ms) |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in report["results"]:
        k = r["kpis"]
        print(
            f"| #{r['preset_idx']} {r['preset_name'][:14]} | M{r['mode']} | {k['collisions']} | "
            f"{k['min_obb_gap']:.3f} | {k['min_curb_margin']:.3f} | {k['terminal_brake_safe_rate']:.1f} | "
            f"{k['avg_speed']:.2f} | {k['plan_consistency']:.4f} | {k['solve_ms']:.2f} |"
        )
    print("\n## Aggregated Mode Summary\n")
    print("| Mode | TotalColl | WorstGap(m) | WorstCurb(m) | AvgBrakeSafe(%) | AvgV(m/s) | AvgConsist(m) | AvgSolve(ms) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for s in report["summary"]:
        print(
            f"| {s['mode_label']} | {s['collisions_total']} | {s['min_obb_gap_worst']:.3f} | "
            f"{s['min_curb_margin_worst']:.3f} | {s['terminal_brake_safe_rate_avg']:.1f} | "
            f"{s['avg_speed_avg']:.2f} | {s['plan_consistency_avg']:.4f} | {s['solve_ms_avg']:.2f} |"
        )
    print(f"\nGATE STATUS: {'PASS' if report['passed'] else 'FAIL'}")
    for f in report["failures"]:
        print("  - FAIL:", f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden Regression Suite across signature IGO scenarios.")
    parser.add_argument("--presets", type=str, default=",".join(map(str, DEFAULT_GOLDEN_PRESETS)))
    parser.add_argument("--modes", type=str, default=",".join(map(str, DEFAULT_MODES)))
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs" / "golden_report.json"))
    args = parser.parse_args()

    presets = [int(x) for x in args.presets.split(",") if x.strip()]
    modes = [int(x) for x in args.modes.split(",") if x.strip()]
    report = run_golden_suite(presets, modes, duration=args.duration, workers=args.workers)
    print_report(report)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved JSON report -> {out_path}")
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
