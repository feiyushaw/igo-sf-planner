#!/usr/bin/env python3
"""CLI entrypoint for IGO-SF Planner & Interactive Autonomous Driving Workbench.

Examples:
  # Launch the interactive Web Workbench (Python/C/Metal backend on port 8765)
  python3 run.py --serve
  # (or: python3 -m igo_sf --serve)

  # Launch directly on Preset #36 (Multi-Car Belief-Space Coupled Game) on port 8766
  python3 run.py --serve --preset 36 --port 8766

  # List all 37 presets and 4 controllers
  python3 run.py --list

  # Run headless simulation on a preset/controller and print KPIs
  python3 run.py --preset 0 --ctrl multi_sat_fwd --duration 4.0

  # Export headless simulation CSV or JSON
  python3 run.py --preset 1 --duration 3.0 --csv-out outputs/roadblock.csv
"""

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict

from igo_sf.specs import ALL_PRESETS, CONTROLLERS
from igo_sf.workbench import WorkbenchEngine
from igo_sf.workbench_server import serve_workbench


def resolve_preset_index(spec: str) -> int:
    if spec.isdigit():
        idx = int(spec)
        if 0 <= idx < len(ALL_PRESETS):
            return idx
        raise ValueError(f"Preset index out of range 0..{len(ALL_PRESETS)-1}: {idx}")
    for pr in ALL_PRESETS:
        if pr["obsMode"] == spec:
            return pr["index"]
    raise ValueError(f"Unknown preset '{spec}'. Use --list to see all 33 presets.")


def run_headless(
    preset_idx: int,
    ctrl: str,
    duration: float,
    csv_out: str,
    json_out: str,
    terminal_mode: int = 0,
) -> Dict[str, Any]:
    eng = WorkbenchEngine(preset_index=preset_idx)
    if ctrl:
        eng.select_controller(ctrl)
    if terminal_mode > 0:
        eng.set_param("igo_terminal_mode", terminal_mode)
    n_steps = max(1, int(round(duration / 0.005)))
    t0 = time.perf_counter()
    eng.step_many(n_steps)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    st = eng.serialize_state(include_meta=False, since_seq=-1)
    recs = st["recs"]
    last = recs[-1]
    min_gap = min(
        (r.get("pair", {}).get("gap", float("inf")) if r.get("pair") else float("inf"))
        for r in recs
    )
    max_ay = max(abs(r["s"][2] * r["s"][2] * r["s"][5]) for r in recs)
    min_v = min(r["s"][2] for r in recs)
    max_v = max(r["s"][2] for r in recs)

    summary = {
        "presetIdx": preset_idx,
        "presetName": ALL_PRESETS[preset_idx]["name"],
        "obsMode": st["obsState"]["mode"],
        "roadType": st["obsState"]["roadType"],
        "ctrl": st["ctrl"],
        "simTimeSec": st["t"],
        "wallMs": round(wall_ms, 1),
        "finalS": round(last["s"][0], 2),
        "finalL": round(last["s"][1], 3),
        "finalV": round(last["s"][2], 2),
        "minV": round(min_v, 2),
        "maxV": round(max_v, 2),
        "maxAbsAy": round(max_ay, 2),
        "avoided": st["obsState"]["avoided"],
        "collisions": st["obsState"]["collisions"],
        "curMinDist": st["obsState"]["curMinDist"],
        "minPairGap": round(min_gap, 3) if math.isfinite(min_gap) else None,
        "bestBranch": st["plan"]["best"]["branchId"] if st["plan"] else "CBF",
    }

    if csv_out:
        out_p = Path(csv_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        hdr = "t,true_s,true_l,true_v,true_a,true_epsi,true_kappa,obs_s,obs_l,obs_v,obs_a,obs_epsi,obs_kappa,yobs_1,yobs_2,yobs_3,yobs_4,act_cmd,act_real\n"
        lines = [hdr]
        for r in recs:
            row = (
                [f"{r['t']:.4f}"]
                + [f"{v:.6f}" for v in r["s"]]
                + [f"{v:.6f}" for v in r["obs"]]
                + [f"{v:.6f}" for v in r["y_obs"]]
                + [f"{r['act_cmd']:.6f}", f"{r['act_real']:.6f}"]
            )
            lines.append(",".join(row) + "\n")
        out_p.write_text("".join(lines), encoding="utf-8")

    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({"summary": summary, "state": st}, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="1:1 Python Autonomous Driving Obstacle Avoidance Workbench")
    parser.add_argument("--serve", action="store_true", help="Launch 1:1 interactive Web Workbench backed by Python")
    parser.add_argument("--host", default="127.0.0.1", help="Server bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Server bind port (default: 8765)")
    parser.add_argument("--list", action="store_true", help="List all 37 presets and 4 controllers")
    parser.add_argument("--preset", default="0", help="Preset index (0..36) or obsMode name (default: 0)")
    parser.add_argument("--ctrl", default="", help="Override controller id (multi_sat_fwd|ilqr_satfwd|ilqr_hardclip|satfwd_cbf)")
    parser.add_argument("--terminal-mode", type=int, default=0, choices=[0, 1, 2, 3], help="Route-2 terminal mode: 0=baseline, 1=manual_qf, 2=rollout_lyap, 3=full_3layer")
    parser.add_argument("--duration", type=float, default=3.0, help="Headless simulation duration in seconds (default: 3.0)")
    parser.add_argument("--csv-out", default="", help="Export headless trajectory to CSV")
    parser.add_argument("--json-out", default="", help="Export headless summary & state to JSON")
    args = parser.parse_args()

    if args.list:
        print("=== Controllers (4) ===")
        for c in CONTROLLERS:
            print(f"  {c['id']:14s} | {c['code']:8s} | {c['label']}")
        print(f"\n=== Presets ({len(ALL_PRESETS)}) ===")
        for pr in ALL_PRESETS:
            print(f"  #{pr['index']:2d} | {pr['obsMode']:20s} | {pr['roadType']:11s} | {pr['ctrl']:13s} | {pr['name']} ({pr['sub']})")
        return

    preset_idx = resolve_preset_index(args.preset)
    if args.serve:
        serve_workbench(host=args.host, port=args.port, preset_index=preset_idx, terminal_mode=args.terminal_mode)
        return

    summary = run_headless(preset_idx, args.ctrl, args.duration, args.csv_out, args.json_out, terminal_mode=args.terminal_mode)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
