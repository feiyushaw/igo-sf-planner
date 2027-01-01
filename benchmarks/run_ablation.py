#!/usr/bin/env python3
"""Route 2: 4-Mode Terminal Cost Ablation Benchmark CLI.

Runs `WorkbenchEngine` across specified presets and terminal modes (0..3),
computes all KPIs from `docs/optimization_design.md` Section 4.2, prints a
Markdown comparison table, and optionally saves structured JSON output.

Usage:
    python3 benchmarks/run_ablation.py \\
        --modes 0,1,2,3 --presets 0,2,3,4,8 --duration 3.0 --out outputs/ablation.json
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Allow running directly as `python3 benchmarks/run_ablation.py` from repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from igo_demo.geometry import eval_curb_margin4, exact_obb_sat_gap_world, prep_world_obs, state_box
from igo_demo.specs import ALL_PRESETS
from igo_demo.terminal_eval import TERMINAL_MODES, run_braking_invariant_gate
from igo_demo.workbench import WorkbenchEngine

_MODE_META: Dict[int, Tuple[str, str]] = {m_id: (slug, label) for m_id, slug, label in TERMINAL_MODES}


def _parse_int_list(raw: str) -> List[int]:
    out: List[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok:
            out.append(int(tok))
    return out


def _sample_traj_l(traj: Sequence[Sequence[float]], s_query: float) -> Optional[float]:
    if not traj or len(traj) < 2 or s_query < traj[0][0] or s_query > traj[-1][0]:
        return None
    lo, hi = 0, len(traj) - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if traj[mid][0] <= s_query:
            lo = mid
        else:
            hi = mid
    ds = traj[hi][0] - traj[lo][0]
    frac = (s_query - traj[lo][0]) / ds if ds > 1e-6 else 0.0
    return traj[lo][1] + frac * (traj[hi][1] - traj[lo][1])


def _overlap_rms_l(prev_x: Sequence[Sequence[float]], cur_x: Sequence[Sequence[float]]) -> Optional[float]:
    if len(prev_x) < 2 or len(cur_x) < 2:
        return None
    ov_lo = max(prev_x[0][0], cur_x[0][0])
    ov_hi = min(prev_x[-1][0], cur_x[-1][0])
    if ov_hi - ov_lo < 4.0:
        return None
    n_pts = 10
    sq_sum = 0.0
    cnt = 0
    for i in range(n_pts):
        sq = ov_lo + (ov_hi - ov_lo) * (i / float(n_pts - 1))
        l_prev = _sample_traj_l(prev_x, sq)
        l_cur = _sample_traj_l(cur_x, sq)
        if l_prev is not None and l_cur is not None:
            diff = l_cur - l_prev
            sq_sum += diff * diff
            cnt += 1
    if cnt == 0:
        return None
    return math.sqrt(sq_sum / float(cnt))


def _audit_plan_frame(
    eng: WorkbenchEngine,
    lp: Dict[str, Any],
    mode: int,
) -> Tuple[bool, bool, float]:
    """Return (brake_safe, is_forced_aeb, solve_ms) for a planning frame."""
    best = lp["best"]
    env = best.get("env") or {}
    is_aeb = bool(env.get("brake") or best.get("branchId") == "BRAKE")
    solve_ms = float(lp.get("solveMs", 0.0))

    # If the planner already attached a Layer-1 certificate in Mode 3, reuse it.
    term_eval = best.get("terminalEval") or (best.get("channels") or {}).get("terminalEval")
    if mode == 3 and isinstance(term_eval, dict) and "brake_safe" in term_eval:
        return bool(term_eval["brake_safe"]), is_aeb, solve_ms

    traj_x = best.get("X") or []
    if not traj_x:
        return False, is_aeb, solve_ms

    x_n = traj_x[-1]
    u_seq = best.get("U") or []
    if u_seq:
        w_n = float(u_seq[-1][1])
        b_n = [float(u_seq[-1][0]), float(u_seq[-1][1])]
    else:
        w_n = 0.0
        b_n = [0.0, 0.0]

    gate = run_braking_invariant_gate(
        x_n,
        w_n,
        b_n,
        env,
        eng.ad_multi_sat,
        fast_mode=False,
        elapsed_n=float(best.get("elapsed", 0.0)),
    )
    return bool(gate["brake_safe"]), is_aeb, solve_ms


def run_single_trial(preset_idx: int, mode: int, duration: float) -> Dict[str, Any]:
    """Run one (preset, terminal_mode) episode and compute all 4.2 KPIs."""
    dt = 0.005
    n_steps = max(1, int(round(duration / dt)))

    eng = WorkbenchEngine(preset_index=preset_idx)
    eng.params["igo_terminal_mode"] = int(mode)
    eng.reset_realtime_simulation(preserve_auto=False)

    min_obb_gap = float("inf")
    min_curb_margin = float("inf")
    peak_ay = 0.0
    steer_tv = 0.0
    jerk_sq_sum = 0.0
    speed_sum = 0.0
    step_count = 0

    plan_frames = 0
    brake_safe_frames = 0
    aeb_frames = 0
    solve_ms_sum = 0.0
    consistency_vals: List[float] = []

    last_plan_step = -999999
    prev_plan_x: Optional[List[List[float]]] = None
    prev_kap = float(eng.rt["s"][5])
    prev_a = float(eng.rt["s"][3])

    t_wall0 = time.perf_counter()

    def _record_plan_if_new() -> None:
        nonlocal last_plan_step, plan_frames, brake_safe_frames, aeb_frames, solve_ms_sum, prev_plan_x
        lp = eng.ad_planner.get("lastPlan")
        cur_ps = int(eng.ad_planner.get("lastPlanStep", -999999))
        if not lp or cur_ps == last_plan_step:
            return
        last_plan_step = cur_ps
        brake_safe, is_aeb, s_ms = _audit_plan_frame(eng, lp, mode)
        plan_frames += 1
        if brake_safe:
            brake_safe_frames += 1
        if is_aeb:
            aeb_frames += 1
        solve_ms_sum += s_ms

        cur_x = lp["best"].get("X") or []
        if not is_aeb and prev_plan_x is not None and len(cur_x) >= 2:
            rms = _overlap_rms_l(prev_plan_x, cur_x)
            if rms is not None:
                consistency_vals.append(rms)
        if not is_aeb and len(cur_x) >= 2:
            prev_plan_x = [list(pt) for pt in cur_x]

    # Audit initial t=0 plan frame.
    _record_plan_if_new()

    for _ in range(n_steps):
        eng.step_realtime_once()
        st = eng.rt["s"]
        s_pos, l_pos, v_pos, a_pos, epsi_pos, kap_pos = (
            float(st[0]),
            float(st[1]),
            float(st[2]),
            float(st[3]),
            float(st[4]),
            float(st[5]),
        )

        # Safety margins (OBB + curb)
        road = eng.ego_road()
        wx, wy, wyaw, _, _ = road.frenet_to_world(s_pos, l_pos, epsi_pos)
        obs_world = prep_world_obs(eng.ad_obs_state["list"], eng.ad_road)
        for wo in obs_world:
            g = exact_obb_sat_gap_world(wx, wy, wyaw, wo)
            if g < min_obb_gap:
                min_obb_gap = g
        if eng.pair is not None:
            peer_box = state_box(eng.pair["car"]["s"])
            g_peer = exact_obb_sat_gap_world(wx, wy, wyaw, peer_box)
            if g_peer < min_obb_gap:
                min_obb_gap = g_peer

        lp_cur = eng.ad_planner.get("lastPlan")
        turn_at = None
        if lp_cur:
            turn_at = ((lp_cur["best"].get("env") or {}).get("p") or {}).get("turnAt")
        split = float(turn_at) if turn_at else float("inf")
        curb_m = eval_curb_margin4(s_pos, l_pos, epsi_pos, road, split=split, n_iter=3)
        if curb_m < min_curb_margin:
            min_curb_margin = curb_m

        # Dynamics & comfort
        ay = v_pos * v_pos * abs(kap_pos)
        if ay > peak_ay:
            peak_ay = ay
        steer_tv += abs(kap_pos - prev_kap)
        act_hist = eng.ad_planner.get("actHist")
        j_val = float(act_hist[-1][0]) if act_hist else ((a_pos - prev_a) / dt)
        jerk_sq_sum += j_val * j_val
        speed_sum += v_pos
        step_count += 1
        prev_kap = kap_pos
        prev_a = a_pos

        _record_plan_if_new()

    wall_s = time.perf_counter() - t_wall0
    preset = ALL_PRESETS[preset_idx]
    slug, label = _MODE_META.get(mode, (f"mode_{mode}", str(mode)))

    return {
        "preset_idx": preset_idx,
        "preset_name": preset["name"],
        "obs_mode": preset["obsMode"],
        "road_type": preset["roadType"],
        "mode": mode,
        "mode_slug": slug,
        "mode_label": label,
        "duration_s": round(duration, 3),
        "plan_frames": plan_frames,
        "wall_s": round(wall_s, 3),
        "kpis": {
            "collisions": int(eng.ad_obs_state["collisions"]),
            "min_obb_gap": round(min_obb_gap, 4) if math.isfinite(min_obb_gap) else 99.0,
            "min_curb_margin": round(min_curb_margin, 4) if math.isfinite(min_curb_margin) else 99.0,
            "terminal_brake_safe_rate": round(100.0 * brake_safe_frames / max(1, plan_frames), 2),
            "forced_aeb_rate": round(100.0 * aeb_frames / max(1, plan_frames), 2),
            "peak_ay": round(peak_ay, 4),
            "steer_tv": round(steer_tv, 4),
            "rms_jerk": round(math.sqrt(jerk_sq_sum / max(1, step_count)), 4),
            "avg_speed": round(speed_sum / max(1, step_count), 4),
            "plan_consistency": round(
                sum(consistency_vals) / len(consistency_vals) if consistency_vals else 0.0, 4
            ),
            "solve_ms": round(solve_ms_sum / max(1, plan_frames), 3),
        },
    }


def summarize_by_mode(results: Sequence[Dict[str, Any]], modes: Sequence[int]) -> List[Dict[str, Any]]:
    summary: List[Dict[str, Any]] = []
    for mode in modes:
        rows = [r for r in results if r["mode"] == mode]
        if not rows:
            continue
        n = float(len(rows))
        slug, label = _MODE_META.get(mode, (f"mode_{mode}", str(mode)))
        summary.append({
            "mode": mode,
            "mode_slug": slug,
            "mode_label": label,
            "n_presets": len(rows),
            "collisions_total": sum(r["kpis"]["collisions"] for r in rows),
            "min_obb_gap_worst": round(min(r["kpis"]["min_obb_gap"] for r in rows), 4),
            "min_curb_margin_worst": round(min(r["kpis"]["min_curb_margin"] for r in rows), 4),
            "terminal_brake_safe_rate_avg": round(
                sum(r["kpis"]["terminal_brake_safe_rate"] for r in rows) / n, 2
            ),
            "forced_aeb_rate_avg": round(sum(r["kpis"]["forced_aeb_rate"] for r in rows) / n, 2),
            "peak_ay_max": round(max(r["kpis"]["peak_ay"] for r in rows), 4),
            "steer_tv_avg": round(sum(r["kpis"]["steer_tv"] for r in rows) / n, 4),
            "rms_jerk_avg": round(sum(r["kpis"]["rms_jerk"] for r in rows) / n, 4),
            "avg_speed_avg": round(sum(r["kpis"]["avg_speed"] for r in rows) / n, 4),
            "plan_consistency_avg": round(sum(r["kpis"]["plan_consistency"] for r in rows) / n, 4),
            "solve_ms_avg": round(sum(r["kpis"]["solve_ms"] for r in rows) / n, 3),
        })
    return summary


def format_markdown_tables(
    results: Sequence[Dict[str, Any]],
    summary: Sequence[Dict[str, Any]],
) -> str:
    lines: List[str] = []
    lines.append("## Route 2 Terminal Ablation Results (Per Preset & Mode)")
    lines.append("")
    lines.append(
        "| Preset | Mode | Coll | MinGap(m) | MinCurb(m) | BrakeSafe(%) | AEB(%) | PeakAy(m/s²) | SteerTV | RMSJerk | AvgV(m/s) | Consist(m) | Solve(ms) |"
    )
    lines.append(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for r in results:
        k = r["kpis"]
        p_label = f"#{r['preset_idx']} {r['preset_name']}"
        lines.append(
            f"| {p_label} | {r['mode_label']} | {k['collisions']} | "
            f"{k['min_obb_gap']:.3f} | {k['min_curb_margin']:.3f} | "
            f"{k['terminal_brake_safe_rate']:.1f} | {k['forced_aeb_rate']:.1f} | "
            f"{k['peak_ay']:.2f} | {k['steer_tv']:.3f} | {k['rms_jerk']:.2f} | "
            f"{k['avg_speed']:.2f} | {k['plan_consistency']:.4f} | {k['solve_ms']:.2f} |"
        )

    if summary:
        lines.append("")
        lines.append("## Aggregated Summary by Terminal Mode")
        lines.append("")
        lines.append(
            "| Mode | Presets | TotalColl | WorstGap(m) | WorstCurb(m) | AvgBrakeSafe(%) | AvgAEB(%) | MaxAy(m/s²) | AvgTV | AvgJerk | AvgV(m/s) | AvgConsist(m) | AvgSolve(ms) |"
        )
        lines.append(
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for s in summary:
            lines.append(
                f"| {s['mode_label']} | {s['n_presets']} | {s['collisions_total']} | "
                f"{s['min_obb_gap_worst']:.3f} | {s['min_curb_margin_worst']:.3f} | "
                f"{s['terminal_brake_safe_rate_avg']:.1f} | {s['forced_aeb_rate_avg']:.1f} | "
                f"{s['peak_ay_max']:.2f} | {s['steer_tv_avg']:.3f} | {s['rms_jerk_avg']:.2f} | "
                f"{s['avg_speed_avg']:.2f} | {s['plan_consistency_avg']:.4f} | {s['solve_ms_avg']:.2f} |"
            )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run 4-mode Route 2 terminal cost ablation benchmark on WorkbenchEngine."
    )
    parser.add_argument(
        "--modes",
        type=str,
        default="0,1,2,3",
        help="Comma-separated terminal modes from 0..3 (default: 0,1,2,3).",
    )
    parser.add_argument(
        "--presets",
        type=str,
        default="0,2,3,4,8",
        help="Comma-separated preset indices (default: 0,2,3,4,8).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=3.0,
        help="Simulation duration in seconds per trial (default: 3.0).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional output JSON file path (e.g. outputs/ablation.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    modes = [m for m in _parse_int_list(args.modes) if 0 <= m <= 3]
    presets = [p for p in _parse_int_list(args.presets) if 0 <= p < len(ALL_PRESETS)]
    duration = max(0.05, float(args.duration))

    if not modes:
        parser.error("No valid modes specified (expected subset of 0,1,2,3).")
    if not presets:
        parser.error(f"No valid preset indices specified (expected 0..{len(ALL_PRESETS) - 1}).")

    results: List[Dict[str, Any]] = []
    for preset_idx in presets:
        for mode in modes:
            res = run_single_trial(preset_idx, mode, duration)
            results.append(res)

    summary = summarize_by_mode(results, modes)
    print(format_markdown_tables(results, summary))

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = {
            "modes": modes,
            "presets": presets,
            "duration_s": duration,
            "results": results,
            "summary_by_mode": summary,
        }
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"\nSaved JSON benchmark report to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
