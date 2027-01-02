#!/usr/bin/env python3
"""Phase 3: Multi-Seed, Multi-Intent, 10-Second Closed-Loop Statistical Evaluation Suite.

Evaluates 6 purely principle-based planners apples-to-apples on identical randomized
scenarios, initial-state perturbations, and unknown dynamic traffic intents:
  1. iLQR (Spatial 6D Dual-Loop)     [ilqr_satfwd]
  2. CEM                             [igo_opt_mode=1, term=2, game=1]
  3. MPPI                            [igo_opt_mode=2, term=2, game=1]
  4. Sep-CMA-ES                      [igo_opt_mode=3, term=2, game=1]
  5. IGO-SF (Unimodal)               [igo_opt_mode=0, gmm=0, term=2, game=1]
  6. GMM-IGO (Multimodal + Belief)   [igo_opt_mode=0, gmm=1, term=2, game=1]

Usage:
  uv run python benchmarks/run_phase3_statistical_eval.py --seeds 12 --duration 10.0 --workers 6
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from igo_sf.baselines import OPT_MODE_CEM, OPT_MODE_CMAES, OPT_MODE_IGO, OPT_MODE_MPPI
from igo_sf.specs import AD_ROAD_L_MAX, AD_ROAD_L_MIN, SAMPLE_SPEC
from igo_sf.workbench import WorkbenchEngine

SCENARIOS: Tuple[Tuple[str, str], ...] = (
    ("S1_curved_gauntlet", "S-Curve Randomized Obstacle Gauntlet"),
    ("S2_symmetric_multimodal", "Symmetric Frontal Clusters + Lat Noise"),
    ("S3_dynamic_multi_intent", "Multi-Car Cut-In & Convoy (Random Unknown Intents)"),
    ("S4_curved_dynamic_stress", "Combined S-Curve + Static + Dynamic Cut-In"),
)

METHODS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    ("iLQR (6D)", {"ctrl": "ilqr_satfwd"}),
    ("CEM", {"ctrl": "multi_sat_fwd", "igo_opt_mode": OPT_MODE_CEM, "igo_gmm_mode": 0, "igo_game_mode": 1, "igo_terminal_mode": 2}),
    ("MPPI", {"ctrl": "multi_sat_fwd", "igo_opt_mode": OPT_MODE_MPPI, "igo_gmm_mode": 0, "igo_game_mode": 1, "igo_terminal_mode": 2}),
    ("Sep-CMA-ES", {"ctrl": "multi_sat_fwd", "igo_opt_mode": OPT_MODE_CMAES, "igo_gmm_mode": 0, "igo_game_mode": 1, "igo_terminal_mode": 2}),
    ("IGO-SF (Uni)", {"ctrl": "multi_sat_fwd", "igo_opt_mode": OPT_MODE_IGO, "igo_gmm_mode": 0, "igo_game_mode": 1, "igo_terminal_mode": 2}),
    ("GMM-IGO (Multi)", {"ctrl": "multi_sat_fwd", "igo_opt_mode": OPT_MODE_IGO, "igo_gmm_mode": 1, "igo_game_mode": 1, "igo_terminal_mode": 2}),
)


def _configure_stochastic_scenario(eng: WorkbenchEngine, scenario_id: str, seed: int) -> Dict[str, Any]:
    """Deterministically generate a paired perturbed scenario for (scenario_id, seed)."""
    rng = random.Random(seed * 1009 + sum(ord(ch) for ch in scenario_id) * 37)

    # Start from a clean straight/curved single-car base preset
    eng.load_preset(0)
    eng.set_auto_spawn(False)
    eng.clear_obstacles()

    # Perturb Ego initial state (same across all 6 planners for paired fairness!)
    l0 = rng.uniform(-0.42, 0.42)
    epsi0 = rng.uniform(-0.055, 0.055)
    v_cruise = 11.0
    v0 = v_cruise + rng.uniform(-1.5, 1.2)
    eng.params["v_cruise"] = v_cruise
    eng.params["sight_dist"] = 60.0
    eng.params["l_0"] = l0
    eng.params["psi_0"] = epsi0
    eng.params["v_0"] = v0
    eng.params["sig_l"] = 0.0
    eng.params["sig_psi"] = 0.0
    eng.params["road_kappa"] = 0.0

    road_type = "straight"
    obs_specs: List[Dict[str, Any]] = []
    pol_choices = (0.05, 0.45, 0.85)

    if scenario_id == "S1_curved_gauntlet":
        road_type = "s_curve"
        eng.params["road_kappa"] = rng.uniform(0.015, 0.023)
        s_cursor = 24.0
        for idx in range(7):
            lane = 0.0 if (idx % 2 == 0) else rng.choice((2.35, -0.15))
            obs_specs.append({
                "s": s_cursor + rng.uniform(-2.0, 2.0),
                "l": lane + rng.uniform(-0.25, 0.25),
                "yaw": rng.uniform(-12.0, 12.0),
                "len": rng.uniform(4.2, 5.4),
                "wid": rng.uniform(1.85, 2.0),
                "kind": "truck" if idx % 3 == 1 else "car",
            })
            s_cursor += rng.uniform(21.0, 26.0)

    elif scenario_id == "S2_symmetric_multimodal":
        road_type = "straight"
        eng.params["sig_l"] = 0.035
        s_cursor = 25.0
        for idx in range(6):
            # Nearly symmetric centered obstacles with slight jitter -> left/right bimodal tie-break!
            obs_specs.append({
                "s": s_cursor + rng.uniform(-1.5, 1.5),
                "l": rng.uniform(-0.12, 0.12),
                "yaw": rng.uniform(-6.0, 6.0),
                "len": rng.uniform(4.5, 5.0),
                "wid": rng.uniform(1.90, 2.05),
                "kind": "truck" if idx % 2 == 1 else "car",
            })
            s_cursor += rng.uniform(23.0, 28.0)

    elif scenario_id == "S3_dynamic_multi_intent":
        road_type = "straight"
        eng.ad_obs_state["mode"] = "game_multi_cutin"
        s_cursor = 22.0
        for idx in range(6):
            is_ci = (idx % 2 == 0)
            from_l = 2.45 if is_ci else 0.0
            to_l = 0.0 if is_ci else 0.0
            vx = rng.uniform(5.6, 7.6) if is_ci else rng.uniform(5.2, 7.8)
            true_pol = rng.choice(pol_choices)
            obs_specs.append({
                "s": s_cursor + rng.uniform(-2.0, 2.0),
                "l": from_l + rng.uniform(-0.15, 0.15),
                "yaw": 0.0,
                "len": 4.6 if is_ci else rng.uniform(4.6, 5.6),
                "wid": 1.92,
                "kind": "car" if is_ci else "truck",
                "vx": vx,
                "target_l": to_l,
                "dyn_mode": "cut_in" if is_ci else "cruise",
                "true_politeness": true_pol,
            })
            s_cursor += rng.uniform(22.0, 28.0)

    elif scenario_id == "S4_curved_dynamic_stress":
        road_type = "s_curve"
        eng.params["road_kappa"] = rng.uniform(0.014, 0.020)
        eng.ad_obs_state["mode"] = "game_multi_cutin"
        s_cursor = 24.0
        for idx in range(6):
            if idx % 2 == 0:
                obs_specs.append({
                    "s": s_cursor + rng.uniform(-1.5, 1.5),
                    "l": rng.uniform(-0.20, 0.20),
                    "yaw": rng.uniform(-10.0, 10.0),
                    "len": 4.6,
                    "wid": 1.92,
                    "kind": "car",
                })
            else:
                true_pol = rng.choice(pol_choices)
                obs_specs.append({
                    "s": s_cursor + rng.uniform(-1.5, 1.5),
                    "l": 2.45,
                    "yaw": 0.0,
                    "len": 4.5,
                    "wid": 1.90,
                    "kind": "car",
                    "vx": rng.uniform(6.0, 7.6),
                    "target_l": 0.0,
                    "dyn_mode": "cut_in",
                    "true_politeness": true_pol,
                })
            s_cursor += rng.uniform(24.0, 29.0)

    eng.set_road_type(road_type)
    eng.reset_realtime_simulation(preserve_auto=False)
    eng.clear_obstacles()
    for sp in obs_specs:
        eng.add_obstacle(
            sp["s"], sp["l"], sp["yaw"], sp["len"], sp["wid"], sp["kind"],
            vx=sp.get("vx", 0.0),
            target_l=sp.get("target_l"),
            dyn_mode=sp.get("dyn_mode", "static"),
            true_politeness=sp.get("true_politeness", 0.45),
        )
    return {"l0": round(l0, 3), "v0": round(v0, 2), "road_kappa": round(float(eng.params["road_kappa"]), 4), "n_obs": len(obs_specs)}


def run_single_trial(task: Tuple[str, int, str, Dict[str, Any], float]) -> Dict[str, Any]:
    scenario_id, seed, method_name, cfg, duration = task
    eng = WorkbenchEngine(preset_index=0)
    meta = _configure_stochastic_scenario(eng, scenario_id, seed)

    ctrl = cfg["ctrl"]
    eng.select_controller(ctrl)
    for k, v in cfg.items():
        if k != "ctrl":
            eng.params[k] = v
    eng.ad_planner["dirty"] = True

    n_steps = max(1, int(round(duration / 0.005)))
    solve_times: List[float] = []
    min_obb_gap = float("inf")
    min_curb = float("inf")
    peak_ay = 0.0
    jerk_sq_sum = 0.0
    steer_tv = 0.0
    prev_kap = float(eng.rt["s"][5])
    v_sum = 0.0
    last_plan_step = -1

    t_wall0 = time.perf_counter()
    for _ in range(n_steps):
        eng.step_many(1)
        st = eng.rt["s"]
        v = float(st[2])
        epsi = float(st[4])
        kap = float(st[5])
        j_cmd = float(eng.rt["cmdVal"][0])
        v_sum += v
        ay = v * v * abs(kap)
        if ay > peak_ay:
            peak_ay = ay
        jerk_sq_sum += j_cmd * j_cmd
        steer_tv += abs(kap - prev_kap)
        prev_kap = kap

        d_cur = float(eng.ad_obs_state.get("curMinDist", float("inf")))
        if d_cur < min_obb_gap:
            min_obb_gap = d_cur
        # Conservative body-corner curb clearance
        half_lat = SAMPLE_SPEC.half_wid * abs(math.cos(epsi)) + max(SAMPLE_SPEC.front_reach, SAMPLE_SPEC.rear_overhang) * abs(math.sin(epsi))
        c_margin = min(AD_ROAD_L_MAX - (float(st[1]) + half_lat), (float(st[1]) - half_lat) - AD_ROAD_L_MIN)
        if c_margin < min_curb:
            min_curb = c_margin

        lp = eng.ad_planner.get("lastPlan")
        ps = eng.ad_planner.get("lastPlanStep", -1)
        if lp is not None and ps != last_plan_step:
            last_plan_step = ps
            sm = lp.get("solveMs")
            if sm is not None and math.isfinite(float(sm)):
                solve_times.append(float(sm))
    wall_s = time.perf_counter() - t_wall0

    lp = eng.ad_planner.get("lastPlan") or {}
    gmm_ch = ((lp.get("best") or {}).get("channels") or {}).get("gmm")
    mode_switches = int(gmm_ch["switches"]) if isinstance(gmm_ch, dict) else 0
    colls = int(eng.ad_obs_state["collisions"])

    solve_mean = statistics.mean(solve_times) if solve_times else 0.0
    solve_p95 = sorted(solve_times)[int(0.95 * (len(solve_times) - 1))] if solve_times else 0.0

    return {
        "scenario": scenario_id,
        "seed": seed,
        "method": method_name,
        "meta": meta,
        "collisions": colls,
        "collision_free": colls == 0,
        "avoided": int(eng.ad_obs_state["avoided"]),
        "distance_m": round(float(eng.rt["s"][0]), 2),
        "avg_speed": round(v_sum / n_steps, 3),
        "min_obb_gap": round(min_obb_gap, 4) if math.isfinite(min_obb_gap) else 99.0,
        "min_curb_margin": round(min_curb, 4),
        "peak_ay": round(peak_ay, 3),
        "rms_jerk": round(math.sqrt(jerk_sq_sum / n_steps), 3),
        "steer_tv": round(steer_tv, 4),
        "mode_switches": mode_switches,
        "solve_ms_mean": round(solve_mean, 2),
        "solve_ms_p95": round(solve_p95, 2),
        "wall_s": round(wall_s, 2),
    }


def _fmt_ms(vals: List[float], digits: int = 2) -> str:
    if not vals:
        return "--"
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.{digits}f} ± {sd:.{digits}f}"


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    by_scen_method: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
        by_scen_method.setdefault(r["scenario"], {}).setdefault(r["method"], []).append(r)

    def _agg(group: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(group)
        cf = sum(1 for r in group if r["collision_free"])
        tot_col = sum(r["collisions"] for r in group)
        gaps = [r["min_obb_gap"] for r in group if r["min_obb_gap"] < 90.0]
        curbs = [r["min_curb_margin"] for r in group]
        spds = [r["avg_speed"] for r in group]
        ays = [r["peak_ay"] for r in group]
        jerks = [r["rms_jerk"] for r in group]
        tvs = [r["steer_tv"] for r in group]
        solves = [r["solve_ms_mean"] for r in group]
        p95s = [r["solve_ms_p95"] for r in group]
        switches = [r["mode_switches"] for r in group]
        return {
            "n_trials": n,
            "collision_free_pct": round(100.0 * cf / max(1, n), 1),
            "total_collisions": tot_col,
            "min_gap_mean": round(statistics.mean(gaps), 3) if gaps else None,
            "min_gap_worst": round(min(gaps), 3) if gaps else None,
            "min_curb_worst": round(min(curbs), 3) if curbs else None,
            "avg_speed_mean": round(statistics.mean(spds), 2),
            "avg_speed_std": round(statistics.stdev(spds), 2) if n > 1 else 0.0,
            "peak_ay_mean": round(statistics.mean(ays), 2),
            "peak_ay_max": round(max(ays), 2),
            "rms_jerk_mean": round(statistics.mean(jerks), 2),
            "steer_tv_mean": round(statistics.mean(tvs), 3),
            "steer_tv_std": round(statistics.stdev(tvs), 3) if n > 1 else 0.0,
            "mode_switches_mean": round(statistics.mean(switches), 2),
            "solve_ms_mean": round(statistics.mean(solves), 2),
            "solve_ms_p95": round(statistics.mean(p95s), 2),
        }

    overall = {m_name: _agg(by_method[m_name]) for m_name, _ in METHODS if m_name in by_method}
    per_scenario = {
        sc_id: {m_name: _agg(by_scen_method[sc_id][m_name]) for m_name, _ in METHODS if m_name in by_scen_method.get(sc_id, {})}
        for sc_id, _ in SCENARIOS if sc_id in by_scen_method
    }
    return {"overall": overall, "per_scenario": per_scenario}


def run_suite(
    n_seeds: int = 10,
    duration: float = 10.0,
    workers: int = 6,
    scenarios: Tuple[Tuple[str, str], ...] = SCENARIOS,
    methods: Tuple[Tuple[str, Dict[str, Any]], ...] = METHODS,
) -> Dict[str, Any]:
    tasks = [
        (sc_id, seed, m_name, cfg, duration)
        for sc_id, _ in scenarios
        for seed in range(1, n_seeds + 1)
        for m_name, cfg in methods
    ]
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    if workers <= 1 or len(tasks) <= 2:
        for tk in tasks:
            rows.append(run_single_trial(tk))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_single_trial, tk) for tk in tasks]
            for f in as_completed(futs):
                rows.append(f.result())
    wall_total = time.perf_counter() - t0
    rows.sort(key=lambda r: (r["scenario"], r["method"], r["seed"]))
    summary = summarize(rows)
    return {
        "config": {
            "n_seeds": n_seeds,
            "duration_sec": duration,
            "n_scenarios": len(scenarios),
            "n_methods": len(methods),
            "n_trials": len(rows),
            "wall_sec": round(wall_total, 2),
        },
        "summary": summary,
        "trials": rows,
    }


def print_markdown_report(report: Dict[str, Any]) -> None:
    cfg = report["config"]
    print(f"# Phase 3 Statistical Evaluation ({cfg['n_seeds']} seeds × {cfg['n_scenarios']} scenarios × {cfg['n_methods']} methods = {cfg['n_trials']} trials, {cfg['duration_sec']}s each, wall={cfg['wall_sec']}s)\n")
    print("## Overall Summary (All Scenarios Combined)\n")
    print("| Method | Coll-Free (%) | Tot Coll | MinGap Mean/Min (m) | Worst Curb (m) | Avg Speed (m/s) | Peak |a_y| (m/s²) | RMS Jerk | Steer TV | Solve Mean/P95 (ms) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m_name, st in report["summary"]["overall"].items():
        mg = f"{st['min_gap_mean']:.2f} / {st['min_gap_worst']:.2f}" if st["min_gap_mean"] is not None else "--"
        print(
            f"| {m_name} | {st['collision_free_pct']:.1f}% | {st['total_collisions']} | {mg} | "
            f"{st['min_curb_worst']:.3f} | {st['avg_speed_mean']:.2f} ± {st['avg_speed_std']:.2f} | "
            f"{st['peak_ay_mean']:.2f} (max {st['peak_ay_max']:.2f}) | {st['rms_jerk_mean']:.2f} | "
            f"{st['steer_tv_mean']:.3f} | {st['solve_ms_mean']:.1f} / {st['solve_ms_p95']:.1f} |"
        )
    print()
    for sc_id, sc_label in SCENARIOS:
        sc_map = report["summary"]["per_scenario"].get(sc_id)
        if not sc_map:
            continue
        print(f"## {sc_id}: {sc_label}\n")
        print("| Method | Coll-Free (%) | Tot Coll | MinGap Mean/Min (m) | Avg Speed (m/s) | Peak |a_y| | RMS Jerk | Steer TV | Solve Mean (ms) |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m_name, st in sc_map.items():
            mg = f"{st['min_gap_mean']:.2f} / {st['min_gap_worst']:.2f}" if st["min_gap_mean"] is not None else "--"
            print(
                f"| {m_name} | {st['collision_free_pct']:.1f}% | {st['total_collisions']} | {mg} | "
                f"{st['avg_speed_mean']:.2f} ± {st['avg_speed_std']:.2f} | {st['peak_ay_mean']:.2f} | "
                f"{st['rms_jerk_mean']:.2f} | {st['steer_tv_mean']:.3f} | {st['solve_ms_mean']:.1f} |"
            )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 multi-seed statistical planner benchmark")
    parser.add_argument("--seeds", type=int, default=10, help="Independent random seeds per scenario (default: 10)")
    parser.add_argument("--duration", type=float, default=10.0, help="Closed-loop duration in seconds (default: 10.0)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes (default: 6)")
    parser.add_argument("--json-out", default="outputs/phase3_statistical_report.json", help="Output JSON report path")
    args = parser.parse_args()

    report = run_suite(n_seeds=args.seeds, duration=args.duration, workers=args.workers)
    out_p = Path(args.json_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_markdown_report(report)
    print(f"Saved detailed report -> {out_p}")


if __name__ == "__main__":
    main()
