#!/usr/bin/env python3
"""Stage C 4-Way Synergy Ablation: Unimodal vs GMM-IGO x Open-Loop vs Coupled Stackelberg Game."""

from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from igo_demo.workbench import WorkbenchEngine

CONFIGS = [
    ("单峰 + 开环", 0, 0),
    ("三模态GMM + 开环", 1, 0),
    ("单峰 + 耦合博弈", 0, 1),
    ("三模态GMM + 耦合博弈", 1, 1),
]
PRESETS = [0, 33, 34, 35, 36]


def run_trial(pidx: int, gmm_m: int, game_m: int, duration: float = 3.5):
    eng = WorkbenchEngine(preset_index=pidx)
    eng.set_param("igo_terminal_mode", 2)
    eng.set_param("igo_gmm_mode", gmm_m)
    eng.set_param("igo_game_mode", game_m)
    steps = int(round(duration / 0.005))
    tv = 0.0
    prev_k = eng.rt["s"][5]
    v_sum = 0.0
    t0 = time.perf_counter()
    for _ in range(steps):
        eng.step_realtime_once()
        tv += abs(eng.rt["s"][5] - prev_k)
        prev_k = eng.rt["s"][5]
        v_sum += eng.rt["s"][2]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    lp = eng.ad_planner.get("lastPlan")
    gmm = ((lp["best"].get("channels") or {}).get("gmm")) if lp else None
    sw = gmm["switches"] if gmm else "-"
    return {
        "coll": eng.ad_obs_state["collisions"],
        "avoided": eng.ad_obs_state["avoided"],
        "avg_v": v_sum / max(1, steps),
        "steer_tv": tv,
        "switches": sw,
        "ms_per_rep": wall_ms / max(1, steps / 10.0),
    }


def main() -> None:
    print("# 4-Way Synergy Ablation (GMM-IGO x Coupled Stackelberg Game, Mode 2 Terminal, 3.5s)\n")
    print("| Preset | Config | Coll | Avoided | AvgV(m/s) | SteerTV | ModeSwitches | Solve(ms/rep) |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for pidx in PRESETS:
        for label, gmm_m, game_m in CONFIGS:
            r = run_trial(pidx, gmm_m, game_m, duration=3.5)
            print(
                f"| #{pidx:2d} | {label} | {r['coll']} | {r['avoided']} | "
                f"{r['avg_v']:.2f} | {r['steer_tv']:.4f} | {r['switches']} | {r['ms_per_rep']:.2f} |"
            )


if __name__ == "__main__":
    main()
