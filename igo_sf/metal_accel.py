"""Native Apple Silicon Metal GPU batch rollout accelerator (zero third-party Python deps)."""

import ctypes
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Sequence

from .coupled_game import belief_weights_from_obs
from .specs import AD_RIGHT_TURN_DIV_L

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "_metal_rollout.m"
_LIB_PATH = _DIR / "libmetal_rollout.dylib"

_ROAD_TYPE_MAP = {
    "straight": 0,
    "const_curve": 1,
    "s_curve": 2,
    "right_angle": 3,
    "nav_turn": 4,
}
_REASON_MAP = {
    0: "", 1: "STATE", 2: "KAPPA", 3: "AY", 4: "OBB", 5: "CURB",
    6: "TURN_LANE", 7: "SOLID", 8: "LANE", 9: "STALL", 10: "HORIZON",
}


class MetalParams(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_float * 6),
        ("w0", ctypes.c_float),
        ("b0", ctypes.c_float * 2),
        ("lf0", ctypes.c_float),
        ("v_cruise", ctypes.c_float), ("ay_max", ctypes.c_float), ("eps", ctypes.c_float),
        ("c4_sat", ctypes.c_float), ("c5_slew", ctypes.c_float), ("lam", ctypes.c_float),
        ("a_min", ctypes.c_float), ("j_brk", ctypes.c_float), ("j_max", ctypes.c_float),
        ("k_lim", ctypes.c_float), ("ay_drift", ctypes.c_float),
        ("tau", ctypes.c_float), ("gain_sc", ctypes.c_float), ("act_bias", ctypes.c_float), ("tc_ms", ctypes.c_float),
        ("hard", ctypes.c_float), ("obs_span", ctypes.c_float), ("curb_span", ctypes.c_float), ("delay", ctypes.c_float),
        ("end_s", ctypes.c_float), ("last_vis_s", ctypes.c_float),
        ("t_pre_use", ctypes.c_float),
        ("term_tail_sec", ctypes.c_float), ("term_beta", ctypes.c_float), ("fixed_t_plan", ctypes.c_float),
        ("approach", ctypes.c_int32), ("robust", ctypes.c_int32),
        ("term_mode", ctypes.c_int32), ("horizon_mode", ctypes.c_int32),
        ("k0", ctypes.c_int32), ("M", ctypes.c_int32),
        ("rg_s0", ctypes.c_float), ("rg_gds", ctypes.c_float), ("rg_n", ctypes.c_int32),
        ("is_straight", ctypes.c_int32), ("road_type_id", ctypes.c_int32), ("n_road_pts", ctypes.c_int32),
        ("k_amp", ctypes.c_float), ("road_s_min", ctypes.c_float), ("road_ds", ctypes.c_float),
        ("n_obs", ctypes.c_int32), ("n_batch", ctypes.c_int32), ("traj_stride", ctypes.c_int32), ("game_mode", ctypes.c_int32),
    ]


class MetalObs(ctypes.Structure):
    _fields_ = [
        ("wx", ctypes.c_float), ("wy", ctypes.c_float),
        ("bx", ctypes.c_float), ("by", ctypes.c_float),
        ("len", ctypes.c_float), ("wid", ctypes.c_float),
        ("s", ctypes.c_float), ("l", ctypes.c_float),
        ("vx", ctypes.c_float), ("vy", ctypes.c_float),
        ("target_l", ctypes.c_float), ("v_des", ctypes.c_float),
        ("origin_l", ctypes.c_float), ("w_yield", ctypes.c_float),
        ("w_assert", ctypes.c_float), ("is_cut_in", ctypes.c_int32),
    ]


class MetalOut(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_int32), ("reason_code", ctypes.c_int32),
        ("n_steps", ctypes.c_int32), ("n_traj", ctypes.c_int32),
        ("mg", ctypes.c_float), ("mc", ctypes.c_float), ("peak", ctypes.c_float),
        ("tv", ctypes.c_float), ("lat_travel", ctypes.c_float),
        ("elapsed", ctypes.c_float), ("hard_loss", ctypes.c_float),
        ("x_end", ctypes.c_float * 6),
        ("first_limit", ctypes.c_float), ("has_first", ctypes.c_int32),
        ("t_obstacle", ctypes.c_float), ("t_edge", ctypes.c_float),
        ("t_l2_clear", ctypes.c_float), ("t_ay_int", ctypes.c_float),
        ("t_rturn_int", ctypes.c_float), ("t_v_loss_int", ctypes.c_float), ("t_response", ctypes.c_float),
        ("term_cost", ctypes.c_float), ("term_j_tail", ctypes.c_float),
        ("term_v_res", ctypes.c_float), ("term_b_brake", ctypes.c_float),
        ("term_brake_safe", ctypes.c_int32),
        ("term_brake_mg", ctypes.c_float), ("term_tail_mg", ctypes.c_float),
        ("lyap_y1", ctypes.c_float), ("lyap_y2", ctypes.c_float), ("lyap_y3", ctypes.c_float),
        ("lyap_vlat", ctypes.c_float), ("lyap_vlon", ctypes.c_float),
        ("fail_s", ctypes.c_float), ("fail_t", ctypes.c_float), ("fail_l", ctypes.c_float),
        ("fail_v", ctypes.c_float), ("fail_e", ctypes.c_float), ("fail_k", ctypes.c_float),
        ("fail_mg", ctypes.c_float), ("fail_mc", ctypes.c_float), ("fail_ay", ctypes.c_float),
        ("has_fail", ctypes.c_int32),
        ("mg_s", ctypes.c_float), ("mg_t", ctypes.c_float), ("mg_l", ctypes.c_float), ("mg_v", ctypes.c_float),
        ("mc_s", ctypes.c_float), ("mc_t", ctypes.c_float), ("mc_l", ctypes.c_float), ("mc_v", ctypes.c_float),
        ("mc_side", ctypes.c_int32),
        ("ay_s", ctypes.c_float), ("ay_t", ctypes.c_float), ("ay_l", ctypes.c_float),
        ("ay_v", ctypes.c_float), ("ay_k", ctypes.c_float),
    ]


_LIB = None
_TRIED_LOAD = False
_TRAJ_STRIDE = 48
_ROAD_F32_CACHE: Dict[Any, Any] = {}


def _load_metal_lib():
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True
    try:
        if not _LIB_PATH.exists() or (_SRC.exists() and _SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime):
            if _SRC.exists():
                subprocess.run(
                    [
                        "clang", "-O3", "-fobjc-arc", "-shared", "-fPIC",
                        "-framework", "Metal", "-framework", "Foundation",
                        str(_SRC), "-o", str(_LIB_PATH), "-lm",
                    ],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
        if _LIB_PATH.exists():
            lib = ctypes.CDLL(str(_LIB_PATH))
            lib.metal_is_available.argtypes = []
            lib.metal_is_available.restype = ctypes.c_int
            lib.metal_device_name.argtypes = []
            lib.metal_device_name.restype = ctypes.c_char_p
            lib.metal_batch_rollout.argtypes = [
                ctypes.POINTER(MetalParams),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(MetalObs),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(MetalOut),
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.metal_batch_rollout.restype = ctypes.c_int
            _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def is_metal_available() -> bool:
    lib = _load_metal_lib()
    if lib is None:
        return False
    try:
        return bool(lib.metal_is_available())
    except Exception:
        return False


def get_metal_device_name() -> str:
    lib = _load_metal_lib()
    if lib is None:
        return "Unavailable"
    try:
        raw = lib.metal_device_name()
        return raw.decode("utf-8", errors="replace") if raw else "Unavailable"
    except Exception:
        return "Unavailable"


def can_use_metal_batch(env_base: Dict[str, Any]) -> bool:
    if not is_metal_available():
        return False
    if env_base.get("peer") or env_base.get("brake") or env_base.get("predictNoise") or env_base.get("pass") or env_base.get("certifiedStop"):
        return False
    if (env_base.get("p") or {}).get("turnAt"):
        return False
    return True


def run_metal_batch_rollout(
    solver: Any,
    initial: Dict[str, Any],
    env_base: Dict[str, Any],
    pols: Sequence[Dict[str, Any]],
    term_mode: int,
    risk_fn: Any,
) -> List[Dict[str, Any]]:
    """Run N fast-mode rollouts simultaneously on Apple Silicon Metal GPU."""
    n_batch = len(pols)
    if n_batch == 0:
        return []
    lib = _load_metal_lib()
    p = env_base["p"]
    m = env_base["m"]
    p0 = pols[0]
    M = int(p0["M"])
    rg = p0["rg"]

    road = solver.ad_road
    rt_type = solver.get_road_type()
    if term_mode >= 2 and not road._is_straight:
        t_tail = min(4.0, max(0.5, float(p.get("term_tail_sec", 2.0))))
        need_s = float(env_base["end"]) + max(35.0, (float(p["v_cruise"]) + 4.0) * t_tail + 30.0)
        if need_s > road.s_max - 5.0:
            road.ensure(rt_type, float(p.get("road_kappa", 0.0)), need_s + 20.0)

    is_str = 1 if road._is_straight else 0
    if is_str or road._n < 2:
        n_road = 0
        rx_ptr = ry_ptr = rth_ptr = rk_ptr = None
    else:
        ckey = (id(road), road.key, road._n)
        cached = _ROAD_F32_CACHE.get(ckey)
        if cached is None:
            ft = ctypes.c_float * road._n
            cached = (ft(*road._X), ft(*road._Y), ft(*road._th), ft(*road._k))
            if len(_ROAD_F32_CACHE) > 8:
                _ROAD_F32_CACHE.clear()
            _ROAD_F32_CACHE[ckey] = cached
        n_road = road._n
        rx_ptr, ry_ptr, rth_ptr, rk_ptr = cached

    can_pre = (not solver.preSteerDone) and initial["x"][2] < 0.45
    t_pre_val = 0.0 if not can_pre else (float(solver.livePreRem) if solver.livePreRem > 0.01 else -1.0)

    mp = MetalParams()
    for j in range(6):
        mp.x0[j] = float(initial["x"][j])
    mp.w0 = float(initial["w"])
    mp.b0[0] = float(initial["b"][0])
    mp.b0[1] = float(initial["b"][1])
    mp.lf0 = float(initial["lf"])
    mp.v_cruise = float(p["v_cruise"])
    mp.ay_max = float(p["ay_max"])
    mp.eps = float(p["eps"])
    mp.c4_sat = float(p["c4_sat"])
    mp.c5_slew = float(p["c5_slew"])
    mp.lam = float(p["lam"])
    mp.a_min = float(p.get("a_min", -8.5))
    mp.j_brk = float(p["j_brk"])
    mp.j_max = float(p["j_max"])
    mp.k_lim = float(env_base["kLim"])
    mp.ay_drift = float(p.get("ay_drift", 0.0))
    mp.tau = float(p.get("act_tau_ms", 0.0)) * 0.001
    mp.gain_sc = 1.0 + float(p.get("act_gain_err", 0.0)) / 100.0
    mp.act_bias = float(p.get("act_bias", 0.0))
    mp.tc_ms = float(p.get("tc_ms", 0.0))
    mp.hard = float(m["hard"])
    mp.obs_span = float(m["obsSpan"])
    mp.curb_span = float(m["curbSpan"])
    mp.delay = float(m["delay"])
    mp.end_s = float(env_base["end"])
    mp.last_vis_s = float(env_base["lastVisRefObsS"])
    mp.t_pre_use = t_pre_val
    mp.term_tail_sec = float(p.get("term_tail_sec", 2.0))
    mp.term_beta = float(p.get("term_beta", 0.10))
    mp.fixed_t_plan = float(p.get("term_plan_sec", 3.5))
    mp.approach = 1 if env_base.get("approach") else 0
    mp.robust = 1 if env_base.get("robust") else 0
    mp.term_mode = int(term_mode)
    mp.horizon_mode = int(round(float(p.get("igo_horizon_mode", 0))))
    mp.k0 = int(p0["k0"])
    mp.M = M
    mp.rg_s0 = float(rg["s0"])
    mp.rg_gds = float(rg["gDs"])
    mp.rg_n = int(rg["n"])
    mp.is_straight = is_str
    mp.road_type_id = _ROAD_TYPE_MAP.get(rt_type, 0)
    mp.n_road_pts = n_road
    mp.k_amp = float(p.get("road_kappa", 0.0))
    mp.road_s_min = float(road.s_min)
    mp.road_ds = float(road.ds)
    obs_list = env_base["obs"]
    mp.n_obs = len(obs_list)
    mp.n_batch = n_batch
    mp.traj_stride = _TRAJ_STRIDE
    mp.game_mode = 1 if int(round(float(p.get("igo_game_mode", 0)))) >= 1 else 0

    obs_arr = (MetalObs * max(1, len(obs_list)))()
    for idx, o in enumerate(obs_list):
        obs_arr[idx].wx = float(o["wx"])
        obs_arr[idx].wy = float(o["wy"])
        obs_arr[idx].bx = float(o["bx"])
        obs_arr[idx].by = float(o["by"])
        obs_arr[idx].len = float(o["len"])
        obs_arr[idx].wid = float(o["wid"])
        obs_arr[idx].s = float(o["s"])
        obs_arr[idx].l = float(o["l"])
        obs_arr[idx].vx = float(o.get("vx", 0.0))
        obs_arr[idx].vy = float(o.get("vy", 0.0))
        obs_arr[idx].target_l = float(o.get("targetL", o["l"]))
        obs_arr[idx].v_des = float(o.get("vDes", o.get("vx", 0.0)))
        obs_arr[idx].origin_l = float(o.get("originL", o["l"]))
        wy_o, wa_o = belief_weights_from_obs(o)
        obs_arr[idx].w_yield = wy_o
        obs_arr[idx].w_assert = wa_o
        obs_arr[idx].is_cut_in = 1 if str(o.get("dynMode", "static")) == "cut_in" else 0

    rg_buf = (ctypes.c_float * rg["n"])(*rg["vCap"])
    flat_l: List[float] = []
    flat_vk: List[float] = []
    flat_c: List[float] = []
    for pol in pols:
        flat_l.extend(pol["lArr"])
        flat_vk.extend(pol["vKnot"])
        flat_c.extend(pol["cArr"])

    bl_arr = (ctypes.c_float * (n_batch * M))(*flat_l)
    bvk_arr = (ctypes.c_float * (n_batch * M))(*flat_vk)
    bc_arr = (ctypes.c_float * (n_batch * 9))(*flat_c)
    out_arr = (MetalOut * n_batch)()
    traj_arr = (ctypes.c_float * (n_batch * _TRAJ_STRIDE * 4))()

    rc = lib.metal_batch_rollout(
        ctypes.byref(mp), rx_ptr, ry_ptr, rth_ptr, rk_ptr,
        obs_arr, rg_buf, bl_arr, bvk_arr, bc_arr, out_arr, traj_arr,
    )
    if rc != 0:
        raise RuntimeError(f"metal_batch_rollout failed with code {rc}")

    results: List[Dict[str, Any]] = []
    for i, pol in enumerate(pols):
        o = out_arr[i]
        env_i = {**env_base, "pol": pol, "brake": False}
        nt = max(1, int(o.n_traj))
        base_t = i * _TRAJ_STRIDE * 4
        X = [
            [float(traj_arr[base_t + j * 4]), float(traj_arr[base_t + j * 4 + 1]), float(traj_arr[base_t + j * 4 + 2]), 0.0, 0.0, 0.0]
            for j in range(nt)
        ]
        t_grid = [float(traj_arr[base_t + j * 4 + 3]) for j in range(nt)]
        X[-1] = [float(o.x_end[j]) for j in range(6)]
        t_grid[-1] = float(o.elapsed)

        rem_s = max(0.0, float(env_base["end"]) - float(o.x_end[0]))
        end_rt = max(0.0, (AD_RIGHT_TURN_DIV_L + 0.35) - float(o.x_end[1]))
        valid = bool(o.valid)
        reason = _REASON_MAP.get(int(o.reason_code), "")

        terms = {
            "response": float(o.t_response), "order": 0.0, "acceleration": 0.0, "deviation": 0.0,
            "obstacle": float(o.t_obstacle), "edge": float(o.t_edge),
            "uncertainty": 0.0, "pressure": 0.0, "noiseAccel": 0.0, "noiseJerk": 0.0, "followDrop": 0.0,
            "duration": 0.55 * float(o.elapsed), "speed": 2.4 * float(o.t_v_loss_int),
            "steering": 1.8 * float(o.tv), "lateral": 0.40 * float(o.lat_travel),
            "centering": 0.24 * float(o.t_l2_clear), "terminal": float(o.term_cost),
            "turnUse": 2.4 * float(o.t_rturn_int), "turnEnd": 1.8 * end_rt * end_rt,
            "ay": 0.35 * float(o.t_ay_int),
            "peak": ((3.0 if env_base.get("approach") else 0.0) + (8.0 if env_base.get("robust") else 0.0)) * ((float(o.peak) / float(p["ay_max"])) ** 2),
            "gapRisk": 4.5 * risk_fn(float(o.mg), float(m["obsSpan"]), float(p["v_cruise"]), 0.0, m),
            "curbRisk": 2.5 * risk_fn(float(o.mc), float(m["curbSpan"]), float(p["v_cruise"]), 0.0, m),
        }
        total_j = solver.eval_tracker.evaluate_terms(terms) + float(o.hard_loss) + (0.0 if valid else (1200.0 + 250.0 * rem_s))
        fail = None
        if o.has_fail:
            fail = {
                "reason": reason, "s": float(o.fail_s), "t": float(o.fail_t), "l": float(o.fail_l),
                "v": float(o.fail_v), "e": float(o.fail_e), "k": float(o.fail_k),
                "mg": float(o.fail_mg), "mc": float(o.fail_mc), "ay": float(o.fail_ay),
                "obsL": None, "obsS": None, "curbSide": int(o.mc_side),
            }
        term_diag = {
            "mode": term_mode,
            "terminalCost": round(float(o.term_cost), 4),
            "jTail": round(float(o.term_j_tail), 4),
            "vRes": round(float(o.term_v_res), 4),
            "bBrake": 0.0,
            "brakeSafe": bool(o.term_brake_safe),
            "brakeViolation": round(float(o.term_b_brake), 4),
            "brakeMinGap": round(float(o.term_brake_mg), 3) if math.isfinite(float(o.term_brake_mg)) else None,
            "tailMinGap": round(float(o.term_tail_mg), 3) if math.isfinite(float(o.term_tail_mg)) else None,
            "terminalTail": [], "tailTGrid": [], "brakeCertTraj": [],
            "lyap": {
                "v_res": float(o.term_v_res), "y1": float(o.lyap_y1), "y2": float(o.lyap_y2),
                "y3": float(o.lyap_y3), "v_lat": float(o.lyap_vlat), "v_lon": float(o.lyap_vlon),
            } if term_mode >= 2 else None,
        }
        results.append({
            "branchId": "IGO-μ", "valid": valid, "rejectReason": reason,
            "X": X, "U": [], "tGrid": t_grid, "minGap": float(o.mg), "curb": float(o.mc),
            "forecastLoss": 0.0, "interactionLoss": 0.0,
            "terms": terms, "laneTerms": {}, "terminalDiag": term_diag,
            "branchScore": total_j, "peak": float(o.peak), "tv": float(o.tv), "latTravel": float(o.lat_travel),
            "env": env_i, "first": {"limit": float(o.first_limit)} if o.has_first else None,
            "elapsed": float(o.elapsed),
            "diag": {
                "fail": fail,
                "minGap": {"val": float(o.mg), "s": float(o.mg_s), "t": float(o.mg_t), "l": float(o.mg_l), "v": float(o.mg_v), "obsL": None, "obsS": None},
                "minCurb": {"val": float(o.mc), "s": float(o.mc_s), "t": float(o.mc_t), "l": float(o.mc_l), "v": float(o.mc_v), "side": int(o.mc_side)},
                "peakAy": {"val": float(o.peak), "s": float(o.ay_s), "t": float(o.ay_t), "l": float(o.ay_l), "v": float(o.ay_v), "k": float(o.ay_k)},
            },
        })
    return results
