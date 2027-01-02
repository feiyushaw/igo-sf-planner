"""Optional native C accelerator for IGO-SF rollout (fast + exact RK4 + 12-core GCD batch)."""

import ctypes
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

from .coupled_game import belief_weights_from_obs
from .specs import AD_RIGHT_TURN_DIV_L, SAMPLE_SPEC

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "_fast_rollout.c"
_LIB_PATH = _DIR / ("libfast_rollout.dylib" if sys.platform == "darwin" else "libfast_rollout.so")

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


class RoadC(ctypes.Structure):
    _fields_ = [
        ("is_straight", ctypes.c_int),
        ("road_type_id", ctypes.c_int),
        ("k_amp", ctypes.c_double),
        ("turn_at", ctypes.c_double),
        ("s_min", ctypes.c_double),
        ("ds", ctypes.c_double),
        ("n_pts", ctypes.c_int),
        ("X", ctypes.POINTER(ctypes.c_double)),
        ("Y", ctypes.POINTER(ctypes.c_double)),
        ("th", ctypes.POINTER(ctypes.c_double)),
        ("k", ctypes.POINTER(ctypes.c_double)),
    ]


class ObsC(ctypes.Structure):
    _fields_ = [
        ("wx", ctypes.c_double), ("wy", ctypes.c_double),
        ("bx", ctypes.c_double), ("by", ctypes.c_double),
        ("len", ctypes.c_double), ("wid", ctypes.c_double),
        ("s", ctypes.c_double), ("l", ctypes.c_double),
        ("vx", ctypes.c_double), ("vy", ctypes.c_double), ("target_l", ctypes.c_double),
        ("v_des", ctypes.c_double), ("origin_l", ctypes.c_double), ("politeness", ctypes.c_double),
        ("w_yield", ctypes.c_double), ("w_assert", ctypes.c_double),
        ("is_cut_in", ctypes.c_int),
    ]


class PeerC(ctypes.Structure):
    _fields_ = [
        ("peer_mode", ctypes.c_int),
        ("first", ctypes.c_int),
        ("straight", ctypes.c_int),
        ("own", ctypes.c_double),
        ("belief_mean", ctypes.c_double),
        ("cruise", ctypes.c_double),
        ("move", ctypes.c_double),
        ("lane", ctypes.c_double),
        ("other_lane", ctypes.c_double),
        ("headway", ctypes.c_double),
        ("self_l", ctypes.c_double),
        ("peer_step", ctypes.c_int),
        ("has_stop_demo", ctypes.c_int),
        ("stop_demo", ctypes.c_double),
        ("has_prev_limit", ctypes.c_int),
        ("prev_limit", ctypes.c_double),
        ("has_rec_cap", ctypes.c_int),
        ("rec_cap", ctypes.c_double),
        ("y", ctypes.c_double * 5),
        ("weights", ctypes.c_double * 6),
        ("has_plan", ctypes.c_int),
        ("age", ctypes.c_double),
        ("s0", ctypes.c_double), ("l0", ctypes.c_double), ("v0", ctypes.c_double), ("e0", ctypes.c_double),
        ("n_plan", ctypes.c_int),
        ("plan_t", ctypes.POINTER(ctypes.c_double)),
        ("plan_s", ctypes.POINTER(ctypes.c_double)),
        ("plan_l", ctypes.POINTER(ctypes.c_double)),
        ("plan_v", ctypes.POINTER(ctypes.c_double)),
        ("plan_e", ctypes.POINTER(ctypes.c_double)),
    ]


class PolicyC(ctypes.Structure):
    _fields_ = [
        ("k0", ctypes.c_int),
        ("M", ctypes.c_int),
        ("l_arr", ctypes.POINTER(ctypes.c_double)),
        ("v_knot", ctypes.POINTER(ctypes.c_double)),
        ("rg_s0", ctypes.c_double),
        ("rg_gds", ctypes.c_double),
        ("rg_n", ctypes.c_int),
        ("rg_vcap", ctypes.POINTER(ctypes.c_double)),
        ("c", ctypes.c_double * 9),
    ]


class RolloutParamsC(ctypes.Structure):
    _fields_ = [
        ("v_cruise", ctypes.c_double), ("ay_max", ctypes.c_double), ("eps", ctypes.c_double),
        ("c4_sat", ctypes.c_double), ("c5_slew", ctypes.c_double), ("lam", ctypes.c_double),
        ("a_min", ctypes.c_double), ("j_brk", ctypes.c_double), ("j_max", ctypes.c_double),
        ("k_lim", ctypes.c_double), ("k_veh", ctypes.c_double), ("ay_drift", ctypes.c_double),
        ("tau", ctypes.c_double), ("act_delay", ctypes.c_double), ("gain_sc", ctypes.c_double),
        ("act_bias", ctypes.c_double), ("tc_ms", ctypes.c_double),
        ("hard", ctypes.c_double), ("obs_span", ctypes.c_double), ("curb_span", ctypes.c_double),
        ("delay", ctypes.c_double),
        ("end_s", ctypes.c_double), ("last_vis_s", ctypes.c_double),
        ("nav_s", ctypes.c_double), ("nav_gap", ctypes.c_double),
        ("nav_right", ctypes.c_int), ("approach", ctypes.c_int), ("robust", ctypes.c_int),
        ("t_pre_use", ctypes.c_double),
        ("term_mode", ctypes.c_int), ("term_tail_sec", ctypes.c_double), ("term_beta", ctypes.c_double),
        ("fast_mode", ctypes.c_int),
        ("horizon_mode", ctypes.c_int),
        ("fixed_t_plan", ctypes.c_double),
        ("game_mode", ctypes.c_int),
    ]


class RolloutOutC(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_int), ("reason_code", ctypes.c_int), ("n_steps", ctypes.c_int),
        ("mg", ctypes.c_double), ("mc", ctypes.c_double), ("peak", ctypes.c_double),
        ("tv", ctypes.c_double), ("lat_travel", ctypes.c_double), ("elapsed", ctypes.c_double),
        ("interaction_loss", ctypes.c_double), ("hard_loss", ctypes.c_double),
        ("x_end", ctypes.c_double * 6),
        ("w_end", ctypes.c_double), ("b_end", ctypes.c_double * 2), ("lf_end", ctypes.c_double),
        ("first_limit", ctypes.c_double), ("has_first", ctypes.c_int),
        ("t_response", ctypes.c_double), ("t_order", ctypes.c_double),
        ("t_acceleration", ctypes.c_double), ("t_deviation", ctypes.c_double),
        ("t_obstacle", ctypes.c_double), ("t_edge", ctypes.c_double), ("t_follow_drop", ctypes.c_double),
        ("t_l2_clear", ctypes.c_double), ("t_ay_int", ctypes.c_double),
        ("t_rturn_int", ctypes.c_double), ("t_v_loss_int", ctypes.c_double),
        ("fail_s", ctypes.c_double), ("fail_t", ctypes.c_double), ("fail_l", ctypes.c_double),
        ("fail_v", ctypes.c_double), ("fail_e", ctypes.c_double), ("fail_k", ctypes.c_double),
        ("fail_mg", ctypes.c_double), ("fail_mc", ctypes.c_double), ("fail_ay", ctypes.c_double),
        ("fail_obs_l", ctypes.c_double), ("fail_obs_s", ctypes.c_double),
        ("fail_has_obs", ctypes.c_int), ("fail_curb_side", ctypes.c_int), ("has_fail", ctypes.c_int),
        ("mg_s", ctypes.c_double), ("mg_t", ctypes.c_double), ("mg_l", ctypes.c_double),
        ("mg_v", ctypes.c_double), ("mg_obs_l", ctypes.c_double), ("mg_obs_s", ctypes.c_double),
        ("mg_has_obs", ctypes.c_int),
        ("mc_s", ctypes.c_double), ("mc_t", ctypes.c_double), ("mc_l", ctypes.c_double),
        ("mc_v", ctypes.c_double), ("mc_side", ctypes.c_int),
        ("ay_s", ctypes.c_double), ("ay_t", ctypes.c_double), ("ay_l", ctypes.c_double),
        ("ay_v", ctypes.c_double), ("ay_k", ctypes.c_double),
        ("term_cost", ctypes.c_double), ("term_j_tail", ctypes.c_double),
        ("term_v_res", ctypes.c_double), ("term_b_brake", ctypes.c_double),
        ("term_brake_safe", ctypes.c_int),
        ("term_brake_mg", ctypes.c_double), ("term_tail_mg", ctypes.c_double),
        ("lyap_y1", ctypes.c_double), ("lyap_y2", ctypes.c_double), ("lyap_y3", ctypes.c_double),
        ("lyap_vlat", ctypes.c_double), ("lyap_vlon", ctypes.c_double),
        ("n_tail", ctypes.c_int), ("n_brake", ctypes.c_int),
    ]


_LIB = None
_TRIED_LOAD = False

# Reusable output buffers for single rollout (fast + exact)
_MAX_EX_PTS = 1201
_MAX_FAST_PTS = 321
_MAX_TAIL_PTS = 120
_MAX_BRK_PTS = 400
_BUF_X = (ctypes.c_double * (_MAX_EX_PTS * 6))()
_BUF_U = (ctypes.c_double * (_MAX_EX_PTS * 2))()
_BUF_T = (ctypes.c_double * _MAX_EX_PTS)()
_BUF_TAIL_X = (ctypes.c_double * (_MAX_TAIL_PTS * 6))()
_BUF_TAIL_T = (ctypes.c_double * _MAX_TAIL_PTS)()
_BUF_BRK_X = (ctypes.c_double * (_MAX_BRK_PTS * 3))()
_K_VEH = SAMPLE_SPEC.k_vehicle

# Reusable dynamic batch buffers (resized on demand)
_BATCH_CAP = 0
_BATCH_X = None
_BATCH_U = None
_BATCH_T = None
_BATCH_OUT = None

# Cached ctypes road arrays (keyed by road cache identity + key + n)
_ROAD_ARRAY_CACHE: Dict[Any, Any] = {}


def _load_lib():
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True
    try:
        if not _LIB_PATH.exists() or (_SRC.exists() and _SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime):
            compiler = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
            if _SRC.exists() and compiler:
                subprocess.run(
                    [compiler, "-O3", "-shared", "-fPIC", str(_SRC), "-o", str(_LIB_PATH), "-lm"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
        if _LIB_PATH.exists():
            lib = ctypes.CDLL(str(_LIB_PATH))
            lib.rollout_c.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                ctypes.POINTER(RolloutParamsC), ctypes.POINTER(RoadC),
                ctypes.POINTER(ObsC), ctypes.c_int,
                ctypes.POINTER(PeerC), ctypes.POINTER(PolicyC),
                ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                ctypes.POINTER(RolloutOutC),
            ]
            lib.rollout_c.restype = None

            lib.batch_rollout_c.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                ctypes.POINTER(RolloutParamsC), ctypes.POINTER(RoadC),
                ctypes.POINTER(ObsC), ctypes.c_int,
                ctypes.POINTER(PeerC),
                ctypes.c_int, ctypes.c_int,
                ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(RolloutOutC),
            ]
            lib.batch_rollout_c.restype = None
            _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def is_native_available() -> bool:
    return _load_lib() is not None


def _ensure_batch_buffers(n_batch: int):
    global _BATCH_CAP, _BATCH_X, _BATCH_U, _BATCH_T, _BATCH_OUT
    if n_batch <= _BATCH_CAP:
        return
    cap = max(64, n_batch)
    _BATCH_CAP = cap
    _BATCH_X = (ctypes.c_double * (cap * _MAX_FAST_PTS * 6))()
    _BATCH_U = (ctypes.c_double * (cap * _MAX_FAST_PTS * 2))()
    _BATCH_T = (ctypes.c_double * (cap * _MAX_FAST_PTS))()
    _BATCH_OUT = (RolloutOutC * cap)()


def _ensure_road_for_terminal(solver: Any, env: Dict[str, Any], term_mode: int) -> None:
    if term_mode < 2 or solver.ad_road._is_straight:
        return
    p = env["p"]
    t_tail = min(4.0, max(0.5, float(p.get("term_tail_sec", 2.0))))
    v_c = max(1.0, float(p.get("v_cruise", 10.0)))
    need_s = float(env["end"]) + max(35.0, (v_c + 4.0) * t_tail + 30.0)
    if need_s > solver.ad_road.s_max - 5.0:
        solver.ad_road.ensure(solver.get_road_type(), float(p.get("road_kappa", 0.0)), need_s + 20.0)


def _get_road_c(road: Any, road_type: str, k_amp: float, turn_at: float) -> RoadC:
    rd = RoadC()
    rd.is_straight = 1 if (road._is_straight and not turn_at) else 0
    rd.road_type_id = _ROAD_TYPE_MAP.get(road_type, 0)
    rd.k_amp = float(k_amp)
    rd.turn_at = float(turn_at)
    rd.s_min = float(road.s_min)
    rd.ds = float(road.ds)
    if rd.is_straight or road._n < 2:
        rd.n_pts = 0
        return rd
    ckey = (id(road), road.key, road._n)
    cached = _ROAD_ARRAY_CACHE.get(ckey)
    if cached is None:
        arr_t = ctypes.c_double * road._n
        cached = (arr_t(*road._X), arr_t(*road._Y), arr_t(*road._th), arr_t(*road._k))
        if len(_ROAD_ARRAY_CACHE) > 8:
            _ROAD_ARRAY_CACHE.clear()
        _ROAD_ARRAY_CACHE[ckey] = cached
    rd.n_pts = road._n
    rd.X, rd.Y, rd.th, rd.k = cached
    return rd


def can_use_native_rollout(env: Dict[str, Any], fast_mode: bool = True) -> bool:
    if _load_lib() is None:
        return False
    if env.get("brake") or env.get("predictNoise") or env.get("pass") or env.get("certifiedStop"):
        return False
    pol = env.get("pol")
    if pol is not None:
        if pol.get("gates") or pol.get("exitCorridors") or pol.get("routeSeq") or pol.get("stopLine") or pol.get("bend") is not None:
            return False
    if (env.get("p") or {}).get("turnAt"):
        return False
    return True


def can_use_native_fast_rollout(env: Dict[str, Any], fast_mode: bool) -> bool:
    return can_use_native_rollout(env, fast_mode)


def _pack_common_c(
    solver: Any,
    initial: Dict[str, Any],
    env: Dict[str, Any],
    term_mode: int,
    fast_mode: bool,
    t_pre_use: float,
):
    p = env["p"]
    m = env["m"]
    peer = env.get("peer")

    _ensure_road_for_terminal(solver, env, term_mode)

    x0_arr = (ctypes.c_double * 6)(*[float(v) for v in initial["x"]])
    b0_arr = (ctypes.c_double * 2)(float(initial["b"][0]), float(initial["b"][1]))

    horizon_mode = int(round(float(p.get("igo_horizon_mode", 0))))
    fixed_t_plan = float(p.get("term_plan_sec", 3.5))

    rp = RolloutParamsC(
        v_cruise=float(p["v_cruise"]),
        ay_max=float(p["ay_max"]),
        eps=float(p["eps"]),
        c4_sat=float(p["c4_sat"]),
        c5_slew=float(p["c5_slew"]),
        lam=float(p["lam"]),
        a_min=float(p.get("a_min", -8.5)),
        j_brk=float(p["j_brk"]),
        j_max=float(p["j_max"]),
        k_lim=float(env["kLim"]),
        k_veh=_K_VEH,
        ay_drift=float(p.get("ay_drift", 0.0)),
        tau=float(p.get("act_tau_ms", 0.0)) * 0.001,
        act_delay=float(p.get("act_delay_ms", 0.0)) * 0.001,
        gain_sc=1.0 + float(p.get("act_gain_err", 0.0)) / 100.0,
        act_bias=float(p.get("act_bias", 0.0)),
        tc_ms=float(p.get("tc_ms", 0.0)),
        hard=float(m["hard"]),
        obs_span=float(m["obsSpan"]),
        curb_span=float(m["curbSpan"]),
        delay=float(m["delay"]),
        end_s=float(env["end"]),
        last_vis_s=float(env["lastVisRefObsS"]),
        nav_s=float(p.get("nav_s", 0.0)),
        nav_gap=float(p.get("nav_gap", 160.0)),
        nav_right=1 if p.get("nav_right") else 0,
        approach=1 if env.get("approach") else 0,
        robust=1 if env.get("robust") else 0,
        t_pre_use=float(t_pre_use),
        term_mode=int(term_mode),
        term_tail_sec=float(p.get("term_tail_sec", 2.0)),
        term_beta=float(p.get("term_beta", 0.10)),
        fast_mode=1 if fast_mode else 0,
        horizon_mode=horizon_mode,
        fixed_t_plan=fixed_t_plan,
        game_mode=1 if int(round(float(p.get("igo_game_mode", 0)))) >= 1 else 0,
    )

    rt_type = solver.get_road_type()
    rd = _get_road_c(solver.ad_road, rt_type, float(p.get("road_kappa", 0.0)), 0.0)

    obs_list = env["obs"]
    n_obs = len(obs_list)
    obs_arr = (ObsC * max(1, n_obs))()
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
        obs_arr[idx].politeness = float(o.get("politeness", 0.45))
        wy_o, wa_o = belief_weights_from_obs(o)
        obs_arr[idx].w_yield = wy_o
        obs_arr[idx].w_assert = wa_o
        obs_arr[idx].is_cut_in = 1 if str(o.get("dynMode", "static")) == "cut_in" else 0

    pc = PeerC()
    peer_bufs: List[Any] = []
    if peer:
        pc.first = 1 if peer.get("first") else 0
        pc.straight = 1 if peer.get("straight") else 0
        pc.own = float(peer.get("own", 0.5))
        pc.belief_mean = float((peer.get("belief") or {}).get("mean", 0.5))
        pc.cruise = float(peer.get("cruise", p["v_cruise"]))
        pc.move = float(peer.get("move", 1.0))
        pc.lane = float(peer.get("lane", 0.0))
        pc.other_lane = float(peer.get("otherLane", 0.0))
        pc.headway = float(peer.get("headway", 0.8))
        pself = peer.get("self")
        pc.self_l = float(pself[1]) if pself else 0.0
        pc.peer_step = int(peer.get("step", 0))
        if peer.get("stopDemo") is not None:
            pc.has_stop_demo = 1
            pc.stop_demo = float(peer["stopDemo"])
        if peer.get("previousLimit") is not None:
            pc.has_prev_limit = 1
            pc.prev_limit = float(peer["previousLimit"])
        if peer.get("recoveryCap") is not None:
            pc.has_rec_cap = 1
            pc.rec_cap = float(peer["recoveryCap"])

        if peer.get("weights"):
            pc.peer_mode = 2
            for j in range(5):
                pc.y[j] = float(peer["y"][j])
            for j in range(6):
                pc.weights[j] = float(peer["weights"][j])
        else:
            pc.peer_mode = 1
            ppath = peer.get("path")
            if ppath:
                np = len(ppath)
                pc.has_plan = 1
                pc.age = 0.0
                pc.n_plan = np
                bt = (ctypes.c_double * np)(*[0.05 * j for j in range(np)])
                bs = (ctypes.c_double * np)(*[float(ppath[j]["s"]) for j in range(np)])
                bl = (ctypes.c_double * np)(*[float(ppath[j]["l"]) for j in range(np)])
                bv = (ctypes.c_double * np)(*[float(ppath[j]["v"]) for j in range(np)])
                be = (ctypes.c_double * np)(*[float(ppath[j]["e"]) for j in range(np)])
                peer_bufs.extend([bt, bs, bl, bv, be])
                pc.plan_t, pc.plan_s, pc.plan_l, pc.plan_v, pc.plan_e = bt, bs, bl, bv, be
            else:
                pc.has_plan = 0
                pc.s0 = float(peer.get("s0", 0.0))
                pc.l0 = float(peer.get("l0", 0.0))
                pc.v0 = float(peer.get("v0", 0.0))
                pc.e0 = float(peer.get("e0", 0.0))

    return x0_arr, b0_arr, rp, rd, obs_arr, n_obs, pc, peer_bufs


def _unpack_rollout_result(
    solver: Any,
    env: Dict[str, Any],
    term_mode: int,
    risk_fn: Any,
    out: RolloutOutC,
    buf_X: Any,
    buf_U: Any,
    buf_T: Any,
    pt_offset: int,
    tail_X: Any = None,
    tail_T: Any = None,
    brk_X: Any = None,
) -> Dict[str, Any]:
    p = env["p"]
    m = env["m"]
    n_st = out.n_steps
    x_off = pt_offset * 6
    u_off = pt_offset * 2
    X = [[buf_X[x_off + i * 6 + j] for j in range(6)] for i in range(n_st)]
    U = [[buf_U[u_off + i * 2], buf_U[u_off + i * 2 + 1]] for i in range(max(0, n_st - 1))]
    t_grid = [buf_T[pt_offset + i] for i in range(n_st)]
    x_end = X[-1]
    rem_s = max(0.0, env["end"] - x_end[0])
    end_rt = max(0.0, (AD_RIGHT_TURN_DIV_L + 0.35) - x_end[1])
    valid = bool(out.valid)
    reason = _REASON_MAP.get(out.reason_code, "")

    terms = {
        "response": out.t_response, "order": out.t_order, "acceleration": out.t_acceleration,
        "deviation": out.t_deviation, "obstacle": out.t_obstacle, "edge": out.t_edge,
        "uncertainty": 0.0, "pressure": 0.0, "noiseAccel": 0.0, "noiseJerk": 0.0,
        "followDrop": out.t_follow_drop,
        "duration": 0.55 * out.elapsed, "speed": 2.4 * out.t_v_loss_int, "steering": 1.8 * out.tv,
        "lateral": 0.40 * out.lat_travel, "centering": 0.24 * out.t_l2_clear,
        "terminal": out.term_cost, "turnUse": 2.4 * out.t_rturn_int,
        "turnEnd": 1.8 * end_rt * end_rt, "ay": 0.35 * out.t_ay_int,
        "peak": ((3.0 if env.get("approach") else 0.0) + (8.0 if env.get("robust") else 0.0)) * ((out.peak / p["ay_max"]) ** 2),
        "gapRisk": 4.5 * risk_fn(out.mg, m["obsSpan"], p["v_cruise"], 0.0, m),
        "curbRisk": 2.5 * risk_fn(out.mc, m["curbSpan"], p["v_cruise"], 0.0, m),
    }
    total_j = solver.eval_tracker.evaluate_terms(terms) + out.hard_loss + (0.0 if valid else (1200.0 + 250.0 * rem_s))

    fail = None
    if out.has_fail:
        fail = {
            "reason": reason, "s": out.fail_s, "t": out.fail_t, "l": out.fail_l,
            "v": out.fail_v, "e": out.fail_e, "k": out.fail_k,
            "mg": out.fail_mg, "mc": out.fail_mc, "ay": out.fail_ay,
            "obsL": out.fail_obs_l if out.fail_has_obs else None,
            "obsS": out.fail_obs_s if out.fail_has_obs else None,
            "curbSide": out.fail_curb_side,
        }

    term_tail: List[List[float]] = []
    tail_t_grid: List[float] = []
    brake_cert: List[List[float]] = []
    if tail_X is not None and out.n_tail > 0:
        for i in range(out.n_tail):
            base = i * 6
            term_tail.append([
                round(tail_X[base], 3), round(tail_X[base + 1], 3),
                round(tail_X[base + 2], 3), round(tail_X[base + 3], 3),
                round(tail_X[base + 4], 4), round(tail_X[base + 5], 4),
            ])
            tail_t_grid.append(round(tail_T[i], 4))
    if brk_X is not None and out.n_brake > 0:
        for i in range(out.n_brake):
            base = i * 3
            brake_cert.append([round(brk_X[base], 3), round(brk_X[base + 1], 3), round(brk_X[base + 2], 3)])

    term_diag = {
        "mode": term_mode,
        "terminalCost": round(out.term_cost, 4),
        "jTail": round(out.term_j_tail, 4),
        "vRes": round(out.term_v_res, 4),
        "bBrake": 0.0,
        "brakeSafe": bool(out.term_brake_safe),
        "brakeViolation": round(out.term_b_brake, 4),
        "brakeMinGap": round(out.term_brake_mg, 3) if math.isfinite(out.term_brake_mg) else None,
        "tailMinGap": round(out.term_tail_mg, 3) if math.isfinite(out.term_tail_mg) else None,
        "terminalTail": term_tail,
        "tailTGrid": tail_t_grid,
        "brakeCertTraj": brake_cert,
        "lyap": {
            "v_res": out.term_v_res, "y1": out.lyap_y1, "y2": out.lyap_y2, "y3": out.lyap_y3,
            "v_lat": out.lyap_vlat, "v_lon": out.lyap_vlon,
        } if term_mode >= 2 else None,
    }
    return {
        "branchId": "IGO-μ", "valid": valid, "rejectReason": reason,
        "X": X, "U": U, "tGrid": t_grid, "minGap": out.mg, "curb": out.mc,
        "forecastLoss": 0.0, "interactionLoss": out.interaction_loss,
        "terms": terms, "laneTerms": {}, "terminalDiag": term_diag,
        "branchScore": total_j, "peak": out.peak, "tv": out.tv, "latTravel": out.lat_travel,
        "env": env, "first": {"limit": out.first_limit} if out.has_first else None,
        "elapsed": out.elapsed,
        "diag": {
            "fail": fail,
            "minGap": {"val": out.mg, "s": out.mg_s, "t": out.mg_t, "l": out.mg_l, "v": out.mg_v,
                       "obsL": out.mg_obs_l if out.mg_has_obs else None, "obsS": out.mg_obs_s if out.mg_has_obs else None},
            "minCurb": {"val": out.mc, "s": out.mc_s, "t": out.mc_t, "l": out.mc_l, "v": out.mc_v, "side": out.mc_side},
            "peakAy": {"val": out.peak, "s": out.ay_s, "t": out.ay_t, "l": out.ay_l, "v": out.ay_v, "k": out.ay_k},
        },
    }


def run_native_rollout(
    solver: Any,
    initial: Dict[str, Any],
    env: Dict[str, Any],
    term_mode: int,
    risk_fn: Any,
    fast_mode: bool = True,
) -> Dict[str, Any]:
    lib = _load_lib()
    pol = env["pol"]
    peer = env.get("peer")

    t_pre_use = (
        solver.livePreRem
        if solver.livePreRem > 0.01
        else pol.get("tPreSteer", 0.0)
    ) if ((not (peer and peer.get("straight"))) and not solver.preSteerDone and initial["x"][2] < 0.45) else 0.0

    x0_arr, b0_arr, rp, rd, obs_arr, n_obs, pc, _peer_bufs = _pack_common_c(
        solver, initial, env, term_mode, fast_mode, t_pre_use
    )

    M = pol["M"]
    rg = pol["rg"]
    l_buf = (ctypes.c_double * M)(*pol["lArr"])
    v_buf = (ctypes.c_double * M)(*pol["vKnot"])
    rg_buf = (ctypes.c_double * rg["n"])(*rg["vCap"])
    pol_c = PolicyC(
        k0=int(pol["k0"]), M=int(M),
        l_arr=l_buf, v_knot=v_buf,
        rg_s0=float(rg["s0"]), rg_gds=float(rg["gDs"]), rg_n=int(rg["n"]), rg_vcap=rg_buf,
    )
    for d in range(9):
        pol_c.c[d] = float(pol["cArr"][d])

    out = RolloutOutC()
    max_pts = _MAX_FAST_PTS if fast_mode else _MAX_EX_PTS
    tail_x_ptr = None if fast_mode else _BUF_TAIL_X
    tail_t_ptr = None if fast_mode else _BUF_TAIL_T
    brk_x_ptr = None if fast_mode else _BUF_BRK_X
    lib.rollout_c(
        x0_arr, float(initial["w"]), b0_arr, float(initial["lf"]),
        ctypes.byref(rp), ctypes.byref(rd), obs_arr, n_obs,
        ctypes.byref(pc), ctypes.byref(pol_c),
        _BUF_X, max_pts, _BUF_U, _BUF_T,
        tail_x_ptr, tail_t_ptr, 0 if fast_mode else _MAX_TAIL_PTS,
        brk_x_ptr, 0 if fast_mode else _MAX_BRK_PTS,
        ctypes.byref(out),
    )

    return _unpack_rollout_result(
        solver, env, term_mode, risk_fn, out,
        _BUF_X, _BUF_U, _BUF_T, 0,
        tail_X=None if fast_mode else _BUF_TAIL_X,
        tail_T=None if fast_mode else _BUF_TAIL_T,
        brk_X=None if fast_mode else _BUF_BRK_X,
    )


def run_native_fast_rollout(
    solver: Any,
    initial: Dict[str, Any],
    env: Dict[str, Any],
    term_mode: int,
    risk_fn: Any,
) -> Dict[str, Any]:
    return run_native_rollout(solver, initial, env, term_mode, risk_fn, fast_mode=True)


def run_native_batch_rollout(
    solver: Any,
    initial: Dict[str, Any],
    env_base: Dict[str, Any],
    pols: Sequence[Dict[str, Any]],
    term_mode: int,
    risk_fn: Any,
) -> List[Dict[str, Any]]:
    """Evaluate a batch of fast-mode policies in 1 C call across all CPU cores (GCD)."""
    n_batch = len(pols)
    if n_batch == 0:
        return []
    lib = _load_lib()
    peer = env_base.get("peer")
    can_pre = (not (peer and peer.get("straight"))) and not solver.preSteerDone and initial["x"][2] < 0.45
    if not can_pre:
        t_pre_sentinel = 0.0
    elif solver.livePreRem > 0.01:
        t_pre_sentinel = float(solver.livePreRem)
    else:
        t_pre_sentinel = -1.0  # tells C worker to use pol.c[7] (tPreSteer)

    x0_arr, b0_arr, rp, rd, obs_arr, n_obs, pc, _peer_bufs = _pack_common_c(
        solver, initial, env_base, term_mode, True, t_pre_sentinel
    )

    p0 = pols[0]
    k0 = int(p0["k0"])
    M = int(p0["M"])
    rg = p0["rg"]
    rg_buf = (ctypes.c_double * rg["n"])(*rg["vCap"])

    flat_l: List[float] = []
    flat_vk: List[float] = []
    flat_c: List[float] = []
    for pol in pols:
        flat_l.extend(pol["lArr"])
        flat_vk.extend(pol["vKnot"])
        flat_c.extend(pol["cArr"])

    bl_arr = (ctypes.c_double * (n_batch * M))(*flat_l)
    bvk_arr = (ctypes.c_double * (n_batch * M))(*flat_vk)
    bc_arr = (ctypes.c_double * (n_batch * 9))(*flat_c)

    _ensure_batch_buffers(n_batch)
    lib.batch_rollout_c(
        n_batch,
        x0_arr, float(initial["w"]), b0_arr, float(initial["lf"]),
        ctypes.byref(rp), ctypes.byref(rd), obs_arr, n_obs,
        ctypes.byref(pc),
        k0, M, float(rg["s0"]), float(rg["gDs"]), int(rg["n"]), rg_buf,
        bl_arr, bvk_arr, bc_arr,
        _MAX_FAST_PTS,
        _BATCH_X, _BATCH_U, _BATCH_T, _BATCH_OUT,
    )

    results: List[Dict[str, Any]] = []
    for i, pol in enumerate(pols):
        env_i = {**env_base, "pol": pol, "brake": False}
        results.append(
            _unpack_rollout_result(
                solver, env_i, term_mode, risk_fn, _BATCH_OUT[i],
                _BATCH_X, _BATCH_U, _BATCH_T, i * _MAX_FAST_PTS,
            )
        )
    return results
