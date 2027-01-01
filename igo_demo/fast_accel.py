"""Optional native C accelerator for IGO-SF fast_mode rollout (with seamless pure-Python fallback)."""

import ctypes
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Sequence

from .specs import AD_RIGHT_TURN_DIV_L, SAMPLE_SPEC

_DIR = Path(__file__).resolve().parent
_SRC = _DIR / "_fast_rollout.c"
_LIB_PATH = _DIR / "libfast_rollout.dylib"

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
    ]


_LIB = None
_TRIED_LOAD = False

# Reusable output buffers (avoid per-rollout allocations)
_BUF_X = (ctypes.c_double * (321 * 6))()
_BUF_U = (ctypes.c_double * (321 * 2))()
_BUF_T = (ctypes.c_double * 321)()
_K_VEH = SAMPLE_SPEC.k_vehicle

# Cached ctypes road arrays (keyed by road cache identity + key + n)
_ROAD_ARRAY_CACHE: Dict[Any, Any] = {}


def _load_lib():
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True
    try:
        if not _LIB_PATH.exists() or (_SRC.exists() and _SRC.stat().st_mtime > _LIB_PATH.stat().st_mtime):
            if _SRC.exists():
                subprocess.run(
                    ["clang", "-O3", "-shared", "-fPIC", str(_SRC), "-o", str(_LIB_PATH), "-lm"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
        if _LIB_PATH.exists():
            lib = ctypes.CDLL(str(_LIB_PATH))
            lib.fast_rollout_c.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                ctypes.POINTER(RolloutParamsC), ctypes.POINTER(RoadC),
                ctypes.POINTER(ObsC), ctypes.c_int,
                ctypes.POINTER(PeerC), ctypes.POINTER(PolicyC),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(RolloutOutC),
            ]
            lib.fast_rollout_c.restype = None
            _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def is_native_available() -> bool:
    return _load_lib() is not None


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


def can_use_native_fast_rollout(env: Dict[str, Any], fast_mode: bool) -> bool:
    if not fast_mode or _load_lib() is None:
        return False
    if env.get("brake") or env.get("predictNoise") or env.get("pass") or env.get("certifiedStop"):
        return False
    pol = env.get("pol")
    if not pol:
        return False
    if pol.get("gates") or pol.get("exitCorridors") or pol.get("routeSeq") or pol.get("stopLine") or pol.get("bend") is not None:
        return False
    if (env.get("p") or {}).get("turnAt"):
        return False
    return True


def run_native_fast_rollout(
    solver: Any,
    initial: Dict[str, Any],
    env: Dict[str, Any],
    term_mode: int,
    risk_fn: Any,
) -> Dict[str, Any]:
    lib = _load_lib()
    p = env["p"]
    m = env["m"]
    pol = env["pol"]
    peer = env.get("peer")

    x0_arr = (ctypes.c_double * 6)(*[float(v) for v in initial["x"]])
    b0_arr = (ctypes.c_double * 2)(float(initial["b"][0]), float(initial["b"][1]))

    t_pre_use = (
        solver.livePreRem
        if solver.livePreRem > 0.01
        else pol.get("tPreSteer", 0.0)
    ) if ((not (peer and peer.get("straight"))) and not solver.preSteerDone and initial["x"][2] < 0.45) else 0.0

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

    pc = PeerC()
    # Keep refs alive across C call
    _peer_bufs = []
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
                _peer_bufs.extend([bt, bs, bl, bv, be])
                pc.plan_t, pc.plan_s, pc.plan_l, pc.plan_v, pc.plan_e = bt, bs, bl, bv, be
            else:
                pc.has_plan = 0
                pc.s0 = float(peer.get("s0", 0.0))
                pc.l0 = float(peer.get("l0", 0.0))
                pc.v0 = float(peer.get("v0", 0.0))
                pc.e0 = float(peer.get("e0", 0.0))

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
    lib.fast_rollout_c(
        x0_arr, float(initial["w"]), b0_arr, float(initial["lf"]),
        ctypes.byref(rp), ctypes.byref(rd), obs_arr, n_obs,
        ctypes.byref(pc), ctypes.byref(pol_c),
        _BUF_X, _BUF_U, _BUF_T, ctypes.byref(out),
    )

    n_st = out.n_steps
    X = [[_BUF_X[i * 6 + j] for j in range(6)] for i in range(n_st)]
    U = [[_BUF_U[i * 2], _BUF_U[i * 2 + 1]] for i in range(max(0, n_st - 1))]
    t_grid = [_BUF_T[i] for i in range(n_st)]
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
    term_diag = {
        "mode": term_mode,
        "terminalCost": round(out.term_cost, 4),
        "jTail": round(out.term_j_tail, 4),
        "vRes": round(out.term_v_res, 4),
        "bBrake": round(out.term_b_brake, 4),
        "brakeSafe": bool(out.term_brake_safe),
        "brakeMinGap": round(out.term_brake_mg, 3) if math.isfinite(out.term_brake_mg) else None,
        "tailMinGap": round(out.term_tail_mg, 3) if math.isfinite(out.term_tail_mg) else None,
        "terminalTail": [], "tailTGrid": [], "brakeCertTraj": [],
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
