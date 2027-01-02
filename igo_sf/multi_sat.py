"""Complete 1:1 port of `makeMultiSat` (IGO-SF + V1-V5 + chooseLane + dual-fork + noise tracking)."""

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .baselines import (
    OPT_MODE_CEM,
    OPT_MODE_CMAES,
    OPT_MODE_IGO,
    OPT_MODE_MPPI,
    SepCMAESState,
    get_igo_opt_mode,
    update_cem,
    update_mppi,
)
from .coupled_game import (
    BELIEF_BRANCH_MIN_W,
    POL_ASSERT,
    POL_YIELD,
    belief_weights_from_obs,
    get_igo_game_mode,
    is_dynamic_obs,
    step_belief_branch_list,
)
from .evaluation import EvaluationTracker
from .fast_accel import can_use_native_rollout, run_native_batch_rollout, run_native_rollout
from .gmm_igo import GMMState, GMM_K, classify_homotopy_mode, get_igo_gmm_mode
from .metal_accel import can_use_metal_batch, run_metal_batch_rollout
from .terminal_eval import evaluate_terminal, get_terminal_mode
from .geometry import body_bounds_at, exact_obb_sat_gap_world, prep_world_obs, vehicle_box
from .igo_v2_v5 import (
    C_DEF,
    C_HI,
    C_LO,
    H_WID,
    KNOT_DS,
    L_HI,
    L_LO,
    P_FRONT,
    R_REAR,
    V_HI,
    V_LO,
    analyze_guidance_scene,
    analyze_trajectory_focus,
    compute_guidance_signals,
    eval_gate_obs_min_gap,
    focus_sort_key,
    generate_focus_repair_children,
    refine_weave_action_v3,
    run_guidance_v5,
    run_route_sequence_v4,
)
from .pair import (
    follow_limit,
    multi_clearance,
    peer_at,
    response_bank,
    step_responses,
)
from .perception import forecast_reserve, update_obstacle_track
from .plant import apply_act_err, held_input, shaped_act_step, step_ad_plant_5ms, step_ad_plant_fast
from .prng import attend, clamp, sat_c2, smooth_range, soft_unit, stop_fraction
from .road import RoadRefCache, eval_road_kappa, fork_map, on_solid, road_k
from .specs import (
    AD_LANE_DIV_L,
    AD_LANE_WIDTH,
    AD_RIGHT_TURN_DIV_L,
    AD_ROAD_L_MAX,
    AD_ROAD_L_MIN,
    BAY_START,
    DEFAULT_OBS_SAFE_MARGIN,
    SAMPLE_SPEC,
    SOLID_LENGTH,
    TURN_ARC,
    curvature_limit,
)
from .v1_v5_stats import (
    get_igo_bay_use_mode,
    get_igo_focus_mode,
    get_igo_guidance_mode,
    get_igo_moderation_mode,
    get_igo_route_mode,
    get_igo_weave_mode,
    igo_mod_review,
    record_focus_frame,
    record_guidance_frame,
    record_moderation_stats,
    record_route_frame,
    record_weave_frame,
)

C_DIM = 9
C_SIG0 = (0.85, 0.18, 0.22, 0.15, 0.28, 0.28, 0.55, 0.45, 0.85)
C_SIG_MIN = (0.08, 0.03, 0.04, 0.03, 0.05, 0.05, 0.08, 0.02, 0.05)
C_SIG_MAX = (1.20, 0.50, 0.34, 0.24, 0.42, 0.42, 0.85, 0.65, 1.40)
L_MID = 0.5 * (L_LO + L_HI)

_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101)
N_PAIRS = 9
MAX_D = 26


def _halton(idx: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = idx
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def _build_z_table() -> List[List[float]]:
    tbl = []
    for m in range(N_PAIRS * 5):
        row = [0.0] * MAX_D
        for d in range(0, MAX_D, 2):
            u1 = clamp(_halton(m + 2, _PRIMES[d % len(_PRIMES)]), 1e-4, 1.0 - 1e-4)
            u2 = clamp(_halton(m + 2, _PRIMES[(d + 1) % len(_PRIMES)]), 1e-4, 1.0 - 1e-4)
            rad = math.sqrt(-2.0 * math.log(u1))
            ang = 2.0 * math.pi * u2
            row[d] = clamp(rad * math.cos(ang), -2.2, 2.2)
            if d + 1 < MAX_D:
                row[d + 1] = clamp(rad * math.sin(ang), -2.2, 2.2)
        tbl.append(row)
    return tbl


Z_TABLE = _build_z_table()


def step_ref_delay(lf: float, l_raw: float, tau_ret: float, h: float) -> float:
    returning = (lf * l_raw > 0.02) and (abs(l_raw) < abs(lf))
    tau_eff = max(0.12, tau_ret) if returning else 0.12
    return l_raw + (lf - l_raw) * math.exp(-h / tau_eff)


def risk_model(p: Dict[str, Any], pref: float) -> Dict[str, float]:
    delay = (float(p.get("obs_delay_ms", 0)) + float(p.get("act_delay_ms", 0)) + float(p.get("act_tau_ms", 0)) + 0.5 * float(p.get("tc_ms", 0))) * 0.001
    unc = math.hypot(float(p.get("sig_l", 0)), SAMPLE_SPEC.front_reach * float(p.get("sig_psi", 0)))
    hard = 0.065 + 0.2 * delay + 2.0 * unc
    return {"delay": delay, "hard": hard, "obsSpan": max(0.05, pref - hard), "curbSpan": max(0.05, 0.375 - hard)}


def risk(g: float, span: float, v: float, k: float, model: Dict[str, float]) -> float:
    u = soft_unit((g - model["hard"]) / span)
    load = 2.5 * v * v / (100.0 + v * v) + 0.5 * k * k / (0.0004 + k * k) + 3.0 * model["delay"]
    return (1.0 + load) * (1.0 - u) / (1.0 + load * (1.0 - u))


def _sample_traj_l(X: Sequence[Sequence[float]], s_query: float) -> Optional[float]:
    if not X or len(X) < 2 or s_query < X[0][0] or s_query > X[-1][0]:
        return None
    lo, hi = 0, len(X) - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if X[mid][0] <= s_query:
            lo = mid
        else:
            hi = mid
    ds = X[hi][0] - X[lo][0]
    f = (s_query - X[lo][0]) / ds if ds > 1e-6 else 0.0
    return X[lo][1] + f * (X[hi][1] - X[lo][1])


class MultiSatSolver:
    """1:1 Python port of `makeMultiSat(runtime)` in `自动驾驶避障试验台.html`."""

    def __init__(
        self,
        get_runtime: Callable[[], Dict[str, Any]],
        get_road_type: Callable[[], str],
        ad_road: RoadRefCache,
        turn_road: RoadRefCache,
        get_obs_safe_margin: Callable[[], float],
        planner_params_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        is_ego_solver: bool = True,
    ) -> None:
        self.get_runtime = get_runtime
        self.get_road_type = get_road_type
        self.ad_road = ad_road
        self.turn_road = turn_road
        self.get_obs_safe_margin = get_obs_safe_margin
        self.planner_params_fn = planner_params_fn
        self.is_ego_solver = is_ego_solver
        self.eval_tracker = EvaluationTracker()
        self.gmm_state = GMMState()
        self.cmaes_state = SepCMAESState()
        self.tracks: Dict[int, Dict[str, Any]] = {}
        self.reset()

    def reset(self) -> None:
        self.gmm_state.reset()
        self.cmaes_state.reset()
        self.muL: Dict[int, float] = {}
        self.sigL: Dict[int, float] = {}
        self.muV: Dict[int, float] = {}
        self.sigV: Dict[int, float] = {}
        self.muC: List[float] = list(C_DEF)
        self.sigC: List[float] = list(C_SIG0)
        self.liveLf: Optional[float] = None
        self.livePreRem: float = 0.0
        self.preSteerDone: bool = False
        self.stopTarget: Optional[float] = None
        self.lastObsSig: str = ""
        self.converged: bool = False
        self.lastBestValid: Optional[Dict[str, Any]] = None
        self.lastCloud: List[Dict[str, Any]] = []
        self.lastCloudS: float = -1e9
        self.tracks.clear()
        self.eval_tracker.reset()
        self.passing: Dict[str, Any] = {
            "phase": "follow", "held": 0.0, "index": None, "reroute": "", "stamp": None,
            "forks": [], "from": None, "merge": 0.0, "delayPlan": None, "weaveSpec": None,
            "routeSeq": None, "guidanceBay": None, "guidanceState": None, "guidancePass": False,
            "weave": False, "dt": 0.0,
        }
        self.frameHist: List[Dict[str, Any]] = []
        self.planHist: List[Dict[str, Any]] = []
        self.planTick: int = 0
        self.blockKey: str = ""
        self.blockFrames: int = 0
        self.learnedCap: float = 0.75

    def _road_k(self, s: float, p: Dict[str, Any]) -> float:
        return road_k(s, p, self.get_road_type())

    def predict(self, y: Sequence[float], p: Dict[str, Any], step: int, memo: Dict[str, Any], planning: bool = False) -> Dict[str, Any]:
        period = max(1, round(float(p.get("ts_ms", 0)) / 5.0)) if p.get("ts_ms", 0) else 1
        rt = self.get_runtime()
        frm = step - (step % period) - round(float(p.get("obs_delay_ms", 0)) / 5.0)
        x = list(y)
        b = list(rt["actState"]) if step else [0.0, 0.0]
        prev = memo["lastDelayedW"]
        rt_type = self.get_road_type()
        for i in range(max(0, frm), step):
            idx = i - memo["histBase"]
            if 0 <= idx < len(memo["actHist"]):
                x = step_ad_plant_5ms(x, memo["actHist"][idx], p, rt_type)
        tc = max(1, round(float(p.get("tc_ms", 0)) / 5.0)) if p.get("tc_ms", 0) else 1
        pending = (tc - step % tc) % tc if planning else 0
        delay = round(float(p.get("act_delay_ms", 0)) / 5.0)
        last = memo["cmdHist"][-1] if memo["cmdHist"] else [0.0, 0.0]
        gain = 1.0 + float(p.get("act_gain_err", 0.0)) / 100.0
        bias = float(p.get("act_bias", 0.0))
        tau = float(p.get("act_tau_ms", 0.0)) / 1000.0
        for i in range(delay + pending):
            queued = bool(step and len(rt["delayBuf"]) == delay and delay > 0)
            u = last if i >= delay else (rt["delayBuf"][(rt["delayPtr"] + i) % delay] if queued else [0.0, 0.0])
            end, mean = shaped_act_step(u, prev, b, tau)
            x = step_ad_plant_5ms(x, apply_act_err(mean, gain, bias), p, rt_type)
            b = end
            prev = u[1]
        lf = x[1] if (self.liveLf is None or not math.isfinite(self.liveLf)) else self.liveLf
        return {"x": x, "b": b, "w": last[1], "lf": lf}

    def build_road_speed_grid(self, s0: float, end: float, p: Dict[str, Any]) -> Dict[str, Any]:
        g_ds = 2.0
        n = max(4, math.ceil((end - s0 + 16.0) / g_ds) + 1)
        v_cap = [0.0] * n
        k_arr = [self._road_k(s0 + i * g_ds, p) for i in range(n)]
        vc = float(p["v_cruise"])
        ay_m = float(p["ay_max"])
        eps = float(p["eps"])
        for i in range(n):
            ka = abs(k_arr[i])
            dk = abs(k_arr[min(n - 1, i + 1)] - k_arr[max(0, i - 1)]) / (2.0 * g_ds)
            v_ay = math.sqrt(0.80 * ay_m / ka) if ka > 0.002 else vc
            v_rt = (0.75 * eps) / dk if dk > 0.005 else vc
            v_cap[i] = min(vc, v_ay, v_rt)
        for i in range(n - 2, -1, -1):
            v_cap[i] = min(v_cap[i], math.sqrt(v_cap[i + 1] ** 2 + 2.0 * 2.35 * g_ds))
        return {"s0": s0, "gDs": g_ds, "n": n, "vCap": v_cap}

    def eval_road_v(self, rg: Dict[str, Any], s: float) -> float:
        z = clamp((s - rg["s0"]) / rg["gDs"], 0.0, float(rg["n"] - 1))
        i = min(rg["n"] - 2, int(z))
        return rg["vCap"][i] + (z - i) * (rg["vCap"][i + 1] - rg["vCap"][i])

    def make_policy(self, k0: int, l_arr: Sequence[float], v_ratio_arr: Sequence[float], c_arr: Sequence[float], rg: Dict[str, Any], v_cruise: float) -> Dict[str, Any]:
        M = len(l_arr)
        l_list = [float(v) for v in l_arr]
        vr_list = [float(v) for v in v_ratio_arr]
        v_knot = [min(self.eval_road_v(rg, (k0 + i) * KNOT_DS), v_cruise * clamp(vr_list[i], V_LO, V_HI)) for i in range(M)]
        for i in range(M - 2, -1, -1):
            v_knot[i] = min(v_knot[i], math.sqrt(v_knot[i + 1] ** 2 + 2.0 * 2.8 * KNOT_DS))
        c_list = [clamp(float(c_arr[d]), C_LO[d], C_HI[d]) for d in range(C_DIM)]
        return {
            "k0": k0, "M": M, "lArr": l_list, "vRatioArr": vr_list, "vKnot": v_knot, "rg": rg, "cArr": c_list,
            "tauRet": c_list[0], "tauLead": c_list[1], "tauVLead": c_list[2], "alphaLam": c_list[3],
            "sat1Mul": c_list[4], "sat2Mul": c_list[5], "sat3Mul": c_list[6], "tPreSteer": c_list[7], "gammaDec": c_list[8],
        }

    def set_exit_corridor(self, pol: Dict[str, Any], env: Dict[str, Any], start: float) -> None:
        m = env["m"]
        pref = m["hard"] + m["obsSpan"]
        outer = AD_ROAD_L_MAX - H_WID
        lane = 0.5 * (AD_ROAD_L_MAX + AD_LANE_DIV_L)
        for o in env["obs"]:
            enter = o["s"] - o["aabbS"] - P_FRONT
            ext = o["s"] + o["aabbS"] + R_REAR
            if ext + 6.0 < start or enter + P_FRONT > env["end"]:
                continue
            inner = o["l"] + o["aabbL"] + H_WID
            half = 0.5 * (outer - inner)
            if half <= m["hard"] or lane - inner >= pref:
                continue
            target = max(lane, inner + min(half, pref))
            ratio = clamp((half - m["hard"]) / m["obsSpan"], 0.0, 1.0)
            cap = min(env["p"]["v_cruise"], 2.8 + (env["p"]["v_cruise"] - 2.8) * (ratio ** 3))
            pol.setdefault("exitCorridors", []).append({"enter": enter, "exit": ext, "target": target, "cap": cap})

    def eval_policy(self, pol: Dict[str, Any], s: float) -> Tuple[float, float]:
        z = clamp(s / KNOT_DS - pol["k0"], 0.0, float(pol["M"] - 1))
        i = min(pol["M"] - 2, int(z))
        t = z - i
        f = 0.5 - 0.5 * math.cos(math.pi * t)
        L = pol["lArr"][i] + f * (pol["lArr"][i + 1] - pol["lArr"][i])
        v_k = pol["vKnot"][i] + t * (pol["vKnot"][i + 1] - pol["vKnot"][i])
        V = min(v_k, self.eval_road_v(pol["rg"], s))
        if pol.get("exitCorridors"):
            goal = L
            for c in pol["exitCorridors"]:
                w = smooth_range(s, c["enter"] - 15.0, c["enter"] - 5.0) * (1.0 - smooth_range(s, c["exit"], c["exit"] + 6.0))
                lead = min(0.05, max(0.0, c["target"] - L)) * (1.0 - smooth_range(s, c["enter"], c["enter"] + 5.0))
                goal = max(goal, L + w * (c["target"] + lead - L))
                V = min(V, math.sqrt(c["cap"] ** 2 + 3.5 * max(0.0, c["enter"] - s, s - c["exit"])))
            L = goal
        if pol.get("gates"):
            gates = pol["gates"]
            L = gates[0]["L"]
            for j in range(1, len(gates)):
                prev, nxt = gates[j - 1], gates[j]
                frm = prev["transFrom"] if prev.get("transFrom") is not None else (prev["far"] - 3.0 + pol.get("offset", 0.0))
                width = prev["transWidth"] if prev.get("transWidth") is not None else clamp((nxt["near"] - prev["far"]) * 0.45, 3.0, 8.0)
                L += (nxt["L"] - L) * smooth_range(s, frm, frm + width)
            if pol.get("bayBypass"):
                g = pol["bayBypass"]
                room = max(0.0, g["destL"] - AD_ROAD_L_MIN - H_WID - 0.40)
                rise = smooth_range(s, g["a"] + 0.6 * g["w1"], g["a"] + g["w1"] + 1.0)
                rel = 1.0 - smooth_range(s, g["b"], g["b"] + g["w2"])
                L -= min(room, 0.26) * rise * rel
            if pol.get("delaySpec"):
                room = max(0.0, s - pol["delaySpec"]["releaseS"])
                V = min(V, math.sqrt(pol["passSpeed"] ** 2 + 4.0 * room))
            else:
                room = max(0.0, 0.0 if pol.get("crawl") else (gates[0]["near"] - P_FRONT - s), s - gates[-2]["far"] - 12.0)
                V = min(V, math.sqrt(pol["passSpeed"] ** 2 + 4.0 * room))
        if pol.get("routeSeq"):
            rs = pol["routeSeq"]
            if rs["kind"] == "staged":
                L = rs["l0"]
                L += (rs["lMid"] - L) * smooth_range(s, rs["s1"], rs["s1"] + rs["w1"])
                L += (rs["lEnd"] - L) * smooth_range(s, rs["s2"], rs["s2"] + rs["w2"])
            else:
                L = rs["lEnd"]
            if rs["entrySpeed"] < rs["vCruise"]:
                room = max(0.0, s - rs["releaseS"])
                V = min(V, math.sqrt(rs["entrySpeed"] ** 2 + 4.0 * room))
        if pol.get("bend") is not None and pol["bend"] <= s <= pol["bend"] + TURN_ARC:
            mid = 0.5 * (AD_RIGHT_TURN_DIV_L + AD_ROAD_L_MIN)
            kr = eval_road_kappa(s, "nav_turn", pol["bend"])
            k = abs(kr / (1.0 - kr * mid))
            r_v = 1.0 + H_WID * k
            sweep = P_FRONT * P_FRONT * k / (math.hypot(r_v, P_FRONT * k) + r_v)
            L -= 0.61 * sweep
            V = min(V, math.sqrt(1.3 / max(1e-5, k)))
        if pol.get("stopLine"):
            sl = pol["stopLine"]
            L = sl["laneL"]
            rem_stop = max(0.0, sl["stopS"] - s)
            v_stop = 0.0 if rem_stop <= 0.15 else min(sl["approachSpeed"], math.sqrt(2.0 * sl["decel"] * rem_stop))
            V = min(V, v_stop)
        return L, V

    def obstacle_feedback(self, o, l, rx, ry, c, sn, v, k, m) -> float:
        force = 0.0
        side = 1.0 if l >= o["l"] else -1.0
        along = c * o["bx"] + sn * o["by"]
        cross = sn * o["bx"] - c * o["by"]
        dx = rx - o["wx"]
        dy = ry - o["wy"]
        o_hl, o_hw = o["len"] * 0.5, o["wid"] * 0.5
        ac, aa = abs(cross), abs(along)
        for end_i in (0, 1):
            h = -R_REAR if end_i else P_FRONT
            t = dx * o["bx"] + dy * o["by"] + h * along
            u = dy * o["bx"] - dx * o["by"] + h * cross
            gap = max(abs(t) - o_hl - H_WID * ac, side * u - o_hw - H_WID * aa)
            force += side * (1.0 if h > 0 else 0.35) * risk(gap, m["obsSpan"], v, k, m)
        return force

    def clearance(self, x: Sequence[float], env: Dict[str, Any], fast: bool = False, elapsed: float = 0.0, bank=None) -> Dict[str, Any]:
        road = self.turn_road if env["p"].get("turnAt") else self.ad_road
        s, l, v, _, e, k = x
        rx, ry, yaw, _, _ = road.frenet_to_world(s, l, e)
        mg = ml = mr = noise_gap = 99.0
        force = 0.0
        obs_l = obs_s = None
        obs_is_peer = False
        c, sn = math.cos(yaw), math.sin(yaw)
        m = env["m"]
        coupled_live = bool(env.get("_coupledObsLive"))
        obs_assert = env.get("_obsAssert")
        obs_weights = env.get("_obsWeights")
        cvar_rate = 0.0
        for idx_o, o in enumerate(env["obs"]):
            if coupled_live and obs_assert is not None and is_dynamic_obs(o):
                oa = obs_assert[idx_o]
                wy, wa = obs_weights[idx_o]
                d_y = exact_obb_sat_gap_world(rx, ry, yaw, o)
                d_a = exact_obb_sat_gap_world(rx, ry, yaw, oa)
                if wy >= BELIEF_BRANCH_MIN_W and d_y < mg:
                    mg, obs_l, obs_s, obs_is_peer = d_y, o["l"], o["s"], False
                if wa >= BELIEF_BRANCH_MIN_W and d_a < mg:
                    mg, obs_l, obs_s, obs_is_peer = d_a, oa["l"], oa["s"], False
                if wy < BELIEF_BRANCH_MIN_W and wa < BELIEF_BRANCH_MIN_W:
                    if d_y < mg:
                        mg, obs_l, obs_s, obs_is_peer = d_y, o["l"], o["s"], False
                    if d_a < mg:
                        mg, obs_l, obs_s, obs_is_peer = d_a, oa["l"], oa["s"], False
                if d_y <= 2.2:
                    force += wy * self.obstacle_feedback(o, l, rx, ry, c, sn, v, k, m)
                if d_a <= 2.2:
                    force += wa * self.obstacle_feedback(oa, l, rx, ry, c, sn, v, k, m)
                tg = (m["hard"] + 0.45) - d_a
                if tg > 0.0:
                    cvar_rate += 1.6 * wa * tg * tg
                continue
            ovx = float(o.get("vx", 0.0))
            ovy = float(o.get("vy", 0.0))
            if (not coupled_live) and elapsed > 1e-6 and (abs(ovx) > 1e-4 or abs(ovy) > 1e-4):
                st_o = float(o["s"]) + ovx * elapsed
                lt_o = float(o["l"])
                tl_o = float(o.get("targetL", lt_o))
                if abs(ovy) > 1e-4:
                    dl_max = abs(ovy) * elapsed
                    lt_o = lt_o + clamp(tl_o - lt_o, -dl_max, dl_max)
                o_yaw_rel = clamp(math.atan2(ovy, max(2.5, ovx)), -0.32, 0.32) if (abs(ovy) > 1e-4 and abs(tl_o - lt_o) > 0.05) else 0.0
                owx, owy, oyaw, _, _ = road.frenet_to_world(st_o, lt_o, o_yaw_rel)
                oi = {**o, "wx": owx, "wy": owy, "bx": math.cos(oyaw), "by": math.sin(oyaw), "s": st_o, "l": lt_o}
            else:
                oi = o
            d = exact_obb_sat_gap_world(rx, ry, yaw, oi)
            if d < mg:
                mg, obs_l, obs_s, obs_is_peer = d, oi["l"], oi["s"], False
            if d > 2.2:
                continue
            if env.get("predictNoise") and not env.get("brake"):
                dur = (2.0 * oi["aabbS"] + P_FRONT + R_REAR) / max(1.0, v)
                noise_gap = min(noise_gap, d - forecast_reserve(oi, elapsed, dur))
            force += self.obstacle_feedback(oi, l, rx, ry, c, sn, v, k, m)

        t_act = elapsed + float(env["p"].get("act_delay_ms", 0.0)) * 0.001
        peer_box = None
        mode_loss = 0.0
        peer = env.get("peer")
        if peer and peer.get("weights"):
            modes = bank if bank is not None else response_bank(peer)
            if bank is None or elapsed == 0.0:
                for j in range(1, math.ceil(t_act / 0.05)):
                    step_responses(modes, peer, x, 0.05 * j)
                step_responses(modes, peer, x, t_act)
            joint = multi_clearance(modes, rx, ry, yaw, t_act)
            move = peer["move"]
            if move < 1.0 and joint["gap"] < 2.2:
                o_p = vehicle_box(joint["box"]["s"], joint["box"]["l"], joint["box"]["v"], peer["y"][4])
                force += (1.0 - move) * smooth_range(2.2 - joint["gap"], 0.0, 0.4) * self.obstacle_feedback(o_p, l, rx, ry, c, sn, v, k, m)
            burden = 0.025 if peer["first"] else (0.60 - 0.20 * peer["own"])
            mode_loss = joint["loss"] + move * burden * joint["disturbance"] / (1.0 + 0.2 * t_act * t_act)
            peer_box = joint["box"]
            slack = 0.0 if env.get("pass") else 4.0 * move * smooth_range(t_act, 1.5, 1.9)
            peer_mg = joint["gap"] - 0.08 + slack
            if peer_mg < mg:
                mg, obs_l, obs_s, obs_is_peer = peer_mg, peer_box["l"], peer_box["s"], True
        elif peer:
            peer_box = peer_at(peer, t_act)
            peer_mg = exact_obb_sat_gap_world(rx, ry, yaw, peer_box)
            if peer_mg < mg:
                mg, obs_l, obs_s, obs_is_peer = peer_mg, peer_box["l"], peer_box["s"], True

        n_it = 3 if fast else 5
        bend_k = self._road_k(s, env["p"]) if ((env.get("pol") or {}).get("bend") is not None) else 0.0
        foot = (1.0 / bend_k - l) * math.sin(e) if bend_k < -1e-5 else -R_REAR
        points = 5 if (-R_REAR < foot < P_FRONT) else 4
        is_str = road._is_straight and not env["p"].get("turnAt")
        turn_at = env["p"].get("turnAt")
        for corner in range(points):
            h_off = foot if corner == 4 else (P_FRONT if corner < 2 else -R_REAR)
            z_off = H_WID if (corner & 1) else -H_WID
            if is_str:
                L_val = ry + h_off * sn + z_off * c
                st = rx + h_off * c - z_off * sn
            else:
                cx = rx + h_off * c - z_off * sn
                cy = ry + h_off * sn + z_off * c
                st = s + h_off
                L_val = 0.0
                for _ in range(n_it):
                    fx, fy, _, tx, ty, nx, ny, fk = road.sample_tuple(st)
                    ddx, ddy = cx - fx, cy - fy
                    L_val = ddx * nx + ddy * ny
                    st += clamp((ddx * tx + ddy * ty) / max(0.15, 1.0 - L_val * fk), -2.0, 2.0)
            right = L_val - AD_ROAD_L_MIN
            left = (AD_RIGHT_TURN_DIV_L if (turn_at and st >= turn_at) else AD_ROAD_L_MAX) - L_val
            mr = min(mr, right)
            if corner == 4:
                continue
            ml = min(ml, left)
            force += (1.0 if h_off > 0 else 0.35) * (risk(right, m["curbSpan"], v, k, m) - risk(left, m["curbSpan"], v, k, m))
        return {"mg": mg, "mc": min(ml, mr), "ml": ml, "mr": mr, "obsL": obs_l, "obsS": obs_s, "obsIsPeer": obs_is_peer, "force": force, "noiseGap": noise_gap, "peerBox": peer_box, "modeLoss": mode_loss, "cvarRate": cvar_rate}

    def forecast_pass(self, x: Sequence[float], env: Dict[str, Any], elapsed: float) -> Optional[Dict[str, Any]]:
        s, l, v, a, e = x[0], x[1], x[2], x[3], x[4]
        p, pol, m = env["p"], env["pol"], env["m"]
        speed = max(1.0, v)
        decel = clamp(-p["a_min"], 0.1, 2.6)
        lag = m["delay"] + 0.05 + max(0.0, a + decel) / (2.0 * max(0.1, p["j_brk"]))
        front_l = l + P_FRONT * math.sin(e)
        best = None
        for o in env["obs"]:
            gap = o["s"] - o["aabbS"] - s - P_FRONT
            if gap <= 0.0 or gap > 5.0 * speed + 5.0:
                continue
            edge = min(env["end"], o["s"] - o["aabbS"] - P_FRONT)
            tL, tV = self.eval_policy(pol, edge)
            diff = tL - o["l"]
            side = (1 if diff > 0 else (-1 if diff < 0 else (1 if front_l >= o["l"] else -1)))
            width = H_WID + o["aabbL"] + m["hard"]
            lat_gap = side * (front_l - o["l"]) - width
            if lat_gap >= o["errorBound"]:
                continue
            eta = 2.0 * gap / max(2.0, speed + tV)
            dur = (2.0 * o["aabbS"] + P_FRONT + R_REAR) / max(1.0, tV)
            reserve = forecast_reserve(o, elapsed + eta, dur)
            need = max(0.0, reserve - lat_gap)
            if need <= 0.0:
                continue
            vy = side * v * math.sin(e)
            ay = max(0.8, 0.50 * p["ay_max"])
            t_lat = (math.sqrt(vy * vy + 2.0 * ay * need) - vy) / ay
            wait = (reserve / o["errorBound"]) * (0.20 + 0.35 * (o["prediction"]["period"] or 0.8))
            req = t_lat + lag + wait
            deficit = max(0.0, req + 0.60 - eta)
            urg = soft_unit(deficit / 0.85) * soft_unit(need / 0.60)
            red = urg * sat_c2(reserve / o["errorBound"], 1.0)
            pass_spd = p["v_cruise"] * (1.0 - 0.22 * red)
            lead_t = min(t_lat, pol["tauVLead"] + 0.50 * t_lat)
            free = max(0.0, gap - speed * (lag + lead_t) - 0.5 * max(0.0, a) * lag * lag)
            v_cap = min(p["v_cruise"], math.sqrt(pass_spd ** 2 + 2.0 * decel * free))
            pressure = max(0.0, speed - v_cap) / max(1.0, p["v_cruise"])
            if best is None or v_cap < best["vCap"] or (v_cap == best["vCap"] and gap < best["gap"]):
                best = {"id": o["id"], "gap": gap, "eta": eta, "required": req, "reserve": reserve, "need": need, "vCap": v_cap, "pressure": pressure, "urgency": urg, "side": side, "free": free}
        return best

    def forward(self, x, b, w, lf, h, env, geo, pre_rem=0.0, elapsed=0.0, behavior=None) -> Dict[str, Any]:
        p, pol, brake = env["p"], env.get("pol"), bool(env.get("brake"))
        s, l, v, a, e, k = x
        kr = self._road_k(s, p)
        tau = float(p.get("act_tau_ms", 0.0)) * 0.001
        eps = float(p["eps"])
        G = float(p["c5_slew"])
        tau_ret = 0.12 if brake else pol["tauRet"]
        tau_lead = 0.68 if brake else pol["tauLead"]
        tau_v_lead = 0.78 if brake else pol["tauVLead"]
        if behavior and not brake and (behavior.get("lead") or behavior.get("vLead")):
            tau_lead = clamp(tau_lead + behavior["lead"], C_LO[1], min(behavior.get("leadCap", C_HI[1]), C_HI[1]))
            tau_v_lead = clamp(tau_v_lead + behavior["vLead"], C_LO[2], C_HI[2])
        alpha_lam = 1.0 if brake else pol["alphaLam"]
        pre_active = (not brake) and pre_rem > 0.01 and v < 0.45

        lead_base = max(1.8, tau_lead * max(3.0, v))
        lead = min(max(0.0, env["end"] - s), max(lead_base, 6.2) if pre_active else lead_base)
        evL, evV = (l, 0.0) if brake else self.eval_policy(pol, s + lead)
        peer = env.get("peer")
        if geo["peerBox"] and not brake and not env.get("pass"):
            other = geo["peerBox"]
            sign = 1.0 if peer["first"] else -1.0
            opening = sign * (s - other["s"] + 0.55 * (v - other["v"]))
            hold = (1.0 - soft_unit((min(opening, sign * (s - other["s"])) - SAMPLE_SPEC.length) / 2.8)) if peer.get("weights") else (1.0 - soft_unit((opening - 2.4) / 3.2))
            home = min(peer["lane"], max(0.0, peer["self"][1])) if peer.get("weights") else peer["lane"]
            keep = hold * peer.get("move", 1.0)
            evL = evL * (1.0 - keep) + home * keep
            if peer.get("straight"):
                evL = clamp(evL, -0.08, 0.08)

        lf_next = l if brake else (evL if pre_active else step_ref_delay(lf, evL, tau_ret, h))
        L = clamp(lf_next + behavior["l"], L_LO, L_HI) if (behavior and not brake and behavior.get("l")) else lf_next
        if brake or pre_active:
            E = 0.0
        else:
            evP_L, _ = self.eval_policy(pol, min(env["end"], s + lead + 2.5))
            evM_L, _ = self.eval_policy(pol, max(s, s + lead - 2.5))
            hold_ratio = min(1.0, 0.5 / max(0.12, tau_ret))
            E = math.atan((evP_L - evM_L) / 5.0) * 0.25 * (0.4 + 0.6 * hold_ratio)

        kr_p = self._road_k(s + clamp((0.46 * tau_lead + tau) * v, 0.5, 2.4), p)
        kr_use = (0.45 * kr + 0.55 * kr_p) if abs(kr_p) > abs(kr) else kr
        K = clamp(kr_use / max(0.35, 1.0 - kr_use * l), -env["kLim"], env["kLim"])

        v_ratio = clamp(v / max(2.0, p["v_cruise"]), 0.15, 1.0)
        rate = (0.20 + 0.08 * (1.0 - v_ratio)) * (p["lam"] / 1.65) * alpha_lam
        lam = (4.2 + 0.8 * (1.0 - v_ratio)) * (0.85 + 0.15 * alpha_lam)
        dk = k - K + tau * b[1] + w * 0.06
        de = e - E
        dl = l - L
        sat1_m = 1.0 if brake else pol.get("sat1Mul", 1.0)
        sat2_m = 1.0 if brake else pol.get("sat2Mul", 1.0)
        sat3_m = 1.5 if brake else pol.get("sat3Mul", 1.5)
        b3_igo = clamp(p["c4_sat"] * sat3_m, p["c4_sat"], eps)
        cap = eps if pre_active else min(eps, max(b3_igo, p["c4_sat"] + (eps - p["c4_sat"]) * min(1.0, 0.65 * (1.0 - v_ratio) + 2.4 * abs(kr_use) + 0.32 * abs(dl))))
        x1, x2, x3 = rate * rate * dl, 1.73 * rate * de / 3.0, dk / 3.0
        y1, y2, y3 = x1 + 2.0 * x2 + x3, x2 + x3, x3
        s1 = sat_c2(lam * y1, lam * rate * 0.95 * sat1_m)
        s2 = sat_c2(lam * y2 + s1, lam * 0.17 * sat2_m)
        fb = -sat_c2(lam * y3 + s2, cap)

        launch_err = (dl + P_FRONT * math.sin(e)) if (pol and pol.get("gates")) else dl
        if pre_active and abs(launch_err) > 0.25:
            sgn_le = 1.0 if launch_err >= 0 else -1.0
            k_des_pre = clamp(-sgn_le * min(env["kLim"], 0.12 + 0.08 * abs(launch_err)), -env["kLim"], env["kLim"])
            fb = sat_c2(3.5 * (k_des_pre - k), eps)
        denom = max(0.3, 1.0 - kr * l)
        ff = sat_c2((self._road_k(s + 0.5, p) - self._road_k(s - 0.5, p)) * v / (denom * denom * denom), eps * 0.88)
        barrier = sat_c2(0.0035 * geo["force"], 0.022) * min(1.0, v / 6.0)
        if brake:
            goal = (ff + fb) if env.get("target") is None else 10.0 * (env["target"] - k)
        elif pre_active:
            goal = fb
        else:
            goal = ff + fb + barrier

        limit = 0.0
        forecast = None
        if not brake and not pre_active:
            t_look = tau_v_lead + tau + env["m"]["delay"]
            _, limit = self.eval_policy(pol, s + v * t_look)
            if behavior and behavior.get("v") and peer and peer.get("first"):
                limit = clamp(limit + behavior["v"], 0.0, self.eval_road_v(pol["rg"], s + v * t_look))
            gamma_dec = pol.get("gammaDec", 0.0)
            if gamma_dec > 0.02:
                k_gap = abs(fb) / max(0.04, eps)
                limit = min(limit, p["v_cruise"] / (1.0 + gamma_dec * k_gap * k_gap))
            k_pred = max(abs(k), abs(k + w * (h + tau + 0.08)))
            if k_pred > 0.004:
                limit = min(limit, math.sqrt(0.92 * p["ay_max"] / k_pred))
            if env.get("predictNoise"):
                forecast = self.forecast_pass(x, env, elapsed)
                if forecast:
                    limit = min(limit, forecast["vCap"])
            if peer and peer.get("speedBias"):
                limit = min(limit, max(0.0, p["v_cruise"] + peer["speedBias"]))
            if env.get("pass") == "right":
                if env.get("entrySpeed", p["v_cruise"]) < 4.0:
                    z = smooth_range(-l, 1.65, 2.35) * smooth_range(0.20 - abs(e), 0.0, 0.16)
                    limit = min(limit, env["entrySpeed"] + (p["v_cruise"] - env["entrySpeed"]) * z)
                elif peer and not peer["first"] and geo["peerBox"]:
                    o = geo["peerBox"]
                    flw = follow_limit(s, v, o["s"], o["v"], peer["headway"])
                    limit -= max(0.0, limit - flw) * (1.0 - smooth_range(abs(l - o["l"]), 0.45, 1.85))
                to_bend = p["turnAt"] - s
                limit = min(limit, math.sqrt(25.0 + 4.0 * max(0.0, to_bend - 2.0)) + (p["v_cruise"] - 5.0) * smooth_range(-to_bend, TURN_ARC - 10.0, TURN_ARC + 5.0))
            elif env.get("pass") == "left" and not pol.get("gates") and env.get("entrySpeed") is not None:
                z = smooth_range(l, 1.65, 2.35) * smooth_range(0.20 - abs(e), 0.0, 0.16)
                cap_l = env["entrySpeed"] + (env["laneSpeed"] - env["entrySpeed"]) * z
                if pol.get("exitCorridors"):
                    limit = min(limit, 4.0 + (p["v_cruise"] - 4.0) * z)
                limit = min(limit, cap_l)
            elif geo["peerBox"] and peer and not peer["first"]:
                other = geo["peerBox"]
                hw = max(0.40, peer["headway"] + behavior["gap"]) if behavior else peer["headway"]
                buf = 1.65 * (1.0 - peer["move"]) if (peer.get("weights") and peer.get("straight")) else 0.0
                nom = follow_limit(s, v, other["s"] - buf, other["v"], hw)
                flw = (nom * (peer["move"] + (1.0 - peer["move"]) * smooth_range(nom, 0.18, 0.65))) if peer.get("straight") else nom
                des = clamp(flw + behavior["v"], 0.0, follow_limit(s, v, other["s"], other["v"], 0.40)) if (behavior and behavior.get("v")) else flw
                yw = 1.0
                if peer.get("weights"):
                    ov = 1.0 - smooth_range(abs(l - other["l"]), SAMPLE_SPEC.width, 2.35)
                    merging = peer["lane"] != peer["otherLane"] and peer["lane"] > 0.0
                    yw = ov + (1.0 - ov) * (peer["move"] if merging else 0.0)
                    limit -= yw * max(0.0, limit - des)
                else:
                    limit = min(limit, des)
            if peer and peer.get("stopDemo") is not None:
                t_demo = 0.005 * peer["step"] + elapsed
                limit = min(limit, p["v_cruise"] * stop_fraction(t_demo, peer["stopDemo"]))
            if env.get("pass") == "escape":
                settled = smooth_range(l, -0.85, -0.15) * smooth_range(0.20 - abs(e), 0.0, 0.16)
                limit = min(limit, env["entrySpeed"] + (p["v_cruise"] - env["entrySpeed"]) * settled)
            if not env.get("pass") and peer and peer.get("recoveryCap") is not None:
                limit = min(limit, peer["recoveryCap"] + 3.0 * elapsed)

            err = limit - v - tau * a
            gain_v = 2.1 + 1.6 * (1.0 - v_ratio)
            comfort = bool(geo["peerBox"] and geo["mg"] > 0.32)
            yielding = bool(peer and peer.get("weights") and peer["lane"] and not peer["first"] and x[1] > 1.5 and geo["peerBox"]["s"] < x[0])
            demand = sat_c2(gain_v * err, (min(3.5 if yielding else 2.8, -p["a_min"]) if comfort else -p["a_min"]) if err < 0 else 3.0)
            j = 4.6 * (demand - a - b[0] * tau)
            coast = (0.05 * smooth_range(limit, 0.0, 0.35)) if (peer and peer.get("straight")) else 0.05
            if a < 0.0 and v - limit < a * a / (2.0 * p["j_max"]) + coast:
                j = max(j, -a * 7.0)
            j = sat_c2(j, p["j_brk"] if j < 0 else p["j_max"])
        elif brake and env.get("decel") and v > 0.0:
            j = clamp((-env["decel"] - a) / h, -min(p["j_brk"], 5.0), p["j_max"])
        else:
            j = min(p["j_max"], -a / h) if v <= 0.0 else -p["j_brk"]
        j = clamp(j, (p["a_min"] - a) / h, (3.0 - a) / h)

        dt_a = h + tau + 0.12
        vf = max(v, v + dt_a * a + 0.5 * max(0.0, j) * dt_a * dt_a)
        bound = max(0.0, min(env["kLim"] - 1e-4, 0.935 * p["ay_max"] / max(0.1, vf * vf)))
        dt_s = h + tau + 0.035
        stop = G * dt_s

        def room(d_val: float) -> float:
            return min(eps, math.sqrt(stop * stop + 2.0 * G * d_val) - stop) if d_val > 0 else max(-eps, d_val / max(0.06, dt_s))

        hi = min(eps, room(bound - k))
        lo = -min(eps, room(bound + k))
        goal = clamp(goal, lo, hi)
        dw = sat_c2(goal - w, G * h)
        return {"u": [j, w + dw], "forecast": forecast, "limit": limit, "L": L, "lfNext": lf_next, "E": E, "K": K, "s1": s1, "s2": s2, "fb": fb, "ff": ff, "lo": lo, "hi": hi, "lead": 0.0 if brake else lead, "slew": dw / h}

    def rollout(self, initial: Dict[str, Any], env: Dict[str, Any], fast_mode: bool = False) -> Dict[str, Any]:
        if can_use_native_rollout(env, fast_mode):
            tm = get_terminal_mode(env["p"]) if self.is_ego_solver else 0
            return run_native_rollout(self, initial, env, tm, risk, fast_mode=fast_mode)
        p, brake, m, end, last_vis_s = env["p"], bool(env.get("brake")), env["m"], env["end"], env["lastVisRefObsS"]
        X, U, t_grid = [], [], []
        x = list(initial["x"])
        w = initial["w"]
        b = list(initial["b"])
        lf = initial["lf"]
        elapsed = 0.0
        peer = env.get("peer")
        t_pre_use = (self.livePreRem if self.livePreRem > 0.01 else (env["pol"].get("tPreSteer", 0.0) if env.get("pol") else 0.0)) if ((not (peer and peer.get("straight")) or env.get("pass")) and not brake and not self.preSteerDone and initial["x"][2] < 0.45 and env.get("pol")) else 0.0
        pre_rem = t_pre_use

        mg = mc = 99.0
        peak = tv = 0.0
        reason = ""
        first = None
        fail = None
        min_gap_ev = {"val": 99.0, "s": x[0], "t": 0.0, "l": x[1], "v": x[2], "obsL": None, "obsS": None}
        min_curb_ev = {"val": 99.0, "s": x[0], "t": 0.0, "l": x[1], "v": x[2], "side": 0}
        peak_ay_ev = {"val": 0.0, "s": x[0], "t": 0.0, "l": x[1], "v": x[2], "k": x[5]}
        waiting = False
        interaction_loss = 0.0
        terms = {k: 0.0 for k in ("response", "order", "acceleration", "deviation", "obstacle", "edge", "uncertainty", "pressure", "noiseAccel", "noiseJerk", "followDrop")}
        hard_loss = l2_clear_int = lat_travel = ay_int = rturn_int = v_loss_int = 0.0
        obs_pref = min(m["hard"] + m["obsSpan"], m["hard"] + 0.48)
        curb_pref = m["hard"] + 0.28
        tau = float(p.get("act_tau_ms", 0.0)) / 1000.0
        gain_sc = 1.0 + float(p.get("act_gain_err", 0.0)) / 100.0
        act_bias = float(p.get("act_bias", 0.0))
        rt_type = self.get_road_type()
        max_it = 320 if fast_mode else 1200
        bank = response_bank(peer) if (peer and peer.get("weights")) else None
        coupled_on = bool((not brake) and get_igo_game_mode(p) == 1 and env["obs"])
        if coupled_on:
            loc_obs_y = [dict(o) for o in env["obs"]]
            loc_obs_a = [dict(o) for o in env["obs"]]
            obs_w_pair = [belief_weights_from_obs(o) for o in env["obs"]]
            roll_env = {**env, "obs": loc_obs_y, "_obsAssert": loc_obs_a, "_obsWeights": obs_w_pair, "_coupledObsLive": True}
            roll_road = self.turn_road if p.get("turnAt") else self.ad_road
        else:
            loc_obs_y = []
            loc_obs_a = []
            obs_w_pair = []
            roll_env = env
            roll_road = None

        for i in range(max_it):
            s, l, v, a, e, k = x
            geo = self.clearance(x, roll_env, fast_mode, elapsed, bank)
            if geo["mg"] < mg:
                mg = geo["mg"]
                min_gap_ev = {"val": mg, "s": s, "t": elapsed, "l": l, "v": v, "obsL": geo["obsL"], "obsS": geo["obsS"]}
            if geo["mc"] < mc:
                mc = geo["mc"]
                min_curb_ev = {"val": mc, "s": s, "t": elapsed, "l": l, "v": v, "side": 1 if geo["mr"] <= geo["ml"] else -1}
            ay = v * v * abs(k)
            if ay > peak:
                peak = ay
                peak_ay_ev = {"val": peak, "s": s, "t": elapsed, "l": l, "v": v, "k": k}
            X.append(list(x))
            t_grid.append(elapsed)
            if not math.isfinite(s + l + v + a + e + k):
                reason = "STATE"
                if not fail:
                    fail = {"reason": reason, "s": X[-2][0] if len(X) > 1 else initial["x"][0], "t": elapsed, "l": initial["x"][1], "v": initial["x"][2], "e": initial["x"][4], "k": initial["x"][5], "mg": geo["mg"], "mc": geo["mc"], "ay": 0.0, "obsL": geo["obsL"], "obsS": geo["obsS"], "curbSide": 0}
                break
            hard_chk = (m["hard"] + 0.02) if fast_mode else m["hard"]
            ay_chk = (p["ay_max"] * 0.975) if fast_mode else (p["ay_max"] + 1e-6)
            if abs(k) > env["kLim"] + 1e-7 and not reason:
                reason = "KAPPA"
            if peak > ay_chk and not reason:
                reason = "AY"
            if (geo["mg"] <= hard_chk or geo["mc"] <= hard_chk) and not reason:
                reason = "OBB" if geo["mg"] <= hard_chk else "CURB"
            if bank is not None and not reason:
                half = H_WID * abs(math.cos(e))
                sn = math.sin(e)
                lo = l - half - max(R_REAR * sn, -P_FRONT * sn)
                hi = l + half + max(-R_REAR * sn, P_FRONT * sn)
                if env.get("pass") not in ("right", "escape", "bay") and lo < AD_RIGHT_TURN_DIV_L:
                    reason = "TURN_LANE"
                nose = s + P_FRONT + H_WID * abs(sn)
                tail = s - R_REAR - H_WID * abs(sn)
                if env.get("pass") == "bay" and lo < AD_RIGHT_TURN_DIV_L:
                    bw = env.get("bayWindow")
                    if not bw or not p.get("nav_right") or get_igo_bay_use_mode(p) != 1:
                        reason = "TURN_LANE"
                    elif tail < bw["start"]:
                        reason = "BEFORE_BAY"
                    elif nose >= bw["solidStart"]:
                        reason = "SOLID"
                    elif p.get("nav_s") and tail < p["nav_s"] + BAY_START and nose > p["nav_s"] - SOLID_LENGTH:
                        reason = "BEFORE_BAY"
                if env.get("pass") == "escape":
                    if hi > 1.25 or (nose >= p["escapeFrom"] - SOLID_LENGTH and lo < AD_RIGHT_TURN_DIV_L):
                        reason = "SOLID"
                if on_solid(p, nose, tail) and lo < 1.25 < hi:
                    reason = "SOLID"
                if env.get("pass") == "right":
                    if nose >= p["turnAt"] - SOLID_LENGTH and hi > AD_RIGHT_TURN_DIV_L:
                        reason = "MISSED_TURN"
                    if p["turnAt"] > p.get("nav_s", 0.0) and tail < p["nav_s"] + BAY_START and lo < AD_RIGHT_TURN_DIV_L:
                        reason = "BEFORE_BAY"
                if not env.get("pass") and peer.get("straight") and hi > 1.25:
                    reason = "LANE"
            if not fail and reason:
                fail = {"reason": reason, "s": s, "t": elapsed, "l": l, "v": v, "e": e, "k": k, "mg": geo["mg"], "mc": geo["mc"], "ay": ay, "obsL": geo["obsL"], "obsS": geo["obsS"], "curbSide": 1 if geo["mr"] <= geo["ml"] else -1}
            if not brake and (s >= end or (not fast_mode and reason)):
                break
            if not brake and int(round(float(p.get("igo_horizon_mode", 0)))) == 1 and float(p.get("term_plan_sec", 3.5)) > 0.5 and elapsed >= float(p.get("term_plan_sec", 3.5)):
                break
            if brake and v <= 0.0:
                break

            queue = bool(not env.get("pass") and bank is not None and peer.get("straight") and ((peer.get("stopDemo") is not None and stop_fraction(0.005 * peer["step"] + elapsed, peer["stopDemo"]) < 0.03) or (not peer["first"] and geo["peerBox"]["s"] > s and geo["peerBox"]["v"] < 0.65)))
            stopped = queue and v < 0.13 and abs(a) < 0.50
            following = bool(not env.get("pass") and bank is not None and peer.get("straight") and not peer["first"])
            creep = following and peer["move"] < 0.5 and elapsed >= 5.0 and v < 2.5 and geo["peerBox"]["s"] - s > SAMPLE_SPEC.length + 1.3 + 0.55 * v + v * v / 5.6 and geo["mg"] > m["hard"] + 0.3 and abs(a) < 1.0
            cs = env.get("certifiedStop")
            cert_stopped = bool(not brake and cs and v <= 0.06 and abs(a) <= 0.45 and cs["minStopS"] <= s <= cs["maxS"] and elapsed >= 0.35)
            if not brake and (cert_stopped if cs else (elapsed >= 1.55 and (stopped or creep))):
                waiting = True
                break
            decel_to_stop = bool(cs and s >= cs["minStopS"])
            if not queue and not brake and not decel_to_stop and elapsed > t_pre_use + 1.2 and i >= 20 and v < 0.10 and abs(w) < 0.03 and s - X[i - 20][0] < 0.18 and end - s > 1.0:
                reason = "STALL"
                if not fail:
                    fail = {"reason": reason, "s": s, "t": elapsed, "l": l, "v": v, "e": e, "k": k, "mg": geo["mg"], "mc": geo["mc"], "ay": ay, "obsL": geo["obsL"], "obsS": geo["obsS"], "curbSide": 1 if geo["mr"] <= geo["ml"] else -1}
                break

            if brake:
                mesh = 0.012
            elif pre_rem > 0.01:
                mesh = 0.06
            elif fast_mode:
                mesh = min((0.55 if (geo["mg"] < 1.5 or geo["mc"] < 0.4) else 1.05) / max(1.5, v), 0.12)
            else:
                mesh = min(0.55 / max(1.2, v), 0.075)
            h = float(p["tc_ms"]) * 0.001 if float(p.get("tc_ms", 0)) >= 20.0 else mesh

            if not brake:
                if geo["peerBox"] and peer:
                    terms["response"] += h * geo["modeLoss"]
                    if elapsed < 5.0:
                        interaction_loss += min(h, 5.0 - elapsed) * geo["modeLoss"]
                    og = (s - geo["peerBox"]["s"]) * (1.0 if peer["first"] else -1.0)
                    terms["order"] += h * 0.20 * peer.get("move", 1.0) * (max(0.0, 5.0 - og) ** 2)
                    terms["acceleration"] += h * 0.08 * a * a
                    terms["deviation"] += h * 0.40 * l * l
                dO = max(0.0, obs_pref - geo["mg"])
                dC = max(0.0, curb_pref - geo["mc"])
                hO = 900.0 * ((m["hard"] - geo["mg"] + 0.08) ** 2) if geo["mg"] <= m["hard"] else 0.0
                hC = 1000.0 * ((m["hard"] - geo["mc"] + 0.08) ** 2) if geo["mc"] <= m["hard"] else 0.0
                terms["obstacle"] += h * 26.0 * dO * dO
                terms["edge"] += h * 34.0 * dC * dC
                hard_loss += h * (hO + hC)
                l2_clear_int += h * (0.04 if s < last_vis_s else 1.0) * l * l
                lat_travel += h * abs(v * math.sin(e))
                ay_int += h * (ay / max(1.0, p["ay_max"])) ** 2
                rt_pen = max(0.0, (AD_RIGHT_TURN_DIV_L + 0.35) - l)
                rturn_int += h * rt_pen * rt_pen
                v_des = self.eval_road_v(env["pol"]["rg"], s)
                v_def = max(0.0, v_des - v)
                v_loss_int += h * (v_def * v_def) / max(9.0, v_des * v_des)

            if bank is not None:
                step_responses(bank, peer, x, elapsed + h + float(p.get("act_delay_ms", 0.0)) * 0.001)
            if coupled_on:
                sr_y = step_belief_branch_list(loc_obs_y, POL_YIELD, s, l, v, roll_road, h)
                sr_a = step_belief_branch_list(loc_obs_a, POL_ASSERT, s, l, v, roll_road, h)
                soc_sum = sum(
                    obs_w_pair[idx_o][0] * sr_y[idx_o] + obs_w_pair[idx_o][1] * sr_a[idx_o]
                    for idx_o in range(len(loc_obs_y))
                ) + geo["cvarRate"]
                soc_dt = h * soc_sum / (1.0 + 0.20 * elapsed * elapsed)
                terms["response"] += soc_dt
                if elapsed < 5.0:
                    interaction_loss += soc_dt
            law = self.forward(x, b, w, lf, h, roll_env, geo, pre_rem, elapsed)
            if env.get("predictNoise") and not brake and (law["forecast"] or geo["noiseGap"] < m["hard"] + 0.28):
                f_p = law["forecast"]
                gd = max(0.0, m["hard"] + 0.28 - geo["noiseGap"])
                terms["uncertainty"] += h * 12.0 * gd * gd
                terms["pressure"] += h * 8.0 * ((f_p["pressure"] if f_p else 0.0) ** 2)
                terms["noiseAccel"] += h * 0.16 * a * a
                terms["noiseJerk"] += h * 0.024 * (law["u"][0] ** 2)
            if first is None:
                first = law
            u = law["u"]
            U.append(u)
            tv += abs(u[1] - w)
            bn, mean = held_input(u, w, b, tau, h) if float(p.get("tc_ms", 0)) >= 20.0 else shaped_act_step(u, w, b, tau, h)
            u_real = apply_act_err(mean, gain_sc, act_bias)
            x = step_ad_plant_fast(x, u_real, p, rt_type, h) if fast_mode else step_ad_plant_5ms(x, u_real, p, rt_type, h)
            b, w, lf = bn, u[1], law["lfNext"]
            pre_rem = max(0.0, pre_rem - h)
            elapsed += h

        if brake and x[2] > 0.0 and not reason:
            reason = "STOP"
        if not brake and env.get("certifiedStop") and not waiting and not reason:
            reason = "STOP"
        reached_time = (not brake) and int(round(float(p.get("igo_horizon_mode", 0)))) == 1 and float(p.get("term_plan_sec", 3.5)) > 0.5 and elapsed >= float(p.get("term_plan_sec", 3.5))
        if not brake and not waiting and not reached_time and X[-1][0] < end and not reason:
            reason = "HORIZON"
        if not fail and reason:
            xe = X[-1]
            fail = {"reason": reason, "s": xe[0], "t": elapsed, "l": xe[1], "v": xe[2], "e": xe[4], "k": xe[5], "mg": mg, "mc": mc, "ay": xe[2] * xe[2] * abs(xe[5]), "obsL": min_gap_ev["obsL"], "obsS": min_gap_ev["obsS"], "curbSide": min_curb_ev["side"]}

        x_end = X[-1]
        rem_s = max(0.0, end - x_end[0])
        end_clear = 1.0 if x_end[0] >= last_vis_s else 0.05
        end_rt = max(0.0, (AD_RIGHT_TURN_DIV_L + 0.35) - x_end[1])
        valid = not reason
        term_mode = get_terminal_mode(p) if (self.is_ego_solver and not brake) else 0
        if term_mode == 0:
            term_cost = 0.58 * end_clear * x_end[1] * x_end[1]
            term_diag: Dict[str, Any] = {
                "mode": 0, "terminalCost": round(term_cost, 4),
                "jTail": 0.0, "vRes": 0.0, "bBrake": 0.0,
                "brakeSafe": True, "brakeViolation": 0.0, "brakeMinGap": round(mg, 3), "tailMinGap": round(mg, 3),
                "terminalTail": [], "tailTGrid": [], "brakeCertTraj": [], "lyap": None,
            }
        else:
            tr = evaluate_terminal(term_mode, x_end, w, b, lf, elapsed, end_clear, roll_env, self, fast_mode=fast_mode)
            term_cost = tr["terminal_cost"]
            term_diag = {
                "mode": tr["mode"],
                "terminalCost": round(tr["terminal_cost"], 4),
                "jTail": round(tr["j_tail"], 4),
                "vRes": round(tr["v_res"], 4),
                "bBrake": 0.0,
                "brakeSafe": bool(tr["brake_safe"]),
                "brakeViolation": round(float(tr.get("brake_violation", 0.0)), 4),
                "brakeMinGap": round(tr["brake_min_gap"], 3) if (tr["brake_min_gap"] is not None and math.isfinite(tr["brake_min_gap"])) else None,
                "tailMinGap": round(tr["tail_min_gap"], 3) if (tr["tail_min_gap"] is not None and math.isfinite(tr["tail_min_gap"])) else None,
                "terminalTail": tr["terminal_tail"],
                "tailTGrid": tr["tail_t_grid"],
                "brakeCertTraj": tr["brake_cert_traj"],
                "lyap": tr["lyap"],
            }
        if not env.get("pass") and peer and peer.get("previousLimit") is not None and first and not brake:
            drop = max(0.0, peer["previousLimit"] - first["limit"] - 0.08)
            terms["followDrop"] = 40.0 * drop * drop
        terms.update({
            "duration": 0.55 * elapsed, "speed": 2.4 * v_loss_int, "steering": 1.8 * tv,
            "lateral": 0.40 * lat_travel, "centering": 0.24 * l2_clear_int,
            "terminal": term_cost, "turnUse": 2.4 * rturn_int,
            "turnEnd": 1.8 * end_rt * end_rt, "ay": 0.35 * ay_int,
            "peak": ((3.0 if env.get("approach") else 0.0) + (8.0 if env.get("robust") else 0.0)) * ((peak / p["ay_max"]) ** 2),
            "gapRisk": 4.5 * risk(mg, m["obsSpan"], p["v_cruise"], 0.0, m),
            "curbRisk": 2.5 * risk(mc, m["curbSpan"], p["v_cruise"], 0.0, m),
        })
        total_j = self.eval_tracker.evaluate_terms(terms) + hard_loss + (0.0 if valid else (1200.0 + 250.0 * rem_s))
        return {
            "branchId": "BRAKE" if brake else "IGO-μ", "valid": valid, "rejectReason": reason,
            "X": X, "U": U, "tGrid": t_grid, "minGap": mg, "curb": mc,
            "forecastLoss": terms["uncertainty"] + terms["pressure"] + terms["noiseAccel"] + terms["noiseJerk"],
            "interactionLoss": interaction_loss, "terms": terms, "laneTerms": {},
            "terminalDiag": term_diag,
            "branchScore": total_j, "peak": peak, "tv": tv, "latTravel": lat_travel,
            "env": env, "first": first, "elapsed": elapsed,
            "diag": {"fail": fail, "minGap": min_gap_ev, "minCurb": min_curb_ev, "peakAy": peak_ay_ev},
        }

    def best_stop(self, initial: Dict[str, Any], env: Dict[str, Any]) -> Dict[str, Any]:
        if env.get("pass") == "right" and initial["x"][2] > 0.1 and self.passing["index"] is not None and self.passing["index"] < len(self.passing["forks"]):
            f = self.passing["forks"][self.passing["index"]]
            soft = self.rollout(initial, {**env, "brake": True, "target": None, "decel": 2.8 + 1.6 * f["load"]}, False)
            if soft["valid"]:
                self.stopTarget = None
                return soft

        def trial(tgt: Optional[float]) -> Dict[str, Any]:
            return self.rollout(initial, {**env, "brake": True, "target": tgt}, False)

        def safer_stop(a, b) -> bool:
            if a["valid"] != b["valid"]:
                return a["valid"]
            if (a["rejectReason"] == "TURN_LANE") != (b["rejectReason"] == "TURN_LANE"):
                return a["rejectReason"] != "TURN_LANE"
            return min(a["minGap"], a["curb"]) > min(b["minGap"], b["curb"])

        best = trial(self.stopTarget)
        has_w = bool((env.get("peer") or {}).get("weights"))
        if (self.stopTarget is None or has_w) and not best["valid"] and initial["x"][2] > 0.1:
            for i in range(-20, 21):
                t = trial(i * env["kLim"] / 20.0)
                if t["peak"] <= env["p"]["ay_max"] and (safer_stop(t, best) if has_w else (min(t["minGap"], t["curb"]) > min(best["minGap"], best["curb"]))):
                    best = t
            res = 0.003
            while res > 0.00005:
                center = best["env"]["target"] if best["env"].get("target") is not None else 0.0
                for j in range(-3, 4):
                    t = trial(center + j * res)
                    if t["peak"] <= env["p"]["ay_max"] and (safer_stop(t, best) if has_w else (min(t["minGap"], t["curb"]) > min(best["minGap"], best["curb"]))):
                        best = t
                res /= 4.0
        self.stopTarget = best["env"].get("target")
        return best

    def update_forks(self, p: Dict[str, Any], x: Sequence[float], obs: Sequence[Dict[str, Any]]) -> None:
        q = self.passing
        exits = fork_map(p)
        nose = x[0] + P_FRONT + H_WID * abs(math.sin(x[4]))
        new_forks = []
        for i, at in enumerate(exits):
            old = q["forks"][i] if (i < len(q["forks"]) and q["forks"][i]["at"] == at) else None
            gate = at - SOLID_LENGTH
            rem = gate - nose
            overlap = 0.0
            for o in obs:
                lat = smooth_range(o["aabbL"] + H_WID - abs(o["l"] + 2.45), 0.0, 0.85)
                app = nose if (q["phase"] == "right" and i == q["index"]) else max(nose, gate - 8.0)
                depth = min(o["s"] + o["aabbS"] - app, at + 2.0 - o["s"] + o["aabbS"])
                overlap = max(overlap, lat * smooth_range(depth, -0.5, 1.5))
            load = attend(old["load"] if old else 0.0, overlap, q["dt"], 0.36, 0.85)
            bypass = load > (0.24 if (old and old["bypass"]) else 0.55)
            new_forks.append({"at": at, "remaining": rem, "load": load, "bypass": bypass, "trend": overlap - load})
        q["forks"] = new_forks
        if q["phase"] not in ("right", "escape"):
            idx = int(p.get("nav_exit", 1)) - 1
            why = ""
            while idx < len(exits):
                f = q["forks"][idx]
                late = (q["index"] is not None and idx < q["index"] and f["remaining"] < max(12.0, x[2] * 2.9))
                if not f["bypass"] and f["remaining"] > 0.0 and not late:
                    break
                why = "已过并道区" if f["remaining"] <= 0 else ("入口占用" if f["bypass"] else "并道余量不足")
                idx += 1
            q["index"] = idx
            q["reroute"] = why
        p["target"] = exits[q["index"]] if (q["index"] is not None and q["index"] < len(exits)) else None
        if p.get("target"):
            self.turn_road.ensure("nav_turn", p["target"], x[0])
        if q["phase"] == "escape":
            p["escapeFrom"] = q["from"]

    def through_gates(self, env: Dict[str, Any], start: float) -> List[Dict[str, Any]]:
        gates: List[Dict[str, Any]] = []
        for o in sorted(env["obs"], key=lambda a: a["s"] - a["aabbS"]):
            near, far = o["s"] - o["aabbS"], o["s"] + o["aabbS"]
            if far < start - R_REAR - 6.0 or near > env["end"]:
                continue
            pad = o["aabbL"] + H_WID + env["m"]["hard"]
            mid = abs(o["l"]) < pad
            left = abs(o["l"] - AD_LANE_WIDTH) < pad
            if mid == left:
                continue
            L = AD_LANE_WIDTH if mid else 0.0
            if gates and gates[-1]["L"] == L:
                gates[-1]["far"] = max(gates[-1]["far"], far)
            else:
                gates.append({"L": L, "near": near, "far": far})
        return gates

    def solid_intervals(self, p: Dict[str, Any]) -> List[Dict[str, float]]:
        if not p.get("nav_s"):
            return []
        return [{"start": at - SOLID_LENGTH, "end": at} for at in fork_map(p)]

    def choose_lane(
        self, best, initial, env_base, step, k0, M, rg, fan_samples,
        focus_mode, focus_meta, weave_mode, weave_meta, env_changed,
        route_mode, route_meta, guidance_mode, bay_use_mode, guidance_meta, memo,
    ):
        p, peer = env_base["p"], env_base.get("peer")
        x = initial["x"]
        start = x[0]
        s_sight = env_base["end"] - start
        decision = None
        if not (peer and peer.get("straight") and peer.get("weights")):
            return best, decision

        q = self.passing
        y = peer["y"]
        lead = start - y[0]
        if not step and x[1] > 1.25:
            q["phase"] = "left"
        if q["phase"] == "escape" and abs(x[1]) < 0.20 and abs(x[4]) < 0.045:
            q["phase"] = "follow"
            self.planHist = []
        stopped = (
            (1.0 - smooth_range(abs(y[1]), 0.45, 1.15))
            * (1.0 - smooth_range(y[2], 0.25, 0.75))
            * (1.0 - smooth_range(y[3], 0.1, 0.42))
            * (1.0 - smooth_range(peer["move"], 0.2, 0.65))
        ) if (not peer["first"] and lead < 0 and -lead < s_sight - P_FRONT) else 0.0
        q["held"] = min(3.0, q["held"] * math.exp(-q["dt"] * (1.0 - stopped) / 0.60) + q["dt"] * stopped)
        held, slow = q["held"], stopped > 0.5
        if q["phase"] == "middle" and best and abs(x[1]) < 0.20 and abs(x[4]) < 0.045:
            q["phase"] = "follow"
            self.planHist = []
        active = q["phase"] != "follow"
        gate = (p["target"] - SOLID_LENGTH) if p.get("target") else float("inf")
        remaining = gate - start - P_FRONT
        span = max(25.0, 3.6 * max(x[2], p["v_cruise"]) + 5.0)
        due, two_lanes = remaining <= span, remaining <= 2.0 * span
        cost = 6.0 - 2.0 * peer["own"]
        nav_value = lambda n: (s_sight + cost) * (1.0 - smooth_range(remaining / span, n - 0.5, n))
        blocked = any(o["s"] > start and o["s"] - o["aabbS"] < env_base["end"] and abs(o["l"]) < H_WID + o["aabbL"] for o in env_base["obs"])
        decision = {
            "phase": q["phase"], "held": held, "target": p.get("target"),
            "exit": (q["index"] + 1) if p.get("target") else None,
            "reroute": q["reroute"],
            "reason": "中道直行" if peer["first"] else ("确认持续低速" if slow else "跟车观察"),
        }
        queued = held >= 2.2 - 0.35 * peer["own"]
        eval_term = self.eval_tracker.evaluate_term
        eval_terms = self.eval_tracker.evaluate_terms

        def value(r: Dict[str, Any]) -> float:
            horizon = 5.0
            ts, Xr = r["tGrid"], r["X"]
            j = 1
            lane_acc = lane_ay = 0.0
            while j < len(ts) and ts[j] < horizon:
                z = Xr[j]
                ay = z[2] * z[2] * z[5]
                dt_j = ts[j] - ts[j - 1]
                lane_acc += dt_j * 0.05 * z[3] * z[3]
                lane_ay += dt_j * 0.10 * ay * ay
                j += 1
            k_i = j - 1
            prog = Xr[k_i][0] - start + (((Xr[j][0] - Xr[k_i][0]) * (horizon - ts[k_i]) / max(1e-9, ts[j] - ts[k_i])) if j < len(ts) else 0.0)
            r["laneTerms"] = {
                "laneAccel": lane_acc, "laneAy": lane_ay, "lanePeer": 0.25 * r["interactionLoss"],
                "laneGap": 5.0 * max(0.0, 0.7 - r["minGap"]), "laneEdge": 2.0 * max(0.0, 0.32 - r["curb"]),
            }
            pens = eval_terms(r["laneTerms"])
            r["laneTerms"]["progress"] = max(0.0, prog)
            return eval_term("progress", r["laneTerms"]["progress"]) - pens

        last_branch_exec = ((memo.get("lastPlan") or {}).get("best") or {}).get("branchId", "")

        if active or queued or due or blocked:
            room = SAMPLE_SPEC.length + 4.5 + 0.85 * y[2] + 1.5 * max(0.0, y[2] - x[2])
            behind_room = SAMPLE_SPEC.length + 2.5 + 1.1 * x[2] + 1.5 * max(0.0, x[2] - y[2])
            clear = (lead > room and peer["first"]) or (lead < -behind_room and not peer["first"])
            prepare = q["phase"] == "left" and two_lanes and remaining > 0 and not clear and y[2] > 0.60 * p["v_cruise"] and x[2] - y[2] < 1.0
            lane_speed = min(p["v_cruise"], max(2.85, y[2] - 2.8)) if prepare else p["v_cruise"]

            def probe(side: str, turn=None):
                if turn is None:
                    turn = p.get("target")
                left, right, escape = side == "left", side == "right", side == "escape"
                cfg = {**p, "target": turn, "turnAt": turn} if right else ({**p, "turnAt": None, "escapeFrom": p.get("target") if q["phase"] == "right" else q["from"]} if escape else p)
                grid = self.build_road_speed_grid(start, env_base["end"], cfg) if (right or escape) else rg
                winner = None
                low = (escape or ((left or right) and abs(x[1]) < 2.05)) and x[2] < 4.0
                targets = (2.85, 2.4, 1.8) if low else ((p["v_cruise"], max(3.0, p["v_cruise"] * (1.0 - 0.55 * q["merge"])), 3.0) if escape else (lane_speed if left else p["v_cruise"],))
                for spd in targets:
                    tight = escape and not low and spd == 3.0 and not winner
                    ca = [0.18, 0.45, 0.75, 1.1, 1.3, 1.3, 2.0, 0.0, 0.4] if tight else ([0.18, 0.55, 0.78, 1.30, 1.5, 1.5, 3.0, 0.65, 0.2] if low else [0.55, 0.65, 0.78, 0.83, 1.0, 1.0, 1.4, 0.0, 0.26])
                    left_ref = 2.35 + 0.15 * smooth_range(x[1], 1.95, 2.3)
                    pol = self.make_policy(k0, [left_ref if left else (-2.45 if right else 0.0)] * M, [1.0] * M, ca, grid, p["v_cruise"])
                    if right and guidance_mode == 2:
                        pol["bend"] = turn
                    if left and guidance_mode == 2 and q.get("guidancePass"):
                        self.set_exit_corridor(pol, env_base, start)
                    tr = self.rollout(initial, {**env_base, "p": cfg, "pol": pol, "brake": False, "pass": side, "entrySpeed": spd, "laneSpeed": lane_speed}, False)
                    tr["branchId"] = "LEFT" if left else ("RIGHT" if right else ("ESCAPE" if escape else "MIDDLE"))
                    fan_samples.append(tr)
                    if not tr["valid"]:
                        decision["reject"] = tr["rejectReason"]
                        continue
                    if escape and q["phase"] == "right":
                        slack = float("inf")
                        crossing = False
                        for st_x in tr["X"]:
                            sn = math.sin(st_x[4])
                            over = st_x[1] - H_WID * abs(math.cos(st_x[4])) - max(R_REAR * sn, -P_FRONT * sn) < AD_RIGHT_TURN_DIV_L
                            if over or crossing:
                                slack = cfg["escapeFrom"] - SOLID_LENGTH - st_x[0] - P_FRONT - H_WID * abs(sn)
                            crossing = over
                        if crossing or slack < 0.25 + 0.05 * x[2]:
                            tr["valid"] = False
                            tr["rejectReason"] = decision["reject"] = "MERGE_MARGIN"
                            continue
                        tr["reserve"] = min(remaining, slack) / max(1.0, x[2])
                    tr["utility"] = value(tr)
                    if not winner or tr["utility"] > winner["utility"]:
                        winner = tr
                return winner

            if q["phase"] in ("right", "escape", "bay"):
                best = None
            choice = best
            score = value(best) if best else -float("inf")

            def consider(r, bonus=0.0, waive=False):
                nonlocal choice, score
                if not r:
                    return
                cont = q["phase"] == r["env"].get("pass")
                sw = 0.0 if (cont or waive) else cost
                committed = q.get("weave") if r["env"]["pol"].get("gates") else q["phase"] in ("middle", "escape")
                comm = cost if (cont and committed) else 0.0
                r["laneTerms"].update({"route": bonus, "switchCost": sw, "commitment": comm})
                cand = r["utility"] + eval_term("route", bonus) + eval_term("commitment", comm) - eval_term("switchCost", sw)
                if cand > score:
                    choice, score = r, cand

            mid_cand = right_cand = route_chosen_cand = route_chosen_spec = None
            route_cont_ran = False
            in_left = x[1] > 2.05 and abs(x[4]) < 0.10
            if q["phase"] == "left" or (not active and (not two_lanes or blocked or not best)):
                left_c = probe("left")
                if left_c and best:
                    decision["gain"] = left_c["utility"] - value(best)
                if not left_c:
                    decision["reason"] = "左道无安全轨迹"
                elif not active:
                    decision["reason"] = "换道收益不足"
                consider(left_c)
                alongside = any(o["s"] + o["aabbS"] > start - R_REAR - 0.8 and o["s"] - o["aabbS"] < start + P_FRONT + 2.0 and abs(o["l"]) < o["aabbL"] + H_WID + 0.25 for o in env_base["obs"])
                if in_left and clear and not alongside:
                    mid_cand = probe("middle")
                    consider(mid_cand, nav_value(2))
            if q["phase"] == "middle":
                mid_cand = probe("middle")
                consider(mid_cand)
            if q["phase"] == "escape":
                back = probe("escape")
                q["merge"] = attend(q["merge"], smooth_range(-x[1], 0.1, 1.5) if back else 0.0, q["dt"], 0.33, 0.65)
                consider(back)
                if not back and q.get("from") and start + P_FRONT < q["from"] - SOLID_LENGTH and x[1] < AD_RIGHT_TURN_DIV_L:
                    idx = next((i for i, fk in enumerate(q["forks"]) if fk["at"] == q["from"]), -1)
                    if idx >= 0:
                        self.turn_road.ensure("nav_turn", q["from"], start)
                        retry = probe("right", q["from"])
                        if retry:
                            q["index"], q["reroute"] = idx, ""
                            decision["exit"], decision["reroute"] = idx + 1, ""
                            decision["target"] = p["target"] = q["from"]
                            consider(retry, 0.0, True)

            aligned = abs(x[1]) < 0.36 and abs(x[4]) < 0.055
            if q["phase"] == "right" or ((due or (two_lanes and (queued or blocked))) and remaining > 0 and aligned and q["phase"] == "follow" and (env_base["end"] >= gate + 2.0 or queued or blocked)):
                right_cand = probe("right")
                f_cur = q["forks"][q["index"]] if (q["index"] is not None and q["index"] < len(q["forks"])) else {"load": 0.0, "remaining": 0.0}
                if right_cand:
                    consider(right_cand, nav_value(1) * (1.0 - f_cur["load"]))
                else:
                    decision["reason"] = "右转道不可达 · 保持直行"
                if route_mode == 2 and q["phase"] == "right" and q.get("routeSeq") and q["routeSeq"]["target"] == p.get("target"):
                    route_cont_ran = True
                    r_cont = run_route_sequence_v4({
                        "routeMode": route_mode, "routeMeta": route_meta, "q": q, "p": p, "x": x, "start": start,
                        "initial": initial, "envBase": env_base, "k0": k0, "M": M, "gate": gate, "remaining": remaining,
                        "span": span, "due": due, "twoLanes": two_lanes, "aligned": aligned, "choice": choice, "score": score,
                        "midCand": mid_cand, "rightCand": right_cand, "value": value, "evaluateTerm": eval_term,
                        "navValue": nav_value, "cost": cost, "envChanged": env_changed, "fanSamples": fan_samples,
                        "decision": decision, "isContinueStage": True, "makePolicy": self.make_policy,
                        "buildRoadSpeedGrid": self.build_road_speed_grid, "rollout": self.rollout,
                        "guidanceActiveEgo": guidance_mode == 2 and self.is_ego_solver,
                    })
                    choice, score = r_cont["choice"], r_cont["score"]
                    route_chosen_cand, route_chosen_spec = r_cont["chosenCand"], r_cont["chosenSpec"]
                    if route_meta:
                        route_meta["diag"], route_meta["chosenCand"] = r_cont["diag"], r_cont["chosenCand"]
                if q["phase"] == "right":
                    has_right = (choice and choice["env"].get("pass") == "right") if route_cont_ran else bool(right_cand)
                    already_w = bool(choice and choice.get("_routeWithdraw"))
                    can_leave = f_cur["remaining"] > 0
                    back = probe("escape") if (not already_w and can_leave and (not has_right or f_cur["load"] > 0.05)) else None
                    space = smooth_range(abs(lead) - SAMPLE_SPEC.length, 1.0, 10.0)
                    press = f_cur["load"] if has_right else 1.0
                    q["merge"] = attend(q["merge"], press * (0.6 + 0.4 * space) if back else 0.0, q["dt"], 0.33, 0.65)
                    if back and not has_right:
                        res_t = back["reserve"]
                        urg = 1.0 - smooth_range(res_t, 0.10, 0.65)
                        sup = 0.4 * f_cur["load"] + 0.6 * q["merge"]
                        decision["reserve"] = res_t
                        if sup > 0.54 - 0.48 * urg:
                            consider(back)
                    if not has_right and not choice:
                        decision["wait"] = "已到实线 · 等待右转道清障" if not can_leave else ("入口变化 · 减速观察" if back else "回中通道受限 · 制动重评")

            # WEAVE + V3
            v3_cand = v3_spec = None
            if (not choice or q.get("weave")) and q["phase"] not in ("right", "escape", "bay"):
                gates = self.through_gates(env_base, start)
                tail_ex = (H_WID * abs(math.sin(x[4])) + 0.15) if weave_mode == 2 else 0.0
                if len(gates) > 1 and (not choice or gates[0]["far"] + R_REAR + tail_ex > start):
                    last_g = gates[-1]
                    side = "left" if last_g["L"] else "middle"
                    correcting = abs(x[4]) > 0.09 or abs(x[1] - gates[0]["L"]) > 0.35
                    crawl = x[2] < 4.0 and correcting
                    speeds = (2.5, 1.8) if crawl else (5.0, 3.5, 2.5)
                    nose_err = x[1] + P_FRONT * math.sin(x[4]) - gates[0]["L"]
                    unwind = abs(x[5]) / max(0.01, p["eps"]) if x[5] * nose_err > 0 else 0.0
                    pre_st = min(C_HI[7], 0.65 + unwind)
                    winner = best_infeas = None
                    for spd in speeds:
                        for off in (0.0, -1.0, 1.0):
                            pol = self.make_policy(k0, [last_g["L"]] * M, [1.0] * M, [0.15, 0.58, 0.78, 1.05, 1.45, 1.45, 2.8, pre_st, 0.20], rg, p["v_cruise"])
                            pol.update({"gates": gates, "offset": off, "passSpeed": spd, "crawl": crawl})
                            tr = self.rollout(initial, {**env_base, "pol": pol, "brake": False, "pass": side}, False)
                            tr["branchId"] = "WEAVE"
                            fan_samples.append(tr)
                            if not tr["valid"]:
                                decision["reject"] = tr["rejectReason"]
                                if weave_mode > 0 and tr["rejectReason"] in ("OBB", "CURB", "AY") and tr["minGap"] > -0.25 and (not best_infeas or tr["minGap"] > best_infeas["minGap"]):
                                    best_infeas = tr
                                continue
                            tr["utility"] = value(tr)
                            if not winner or tr["utility"] > winner["utility"]:
                                winner = tr
                        if winner and winner["minGap"] > 0.30:
                            break
                    if weave_mode > 0:
                        v3_res = refine_weave_action_v3(
                            winner, best_infeas, gates, initial, env_base, side, crawl, pre_st, speeds,
                            k0, M, rg, p, start, weave_mode, q, env_changed,
                            bool(weave_meta and weave_meta.get("deferExtraSearch")),
                            value, fan_samples, self.make_policy, self.rollout,
                            self.turn_road if p.get("turnAt") else self.ad_road, self.get_obs_safe_margin(),
                        )
                        if weave_meta:
                            weave_meta["diag"] = v3_res["diag"]
                        if weave_mode == 2 and v3_res["v3Candidate"]:
                            winner = v3_res["winner"]
                            v3_cand = v3_res["v3Candidate"]
                            v3_spec = v3_res["weaveSpec"]
                    prot_same = False
                    if weave_mode == 2 and winner and q.get("weave") and choice and gates:
                        obs_tgt = max(env_base["m"]["hard"] + 0.12, min(self.get_obs_safe_margin(), env_base["m"]["hard"] + 0.30))
                        rd_use = self.turn_road if p.get("turnAt") else self.ad_road
                        if eval_gate_obs_min_gap(choice, env_base, gates[0], start, x[4], rd_use) < min(obs_tgt, eval_gate_obs_min_gap(winner, env_base, gates[0], start, x[4], rd_use)) - 0.025:
                            prot_same = True
                    if winner and q.get("weave") and choice and (choice["minGap"] < min(0.34, winner["minGap"]) or prot_same):
                        if weave_meta and weave_meta.get("diag") and (prot_same or v3_cand):
                            weave_meta["diag"]["arbitrationProtected"] = True
                        choice, score = None, -float("inf")
                    consider(winner)

            # V2 Solid-line delayed lane-change
            if focus_mode > 0 and q["phase"] not in ("right", "escape", "bay"):
                raw_gates = self.through_gates(env_base, start)
                cur_l = AD_LANE_WIDTH if x[1] >= AD_LANE_DIV_L else 0.0
                tail_now = start - R_REAR - H_WID * abs(math.sin(x[4]))
                first_diff = next((i for i, g in enumerate(raw_gates) if g["L"] != cur_l), -1)
                tgt_gate = raw_gates[first_diff] if first_diff >= 0 else None
                dp = q.get("delayPlan")
                act_delay = bool(dp and start < dp["transFrom"] + dp["transWidth"] + 4.0 and abs(x[1] - dp["toL"]) > 0.30 and (not tgt_gate or tgt_gate["L"] == dp["toL"]))
                matched_seg = next((seg for seg in self.solid_intervals(p) if tgt_gate and tail_now <= seg["end"] + 0.35 and tgt_gate["near"] > seg["end"] + 1.5), None)
                has_sol = decision.get("reject") == "SOLID" or any(r and not r["valid"] and r.get("rejectReason") == "SOLID" for r in fan_samples)
                should_delay = (has_sol or not choice or act_delay) and (bool(matched_seg) or act_delay)
                if should_delay and focus_meta:
                    focus_meta["delayTriggered"] = True
                if focus_mode == 2 and should_delay and not (focus_meta and focus_meta.get("deferExtraSearch")):
                    seg = matched_seg or {"start": dp["solidStart"], "end": dp["solidEnd"]}
                    from_l = dp["fromL"] if act_delay else cur_l
                    to_l = dp["toL"] if act_delay else tgt_gate["L"]
                    downstream = raw_gates[first_diff:] if first_diff >= 0 else [{"L": to_l, "near": max(seg["end"] + 12.0, dp["transFrom"] + dp["transWidth"] + 4.0), "far": max(seg["end"] + 18.0, dp["transFrom"] + dp["transWidth"] + 10.0)}]
                    nxt_near = downstream[0]["near"]
                    s_min = max(seg["end"] + R_REAR + 0.75, min(seg["end"] + 2.0, nxt_near - P_FRONT - 5.0))
                    s_max = max(s_min + 0.5, min(seg["end"] + 12.0, nxt_near - P_FRONT - 3.0))
                    max_w = clamp((nxt_near - seg["end"]) * 0.65, 4.0, 11.0)

                    def uniq(arr, lo, hi, tol=0.25):
                        res = []
                        for v in arr:
                            cv = clamp(v, lo, hi)
                            if not any(abs(u - cv) < tol for u in res):
                                res.append(cv)
                        return res

                    from_list = uniq([dp["transFrom"], dp["transFrom"] - 1.5, dp["transFrom"] + 1.5, s_min + 1.5] if act_delay else [s_min + 0.5, s_min + 2.5, s_min + 5.0, s_min + 7.5], s_min, s_max, 0.35)
                    width_list = uniq([dp["transWidth"], dp["transWidth"] - 1.8, dp["transWidth"] + 1.8] if act_delay else [4.5, 7.0, 9.5], 3.5, max_w, 0.4)
                    v_cur = max(2.5, x[2])
                    speed_list = uniq([dp["entrySpeed"], min(p["v_cruise"], max(4.5, v_cur)), max(2.6, dp["entrySpeed"] - 1.5)] if act_delay else [min(p["v_cruise"], 6.2), min(p["v_cruise"], 4.5), 2.8], 2.0, p["v_cruise"], 0.3)
                    side_d = "left" if to_l else "middle"
                    nose_err = x[1] + P_FRONT * math.sin(x[4]) - from_l
                    unwind = abs(x[5]) / max(0.01, p["eps"]) if x[5] * nose_err > 0 else 0.0
                    pre_st = min(C_HI[7], 0.65 + unwind) if (x[2] < 0.45 and abs(nose_err) > 0.25) else 0.0
                    d_winner = None
                    eval_cnt = feas_cnt = 0

                    def try_delay(tf, tw, es):
                        nonlocal d_winner, eval_cnt, feas_cnt
                        hg = {"L": from_l, "near": seg["start"], "far": seg["end"], "transFrom": tf, "transWidth": tw, "solidHold": True}
                        dg = [hg] + downstream
                        rel_s = (dg[-2]["far"] - 4.0) if len(dg) >= 3 else (tf + tw)
                        pol = self.make_policy(k0, [to_l] * M, [1.0] * M, [0.15, 0.58, 0.78, 1.05, 1.45, 1.45, 2.8, pre_st, 0.20], rg, p["v_cruise"])
                        pol.update({"gates": dg, "offset": 0.0, "passSpeed": es, "crawl": False, "delaySpec": {"solidStart": seg["start"], "solidEnd": seg["end"], "fromL": from_l, "toL": to_l, "transFrom": tf, "transWidth": tw, "entrySpeed": es, "releaseS": rel_s}})
                        tr = self.rollout(initial, {**env_base, "pol": pol, "brake": False, "pass": side_d}, False)
                        tr["branchId"] = "DELAY_LC"
                        eval_cnt += 1
                        fan_samples.append(tr)
                        if not tr["valid"]:
                            decision["reject"] = tr["rejectReason"]
                            return None
                        feas_cnt += 1
                        tr["utility"] = value(tr)
                        if not d_winner or tr["utility"] > d_winner["utility"]:
                            d_winner = tr
                        return tr

                    if act_delay:
                        warm = try_delay(dp["transFrom"], dp["transWidth"], dp["entrySpeed"])
                        if not warm or warm["minGap"] < 0.30:
                            for sp in speed_list:
                                for tf in from_list:
                                    for tw in width_list:
                                        if eval_cnt >= 14:
                                            break
                                        if abs(tf - dp["transFrom"]) < 0.2 and abs(tw - dp["transWidth"]) < 0.2 and abs(sp - dp["entrySpeed"]) < 0.2:
                                            continue
                                        try_delay(tf, tw, sp)
                                    if eval_cnt >= 14:
                                        break
                                if d_winner and d_winner["minGap"] > 0.30:
                                    break
                    else:
                        for sp in speed_list:
                            for tf in from_list:
                                for tw in width_list:
                                    if eval_cnt >= 18:
                                        break
                                    try_delay(tf, tw, sp)
                                if eval_cnt >= 18:
                                    break
                            if d_winner and d_winner["minGap"] > 0.30:
                                break
                    if focus_meta:
                        focus_meta["delayEvaluated"] += eval_cnt
                        focus_meta["delayFeasible"] += feas_cnt
                        if d_winner:
                            focus_meta["delaySpec"] = dict(d_winner["env"]["pol"]["delaySpec"])
                    if d_winner:
                        consider(d_winner, 0.0, act_delay)

            # V4 initial trigger
            if route_mode > 0 and not route_cont_ran:
                r_init = run_route_sequence_v4({
                    "routeMode": route_mode, "routeMeta": route_meta, "q": q, "p": p, "x": x, "start": start,
                    "initial": initial, "envBase": env_base, "k0": k0, "M": M, "gate": gate, "remaining": remaining,
                    "span": span, "due": due, "twoLanes": two_lanes, "aligned": aligned, "choice": choice, "score": score,
                    "midCand": mid_cand, "rightCand": right_cand, "value": value, "evaluateTerm": eval_term,
                    "navValue": nav_value, "cost": cost, "envChanged": env_changed, "fanSamples": fan_samples,
                    "decision": decision, "isContinueStage": False, "makePolicy": self.make_policy,
                    "buildRoadSpeedGrid": self.build_road_speed_grid, "rollout": self.rollout,
                    "guidanceActiveEgo": guidance_mode == 2 and self.is_ego_solver,
                })
                choice, score = r_init["choice"], r_init["score"]
                route_chosen_cand, route_chosen_spec = r_init["chosenCand"], r_init["chosenSpec"]
                if route_meta:
                    route_meta["diag"], route_meta["chosenCand"] = r_init["diag"], r_init["chosenCand"]

            # V5 Guidance
            g_cand = g_spec = g_bz = g_bf = None
            if guidance_mode > 0:
                g_res = run_guidance_v5({
                    "guidanceMode": guidance_mode, "bayUseMode": bay_use_mode, "guidanceMeta": guidance_meta,
                    "q": q, "p": p, "x": x, "start": start, "initial": initial, "envBase": env_base,
                    "k0": k0, "M": M, "rg": rg, "choice": choice, "score": score, "value": value,
                    "envChanged": env_changed, "fanSamples": fan_samples, "decision": decision, "step": step,
                    "makePolicy": self.make_policy, "setExitCorridor": self.set_exit_corridor, "rollout": self.rollout,
                    "lastBranchExec": last_branch_exec,
                })
                if guidance_mode == 2:
                    choice, score = g_res["choice"], g_res["score"]
                    g_cand, g_spec, g_bz, g_bf = g_res["chosenCand"], g_res["chosenSpec"], g_res["bayZoneUsed"], g_res["blkFarUsed"]
                if guidance_meta:
                    guidance_meta["diag"], guidance_meta["chosenCand"] = g_res["diag"], g_res["chosenCand"]

            q["weave"] = bool(choice and (choice["env"].get("pol") or {}).get("gates"))
            if weave_mode == 2 and choice and v3_cand and choice is v3_cand:
                q["weaveSpec"] = v3_spec
                if weave_meta and weave_meta.get("diag"):
                    weave_meta["diag"]["finalChosen"] = True
            else:
                q["weaveSpec"] = None

            if choice:
                best = choice
                if route_mode == 2:
                    if choice.get("_routeWithdraw"):
                        q["routeSeq"] = None
                        q["from"] = p["target"]
                        q["index"] += 1
                        while q["index"] < len(q["forks"]) and q["forks"][q["index"]]["bypass"]:
                            q["index"] += 1
                        q["reroute"] = "退出受阻入口"
                        decision["target"] = choice["env"]["p"]["target"] = q["forks"][q["index"]]["at"] if q["index"] < len(q["forks"]) else None
                        decision["exit"] = (q["index"] + 1) if decision["target"] else None
                        decision["reroute"] = q["reroute"]
                    elif choice["env"].get("pass") == "right" and (choice is route_chosen_cand or (choice["env"].get("pol") or {}).get("routeSeq")):
                        q["routeSeq"] = {"active": True, "target": p["target"], "spec": dict(route_chosen_spec or choice["env"]["pol"]["routeSeq"])}
                    elif choice["env"].get("pass") != "right":
                        q["routeSeq"] = None
                else:
                    q["routeSeq"] = None

                if (choice["env"].get("pol") or {}).get("delaySpec"):
                    q["delayPlan"] = dict(choice["env"]["pol"]["delaySpec"])
                    if focus_meta:
                        focus_meta["delayAdopted"] = True
                        focus_meta["delaySpec"] = dict(choice["env"]["pol"]["delaySpec"])
                elif q.get("delayPlan") and (abs(x[1] - q["delayPlan"]["toL"]) < 0.30 or choice["env"].get("pass") in ("right", "escape") or not choice["env"].get("pass")):
                    q["delayPlan"] = None

                if choice["env"].get("pass") == "escape" and q["phase"] == "right":
                    q["from"] = p["target"]
                    q["index"] += 1
                    while q["index"] < len(q["forks"]) and q["forks"][q["index"]]["bypass"]:
                        q["index"] += 1
                    q["reroute"] = "退出受阻入口"
                    decision["target"] = choice["env"]["p"]["target"] = q["forks"][q["index"]]["at"] if q["index"] < len(q["forks"]) else None
                    decision["exit"] = (q["index"] + 1) if decision["target"] else None
                    decision["reroute"] = q["reroute"]

                if guidance_mode == 2:
                    if choice["env"].get("pass") == "bay" and g_spec and g_bz:
                        prev_gb = q.get("guidanceBay") or {}
                        bm = (guidance_meta.get("diag") or {}).get("bayMetrics") if guidance_meta else None
                        q["guidanceBay"] = {
                            "active": True, "spec": dict(g_spec), "bayZone": dict(g_bz),
                            "blkFar": g_bf if g_bf is not None else g_spec["blkFar"],
                            "enteredBay": bool(prev_gb.get("enteredBay") or body_bounds_at(x)["lo"] < AD_RIGHT_TURN_DIV_L),
                            "firstEnterTail": prev_gb.get("firstEnterTail") if prev_gb.get("firstEnterTail") is not None else (bm.get("enterTail") if bm else None),
                            "lastExitNose": (bm.get("exitNose") if bm and bm.get("exitNose") is not None else prev_gb.get("lastExitNose")),
                            "lastExitMargin": (bm.get("exitMargin") if bm and bm.get("exitMargin") is not None else prev_gb.get("lastExitMargin")),
                            "maxIntrusion": max(prev_gb.get("maxIntrusion", 0.0), bm.get("maxIntrusion", 0.0) if bm else 0.0),
                        }
                    elif choice["env"].get("pass") != "bay":
                        q["guidanceBay"] = None
                else:
                    q["guidanceBay"] = None

                if choice["env"].get("pass") != "left":
                    q["guidancePass"] = False
                q["phase"] = choice["env"].get("pass") or "follow"
                if q["phase"] == "escape":
                    decision["reason"] = "虚线内回到中道"
                if q["phase"] == "follow" and active:
                    self.livePreRem = 0.0
                if choice["env"].get("pass"):
                    decision.pop("reject", None)
                if q["phase"] == "left":
                    decision["reason"] = "导航 · 等待中道间隙" if prepare else ("左道直行" if in_left else "向左换道")
                if q["phase"] == "middle":
                    decision["reason"] = "导航 · 先进入中道" if two_lanes else "前方受阻 · 转入中道"
                if choice.get("_routeWithdraw"):
                    decision["reason"] = "入口受阻 · 合法退出连续右转"
                pol_c = choice["env"].get("pol") or {}
                if choice["branchId"] == "BAY_BYPASS":
                    decision["reason"] = "虚线区临时占用 · 绕障回左道" if (pol_c.get("bayBypass") or {}).get("returnL", 0) > AD_LANE_DIV_L else "虚线区临时占用 · 绕障回中道"
                elif choice["branchId"] == "ADVANCE_WAIT":
                    decision["reason"] = "直行受阻 · 前移至认证安全等待点"
                elif choice["branchId"] == "GUIDANCE_STR":
                    decision["reason"] = "车道中心受阻 · 直行余隙通过"
                elif pol_c.get("delaySpec"):
                    decision["reason"] = "实线后换道 · " + " → ".join("左道" if g["L"] else "中道" for g in pol_c["gates"])
                elif pol_c.get("gates"):
                    decision["reason"] = "连续绕障 · " + " → ".join("左道" if g["L"] > AD_LANE_DIV_L else "中道" for g in pol_c["gates"])
                if q["phase"] == "right":
                    decision["reason"] = "连续换道右转 · 借中道并入" if (pol_c.get("routeSeq") and start < p["target"]) else ("驶入右转道" if start < p["target"] else ("右转中" if start < p["target"] + TURN_ARC else "已完成右转"))
            else:
                best = None
                q["delayPlan"] = None
                if q.get("routeSeq") and route_cont_ran and q["phase"] == "right":
                    q["routeSeq"]["spec"] = None
                else:
                    q["routeSeq"] = None
                if q.get("guidanceBay") and q["phase"] == "bay" and body_bounds_at(x)["lo"] < AD_RIGHT_TURN_DIV_L:
                    q["guidanceBay"]["spec"] = None
                elif q["phase"] != "bay":
                    q["guidanceBay"] = None
                decision["reason"] = decision.get("wait") or "暂未找到安全通道 · 制动重评"
            decision["phase"] = q["phase"]
        else:
            if best:
                value(best)
            if route_mode > 0 and route_meta:
                nav_act = bool(p.get("nav_right") and p.get("target") and q["index"] is not None and q["index"] < len(q["forks"]))
                b_n = body_bounds_at(x)
                route_meta["diag"] = {
                    "navActive": nav_act, "target": p.get("target") if nav_act else None,
                    "exit": (q["index"] + 1) if nav_act else None, "gate": gate if nav_act else None,
                    "remToSolid": round(gate - b_n["nose"], 2) if nav_act else None,
                    "phaseBefore": q["phase"], "baseStatus": "not_applicable", "triggered": False,
                    "triggerReason": ("solid_closed" if remaining <= 0 else ("gate_far" if not two_lanes else "not_left_or_mid")) if nav_act else "no_nav",
                    "alignEstimate": None, "budget": 0, "rollouts": 0, "tried": 0, "feasible": 0,
                    "adopted": False, "withdrawn": False, "stopReason": "not_needed", "selectedSpec": None, "crossings": None, "trials": [],
                }
            if guidance_mode > 0 and guidance_meta:
                g_obs = run_guidance_v5({
                    "guidanceMode": 1, "bayUseMode": bay_use_mode, "guidanceMeta": guidance_meta,
                    "q": q, "p": p, "x": x, "start": start, "initial": initial, "envBase": env_base,
                    "k0": k0, "M": M, "rg": rg, "choice": best, "score": value(best) if best else -float("inf"),
                    "value": value, "envChanged": env_changed, "fanSamples": fan_samples, "decision": decision, "step": step,
                    "makePolicy": self.make_policy, "setExitCorridor": self.set_exit_corridor, "rollout": self.rollout,
                    "lastBranchExec": last_branch_exec,
                })
                guidance_meta["diag"] = {**g_obs["diag"], "mode": guidance_mode, "stopReason": g_obs["diag"]["stopReason"] if g_obs["diag"]["triggered"] else "not_needed"}

        if p.get("nav_right"):
            if q["phase"] not in ("right", "escape"):
                q["merge"] = attend(q["merge"], 0.0, q["dt"], 0.33, 0.65)
            decision["loads"] = [fk["load"] for fk in q["forks"]]
            decision["trends"] = [fk["trend"] for fk in q["forks"]]
            decision["merge"] = q["merge"]
            if q["phase"] == "escape":
                decision["from"] = q["from"]
        return best, decision

    def plan(self, y: Sequence[float], obs_list: Sequence[Dict[str, Any]], p_in: Dict[str, Any], step: int, memo: Dict[str, Any]) -> Dict[str, Any]:
        p = self.planner_params_fn(p_in)
        peer = memo.get("peer")
        if peer and peer.get("slow"):
            p.pop("nav_right", None)
            p.pop("nav_exit", None)
        if p.get("nav_right"):
            if self.passing["index"] is None:
                self.passing["index"] = int(p.get("nav_exit", 1)) - 1
            if not step and y[1] < AD_RIGHT_TURN_DIV_L:
                self.passing["phase"] = "right"
            if self.passing["phase"] == "right" and self.passing["index"] < 2:
                p["turnAt"] = fork_map(p)[self.passing["index"]]

        t0 = time.perf_counter()
        initial = self.predict(y, p, step, memo, True)
        x = initial["x"]
        start = x[0]
        s_sight = float(p["sight_dist"])
        end = start + s_sight
        pref = self.get_obs_safe_margin()
        m = risk_model(p, pref)

        visible = [o for o in obs_list if o["s"] + o["len"] * 0.5 >= start - 15.0 and o["s"] - o["len"] * 0.5 <= end]
        noisy = any(o.get("errorBound", 0.0) > 0.0 for o in visible)
        robust = noisy and p.get("obs_robust", 1) != 0
        vis_ids = {o["id"] for o in visible}
        for tid in list(self.tracks.keys()):
            if not robust or tid not in vis_ids:
                del self.tracks[tid]
        updates = [update_obstacle_track(self.tracks, z, step) for z in visible] if robust else []
        obs = prep_world_obs([u["obs"] for u in updates] if robust else visible, self.ad_road)
        self.eval_tracker.begin_evaluation(step, p, updates)
        self.passing["dt"] = max(0, step - (self.passing["stamp"] if self.passing["stamp"] is not None else step)) * 0.005
        self.passing["stamp"] = step
        if p.get("nav_right"):
            self.update_forks(p, x, obs)

        last_vis_s = -1e9
        blocker = None
        for o in obs:
            if o["s"] + o["len"] * 0.5 > start and abs(o["l"]) < o["wid"] * 0.5 + H_WID + 0.55:
                if not blocker or o["s"] - o["aabbS"] < blocker["s"] - blocker["aabbS"]:
                    blocker = o
                last_vis_s = max(last_vis_s, o["s"] + o["len"] * 0.5 + 1.5)
        k_lim = curvature_limit(p)
        key = (blocker.get("trackKey") or f"{blocker['id']}/{blocker['s']}/{blocker['l']}/{blocker['len']}/{blocker['wid']}/{blocker['yawDeg']}") if blocker else ""
        self.blockFrames = (min(3, self.blockFrames + 1) if key == self.blockKey else 1) if key else 0
        if key != self.blockKey:
            self.learnedCap = 0.75
        self.blockKey = key
        approach = bool(blocker and blocker["s"] - blocker["aabbS"] - P_FRONT - start > max(10.0, 1.4 * x[2]) and x[2] > 2.0)
        predict_noise = robust and p.get("obs_predict", 1) != 0
        env_base = {"p": p, "obs": obs, "peer": peer, "m": m, "end": end, "kLim": k_lim, "lastVisRefObsS": last_vis_s, "approach": approach, "robust": robust, "predictNoise": predict_noise}

        if p["v_cruise"] <= 0.05:
            brk = self.best_stop(initial, env_base if self.passing["phase"] == "follow" else {**env_base, "pass": self.passing["phase"], "bayWindow": (self.passing.get("guidanceBay") or {}).get("bayZone")})
            brk["channels"] = {
                "evaluation": self.eval_tracker.commit_evaluation(brk, None),
                "decision": {"phase": self.passing["phase"], "target": p.get("target"), "exit": (self.passing["index"] + 1) if p.get("target") else None, "reason": "停车"} if (peer and peer.get("straight")) else None,
                "C1": 1.0, "C2": 0.0, "liveObs": risk(brk["minGap"], m["obsSpan"], x[2], x[5], m),
                "liveCurb": risk(brk["curb"], m["curbSpan"], x[2], x[5], m), "vRisk": 0.0, "C3": 0.0,
                "mg": brk["minGap"], "mc": brk["curb"], "avgSigL": 0.0, "tauRet": self.muC[0],
                "tauLead": 0.0, "tauVLead": self.muC[2], "alphaLam": self.muC[3],
            }
            return {"best": brk, "candidates": [brk], "sSight": s_sight, "stopReserve": min(brk["minGap"], brk["curb"]) - m["hard"], "solveMs": (time.perf_counter() - t0) * 1000.0}

        rg = self.build_road_speed_grid(start, end, p)
        k0 = math.floor(start / KNOT_DS)
        k1 = math.ceil((end + 4.0) / KNOT_DS)
        M = max(4, min(10, k1 - k0 + 1))
        for kk in [k for k in self.muL if k < k0 - 4]:
            del self.muL[kk], self.sigL[kk], self.muV[kk], self.sigV[kk]

        obs_sig = (",".join(o.get("trackKey", "") for o in obs) + "|B:" + key) if robust else (",".join(f"{o['id']}:{o['s']:.1f}:{o['l']:.1f}" for o in obs) + "|V:" + (str(round(last_vis_s)) if last_vis_s > start else "CLR"))
        env_changed = bool(memo.get("dirty") or obs_sig != self.lastObsSig)
        self.lastObsSig = obs_sig
        self.planTick += 1
        self.frameHist = [fh for fh in self.frameHist if 0.0 <= start - fh["x"][0] <= 24.0]
        active_anchors = [fh for fh in self.frameHist if start - fh["x"][0] >= 2.2][-2:]

        def eval_consistency(res: Dict[str, Any], apply_pen: bool) -> float:
            if not apply_pen or not res["valid"] or not self.planHist or len(res["X"]) < 3:
                return 0.0
            path_ch = steer_ch = prev_ch = 0.0
            w_dec = 1.0
            for hi in range(len(self.planHist) - 1, -1, -1):
                ph = self.planHist[hi]
                ov_lo, ov_hi = max(start + 1.0, ph["s0"]), min(end - 1.0, ph["sEnd"])
                if ov_hi - ov_lo >= 6.0:
                    sq_sum = cnt = 0
                    for pi in range(6):
                        sq = ov_lo + (ov_hi - ov_lo) * (pi / 5.0)
                        ln, lo = _sample_traj_l(res["X"], sq), _sample_traj_l(ph["X"], sq)
                        if ln is not None and lo is not None:
                            sq_sum += (ln - lo) ** 2
                            cnt += 1
                    if cnt:
                        path_ch += w_dec * 0.50 * (sq_sum / cnt)
                if hi == len(self.planHist) - 1 and res["U"] and ph.get("uLastW") is not None:
                    dw0 = res["U"][0][1] - ph["uLastW"]
                    steer_ch = 12.0 * dw0 * dw0
                w_dec *= 0.55
            if robust and self.lastBestValid:
                dt_l = res["env"]["pol"]["tauLead"] - self.lastBestValid["tauLead"]
                prev_ch = 0.6 * dt_l * dt_l
            res["terms"].update({"pathChange": path_ch, "steerChange": steer_ch, "previewChange": prev_ch})
            return self.eval_tracker.evaluate_terms({"pathChange": path_ch, "steerChange": steer_ch, "previewChange": prev_ch})

        last_raw = (self.eval_tracker.previous_evaluation or {}).get("raw")
        anchor_evidence = {k: last_raw[k] for k in ("anchorL", "anchorYaw", "anchorV")} if (active_anchors and last_raw) else None

        def eval_mf_anchor(la, va, ca, cur_score, errors):
            if not active_anchors:
                return cur_score
            a_sum = a_cnt = 0.0
            for ai, af in enumerate(active_anchors):
                k0_a = math.floor(af["x"][0] / KNOT_DS)
                MA = max(M, (k0 + M - 1) - k0_a + 1)
                la_mf, va_mf = [0.0] * MA, [0.0] * MA
                for j in range(MA):
                    kk = k0_a + j
                    if k0 <= kk < k0 + M:
                        la_mf[j], va_mf[j] = la[kk - k0], va[kk - k0]
                    else:
                        la_mf[j] = self.muL.get(kk, clamp(af["x"][1], L_LO, L_HI))
                        va_mf[j] = self.muV.get(kk, 0.85)
                end_a = min(af["end"], start + 24.0)
                rg_a = self.build_road_speed_grid(af["x"][0], end_a, p)
                pol_mf = self.make_policy(k0_a, la_mf, va_mf, ca, rg_a, p["v_cruise"])
                rA = self.rollout(af, {**env_base, "peer": af["peer"], "obs": af["obs"], "approach": af["approach"], "predictNoise": af["predictNoise"] and predict_noise, "end": end_a, "lastVisRefObsS": af["lastVisRefObsS"], "pol": pol_mf, "brake": False}, True)
                plant_err = 0.0
                Xa = rA["X"]
                if len(Xa) >= 2 and Xa[0][0] <= start <= Xa[-1][0]:
                    lo_i, hi_i = 0, len(Xa) - 1
                    while hi_i - lo_i > 1:
                        md = (lo_i + hi_i) >> 1
                        if Xa[md][0] <= start:
                            lo_i = md
                        else:
                            hi_i = md
                    ds_s = Xa[hi_i][0] - Xa[lo_i][0]
                    fr = (start - Xa[lo_i][0]) / ds_s if ds_s > 1e-6 else 0.0
                    lP = Xa[lo_i][1] + fr * (Xa[hi_i][1] - Xa[lo_i][1])
                    vP = Xa[lo_i][2] + fr * (Xa[hi_i][2] - Xa[lo_i][2])
                    eP = Xa[lo_i][4] + fr * (Xa[hi_i][4] - Xa[lo_i][4])
                    err = {"anchorL": 2.5 * (lP - x[1]) ** 2, "anchorYaw": 7.5 * (eP - x[4]) ** 2, "anchorV": 0.15 * (vP - x[2]) ** 2}
                    plant_err = self.eval_tracker.evaluate_terms(err)
                    share = 1.0 if len(active_anchors) == 1 else ((0.65 if ai == 0 else 1.0) / 1.65)
                    for ek, ev in err.items():
                        errors[ek] = errors.get(ek, 0.0) + share * ev
                wA = 1.0 if ai == len(active_anchors) - 1 else 0.65
                a_sum += wA * (rA["branchScore"] + plant_err)
                a_cnt += wA
            return 0.50 * cur_score + 0.50 * (a_sum / max(1e-6, a_cnt))

        ml, sl, mv, sv = [0.0] * M, [0.0] * M, [0.0] * M, [0.0] * M
        mc, sc = list(self.muC), list(self.sigC)
        for i in range(M):
            kk = k0 + i
            if kk not in self.muL:
                ml[i] = clamp(x[1], L_LO, L_HI) if i == 0 else 0.0
                sl[i], mv[i], sv[i] = 1.15, 0.90, 0.24
            else:
                ml[i], sl[i], mv[i], sv[i] = self.muL[kk], max(0.16, self.sigL[kk]), self.muV[kk], max(0.05, self.sigV[kk])
            if env_changed:
                sl[i], sv[i] = max(sl[i], 0.95), max(sv[i], 0.24)
        inter_fb = memo.get("interactiveFeedback") or {}
        pred_res_fb = float(inter_fb.get("predResidual") or 0.0)
        cw_fb = inter_fb.get("conflictWindow")
        residual_expanded = False
        if pred_res_fb > 0.35:
            residual_expanded = True
            for i in range(M):
                sl[i] = max(sl[i], 1.15)
                sv[i] = max(sv[i], 0.28)
        if env_changed:
            for d in range(C_DIM):
                sc[d] = max(sc[d], C_SIG0[d] * 0.85)

        user_cap = clamp(float(p.get("lead_max", C_HI[1])), C_LO[1], C_HI[1])
        confirmations = sum(1 for fh in active_anchors if fh.get("blockKey") == key) if approach else 0
        confirmed = self.blockFrames >= 2 and confirmations > 0
        ceiling = min(user_cap, (C_HI[1] if confirmations == 2 else 1.60) if confirmed else (0.75 if approach else 1.15))
        lead_cap = min(ceiling, self.learnedCap if approach else 1.15)
        mc[1] = min(mc[1], lead_cap)
        lead_trace = []

        def eval_exact(la, va, ca):
            return self.rollout(initial, {**env_base, "pol": self.make_policy(k0, la, va, ca, rg, p["v_cruise"]), "brake": False}, False)

        def eval_fast(la, va, ca):
            return self.rollout(initial, {**env_base, "pol": self.make_policy(k0, la, va, ca, rg, p["v_cruise"]), "brake": False}, True)

        def eval_fast_batch(entries: List[Dict[str, Any]]) -> None:
            if not entries:
                return
            use_gpu = int(round(float(p.get("igo_compute_backend", 0)))) == 1
            if use_gpu and len(entries) >= 8 and can_use_metal_batch(env_base):
                pols = [self.make_policy(k0, e["lA"], e["vA"], e["cA"], rg, p["v_cruise"]) for e in entries]
                tm = get_terminal_mode(p) if self.is_ego_solver else 0
                try:
                    batch_res = run_metal_batch_rollout(self, initial, env_base, pols, tm, risk)
                    for e, res in zip(entries, batch_res):
                        e["res"] = res
                    return
                except Exception:
                    pass
            if len(entries) >= 2 and can_use_native_rollout(env_base, True):
                pols = [self.make_policy(k0, e["lA"], e["vA"], e["cA"], rg, p["v_cruise"]) for e in entries]
                tm = get_terminal_mode(p) if self.is_ego_solver else 0
                batch_res = run_native_batch_rollout(self, initial, env_base, pols, tm, risk)
                for e, res in zip(entries, batch_res):
                    e["res"] = res
            else:
                for e in entries:
                    e["res"] = eval_fast(e["lA"], e["vA"], e["cA"])

        mean_exact = eval_exact(ml, mv, mc)
        best_exact = mean_exact if mean_exact["valid"] else None
        mod_mode = get_igo_moderation_mode(p) if self.is_ego_solver else 0
        focus_mode = get_igo_focus_mode(p) if self.is_ego_solver else 0
        weave_mode = get_igo_weave_mode(p) if self.is_ego_solver else 0
        route_mode = get_igo_route_mode(p) if self.is_ego_solver else 0
        guidance_mode = get_igo_guidance_mode(p) if self.is_ego_solver else 0
        bay_use_mode = get_igo_bay_use_mode(p) if self.is_ego_solver else 0

        far_ahead = (not peer) or (peer.get("y") and peer["y"][0] > end + SAMPLE_SPEC.length and peer["y"][2] >= 0)
        defer_extra = bool(far_ahead and not robust and not env_changed and x[2] < 0.05 and ((memo.get("lastPlan") or {}).get("best") or {}).get("env", {}).get("brake") and self.planTick % 10 != 0)
        focus_meta = {"rounds": 0, "focusRounds": 0, "repairTriggers": 0, "repairsTried": 0, "repairsImproved": 0, "repairsFeasible": 0, "repairsAdopted": 0, "repairExactAdopted": False, "delayTriggered": False, "delayEvaluated": 0, "delayFeasible": 0, "delayAdopted": False, "delaySpec": None, "primaryFocus": None, "deferExtraSearch": defer_extra} if focus_mode > 0 else None
        weave_meta = {"diag": None, "deferExtraSearch": defer_extra} if weave_mode > 0 else None
        route_meta = {"diag": None, "chosenCand": None, "deferExtraSearch": defer_extra} if route_mode > 0 else None
        guidance_meta = {"diag": None, "chosenCand": None, "deferExtraSearch": defer_extra} if guidance_mode > 0 else None
        guard_state = {"anchor": mean_exact, "saved": [list(a) for a in (ml, mv, mc, sl, sv, sc)]} if mod_mode > 0 else None
        frame_mod = frame_focus = frame_weave = frame_route = frame_guidance = None
        fan_samples = [mean_exact]

        if not mean_exact["valid"]:
            for i in range(M):
                sl[i], sv[i] = max(sl[i], 1.65), max(sv[i], 0.30)
            for d in range(C_DIM):
                sc[d] = max(sc[d], C_SIG0[d])

        needs_ret = (last_vis_s <= start and abs(x[1]) > 0.35 and (mc[0] > 0.55 or abs(ml[-1]) > 0.25)) or (x[1] < AD_RIGHT_TURN_DIV_L + 0.25)
        comfortable = mean_exact["valid"] and not needs_ret and mean_exact["minGap"] > min(pref, m["hard"] + 0.34) and mean_exact["curb"] > m["hard"] + 0.22
        holding_stop = (not mean_exact["valid"]) and self.stopTarget is not None and x[2] < 0.05 and not env_changed
        mf_pulse = comfortable and not env_changed and self.converged and bool(active_anchors) and x[2] > 1.5 and (self.planTick % 4 == 0)
        expanding = confirmed and lead_cap < ceiling and mean_exact["valid"]
        steady = comfortable and not env_changed and self.converged and not mf_pulse
        refine_noise = robust and steady and not expanding
        skip_search = steady and not robust
        req_iters = 0 if self.passing["phase"] != "follow" else (2 if expanding else (0 if skip_search else (1 if (holding_stop or mf_pulse or refine_noise) else (2 if mean_exact["valid"] else 5))))
        n_iters = min(peer["iterCap"], req_iters) if (peer and peer.get("slow")) else req_iters
        use_consist = mean_exact["valid"] and not env_changed

        prev_ref = self.lastBestValid["tauLead"] if self.lastBestValid else None
        lead_step = min((0.05 / max(0.05, (u["period"] or 0.6) * (0.25 + u["intensity"])) for u in updates), default=float("inf")) if (robust and comfortable and not env_changed and prev_ref is not None) else float("inf")

        def smooth_timing(r):
            if not r["valid"] or not math.isfinite(lead_step):
                return r
            pol = r["env"]["pol"]
            dt_l = pol["tauLead"] - prev_ref
            if abs(dt_l) <= 0.95 * lead_step:
                return r
            ca = list(pol["cArr"])
            ca[1] = min(lead_cap, prev_ref + sat_c2(dt_l, lead_step))
            adj = eval_exact(pol["lArr"], pol["vRatioArr"], ca)
            return adj if adj["valid"] else r

        if best_exact:
            best_exact = smooth_timing(best_exact)
        exact_cost = lambda r: r["branchScore"] + eval_consistency(r, use_consist)

        def lex_key_res(r: Dict[str, Any], score: float) -> Tuple[int, int, float, float]:
            td = r.get("terminalDiag") or {}
            b_safe = 0 if td.get("brakeSafe", True) else 1
            b_viol = float(td.get("brakeViolation", 0.0)) if b_safe else 0.0
            return (0 if r["valid"] else 1, b_safe, b_viol, score)

        def consider(r):
            nonlocal best_exact
            r = smooth_timing(r)
            if not r["valid"]:
                return
            if not best_exact:
                best_exact = r
                return
            k_new = lex_key_res(r, exact_cost(r))
            k_old = lex_key_res(best_exact, exact_cost(best_exact))
            if (k_new[0], k_new[1], k_new[2]) < (k_old[0], k_old[1], k_old[2]) or (
                (k_new[0], k_new[1], k_new[2]) == (k_old[0], k_old[1], k_old[2]) and k_new[3] < k_old[3] - 1e-6
            ):
                best_exact = r

        if confirmed and self.lastBestValid and self.lastBestValid["tauLead"] <= lead_cap and abs(self.lastBestValid["tauLead"] - mc[1]) > 0.02:
            ca = list(mc)
            ca[1] = self.lastBestValid["tauLead"]
            consider(eval_exact(ml, mv, ca))
        if peer:
            seed = list(C_DEF)
            seed[1] = min(seed[1], lead_cap)
            consider(eval_exact([0.0] * M, [1.0] * M, seed))
            if not best_exact and peer.get("weights") and peer.get("lane"):
                for vr in (0.68, 0.48):
                    ca = [0.16, min(0.56, lead_cap), 0.62, 1.28, 1.5, 1.5, 2.8, 0.0, 0.25]
                    consider(eval_exact([0.08] * M, [vr] * M, ca))

        elite = {"lA": list(ml), "vA": list(mv), "cA": list(mc), "res": eval_fast(ml, mv, mc)}
        elite["res"]["branchScore"] += eval_consistency(elite["res"], use_consist)
        top_valid = []
        n_valid_modes = 1 if mean_exact["valid"] else 0
        alt_mode_res = None

        rel_u = [u for u in updates if u["obs"]["s"] + 0.5 * u["obs"]["len"] >= start]
        intensity = max((u["intensity"] for u in rel_u), default=0.0)
        guard_i = intensity if (robust and comfortable and not env_changed) else 0.0
        gain = 1.0 - 0.65 * guard_i
        eta_mu, eta_sig = 0.72 * gain, 0.38 * gain
        eta_mu_c = gain * (0.34 if active_anchors else 0.48)
        eta_sig_c = gain * (0.22 if active_anchors else 0.30)
        noise = {"robust": robust, "updates": updates, "visible": visible, "intensity": intensity, "gain": gain, "etaMu": eta_mu, "etaMuC": eta_mu_c, "envChanged": env_changed, "nIters": n_iters, "leadStep": lead_step, "saturated": 0} if noisy else None

        def update_mean(delta: float, scale: float) -> float:
            if not guard_i:
                return delta
            if abs(delta) > 0.95 * scale * gain:
                noise["saturated"] += 1
            return sat_c2(delta, scale * gain)

        opt_mode = get_igo_opt_mode(p) if self.is_ego_solver else OPT_MODE_IGO
        gmm_enabled = bool(self.is_ego_solver and opt_mode == OPT_MODE_IGO and get_igo_gmm_mode(p) == 1)
        gmm_diag: Optional[Dict[str, Any]] = None
        if gmm_enabled:
            gmm_ml, gmm_sl, gmm_mv, gmm_sv, gmm_mc, gmm_sc = self.gmm_state.extract_window(
                k0, M, x[1], env_changed, lead_cap, pred_res_expand=residual_expanded
            )
            act_k = self.gmm_state.active_mode
            ml, sl, mv, sv = list(gmm_ml[act_k]), list(gmm_sl[act_k]), list(gmm_mv[act_k]), list(gmm_sv[act_k])
            mc, sc = list(gmm_mc[act_k]), list(gmm_sc[act_k])
            gmm_last_upd: Optional[Dict[str, Any]] = None

        search_rounds = 0
        for it in range(n_iters):
            search_rounds += 1
            pop: List[Dict[str, Any]] = [elite]
            pending: List[Dict[str, Any]] = []
            if it == 0 and cw_fb and len(cw_fb) == 2 and float(cw_fb[0]) < 4.0:
                cw_t0, cw_t1 = float(cw_fb[0]), float(cw_fb[1])
                s_cw_end = start + max(1.0, x[2]) * cw_t1 + 8.0
                # Yield-window seed: decelerate smoothly before conflict window
                va_yield = [clamp(0.58, V_LO, 1.0) if (k0 + i) * KNOT_DS <= s_cw_end else mv[i] for i in range(M)]
                pending.append({"lA": list(ml), "vA": va_yield, "cA": list(mc)})
                # Beat-window assertive seed: keep full speed + slight lateral buffer
                lat_nudge = 0.35 if x[1] >= 0.0 else -0.35
                la_beat = [clamp(ml[i] + lat_nudge, L_LO, L_HI) for i in range(M)]
                va_beat = [1.0 if (k0 + i) * KNOT_DS <= s_cw_end else mv[i] for i in range(M)]
                pending.append({"lA": la_beat, "vA": va_beat, "cA": list(mc)})
            if it == 0 and peer and peer.get("weights"):
                for dv in (0.0, -1.2, -3.8):
                    va = [clamp((x[2] + dv) / p["v_cruise"], V_LO, 1.0) if (k0 + i) * KNOT_DS <= start + 2.0 * x[2] + KNOT_DS else mv[i] for i in range(M)]
                    pending.append({"lA": list(ml), "vA": va, "cA": list(mc)})
            if best_exact and confirmed:
                lead_cap = min(ceiling, lead_cap + 0.55)
                base_p = best_exact["env"]["pol"]
                st_l = 0.22 * gain
                for tv in {max(C_LO[1], base_p["tauLead"] - st_l), min(lead_cap, base_p["tauLead"] + st_l), lead_cap}:
                    if abs(tv - base_p["tauLead"]) < 1e-5:
                        continue
                    ca = list(base_p["cArr"])
                    ca[1] = tv
                    pending.append({"lA": list(base_p["lArr"]), "vA": list(base_p["vRatioArr"]), "cA": ca})
            if predict_noise and it == 0 and best_exact and best_exact["first"] and best_exact["first"].get("forecast"):
                base_p = best_exact["env"]["pol"]
                fp = best_exact["first"]["forecast"]
                for fac in (1.0, max(0.60, fp["vCap"] / p["v_cruise"] - 0.08)):
                    va = [fac if (k0 + i) * KNOT_DS <= start + fp["gap"] + KNOT_DS else base_p["vRatioArr"][i] for i in range(M)]
                    ca = list(base_p["cArr"])
                    ca[2] = clamp(ca[2] + (0.16 if fac < 1.0 else -0.10), C_LO[2], C_HI[2])
                    pending.append({"lA": list(base_p["lArr"]), "vA": va, "cA": ca})
            if it > 0:
                pending.append({"lA": list(ml), "vA": list(mv), "cA": list(mc), "_isMean": True})

            if it == 0 and approach and (not comfortable or env_changed):
                edge = blocker["s"] - blocker["aabbS"] - P_FRONT
                sp_a = clamp(2.7 * x[2], 18.0, 36.0)
                ex_l = forecast_reserve(blocker, max(0.0, edge - start) / max(1.0, x[2]), (2.0 * blocker["aabbS"] + P_FRONT + R_REAR) / max(1.0, x[2])) if predict_noise else 0.0
                for side in (1.0, -1.0):
                    tL = clamp(blocker["l"] + side * (H_WID + blocker["aabbL"] + 0.38 + ex_l), L_LO + 0.15, L_HI - 0.15) if predict_noise else side * 2.35
                    la = [x[1] + clamp(((k0 + i) * KNOT_DS - edge + sp_a) / sp_a, 0.0, 1.0) * (tL - x[1]) for i in range(M)]
                    ca = list(C_DEF)
                    ca[1] = min(lead_cap, mc[1])
                    pending.append({"lA": la, "vA": [1.0] * M, "cA": ca})

            if it == 0 and (not comfortable or env_changed):
                lL, lR, lC = min(L_HI - 0.14, 2.45), max(L_LO + 0.14, -2.45), clamp(x[1], L_LO, L_HI)
                denom = max(1, M - 1)
                mk = lambda fn: [clamp(fn(i / denom, i), L_LO, L_HI) for i in range(M)]
                cFS = [0.22, 0.56, 0.72, 1.18, 1.38, 1.38, 2.75, 0.00, 0.15]
                cFR = [0.18, 0.62, 0.78, 1.08, 1.18, 1.18, 2.15, 0.00, 0.20]
                cHR = [3.00, 0.70, 0.78, 1.05, 1.22, 1.22, 2.25, 0.00, 0.25]
                cPT = [0.35, 0.92, 1.10, 1.22, 1.32, 1.32, 2.55, 0.00, 1.80]
                cDC = [0.22, 0.55, 0.85, 1.25, 1.45, 1.45, 3.00, 0.00, 3.20]
                cPS = [0.20, 0.52, 0.80, 1.28, 1.50, 1.50, 3.20, 1.25, 2.80]
                basis = [
                    (mk(lambda t, i: 0.0), 1.00, cFR), (mk(lambda t, i: lL), 0.98, cHR),
                    (mk(lambda t, i: lL * (1 - t)), 0.96, cFS), (mk(lambda t, i: lL if i <= 1 else 0.0), 0.96, cFS),
                    (mk(lambda t, i: lR if i <= 2 else 0.0), 0.92, cFS), (mk(lambda t, i: lC + (lL - lC) * math.sin(math.pi * t)), 0.96, cFS),
                    (mk(lambda t, i: lL), 0.76, cHR), (mk(lambda t, i: lL), 0.34, cPT),
                    (mk(lambda t, i: lR), 0.80, cFS), (mk(lambda t, i: lR), 0.34, cPT),
                    (mk(lambda t, i: lC), 0.30, cHR), (mk(lambda t, i: lR if i <= 2 else 0.0), 0.42, cPT),
                    (mk(lambda t, i: 0.0 if i <= 1 else lL), 0.24, cDC), (mk(lambda t, i: 0.0 if i <= 2 else lL), 0.20, cDC),
                    (mk(lambda t, i: 0.0 if i <= 1 else lL), 0.88, cFS), (mk(lambda t, i: lR if i <= 1 else lL), 0.60, cFR),
                    (mk(lambda t, i: lR if i <= 1 else lL), 0.22, cDC), (mk(lambda t, i: lR if i <= 2 else lL), 0.24, cDC),
                    (mk(lambda t, i: lR if i <= 0 else (lL if i <= 2 else 0.0)), 0.46, cFR),
                    (mk(lambda t, i: lL if i <= 1 else lR), 0.60, cFR), (mk(lambda t, i: lL if i <= 2 else 0.0), 0.35, cDC),
                    (mk(lambda t, i: lL if i <= 0 else (lR if i <= 2 else 0.0)), 0.46, cFR),
                    (mk(lambda t, i: lL * (1 - t)), 0.76, cHR), (mk(lambda t, i: lR * (1 - t)), 0.74, cFR),
                    (mk(lambda t, i: 0.5 * lL * (1 - math.cos(2 * math.pi * t))), 0.62, cFS),
                    (mk(lambda t, i: 0.5 * lR * (1 - math.cos(2 * math.pi * t))), 0.62, cFS),
                ]
                if x[2] < 0.8:
                    basis.extend([
                        (mk(lambda t, i: 0.0), 0.28, cPS), (mk(lambda t, i: lL), 0.28, cPS), (mk(lambda t, i: lR), 0.28, cPS),
                        (mk(lambda t, i: 0.0 if i <= 1 else lL), 0.26, cPS), (mk(lambda t, i: lR if i <= 1 else lL), 0.26, cPS),
                        (mk(lambda t, i: 0.0 if i <= 2 else lL), 0.26, cPS), (mk(lambda t, i: lR if i <= 2 else 0.0), 0.26, cPS),
                    ])
                for la, v0p, c_sd in basis:
                    ca = list(c_sd)
                    ca[1] = min(lead_cap, ca[1])
                    va = [v0p] * M
                    pending.append({"lA": la, "vA": va, "cA": ca})

            cfg_pairs = max(N_PAIRS, int(round(float(p.get("igo_batch_samples", 18)) / 2.0)))
            n_pairs_u = (2 if comfortable else 4) if (peer and peer.get("slow")) else (2 if refine_noise else (4 if comfortable else (6 if holding_stop else cfg_pairs)))
            off_z = self.planTick * n_pairs_u if refine_noise else 0
            if gmm_enabled:
                gmm_props = self.gmm_state.sample_proposals(
                    gmm_ml, gmm_sl, gmm_mv, gmm_sv, gmm_mc, gmm_sc,
                    max(n_pairs_u, 9), Z_TABLE, it, off_z, gain, lead_cap, M, MAX_D, C_DIM,
                )
                pending.extend(gmm_props)
            else:
                mid_k = M // 2
                for mi in range(n_pairs_u):
                    z_row = Z_TABLE[(off_z + it * N_PAIRS + mi) % len(Z_TABLE)]
                    for sgn in (1.0, -1.0):
                        dzV0, dzV1 = sgn * z_row[M % MAX_D], sgn * z_row[(M + 1) % MAX_D]
                        la = [clamp(ml[i] + sl[i] * gain * sgn * z_row[i % MAX_D], L_LO, L_HI) for i in range(M)]
                        va = [clamp(mv[i] + sv[i] * gain * (dzV0 if i < mid_k else dzV1), V_LO, V_HI) for i in range(M)]
                        ca = [clamp(mc[d] + sc[d] * gain * sgn * z_row[(M + 2 + d) % MAX_D], C_LO[d], lead_cap if d == 1 else C_HI[d]) for d in range(C_DIM)]
                        pending.append({"lA": la, "vA": va, "cA": ca})

            eval_fast_batch(pending)
            pop.extend(pending)

            for c in pop:
                if c is not elite and c["res"]["valid"] and use_consist:
                    c["res"]["branchScore"] += eval_consistency(c["res"], True)

            round_focus = None
            repair_round = False
            if focus_mode > 0:
                focus_meta["rounds"] += 1
                base_fc = 0
                for c in pop:
                    c["focus"] = analyze_trajectory_focus(c["res"], env_base, start, k0, M, c["res"]["env"].get("pol"))
                    if c["res"]["valid"]:
                        base_fc += 1
                mean_f = analyze_trajectory_focus(mean_exact, env_base, start, k0, M, mean_exact["env"].get("pol")) if it == 0 else (next((c["focus"] for c in pop if c.get("_isMean")), pop[0]["focus"]))
                round_focus = mean_f
                if round_focus["intensity"] < 0.20 and (not mean_exact["valid"] or base_fc < 3):
                    probs = [c for c in pop if not c["res"]["valid"] and c["focus"]["intensity"] >= 0.20]
                    if probs:
                        round_focus = min(probs, key=lambda c: c["res"]["branchScore"])["focus"]
                if round_focus["intensity"] >= 0.20:
                    focus_meta["focusRounds"] += 1
                    if not focus_meta["primaryFocus"] or round_focus["intensity"] > focus_meta["primaryFocus"]["intensity"]:
                        focus_meta["primaryFocus"] = round_focus
                if (not mean_exact["valid"] or base_fc < 3) and round_focus["intensity"] >= 0.20 and not defer_extra:
                    repair_round = focus_mode == 2
                    focus_meta["repairTriggers"] += 1
                    if focus_mode == 2:
                        prob_cands = sorted([c for c in pop if c.get("focus") and c["focus"]["intensity"] >= 0.20], key=lambda c: (1 if c["res"]["valid"] else 0, c["res"]["branchScore"]))
                        parents = []
                        if prob_cands:
                            parents.append(prob_cands[0])
                            p0 = prob_cands[0]
                            for cand in prob_cands[1:]:
                                if len(parents) >= 2:
                                    break
                                if cand["focus"]["issue"] != p0["focus"]["issue"] or (cand["focus"]["focusS"] is not None and p0["focus"]["focusS"] is not None and abs(cand["focus"]["focusS"] - p0["focus"]["focusS"]) >= 4.0) or abs(cand["lA"][0] - p0["lA"][0]) >= 0.60:
                                    parents.append(cand)
                        repairs = generate_focus_repair_children(parents, 4, env_base, start, k0, M, lead_cap, eval_fast)
                        focus_meta["repairsTried"] += len(repairs)
                        for ch in repairs:
                            if ch["res"]["valid"]:
                                focus_meta["repairsFeasible"] += 1
                            if ch["focusImproved"]:
                                focus_meta["repairsImproved"] += 1
                                if ch["res"]["valid"] and use_consist:
                                    ch["res"]["branchScore"] += eval_consistency(ch["res"], True)
                                pop.append(ch)

            if repair_round and round_focus and round_focus["intensity"] >= 0.45:
                pop.sort(key=focus_sort_key)
            else:
                pop.sort(key=lambda c: lex_key_res(c["res"], c["res"]["branchScore"]))

            if lex_key_res(pop[0]["res"], pop[0]["res"]["branchScore"]) < lex_key_res(elite["res"], elite["res"]["branchScore"]):
                elite = pop[0]
            feas_pop = [c for c in pop if c["res"]["valid"]]
            top_valid = feas_pop[:3]

            if gmm_enabled:
                gmm_last_upd = self.gmm_state.update_from_population(
                    pop, gmm_ml, gmm_sl, gmm_mv, gmm_sv, gmm_mc, gmm_sc,
                    M, C_DIM, eta_mu, eta_sig, eta_mu_c, eta_sig_c, lead_cap, x[1], update_mean,
                )
                cm = gmm_last_upd["chosenMode"]
                ml, sl = list(gmm_ml[cm]), list(gmm_sl[cm])
                mv, sv = list(gmm_mv[cm]), list(gmm_sv[cm])
                mc, sc = list(gmm_mc[cm]), list(gmm_sc[cm])
                n_valid_modes = len(gmm_last_upd["validModes"])
                # Pick elite strictly from the hysteresis-selected homotopy mode if available
                cm_best = gmm_last_upd["modeBest"][cm]
                if cm_best is not None:
                    elite = cm_best
                mu_eff = max(1, min(3, gmm_last_upd["modeFeasCnt"][cm]))
                mf_pool = [c for c in gmm_last_upd["modeBest"] if c is not None] or pop[:3]
                other_modes = [k for k in gmm_last_upd["validModes"] if k != cm]
                if other_modes:
                    alt_k = min(other_modes, key=lambda k: float(gmm_last_upd["modeScores"][k]))
                    if gmm_last_upd["modeBest"][alt_k] is not None:
                        alt_mode_res = gmm_last_upd["modeBest"][alt_k]["res"]
            elif opt_mode == OPT_MODE_CEM:
                mu_eff = update_cem(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, lead_cap, update_mean)
                n_valid_modes = 1 if feas_pop else 0
                mf_pool = pop[: max(2, min(4, len(pop)))]
            elif opt_mode == OPT_MODE_MPPI:
                mu_eff = update_mppi(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, lead_cap, update_mean)
                n_valid_modes = 1 if feas_pop else 0
                mf_pool = pop[: max(2, min(4, len(pop)))]
            elif opt_mode == OPT_MODE_CMAES:
                mu_eff = self.cmaes_state.update(pop, ml, sl, mv, sv, mc, sc, M, C_DIM, lead_cap, update_mean)
                n_valid_modes = 1 if feas_pop else 0
                mf_pool = pop[: max(2, min(4, len(pop)))]
            else:
                clusters: List[List[Dict[str, Any]]] = [[], [], []]
                n_k = min(3, M)
                for cand in feas_pop:
                    l_near = sum(cand["lA"][:n_k]) / n_k
                    clusters[0 if l_near > 0.90 else (2 if l_near < -0.90 else 1)].append(cand)
                active_cl = sorted([cl for cl in clusters if cl], key=lambda cl: cl[0]["res"]["branchScore"])
                n_valid_modes = len(active_cl)
                win_pool = active_cl[0] if active_cl else pop
                mu_eff = max(1, min(len(win_pool), max(2, int(len(win_pool) * 0.45)))) if feas_pop else min(3, len(win_pool))
                if focus_mode == 2 and any(c.get("focusRepair") for c in win_pool[:mu_eff]):
                    focus_meta["repairsAdopted"] += 1
                wts = [max(1e-3, math.log(mu_eff + 0.5) - math.log(r + 1)) for r in range(mu_eff)]
                ws = sum(wts)
                wts = [w / ws for w in wts]

                for i in range(M):
                    tgt_l = sum(wts[r] * win_pool[r]["lA"][i] for r in range(mu_eff))
                    tgt_v = sum(wts[r] * win_pool[r]["vA"][i] for r in range(mu_eff))
                    ol, ov = ml[i], mv[i]
                    ml[i] = clamp(ol + update_mean(eta_mu * (tgt_l - ol), 0.40), L_LO, L_HI)
                    mv[i] = clamp(ov + update_mean(eta_mu * (tgt_v - ov), 0.12), V_LO, V_HI)
                    vl = sum(wts[r] * (win_pool[r]["lA"][i] - ol) ** 2 for r in range(mu_eff))
                    vv = sum(wts[r] * (win_pool[r]["vA"][i] - ov) ** 2 for r in range(mu_eff))
                    sl[i] = clamp(math.sqrt((1.0 - eta_sig) * sl[i] * sl[i] + eta_sig * vl), 0.14, 2.10)
                    sv[i] = clamp(math.sqrt((1.0 - eta_sig) * sv[i] * sv[i] + eta_sig * vv), 0.05, 0.34)

                mf_pool = []
                if active_cl:
                    for ci, cl in enumerate(active_cl):
                        mf_pool.extend(cl[: (6 if ci == 0 else 2)])
                else:
                    mf_pool = pop[:4]
                if active_anchors and feas_pop:
                    scored = []
                    for cand in mf_pool:
                        errs: Dict[str, float] = {}
                        scored.append((eval_mf_anchor(cand["lA"], cand["vA"], cand["cA"], cand["res"]["branchScore"], errs), errs, cand))
                    scored.sort(key=lambda t: t[0])
                    anchor_evidence = scored[0][1]
                    mf_pool = [t[2] for t in scored]
                mu_eff_c = max(1, min(max(2, int(len(mf_pool) * 0.55)), len(mf_pool)))
                wtsc = [max(1e-3, math.log(mu_eff_c + 0.5) - math.log(r + 1)) for r in range(mu_eff_c)]
                wsc = sum(wtsc)
                wtsc = [w / wsc for w in wtsc]
                for d in range(C_DIM):
                    tgt_c = sum(wtsc[r] * mf_pool[r]["cA"][d] for r in range(mu_eff_c))
                    oc = mc[d]
                    mc[d] = clamp(oc + update_mean(eta_mu_c * (tgt_c - oc), C_SIG0[d]), C_LO[d], C_HI[d])
                    vc_v = sum(wtsc[r] * (mf_pool[r]["cA"][d] - oc) ** 2 for r in range(mu_eff_c))
                    sc[d] = clamp(math.sqrt((1.0 - eta_sig_c) * sc[d] * sc[d] + eta_sig_c * vc_v), C_SIG_MIN[d], C_SIG_MAX[d])

                if len(active_cl) > 1:
                    alt_mode_res = active_cl[1][0]["res"]
            iter_cloud = []
            for r, c in enumerate(pop):
                item = c["res"]
                item["igoElite"] = item["valid"] and r < mu_eff
                item["igoRank"] = r
                item["igoIter"] = it
                item["igoFade"] = 1.0
                iter_cloud.append(item)
            if it == 0 and n_iters > 1:
                for r in range(0, len(pop), 2):
                    p0 = pop[r]["res"]
                    fan_samples.append({"X": p0["X"], "valid": p0["valid"], "branchId": p0["branchId"], "rejectReason": p0["rejectReason"], "branchScore": p0["branchScore"], "igoElite": False, "igoFade": 0.55})
            if it == n_iters - 1 or (len(feas_pop) >= 2 and it >= 1):
                fan_samples = fan_samples[:10] + iter_cloud

            if feas_pop or it == n_iters - 1:
                mean_exact = eval_exact(ml, mv, mc)
                if guard_state:
                    rev = igo_mod_review(guard_state, step, it, [ml, mv, mc, sl, sv, sc], mean_exact, eval_exact, exact_cost, mod_mode)
                    mean_exact = rev["kept"]
                    frame_mod = record_moderation_stats(memo["moderationStats"], rev["row"])
                consider(mean_exact)
                if elite["res"]["valid"] and (not best_exact or approach):
                    prev_b = best_exact
                    consider(eval_exact(elite["lA"], elite["vA"], elite["cA"]))
                    if focus_mode == 2 and elite.get("focusRepair") and best_exact and best_exact is not prev_b:
                        focus_meta["repairExactAdopted"] = True
                if focus_mode == 2:
                    best_rep = next((c for c in pop if c.get("focusRepair") and c["res"]["valid"] and c is not elite), None)
                    if best_rep:
                        prev_b = best_exact
                        consider(eval_exact(best_rep["lA"], best_rep["vA"], best_rep["cA"]))
                        if best_exact and best_exact is not prev_b:
                            focus_meta["repairExactAdopted"] = True
                if confirmed and mf_pool[0] is not elite and mf_pool[0]["res"]["valid"]:
                    consider(eval_exact(mf_pool[0]["lA"], mf_pool[0]["vA"], mf_pool[0]["cA"]))
                lead_trace.append({"it": it, "cap": lead_cap, "mean": mc[1], "selected": best_exact["env"]["pol"]["tauLead"] if best_exact else None, "cost": exact_cost(best_exact) if best_exact else None})
                if best_exact and best_exact["minGap"] > min(pref, m["hard"] + 0.28) and best_exact["curb"] > m["hard"] + 0.18 and it >= 1:
                    break

        if not best_exact:
            for c in [elite] + top_valid:
                if c and c["res"]["valid"]:
                    el_ex = eval_exact(c["lA"], c["vA"], c["cA"])
                    if el_ex["valid"]:
                        best_exact = el_ex
                        ml, mv, mc = list(c["lA"]), list(c["vA"]), list(c["cA"])
                        break
        if not best_exact and peer and peer.get("weights") and peer.get("lane"):
            la = [2.45 if i <= 2 else 0.0 for i in range(M)]
            ca = [0.22, min(0.55, lead_cap), 0.85, 1.25, 1.45, 1.45, 3.0, 0.0, 3.2]
            consider(eval_exact(la, [0.35] * M, ca))
        if not best_exact and self.lastBestValid and self.lastBestValid["tauLead"] <= lead_cap:
            pr = self.lastBestValid
            p_pol = self.make_policy(pr["k0"], pr["lArr"], pr["vRatioArr"], pr["cArr"], rg, p["v_cruise"])
            p_ex = self.rollout(initial, {**env_base, "pol": p_pol, "brake": False}, False)
            if p_ex["valid"]:
                best_exact = p_ex

        if gmm_enabled:
            if gmm_last_upd is not None:
                gmm_diag = self.gmm_state.commit_window(
                    k0, M, gmm_ml, gmm_sl, gmm_mv, gmm_sv, gmm_mc, gmm_sc,
                    gmm_last_upd["chosenMode"], gmm_last_upd["modeScores"],
                    gmm_last_upd["modeFeasCnt"], gmm_last_upd["hystHeld"],
                    avg_entropy=float(gmm_last_upd.get("avgEntropy", 0.0)),
                )
            else:
                gmm_diag = self.gmm_state.commit_window(
                    k0, M, gmm_ml, gmm_sl, gmm_mv, gmm_sv, gmm_mc, gmm_sc,
                    self.gmm_state.active_mode, [None, None, None], [0, 0, 0], False,
                    avg_entropy=0.0,
                )

        for i in range(M):
            kk = k0 + i
            self.muL[kk], self.sigL[kk], self.muV[kk], self.sigV[kk] = ml[i], sl[i], mv[i], sv[i]
        self.muC, self.sigC = list(mc), list(sc)
        self.learnedCap = lead_cap if (approach and best_exact) else 0.75

        best, decision = self.choose_lane(
            best_exact, initial, env_base, step, k0, M, rg, fan_samples,
            focus_mode, focus_meta, weave_mode, weave_meta, env_changed,
            route_mode, route_meta, guidance_mode, bay_use_mode, guidance_meta, memo,
        )
        if not best:
            sn = math.sin(x[4])
            across = bool(peer and peer.get("straight") and x[1] + H_WID * abs(math.cos(x[4])) + max(-R_REAR * sn, P_FRONT * sn) > AD_LANE_WIDTH * 0.5)
            bw_stop = (self.passing.get("guidanceBay") or {}).get("bayZone") if self.passing["phase"] == "bay" else None
            best = self.best_stop(initial, env_base if (self.passing["phase"] == "follow" and not across) else {**env_base, "pass": "middle" if self.passing["phase"] == "follow" else self.passing["phase"], "bayWindow": bw_stop, "p": {**p, "turnAt": p.get("target")} if self.passing["phase"] == "right" else p})
            self.converged = False
            self.livePreRem = 0.0
            for i in range(M):
                kk = k0 + i
                self.muL[kk] = 0.5 * ml[i] + 0.5 * L_MID
                self.sigL[kk] = max(sl[i], 1.65)
        else:
            if not best["env"].get("pass"):
                self.lastBestValid = best["env"]["pol"]
            self.stopTarget = None
            self.converged = best["minGap"] > m["hard"] + 0.20 and best["curb"] > m["hard"] + 0.16
            if (not (peer and peer.get("straight")) or best["env"].get("pass")) and x[2] < (0.45 if best["env"].get("pass") else 0.35) and not self.preSteerDone and best["env"]["pol"]["tPreSteer"] > 0.08 and self.livePreRem <= 0.01:
                self.livePreRem = best["env"]["pol"]["tPreSteer"]
            elif x[2] >= 0.55:
                self.livePreRem = 0.0
                self.preSteerDone = False

        if not best["env"].get("pass") and (not self.frameHist or start - self.frameHist[-1]["x"][0] >= 3.5):
            self.frameHist.append({"x": list(x), "b": list(initial["b"]), "w": initial["w"], "lf": initial["lf"], "obs": list(obs), "peer": peer, "lastVisRefObsS": last_vis_s, "end": end, "step": step, "blockKey": key, "approach": approach, "predictNoise": predict_noise})
            if len(self.frameHist) > 4:
                self.frameHist.pop(0)
        if not best["env"].get("pass") and not best["env"].get("brake") and len(best["X"]) > 2:
            self.planHist.append({"s0": start, "sEnd": best["X"][-1][0], "X": best["X"], "uLastW": best["U"][0][1] if best["U"] else initial["w"]})
            if len(self.planHist) > 3:
                self.planHist.pop(0)

        # Record V2-V5 frames on Ego
        if focus_mode > 0 and self.is_ego_solver:
            rf = focus_meta["primaryFocus"]
            if not rf or rf["intensity"] < 0.20:
                sf = next((r for r in fan_samples if r and not r["valid"] and r.get("rejectReason") == "SOLID"), None) if focus_meta["delayTriggered"] else None
                ds = sf or (mean_exact if not mean_exact["valid"] else best)
                rf = analyze_trajectory_focus(ds, env_base, start, k0, M, (ds.get("env") or {}).get("pol"))
            frame_focus = record_focus_frame(memo["focusStats"], {
                "step": step, "t": step * 0.005, "mode": focus_mode, "issue": rf["issue"], "reason": rf["reason"],
                "intensity": round(rf["intensity"], 3), "focusS": round(rf["focusS"], 2) if rf["focusS"] is not None else None,
                "focusT": round(rf["focusT"], 3) if rf["focusT"] is not None else None, "deltaS": round(rf["deltaS"], 2) if rf["deltaS"] is not None else None,
                "lNodes": rf["lNodes"], "vNodes": rf["vNodes"],
                **{k: focus_meta[k] for k in ("rounds", "focusRounds", "repairTriggers", "repairsTried", "repairsImproved", "repairsFeasible", "repairsAdopted", "repairExactAdopted", "delayTriggered", "delayEvaluated", "delayFeasible", "delayAdopted")},
                "delaySpec": {k: round(focus_meta["delaySpec"][k], 2) for k in ("solidEnd", "transFrom", "transWidth", "entrySpeed", "fromL", "toL")} if focus_meta["delaySpec"] else None,
                "chosenBranch": best["branchId"],
            })
        if weave_mode > 0 and self.is_ego_solver:
            d = weave_meta.get("diag")
            frame_weave = record_weave_frame(memo["weaveStats"], {**(d or {"weaveActive": False, "triggered": False, "budget": 0, "rollouts": 0, "warmReused": False, "primaryObs": None, "nextObs": None, "baseMetrics": None, "finalMetrics": None, "actions": [], "stopReason": "not_weave", "improved": False, "reverted": False, "arbitrationProtected": False, "finalChosen": False, "gatesSummary": []}), "step": step, "t": step * 0.005, "mode": weave_mode, "chosenBranch": best["branchId"]})
        if route_mode > 0 and self.is_ego_solver:
            rd = route_meta.get("diag")
            act_ad = bool(rd and rd.get("adopted") and route_meta.get("chosenCand") is best)
            frame_route = record_route_frame(memo["routeStats"], {**(rd or {"navActive": False, "target": None, "exit": None, "gate": None, "remToSolid": None, "phaseBefore": self.passing["phase"], "baseStatus": "not_applicable", "triggered": False, "triggerReason": "no_nav", "alignEstimate": None, "budget": 0, "rollouts": 0, "tried": 0, "feasible": 0, "withdrawn": False, "stopReason": "not_needed", "selectedSpec": None, "crossings": None, "trials": []}), "step": step, "t": step * 0.005, "mode": route_mode, "adopted": act_ad, "phaseAfter": self.passing["phase"], "chosenBranch": best["branchId"], "decisionReason": (decision or {}).get("reason", "")})
        if guidance_mode > 0 and self.is_ego_solver:
            gd = guidance_meta.get("diag")
            if not gd:
                bn = body_bounds_at(x)
                sc_g = analyze_guidance_scene(x, env_base, self.passing, p, start, end, bn, bay_use_mode == 1)
                sg_g = compute_guidance_signals(sc_g, x, env_base, self.passing, p, start, end, bn, best, env_changed, step, ((memo.get("lastPlan") or {}).get("best") or {}).get("branchId", ""))
                frame_guidance = record_guidance_frame(memo["guidanceStats"], {
                    "step": step, "t": step * 0.005, "dt": sg_g["dt"], "mode": guidance_mode, "bayUse": bay_use_mode,
                    "corridorStatus": sc_g["corridorStatus"], "laneGuidance": round(sc_g["laneGuidance"], 3),
                    "rightTrafficObserved": sc_g["rightTrafficObserved"],
                    "signals": {k: sg_g[k] for k in ("reachability", "efficiency", "responsibility", "risk", "predictability")},
                    "channels": {"before": [[round(iv[0], 2), round(iv[1], 2)] for iv in sc_g["beforeFree"]], "atBlock": [[round(iv[0], 2), round(iv[1], 2)] for iv in sc_g["atBlockFree"]], "after": [[round(iv[0], 2), round(iv[1], 2)] for iv in sc_g["afterFree"]], "bayZone": dict(sc_g["bayZone"]) if sc_g["bayZone"] else None, "primaryBlock": {"near": round(sc_g["primaryBlock"]["near"], 2), "far": round(sc_g["primaryBlock"]["far"], 2), "obsMinL": round(sc_g["primaryBlock"]["obsMinL"], 2), "obsMaxL": round(sc_g["primaryBlock"]["obsMaxL"], 2)} if sc_g["primaryBlock"] else None, "returnL": round(sc_g["primaryReturnL"], 2) if sc_g["primaryReturnL"] is not None else None},
                    "bayMetrics": None, "waitMetrics": None, "selectedDeviations": None, "triggered": False,
                    "triggerReason": "bay_not_zone" if sc_g["primaryBlock"] else "clear_straight",
                    "stopReason": "not_needed", "budget": 12, "rollouts": 0, "tried": 0, "feasible": 0,
                    "adopted": False, "adoptedKind": "", "phaseBefore": self.passing["phase"], "phaseAfter": self.passing["phase"],
                    "chosenBranch": best["branchId"], "decisionReason": (decision or {}).get("reason", ""), "trials": [],
                })
            else:
                frame_guidance = record_guidance_frame(memo["guidanceStats"], {**gd, "step": step, "t": step * 0.005, "mode": guidance_mode, "bayUse": bay_use_mode, "adopted": bool(gd.get("adopted") and guidance_meta.get("chosenCand") is best), "phaseAfter": self.passing["phase"], "chosenBranch": best["branchId"], "decisionReason": (decision or {}).get("reason", "")})

        avg_sig_l = sum(sl) / M
        brk_flag = bool(best["env"].get("brake"))
        pol_u = best["env"].get("pol")
        sat3_u = pol_u["sat3Mul"] if pol_u else self.muC[6]
        best["channels"] = {
            "C1": 1.0 if brk_flag else risk(best["minGap"], m["obsSpan"], p["v_cruise"], 0.0, m),
            "C2": 0.0 if brk_flag else risk(best["curb"], m["curbSpan"], p["v_cruise"], 0.0, m),
            "liveObs": risk(best["minGap"], m["obsSpan"], x[2], x[5], m),
            "liveCurb": risk(best["curb"], m["curbSpan"], x[2], x[5], m),
            "vRisk": (best["first"] or {}).get("limit", 0.0),
            "C3": (best["first"] or {}).get("limit", 0.0),
            "mg": best["minGap"], "mc": best["curb"], "avgSigL": avg_sig_l,
            "tauRet": pol_u["tauRet"] if pol_u else 0.0, "tauLead": pol_u["tauLead"] if pol_u else 0.0,
            "leadMean": mc[1], "leadSigma": sc[1], "leadCap": lead_cap, "leadTrace": lead_trace,
            "blockFrames": self.blockFrames, "noise": noise,
            "tauVLead": pol_u["tauVLead"] if pol_u else 0.0, "alphaLam": pol_u["alphaLam"] if pol_u else 1.0,
            "sat1Mul": pol_u["sat1Mul"] if pol_u else self.muC[4], "sat2Mul": pol_u["sat2Mul"] if pol_u else self.muC[5],
            "sat3Mul": sat3_u, "b3Cap": clamp(p["c4_sat"] * sat3_u, p["c4_sat"], p["eps"]),
            "preSteerRem": self.livePreRem, "gammaDec": pol_u["gammaDec"] if pol_u else 0.0,
            "evaluation": self.eval_tracker.commit_evaluation(best, anchor_evidence),
            "moderationFrame": frame_mod, "focusFrame": frame_focus, "weaveFrame": frame_weave,
            "routeFrame": frame_route, "guidanceFrame": frame_guidance,
            "decision": decision, "searchBudget": n_iters, "searchRounds": search_rounds,
            "mfFrames": 1 + len(active_anchors), "nModes": n_valid_modes,
            "residualExpanded": residual_expanded,
            "predResidual": round(pred_res_fb, 3),
            "gmm": gmm_diag,
        }

        vis_cloud = [c for c in fan_samples if c and c is not best and c.get("X") and len(c["X"]) > 1]
        if alt_mode_res and alt_mode_res is not best and len(alt_mode_res.get("X", [])) > 1:
            vis_cloud.insert(0, {"X": alt_mode_res["X"], "valid": True, "branchId": "ALT", "rejectReason": "", "branchScore": alt_mode_res["branchScore"], "igoAltMode": True, "igoElite": True, "igoFade": 1.0})
        if vis_cloud:
            vis_cloud.sort(key=lambda a: -1 if a.get("igoAltMode") else (0 if a.get("igoElite") else (1 if a.get("valid") else 2)))
            vis_cloud = vis_cloud[:36]
            self.lastCloud, self.lastCloudS = vis_cloud, start
        elif self.lastCloud and abs(start - self.lastCloudS) < 8.0:
            dec = max(0.25, 1.0 - abs(start - self.lastCloudS) / 8.0)
            vis_cloud = [{**c, "igoFade": c.get("igoFade", 1.0) * dec} for c in self.lastCloud]

        return {"best": best, "candidates": [best] + vis_cloud, "sSight": s_sight, "stopReserve": min(best["minGap"], best["curb"]) - m["hard"], "solveMs": (time.perf_counter() - t0) * 1000.0}

    def ctrl(self, y: Sequence[float], p_in: Dict[str, Any], step: int, memo: Dict[str, Any], behavior: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        p = self.planner_params_fn(p_in)
        best = memo["lastPlan"]["best"]
        if best["env"]["p"].get("turnAt"):
            p["turnAt"] = best["env"]["p"]["turnAt"]
        pred = self.predict(y, p, step, memo, False)
        x, b, w, lf = pred["x"], pred["b"], pred["w"], pred["lf"]
        env, ch = best["env"], best["channels"]
        h = max(0.005, float(p.get("tc_ms", 0.0)) * 0.001)
        elapsed = max(0, step - memo["lastPlanStep"]) * 0.005
        live_beh = ({**behavior, "leadCap": ch.get("leadCap", C_HI[1])} if behavior else None)
        law = self.forward(x, b, w, lf, h, env, self.clearance(x, env, False, elapsed), self.livePreRem, elapsed, live_beh)
        self.liveLf = law["lfNext"]
        if self.livePreRem > 0.0:
            self.livePreRem = max(0.0, self.livePreRem - 0.005)
            if self.livePreRem <= 0.001:
                self.livePreRem = 0.0
                self.preSteerDone = True
        ch["preSteerRem"] = self.livePreRem
        j_cmd, u = law["u"][0], law["u"][1]
        memo["lastAppliedW"], memo["lastAppliedJ"] = u, j_cmd
        ch["C3"], ch["C4"] = law["limit"], law
        ch["C5"] = {"slew": law["slew"], "maxG": p["c5_slew"]}
        ch["C6"] = {"j": j_cmd, "blocked": bool(env.get("brake"))}
        return {
            "u": u, "jCmd": j_cmd, "tau": u, "lRef": law["L"], "vRef": law["limit"],
            "y_obs": [law["L"], law["limit"], ch["mg"], 0.0],
            "satInfo": [
                {"name": "预瞄 τ (s)", "arg": ch.get("tauLead", 0.0), "lim": ch.get("leadCap", C_HI[1])},
                {"name": "IGO 饱和 b₃", "arg": ch.get("b3Cap", p["c4_sat"]), "lim": p["eps"]},
                {"name": "τ_ret 回中时延", "arg": ch.get("tauRet", 0.0), "lim": 3.60},
                {"name": "IGO 分布 σ_l", "arg": ch.get("avgSigL", 0.0), "lim": 2.10},
                {"name": "C1 ρ障碍", "arg": ch["liveObs"], "lim": 1.0},
                {"name": "C2 ρ路缘", "arg": ch["liveCurb"], "lim": 1.0},
                {"name": "C4 嵌套前推", "arg": law["fb"], "lim": p["eps"]},
                {"name": "C5 曲率斜率", "arg": law["slew"], "lim": p["c5_slew"]},
                {"name": "C3 横加包络", "arg": x[2] * x[2] * x[5], "lim": p["ay_max"]},
                {"name": "C6 纵向/AEB", "arg": j_cmd, "lim": p["j_brk"] if j_cmd < 0 else p["j_max"]},
            ],
        }
