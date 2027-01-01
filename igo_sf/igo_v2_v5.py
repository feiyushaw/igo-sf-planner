"""Complete 1:1 port of V2 Focus, V3 Weave, V4 Route Sequence, and V5 Guidance engines."""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .geometry import body_bounds_at, exact_obb_sat_gap_world
from .prng import attend, clamp, smooth_range
from .road import RoadRefCache, fork_map
from .specs import (
    AD_LANE_DIV_L,
    AD_LANE_WIDTH,
    AD_RIGHT_TURN_DIV_L,
    AD_ROAD_L_MAX,
    AD_ROAD_L_MIN,
    BAY_START,
    SAMPLE_SPEC,
    SOLID_LENGTH,
)

KNOT_DS = 10.5
P_FRONT = SAMPLE_SPEC.front_reach
H_WID = SAMPLE_SPEC.half_wid
R_REAR = SAMPLE_SPEC.rear_overhang
L_LO = AD_ROAD_L_MIN + H_WID + 0.05
L_HI = AD_ROAD_L_MAX - H_WID - 0.05
V_LO = 0.05
V_HI = 1.0
C_LO = (0.12, 0.35, 0.45, 0.75, 0.70, 0.70, 1.00, 0.00, 0.00)
C_HI = (3.60, 2.40, 1.45, 1.40, 1.75, 1.75, 3.20, 1.50, 4.00)
C_DEF = (0.55, 0.65, 0.76, 1.05, 1.12, 1.12, 1.85, 0.00, 0.20)


# =========================================================================
# V2 Focus Attention & Repair
# =========================================================================
def choose_obs_escape_side(l_focus: float, obs_l: Optional[float], env: Dict[str, Any]) -> int:
    if obs_l is None:
        return -1 if l_focus >= 0.0 else 1
    peer = env.get("peer")
    right_min = (AD_RIGHT_TURN_DIV_L + H_WID + 0.12) if (peer and peer.get("weights") and not env.get("pass")) else (L_LO + 0.12)
    left_max = (AD_LANE_DIV_L - H_WID - 0.08) if (peer and peer.get("straight") and not env.get("pass")) else (L_HI - 0.12)
    room_left = left_max - obs_l
    room_right = obs_l - right_min
    if abs(l_focus - obs_l) > 0.35:
        cur_side = 1 if l_focus >= obs_l else -1
        if (cur_side > 0 and room_left > 1.2) or (cur_side < 0 and room_right > 1.2):
            return cur_side
    return 1 if room_left >= room_right else -1


def compute_knot_attribution(
    issue: str,
    intensity: float,
    focus_s: Optional[float],
    v_focus: float,
    pol: Optional[Dict[str, Any]],
    env: Dict[str, Any],
    start: float,
    k0: int,
    M: int,
) -> Dict[str, Any]:
    wL = [0.0] * M
    wV = [0.0] * M
    if issue == "none" or intensity <= 1e-6 or focus_s is None:
        return {"wL": wL, "wV": wV, "lNodes": [], "vNodes": []}
    p = env["p"]
    v_ref = max(2.0, v_focus or 0.0)
    tau_lead = pol["tauLead"] if pol else C_DEF[1]
    tau_v_lead = pol["tauVLead"] if pol else C_DEF[2]
    d_lead_l = clamp(tau_lead * max(3.0, v_ref), 2.5, 22.0)
    d_lead_v = clamp(tau_v_lead * v_ref, 2.0, 16.0)
    a_dec = max(1.5, min(3.8, -float(p.get("a_min", -8.5)) * 0.45))
    d_brake = clamp((v_ref * v_ref) / (2.0 * a_dec), 4.0, 30.0)
    dist = max(3.0, focus_s - start)
    s_peak_l = clamp(focus_s - min(d_lead_l + 0.55 * v_ref, 0.75 * dist), start, focus_s)
    s_peak_v = clamp(focus_s - min(d_lead_v + 0.45 * d_brake, 0.80 * dist), start, focus_s)
    span_up_l = clamp(d_lead_l + 1.35 * v_ref + 6.0, 12.0, 32.0)
    span_up_v = clamp(d_lead_v + d_brake + 6.0, 14.0, 38.0)
    span_dn_l = 6.5
    span_dn_v = 4.0
    max_l = max_v = 0.0
    for i in range(M):
        sk = (k0 + i) * KNOT_DS
        dL = (s_peak_l - sk) / span_up_l if sk <= s_peak_l else (sk - s_peak_l) / span_dn_l
        val_l = 0.0 if dL > 1.7 else math.exp(-(1.8 if sk <= s_peak_l else 3.2) * dL * dL)
        dV = (s_peak_v - sk) / span_up_v if sk <= s_peak_v else (sk - s_peak_v) / span_dn_v
        val_v = 0.0 if dV > 1.7 else math.exp(-(1.7 if sk <= s_peak_v else 3.5) * dV * dV)
        wL[i] = val_l
        wV[i] = val_v
        max_l = max(max_l, val_l)
        max_v = max(max_v, val_v)

    straight_clamped = bool(env.get("peer") and env["peer"].get("straight") and not env.get("pass"))
    gL, gV = 1.0, 0.8
    if issue == "obs":
        gL, gV = (0.15, 1.0) if straight_clamped else (1.0, 0.78)
    elif issue == "curb":
        gL, gV = 1.0, 0.55
    elif issue == "ay":
        gL, gV = 0.35, 1.0
    elif issue == "rule":
        gL, gV = (0.20 if straight_clamped else 0.95), 0.85
    elif issue == "stall":
        gL, gV = 0.30, 0.80

    l_nodes = []
    v_nodes = []
    for i in range(M):
        wL[i] = (wL[i] / max_l) * gL if max_l > 1e-6 else 0.0
        wV[i] = (wV[i] / max_v) * gV if max_v > 1e-6 else 0.0
        sk = (k0 + i) * KNOT_DS
        if wL[i] >= 0.25:
            l_nodes.append({"idx": i, "k": k0 + i, "s": sk, "w": round(wL[i] * intensity, 2)})
        if wV[i] >= 0.25:
            v_nodes.append({"idx": i, "k": k0 + i, "s": sk, "w": round(wV[i] * intensity, 2)})
    l_nodes.sort(key=lambda n: -n["w"])
    v_nodes.sort(key=lambda n: -n["w"])
    return {"wL": wL, "wV": wV, "lNodes": l_nodes[:3], "vNodes": v_nodes[:3]}


def analyze_trajectory_focus(
    res: Optional[Dict[str, Any]], env: Dict[str, Any], start: float, k0: int, M: int, pol: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    d = res.get("diag") if res else None
    m = env["m"]
    p = env["p"]
    if not res or not d:
        return {
            "issue": "none", "reason": "", "intensity": 0.0, "hard": False,
            "focusS": None, "focusT": None, "deltaS": None, "vFocus": 0.0,
            "lFocus": 0.0, "side": 0, "obsL": None, "wL": [0.0] * M, "wV": [0.0] * M,
            "lNodes": [], "vNodes": [],
        }
    obs_band = m["hard"] + 0.30
    curb_band = m["hard"] + 0.22
    ay_band = 0.80 * p["ay_max"]
    issue = "none"
    reason = res.get("rejectReason", "")
    intensity = 0.0
    hard = not res["valid"]
    focus_s = focus_t = obs_l = None
    v_focus = l_focus = 0.0
    side = 0

    if not res["valid"] and d.get("fail"):
        f = d["fail"]
        reason = f["reason"]
        focus_s, focus_t, v_focus, l_focus, obs_l = f["s"], f["t"], f["v"], f["l"], f["obsL"]
        if reason == "OBB":
            issue = "obs"
            df = max(0.0, (m["hard"] + 0.02) - f["mg"])
            intensity = clamp(0.65 + 0.35 * clamp(df / 0.45, 0.0, 1.0), 0.65, 1.0)
            side = choose_obs_escape_side(f["l"], f["obsL"], env)
        elif reason == "CURB":
            issue = "curb"
            df = max(0.0, (m["hard"] + 0.02) - f["mc"])
            intensity = clamp(0.62 + 0.35 * clamp(df / 0.35, 0.0, 1.0), 0.62, 0.98)
            side = f["curbSide"] or (-1 if f["l"] >= 0 else 1)
        elif reason in ("AY", "KAPPA"):
            issue = "ay"
            over = max(0.0, f["ay"] - p["ay_max"]) / max(0.5, 0.35 * p["ay_max"]) if reason == "AY" else 0.45
            intensity = clamp(0.60 + 0.35 * clamp(over, 0.0, 1.0), 0.60, 0.96)
            side = -1 if f["k"] >= 0 else 1
        elif reason in ("SOLID", "LANE", "TURN_LANE", "MISSED_TURN", "BEFORE_BAY"):
            issue = "rule"
            intensity = 0.78
            l0 = res["X"][0][1] if res.get("X") else 0.0
            if reason in ("TURN_LANE", "BEFORE_BAY"):
                side = 1
            elif reason in ("LANE", "MISSED_TURN"):
                side = -1
            else:
                side = -1 if l0 < AD_LANE_DIV_L else 1
        else:
            issue = "stall"
            intensity = 0.55
            side = choose_obs_escape_side(f["l"], f["obsL"], env)
    else:
        u_obs = clamp((obs_band - d["minGap"]["val"]) / max(0.08, obs_band - m["hard"]), 0.0, 1.0) if d["minGap"]["val"] < obs_band else 0.0
        u_curb = clamp((curb_band - d["minCurb"]["val"]) / max(0.06, curb_band - m["hard"]), 0.0, 1.0) if d["minCurb"]["val"] < curb_band else 0.0
        u_ay = clamp((d["peakAy"]["val"] - ay_band) / max(0.2, p["ay_max"] - ay_band), 0.0, 1.0) if d["peakAy"]["val"] > ay_band else 0.0
        cands = [
            {"issue": "obs", "raw": 0.55 * u_obs * u_obs, "prio": 1.15 * 0.55 * u_obs * u_obs, "ev": d["minGap"]},
            {"issue": "curb", "raw": 0.48 * u_curb * u_curb, "prio": 1.00 * 0.48 * u_curb * u_curb, "ev": d["minCurb"]},
            {"issue": "ay", "raw": 0.45 * u_ay * u_ay, "prio": 0.95 * 0.45 * u_ay * u_ay, "ev": d["peakAy"]},
        ]
        cands.sort(key=lambda c: -c["prio"])
        if cands[0]["raw"] >= 0.08:
            top = cands[0]
            issue = top["issue"]
            intensity = top["raw"]
            ev = top["ev"]
            focus_s, focus_t, v_focus, l_focus = ev["s"], ev["t"], ev["v"], ev["l"]
            if issue == "obs":
                obs_l = ev["obsL"]
                side = choose_obs_escape_side(l_focus, obs_l, env)
            elif issue == "curb":
                side = ev["side"] or (-1 if l_focus >= 0 else 1)
            else:
                side = -1 if ev.get("k", 0.0) >= 0 else 1

    attr = compute_knot_attribution(issue, intensity, focus_s, v_focus, pol or (res.get("env") or {}).get("pol"), env, start, k0, M)
    return {
        "issue": issue, "reason": reason, "intensity": intensity, "hard": hard,
        "focusS": focus_s, "focusT": focus_t,
        "deltaS": (focus_s - start) if focus_s is not None else None,
        "vFocus": v_focus, "lFocus": l_focus, "side": side, "obsL": obs_l,
        "wL": attr["wL"], "wV": attr["wV"], "lNodes": attr["lNodes"], "vNodes": attr["vNodes"],
    }


def is_focus_repair_improved(parent: Dict[str, Any], child: Dict[str, Any]) -> Tuple[bool, bool]:
    p_res, c_res, pf, cf = parent["res"], child["res"], parent["focus"], child["focus"]
    if not p_res["valid"] and c_res["valid"]:
        return True, True
    if p_res["valid"] and not c_res["valid"]:
        return False, False
    if not p_res["valid"] and not c_res["valid"]:
        p_fs = (p_res.get("diag", {}).get("fail") or {}).get("s", p_res["X"][0][0])
        c_fs = (c_res.get("diag", {}).get("fail") or {}).get("s", c_res["X"][0][0])
        if pf["issue"] == "obs":
            ok = (c_res["rejectReason"] != "OBB" and c_fs > p_fs + 1.5) or (c_res["minGap"] > p_res["minGap"] + 0.04 and c_fs >= p_fs - 0.5) or (c_fs > p_fs + 2.5)
            return ok, False
        if pf["issue"] == "curb":
            ok = (c_res["rejectReason"] != "CURB" and c_fs > p_fs + 1.5) or (c_res["curb"] > p_res["curb"] + 0.04 and c_fs >= p_fs - 0.5) or (c_fs > p_fs + 2.5)
            return ok, False
        if pf["issue"] == "ay":
            ok = (c_res["rejectReason"] not in ("AY", "KAPPA") and c_fs > p_fs + 1.5) or (c_res["peak"] < p_res["peak"] - 0.25 and c_fs >= p_fs - 0.5)
            return ok, False
        if pf["issue"] == "rule":
            ok = (c_res["rejectReason"] != p_res["rejectReason"] and c_fs > p_fs + 1.5) or (c_fs > p_fs + 2.5)
            return ok, False
        return (c_fs > p_fs + 2.5 or c_res["branchScore"] < p_res["branchScore"] - 40.0), False
    return (cf["intensity"] <= pf["intensity"] - 0.08), False


def generate_focus_repair_children(
    parents: Sequence[Dict[str, Any]],
    max_total: int,
    env: Dict[str, Any],
    start: float,
    k0: int,
    M: int,
    lead_cap: float,
    eval_fast: Callable[[List[float], List[float], List[float]], Dict[str, Any]],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not parents or max_total <= 0:
        return out
    straight_clamped = bool(env.get("peer") and env["peer"].get("straight") and not env.get("pass"))
    per_parent = max_total if len(parents) == 1 else max_total // len(parents)
    for parent in parents:
        if len(out) >= max_total:
            break
        f = parent.get("focus")
        if not f or f["intensity"] < 0.20:
            continue
        budget = min(per_parent, max_total - len(out))
        side = f["side"] or 1
        step_l = clamp(0.45 + 0.90 * f["intensity"], 0.45, 1.40)
        drop_v1 = clamp(0.16 + 0.22 * f["intensity"], 0.14, 0.40)
        drop_v2 = clamp(0.28 + 0.28 * f["intensity"], 0.25, 0.55)
        variants: List[Dict[str, Any]] = []
        if straight_clamped and f["issue"] in ("obs", "rule"):
            variants = [
                {"dL": 0.0, "dV": -drop_v1, "cNudge": None},
                {"dL": 0.0, "dV": -drop_v2, "cNudge": (2, 0.14)},
                {"dL": side * 0.08, "dV": -drop_v2, "cNudge": (8, 0.35)},
            ]
        elif f["issue"] == "obs":
            variants = [
                {"dL": side * step_l, "dV": 0.0, "cNudge": None},
                {"dL": side * 0.85 * step_l, "dV": -drop_v1, "cNudge": None},
                {"dL": -side * 1.05 * step_l, "dV": -0.14, "cNudge": None},
                {"dL": side * 0.65 * step_l, "dV": -drop_v2, "cNudge": (8, 0.45)},
            ]
        elif f["issue"] == "curb":
            variants = [
                {"dL": side * (0.50 + 0.80 * f["intensity"]), "dV": 0.0, "cNudge": None},
                {"dL": side * (0.50 + 0.70 * f["intensity"]), "dV": -drop_v1, "cNudge": None},
                {"dL": side * (0.85 + 0.60 * f["intensity"]), "dV": -drop_v2, "cNudge": None},
            ]
        elif f["issue"] == "ay":
            variants = [
                {"dL": 0.0, "dV": -drop_v1, "cNudge": None},
                {"dL": 0.0, "dV": -drop_v2, "smoothL": 0.35, "cNudge": (8, 0.50)},
                {"dL": 0.0, "dV": -drop_v1, "smoothL": 0.45, "cNudge": (1, 0.10)},
            ]
        elif f["issue"] == "rule":
            variants = [
                {"dL": side * (0.55 + 0.75 * f["intensity"]), "dV": -drop_v1, "cNudge": None},
                {"dL": side * (0.75 + 0.65 * f["intensity"]), "dV": -drop_v2, "cNudge": None},
            ]
        else:
            variants = [
                {"dL": 0.0, "dV": 0.22 + 0.18 * f["intensity"], "cNudge": None},
                {"dL": side * 0.45, "dV": 0.25, "cNudge": None},
            ]
        for spec in variants[:budget]:
            la = list(parent["lA"])
            va = list(parent["vA"])
            ca = list(parent["cA"])
            for i in range(M):
                wl, wv = f["wL"][i], f["wV"][i]
                if wl >= 0.08:
                    l_new = la[i] + spec["dL"] * wl
                    if spec.get("smoothL") and 0 < i < M - 1:
                        avg = 0.5 * (parent["lA"][i - 1] + parent["lA"][i + 1])
                        l_new = l_new + spec["smoothL"] * wl * (avg - l_new)
                    la[i] = clamp(l_new, L_LO, L_HI)
                if wv >= 0.08 and spec["dV"]:
                    va[i] = clamp(va[i] + spec["dV"] * wv, V_LO, V_HI)
            if spec["cNudge"]:
                d_idx, delta = spec["cNudge"]
                ca[d_idx] = clamp(ca[d_idx] + delta, C_LO[d_idx], lead_cap if d_idx == 1 else C_HI[d_idx])
            res = eval_fast(la, va, ca)
            child = {"lA": la, "vA": va, "cA": ca, "res": res, "focusRepair": True, "focusParentIssue": f["issue"]}
            child["focus"] = analyze_trajectory_focus(res, env, start, k0, M, (res.get("env") or {}).get("pol"))
            imp, rec = is_focus_repair_improved(parent, child)
            child["focusImproved"] = imp
            child["focusRecovered"] = rec
            out.append(child)
    return out


def focus_sort_key(c: Dict[str, Any]) -> Tuple[int, int, int, float]:
    res = c["res"]
    if res["valid"]:
        return (0, 0, 0, res["branchScore"] + 18.0 * (c.get("focus", {}).get("intensity", 0.0)))
    fail_s = (res.get("diag", {}).get("fail") or {}).get("s", res["X"][0][0])
    dist_band = int(math.floor((fail_s - res["X"][0][0]) / 3.0))
    sev = int(math.floor((c.get("focus", {}).get("intensity", 1.0)) * 10.0))
    return (1, -dist_band, sev, res["branchScore"])


# =========================================================================
# V3 Weave Local Action Iteration
# =========================================================================
def evaluate_weave_profile(
    res: Dict[str, Any],
    env: Dict[str, Any],
    gates: Sequence[Dict[str, Any]],
    start: float,
    road: RoadRefCache,
    obs_safe_margin: float,
) -> Dict[str, Any]:
    m = env["m"]
    p = env["p"]
    obs_target = max(m["hard"] + 0.12, min(obs_safe_margin, m["hard"] + 0.30))
    curb_target = max(m["hard"] + 0.12, min(m["hard"] + m["curbSpan"], m["hard"] + 0.22))
    ay_hard = max(1.0, p["ay_max"])
    ay_target = 0.80 * ay_hard
    X = res.get("X") or []
    t_grid = res.get("tGrid") or []
    x0 = X[0] if X else [start, 0.0, 0.0, 0.0, 0.0, 0.0]
    tail0 = x0[0] - R_REAR - H_WID * abs(math.sin(x0[4]))
    active_obs = [o for o in env["obs"] if o["s"] + o["aabbS"] >= tail0 - 0.15]
    restrict_turn = bool(env.get("peer") and env["peer"].get("weights") and env.get("pass") not in ("right", "escape"))
    w_pos = []
    div_right = 99.0
    div_right_s = start
    for st in X:
        s, l, _, _, e = st[0], st[1], st[2], st[3], st[4]
        wx, wy, wyaw, _, _ = road.frenet_to_world(s, l, e)
        w_pos.append((wx, wy, wyaw))
        if restrict_turn:
            sn = math.sin(e)
            lo = l - H_WID * abs(math.cos(e)) - max(R_REAR * sn, -P_FRONT * sn)
            margin_r = lo - AD_RIGHT_TURN_DIV_L
            if margin_r < div_right:
                div_right = margin_r
                div_right_s = s
    raw_curb = res.get("curb", 99.0)
    eff_curb = min(raw_curb, div_right)
    eff_curb_side = 1 if div_right < raw_curb else ((res.get("diag") or {}).get("minCurb", {}).get("side") or (-1 if x0[1] >= AD_LANE_DIV_L else 1))
    min_curb_s = div_right_s if div_right < raw_curb else ((res.get("diag") or {}).get("minCurb", {}).get("s", start))
    curb_p = max(0.0, (curb_target - eff_curb) / max(0.05, curb_target - m["hard"]))
    peak_ay = res.get("peak", 0.0)
    peak_ay_s = (res.get("diag") or {}).get("peakAy", {}).get("s", start)
    ay_p = max(0.0, (peak_ay - ay_target) / max(0.2, ay_hard - ay_target))

    obs_profiles = []
    obs_map: Dict[int, Dict[str, Any]] = {}
    for o in active_obs:
        min_gap = 99.0
        at_s, at_t, at_l, at_v, at_e = start, 0.0, x0[1], x0[2], x0[4]
        for i, w in enumerate(w_pos):
            g = exact_obb_sat_gap_world(w[0], w[1], w[2], o)
            if g < min_gap:
                min_gap = g
                at_s, at_t, at_l, at_v, at_e = X[i][0], t_grid[i], X[i][1], X[i][2], X[i][4]
        seg_idx = 0
        best_dist = float("inf")
        for j, gt in enumerate(gates):
            d = (gt["near"] - o["s"]) if o["s"] < gt["near"] else ((o["s"] - gt["far"]) if o["s"] > gt["far"] else 0.0)
            if d < best_dist:
                best_dist = d
                seg_idx = j
        ego_center = at_s + SAMPLE_SPEC.com_offset
        if seg_idx < len(gates) - 1 and ego_center >= o["s"] - 0.35:
            phase = "depart"
        elif seg_idx > 0 and ego_center < o["s"] + 0.35:
            phase = "approach"
        else:
            phase = "approach" if ego_center < o["s"] else "depart"
        seg_ref_l = gates[seg_idx]["L"] if seg_idx < len(gates) else at_l
        diff = seg_ref_l - o["l"]
        away_sign = (1 if diff > 0 else (-1 if diff < 0 else (1 if at_l >= o["l"] else -1)))
        pval = max(0.0, (obs_target - min_gap) / max(0.05, obs_target - m["hard"]))
        item = {
            "id": o["id"], "s": o["s"], "l": o["l"], "near": o["s"] - o["aabbS"], "far": o["s"] + o["aabbS"],
            "segIdx": seg_idx, "phase": phase, "awaySign": away_sign, "minGap": min_gap,
            "atS": at_s, "atT": at_t, "atL": at_l, "atV": at_v, "atE": at_e, "P": pval,
        }
        obs_profiles.append(item)
        obs_map[o["id"]] = item
    obs_profiles.sort(key=lambda a: (-a["P"], a["minGap"], a["s"]))
    primary = obs_profiles[0] if obs_profiles else None
    nxt = None
    if primary:
        nxt = next((o for o in obs_profiles if o["id"] != primary["id"] and o["segIdx"] > primary["segIdx"]), None)
        if nxt is None:
            nxt = next((o for o in obs_profiles if o["id"] != primary["id"] and o["s"] > primary["s"]), None)
        if nxt is None and len(obs_profiles) > 1:
            nxt = obs_profiles[1]
    primary_p = primary["P"] if primary else 0.0
    max_other = obs_profiles[1]["P"] if len(obs_profiles) > 1 else 0.0
    total_p = primary_p + 0.45 * max_other + 0.55 * curb_p + 0.35 * ay_p
    return {
        "obsTarget": obs_target, "curbTarget": curb_target, "ayTarget": ay_target, "ayHard": ay_hard,
        "obsProfiles": obs_profiles, "obsMap": obs_map, "primaryObs": primary, "nextObs": nxt,
        "primaryP": primary_p, "maxOtherObsP": max_other, "curbP": curb_p, "ayP": ay_p, "totalP": total_p,
        "effCurb": eff_curb, "rawCurb": raw_curb, "effCurbSide": eff_curb_side, "minCurbS": min_curb_s,
        "peakAy": peak_ay, "peakAyS": peak_ay_s,
    }


def eval_gate_obs_min_gap(
    res: Dict[str, Any], env: Dict[str, Any], gate0: Dict[str, Any], start: float, ego_yaw: float, road: RoadRefCache
) -> float:
    X = res.get("X") or []
    if not X or not gate0:
        return res.get("minGap", 99.0)
    tail0 = start - R_REAR - H_WID * abs(math.sin(ego_yaw))
    target_obs = [
        o for o in env["obs"]
        if o["s"] + o["aabbS"] >= tail0 - 0.15
        and o["s"] - o["aabbS"] <= gate0["far"] + 1.5
        and o["s"] + o["aabbS"] >= gate0["near"] - 1.5
    ]
    if not target_obs:
        return res["minGap"]
    min_g = 99.0
    for st in X:
        if st[0] > gate0["far"] + R_REAR + 6.0:
            break
        wx, wy, wyaw, _, _ = road.frenet_to_world(st[0], st[1], st[4])
        for o in target_obs:
            min_g = min(min_g, exact_obb_sat_gap_world(wx, wy, wyaw, o))
    return min_g


def _is_weave_variant_acceptable(
    cand: Optional[Dict[str, Any]], cand_prof: Optional[Dict[str, Any]],
    anchor: Optional[Dict[str, Any]], anchor_prof: Optional[Dict[str, Any]],
    base: Optional[Dict[str, Any]], base_prof: Optional[Dict[str, Any]],
    env_base: Dict[str, Any], is_speed_rec: bool = False,
) -> Tuple[bool, str]:
    if not cand or not cand["valid"] or not cand_prof:
        return False, (cand.get("rejectReason") if cand else "INVALID") or "INVALID"
    m = env_base["m"]
    if base and base["valid"] and base_prof:
        for bo in base_prof["obsProfiles"]:
            co = cand_prof["obsMap"].get(bo["id"])
            if not co:
                continue
            floor_gap = min(bo["minGap"], cand_prof["obsTarget"]) - 0.04
            prot_gap = min(bo["minGap"], m["hard"] + 0.24)
            if co["minGap"] < max(floor_gap, prot_gap - 0.005) and co["minGap"] < bo["minGap"] - 0.025:
                return False, "OBS_DEGRADE"
        curb_floor = min(base_prof["effCurb"], cand_prof["curbTarget"]) - 0.025
        if cand_prof["effCurb"] < curb_floor and cand_prof["effCurb"] < base_prof["effCurb"] - 0.015:
            return False, "CURB_DEGRADE"
        if cand["peak"] > max(base["peak"], cand_prof["ayTarget"]) + 0.25:
            return False, "AY_DEGRADE"
        if cand["interactionLoss"] > base["interactionLoss"] + max(0.45, 0.25 * base["interactionLoss"]):
            return False, "PEER_DEGRADE"
        base_prog = (base.get("laneTerms") or {}).get("progress", 0.0)
        cand_prog = (cand.get("laneTerms") or {}).get("progress", 0.0)
        if cand_prog < base_prog - max(2.5, 0.16 * base_prog):
            return False, "PROG_DEGRADE"
    if not anchor or not anchor["valid"] or not anchor_prof:
        return True, "RECOVERED"
    if is_speed_rec:
        a_prog = (anchor.get("laneTerms") or {}).get("progress", 0.0)
        c_prog = (cand.get("laneTerms") or {}).get("progress", 0.0)
        ok = cand_prof["totalP"] <= max(0.05, anchor_prof["totalP"] + 0.025) and c_prog > a_prog + 0.8 and cand["utility"] > anchor["utility"] + 0.3
        return ok, ("SPEED_RECOVER" if ok else "SPEED_NO_GAIN")
    pid = anchor_prof["primaryObs"]["id"] if anchor_prof.get("primaryObs") else None
    cand_p_same = cand_prof["obsMap"][pid]["P"] if (pid is not None and pid in cand_prof["obsMap"]) else cand_prof["primaryP"]
    d_prim = anchor_prof["primaryP"] - cand_p_same
    d_tot = anchor_prof["totalP"] - cand_prof["totalP"]
    if (d_prim >= 0.03 and d_tot >= 0.015) or d_tot >= 0.03:
        return True, "IMPROVED"
    return False, "SMALL_GAIN"


def _summarize_weave_metrics(res: Optional[Dict[str, Any]], prof: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not res:
        return None
    pol = (res.get("env") or {}).get("pol") or {}
    return {
        "valid": bool(res["valid"]),
        "minGap": round(res.get("minGap", 0.0), 4),
        "curb": round(prof["effCurb"] if prof else res.get("curb", 0.0), 4),
        "peakAy": round(res.get("peak", 0.0), 3),
        "progress": round((res.get("laneTerms") or {}).get("progress", 0.0), 2),
        "interactionLoss": round(res.get("interactionLoss", 0.0), 3),
        "utility": round(res["utility"], 3) if math.isfinite(res.get("utility", float("nan"))) else None,
        "passSpeed": round(pol.get("passSpeed", 0.0), 2),
        "offset": round(pol["offset"], 2) if pol.get("offset") is not None else None,
        "primaryP": round(prof["primaryP"], 3) if prof else 0.0,
        "curbP": round(prof["curbP"], 3) if prof else 0.0,
        "ayP": round(prof["ayP"], 3) if prof else 0.0,
        "totalP": round(prof["totalP"], 3) if prof else 0.0,
    }


def refine_weave_action_v3(
    base_winner: Optional[Dict[str, Any]],
    best_infeasible: Optional[Dict[str, Any]],
    gates: List[Dict[str, Any]],
    initial: Dict[str, Any],
    env_base: Dict[str, Any],
    side: str,
    crawl: bool,
    pre_steer: float,
    speeds: Sequence[float],
    k0: int,
    M: int,
    rg: Dict[str, Any],
    p: Dict[str, Any],
    start: float,
    weave_mode: int,
    q: Dict[str, Any],
    env_changed: bool,
    defer_extra_search: bool,
    value_fn: Callable[[Dict[str, Any]], float],
    fan_samples: List[Dict[str, Any]],
    make_policy_fn: Callable,
    rollout_fn: Callable,
    road: RoadRefCache,
    obs_safe_margin: float,
) -> Dict[str, Any]:
    K = len(gates)
    base_ref = base_winner or best_infeasible
    base_prof = evaluate_weave_profile(base_ref, env_base, gates, start, road, obs_safe_margin) if base_ref else None
    triggered = (not base_winner) or (base_prof is not None and base_prof["totalP"] > 0.02)

    def make_diag(final_res, final_prof, rollouts, budget, actions, stop_reason, improved, reverted, warm_reused):
        p_base = base_prof["primaryObs"] if base_prof else None
        p_fin = (final_prof["obsMap"].get(p_base["id"]) if (p_base and final_prof) else None) or (final_prof["primaryObs"] if final_prof else None) or p_base
        n_base = base_prof["nextObs"] if base_prof else None
        n_fin = (final_prof["obsMap"].get(n_base["id"]) if (n_base and final_prof) else None) or (final_prof["nextObs"] if final_prof else None) or n_base
        fin_gates = ((final_res.get("env") or {}).get("pol") or {}).get("gates", gates) if final_res else gates
        pol_off = ((final_res.get("env") or {}).get("pol") or {}).get("offset", 0.0) if final_res else 0.0
        return {
            "weaveActive": True, "triggered": triggered, "budget": budget, "rollouts": rollouts, "warmReused": warm_reused,
            "primaryObs": {
                "id": p_base["id"], "s": round(p_base["s"], 2), "l": round(p_base["l"], 2),
                "segIdx": p_base["segIdx"], "phase": p_base["phase"], "awaySign": p_base["awaySign"],
                "baseGap": round(p_base["minGap"], 4), "finalGap": round(p_fin["minGap"], 4),
                "basePressure": round(p_base["P"], 3), "finalPressure": round(p_fin["P"], 3),
                "atS": round(p_base["atS"], 2), "atT": round(p_base["atT"], 3),
            } if p_base else None,
            "nextObs": {
                "id": n_base["id"], "s": round(n_base["s"], 2), "l": round(n_base["l"], 2),
                "baseGap": round(n_base["minGap"], 4), "finalGap": round(n_fin["minGap"], 4),
            } if n_base else None,
            "baseMetrics": _summarize_weave_metrics(base_ref, base_prof),
            "finalMetrics": _summarize_weave_metrics(final_res, final_prof),
            "actions": actions, "stopReason": stop_reason, "improved": improved, "reverted": reverted,
            "arbitrationProtected": False, "finalChosen": False, "chosenBranch": "",
            "gatesSummary": [
                {
                    "L": round(g["L"], 3),
                    "transFrom": round(g["transFrom"] if g.get("transFrom") is not None else (g["far"] - 3.0 + pol_off), 2) if j < len(fin_gates) - 1 else None,
                    "transWidth": round(g["transWidth"] if g.get("transWidth") is not None else clamp((fin_gates[j + 1]["near"] - g["far"]) * 0.45, 3.0, 8.0), 2) if j < len(fin_gates) - 1 else None,
                }
                for j, g in enumerate(fin_gates)
            ],
        }

    if weave_mode == 1:
        return {"winner": base_winner, "v3Candidate": None, "weaveSpec": None, "diag": make_diag(base_ref, base_prof, 0, 0, [], "observe_only" if triggered else "within_band", False, False, False)}
    if not base_ref or not base_prof:
        return {"winner": base_winner, "v3Candidate": None, "weaveSpec": None, "diag": make_diag(None, None, 0, 0, [], "no_feasible", False, False, False)}
    if base_winner and not triggered:
        return {"winner": base_winner, "v3Candidate": None, "weaveSpec": None, "diag": make_diag(base_winner, base_prof, 0, 0, [], "within_band", False, False, False)}
    if defer_extra_search:
        return {"winner": base_winner, "v3Candidate": None, "weaveSpec": None, "diag": make_diag(base_ref, base_prof, 0, 0, [], "deferred", False, False, False)}

    p_seed = base_prof["totalP"] if base_winner else 1.0
    budget = min(12, 4 if p_seed < 0.15 else (7 if p_seed < 0.35 else (10 if p_seed < 0.65 else 12)))
    m = env_base["m"]
    road_left_safe = AD_ROAD_L_MAX - H_WID - m["hard"] - 0.14
    restrict_turn = bool(env_base.get("peer") and env_base["peer"].get("weights") and side not in ("right", "escape"))
    road_right_safe = (AD_RIGHT_TURN_DIV_L + H_WID + m["hard"] + 0.14) if restrict_turn else (AD_ROAD_L_MIN + H_WID + m["hard"] + 0.14)
    seg_lo = [max(road_right_safe, g["L"] - 0.45) for g in gates]
    seg_hi = [min(road_left_safe, g["L"] + 0.45) for g in gates]
    from_lo, from_hi, width_lo, width_hi = [], [], [], []
    for j in range(K - 1):
        lo = max(start - 2.0, gates[j]["far"] - 8.0)
        hi = max(lo + 0.5, gates[j + 1]["near"] - P_FRONT - 2.0)
        from_lo.append(lo)
        from_hi.append(hi)
        width_lo.append(2.5)
        width_hi.append(clamp((gates[j + 1]["near"] - gates[j]["far"]) * 0.75, 4.0, 12.0))

    speed_lo = 1.8
    top_speed = min(p["v_cruise"], speeds[0] if speeds else 5.0)
    speed_hi = min(p["v_cruise"], max(top_speed, 6.0))
    base_off = ((base_ref.get("env") or {}).get("pol") or {}).get("offset", 0.0)
    cur_best = base_ref
    cur_prof = base_prof
    cur_params = {
        "segL": [g["L"] for g in gates],
        "transFrom": [clamp(gates[j]["far"] - 3.0 + base_off, from_lo[j], from_hi[j]) for j in range(K - 1)],
        "transWidth": [clamp((gates[j + 1]["near"] - gates[j]["far"]) * 0.45, 3.0, 8.0) for j in range(K - 1)],
        "passSpeed": clamp(((base_ref.get("env") or {}).get("pol") or {}).get("passSpeed", speeds[0] if speeds else 3.5), speed_lo, speed_hi),
    }

    actions: List[Dict[str, Any]] = []
    rollouts = 0
    warm_reused = False
    stop_reason = ""
    speed_rec_tried = False

    def eval_cand(cp: Dict[str, Any]):
        nonlocal rollouts
        mod_gates = []
        for j, g in enumerate(gates):
            mg = dict(g)
            mg["L"] = cp["segL"][j]
            if j < K - 1:
                mg["transFrom"] = cp["transFrom"][j]
                mg["transWidth"] = cp["transWidth"][j]
            mod_gates.append(mg)
        ca = [0.15, 0.58, 0.78, 1.05, 1.45, 1.45, 2.8, pre_steer, 0.20]
        pol = make_policy_fn(k0, [mod_gates[-1]["L"]] * M, [1.0] * M, ca, rg, p["v_cruise"])
        pol.update({"gates": mod_gates, "offset": 0.0, "passSpeed": cp["passSpeed"], "crawl": crawl})
        trial = rollout_fn(initial, {**env_base, "pol": pol, "brake": False, "pass": side}, False)
        trial["branchId"] = "WEAVE"
        rollouts += 1
        fan_samples.append(trial)
        if trial["valid"]:
            trial["utility"] = value_fn(trial)
        prof = evaluate_weave_profile(trial, env_base, mod_gates, start, road, obs_safe_margin) if trial["valid"] else None
        return trial, prof

    base_gate_key = ",".join(f"{g['L']}/{g['near']}/{g['far']}" for g in gates)
    ws = q.get("weaveSpec")
    if not env_changed and q.get("weave") and ws and ws["gateKey"] == base_gate_key and len(ws["segL"]) == K and rollouts < budget:
        warm_p = {
            "segL": [clamp(ws["segL"][j], seg_lo[j], seg_hi[j]) for j in range(K)],
            "transFrom": [clamp(ws["transFrom"][j], from_lo[j], from_hi[j]) for j in range(K - 1)],
            "transWidth": [clamp(ws["transWidth"][j], width_lo[j], width_hi[j]) for j in range(K - 1)],
            "passSpeed": clamp(ws["passSpeed"], speed_lo, speed_hi),
        }
        tr, pr = eval_cand(warm_p)
        acc_ok, acc_rsn = _is_weave_variant_acceptable(tr, pr, base_winner, base_prof, base_winner, base_prof, env_base, False)
        actions.append({
            "iter": rollouts, "kind": "reverify", "segIdx": 0, "delta": 0, "normDelta": 1,
            "value": round(warm_p["transFrom"][0], 2), "valid": bool(tr["valid"]), "rejectReason": tr.get("rejectReason", ""),
            "gain": round(base_prof["primaryP"] - pr["primaryP"], 3) if (tr["valid"] and pr) else -1,
            "netGain": round(base_prof["totalP"] - pr["totalP"], 3) if (tr["valid"] and pr) else -1,
            "primaryP": round(pr["primaryP"], 3) if pr else 1, "totalP": round(pr["totalP"], 3) if pr else 1,
            "minGap": round(tr.get("minGap", 0.0), 4), "curb": round(pr["effCurb"] if pr else tr.get("curb", 0.0), 4),
            "peakAy": round(tr.get("peak", 0.0), 3), "accepted": acc_ok, "note": acc_rsn,
        })
        if acc_ok:
            cur_best, cur_prof, cur_params, warm_reused = tr, pr, warm_p, True

    channels: Dict[str, Dict[str, Any]] = {}

    def ensure_ch(kind, seg_idx, init_dir, init_step, min_step, scale, prior):
        key = f"{kind}:{seg_idx}"
        ch = channels.get(key)
        if not ch:
            ch = {
                "key": key, "kind": kind, "segIdx": seg_idx, "dir": init_dir, "step": init_step,
                "minStep": min_step, "scale": scale, "prior": prior, "tries": 0, "noImproveStreak": 0,
                "lastGain": None, "prevGain": None, "lastNetGain": None, "sideEffect": False,
                "flipped": False, "exhausted": False,
            }
            channels[key] = ch
        else:
            ch["prior"] = max(ch["prior"] * 0.6, prior)
        return ch

    def collect_rel(prof, valid_anchor):
        rel = []
        def add(kind, seg_idx, d, step, min_s, sc, pr):
            ch = ensure_ch(kind, seg_idx, d, step, min_s, sc, pr)
            if not ch["exhausted"]:
                rel.append(ch)
        if not valid_anchor:
            obs = prof.get("primaryObs") if prof else None
            seg = obs["segIdx"] if obs else 0
            away = obs["awaySign"] if obs else (1 if gates[0]["L"] >= 1.25 else -1)
            if seg < K - 1:
                add("from", seg, 1, 2.0, 0.5, 2.0, 1.00)
            elif K > 1:
                add("from", K - 2, -1, 2.0, 0.5, 2.0, 1.00)
            add("lat", seg, away, 0.12, 0.04, 0.12, 0.82)
            add("speed", 0, -1, 1.2, 0.5, 1.5, 0.65)
            add("width", min(seg, K - 2), -1, 1.5, 0.6, 2.0, 0.45)
            return rel
        if prof["curbP"] > prof["primaryP"] and prof["curbP"] > 0.02:
            c_seg, b_dist = 0, float("inf")
            for j, g in enumerate(gates):
                d = (g["near"] - prof["minCurbS"]) if prof["minCurbS"] < g["near"] else ((prof["minCurbS"] - g["far"]) if prof["minCurbS"] > g["far"] else 0.0)
                if d < b_dist:
                    b_dist, c_seg = d, j
            add("lat", c_seg, prof["effCurbSide"], 0.08, 0.03, 0.12, 1.00)
            add("width", min(c_seg, K - 2), 1, 1.5, 0.6, 2.0, 0.55)
            add("speed", 0, -1, 1.0, 0.5, 1.5, 0.40)
            return rel
        if prof["ayP"] > prof["primaryP"] and prof["ayP"] > 0.02:
            a_seg, b_dist = 0, float("inf")
            for j in range(K - 1):
                mid = cur_params["transFrom"][j] + 0.5 * cur_params["transWidth"][j]
                if abs(prof["peakAyS"] - mid) < b_dist:
                    b_dist, a_seg = abs(prof["peakAyS"] - mid), j
            add("speed", 0, -1, 1.0, 0.5, 1.5, 1.00)
            add("width", a_seg, 1, 1.5, 0.6, 2.0, 0.78)
            return rel
        obs = prof.get("primaryObs")
        if not obs:
            return rel
        seg = obs["segIdx"]
        curb_tight = prof["effCurb"] < prof["curbTarget"] + 0.04 and obs["awaySign"] == -prof["effCurbSide"]
        lat_prior = 0.32 if curb_tight else 0.74
        lat_step = 0.05 if curb_tight else 0.10
        if obs["phase"] == "depart" and seg < K - 1:
            add("from", seg, 1, 1.5, 0.5, 2.0, 1.00)
            add("lat", seg, obs["awaySign"], lat_step, 0.035, 0.12, lat_prior)
            add("width", seg, -1, 1.5, 0.6, 2.0, 0.38)
            add("speed", 0, -1, 1.0, 0.5, 1.5, 0.30)
            if seg + 1 < K and prof.get("nextObs") and prof["nextObs"]["P"] > 0.05:
                add("lat", seg + 1, prof["nextObs"]["awaySign"], 0.08, 0.035, 0.12, 0.48)
        elif obs["phase"] == "approach" and seg > 0:
            add("from", seg - 1, -1, 1.5, 0.5, 2.0, 1.00)
            add("lat", seg, obs["awaySign"], lat_step, 0.035, 0.12, lat_prior + 0.04)
            add("width", seg - 1, -1, 1.5, 0.6, 2.0, 0.45)
            add("speed", 0, -1, 1.0, 0.5, 1.5, 0.32)
        else:
            add("lat", seg, obs["awaySign"], lat_step, 0.035, 0.12, 1.00)
            if seg < K - 1:
                add("from", seg, 1, 1.5, 0.5, 2.0, 0.70)
            elif K > 1:
                add("from", K - 2, -1, 1.5, 0.5, 2.0, 0.65)
            add("speed", 0, -1, 1.0, 0.5, 1.5, 0.45)
        return rel

    def score_ch(ch):
        if ch["tries"] == 0:
            return ch["prior"]
        dim = ch["prevGain"] is not None and ch["prevGain"] > 0.08 and (ch["lastGain"] or 0.0) < 0.45 * ch["prevGain"]
        if (ch["lastNetGain"] or -1.0) > 0.06 and not ch["sideEffect"] and not dim:
            return 0.80 + min(1.2, ch["lastNetGain"] * 1.4)
        if (ch["lastNetGain"] or -1.0) > 0.02 and not ch["sideEffect"]:
            return 0.25 + ch["lastNetGain"]
        return 0.12 * ch["prior"] / (1 + ch["tries"])

    while rollouts < budget:
        if cur_best["valid"] and cur_prof["totalP"] <= 0.02:
            if not speed_rec_tried and cur_params["passSpeed"] < top_speed - 0.15 and rollouts < budget:
                speed_rec_tried = True
                cp = {k: (list(v) if isinstance(v, list) else v) for k, v in cur_params.items()}
                d_v = top_speed - cp["passSpeed"]
                cp["passSpeed"] = top_speed
                tr, pr = eval_cand(cp)
                acc_ok, acc_rsn = _is_weave_variant_acceptable(tr, pr, cur_best, cur_prof, base_winner, base_prof, env_base, True)
                actions.append({
                    "iter": rollouts, "kind": "speed", "segIdx": 0, "delta": round(d_v, 3),
                    "normDelta": round(abs(d_v) / 1.5, 3), "value": round(top_speed, 2),
                    "valid": bool(tr["valid"]), "rejectReason": tr.get("rejectReason", ""),
                    "gain": round((cur_prof["primaryP"] - pr["primaryP"]) / (abs(d_v) / 1.5), 3) if (tr["valid"] and pr) else -1,
                    "netGain": round((cur_prof["totalP"] - pr["totalP"]) / (abs(d_v) / 1.5), 3) if (tr["valid"] and pr) else -1,
                    "primaryP": round(pr["primaryP"], 3) if pr else 1, "totalP": round(pr["totalP"], 3) if pr else 1,
                    "minGap": round(tr.get("minGap", 0.0), 4), "curb": round(pr["effCurb"] if pr else tr.get("curb", 0.0), 4),
                    "peakAy": round(tr.get("peak", 0.0), 3), "accepted": acc_ok, "note": acc_rsn,
                })
                if acc_ok:
                    cur_best, cur_prof, cur_params = tr, pr, cp
            stop_reason = "within_band"
            break

        rel = collect_rel(cur_prof, cur_best["valid"])
        if not rel:
            stop_reason = "no_gain" if cur_best["valid"] else "no_feasible"
            break
        rel.sort(key=lambda c: -score_ch(c))
        ch = rel[0]
        cp = {k: (list(v) if isinstance(v, list) else v) for k, v in cur_params.items()}
        d_req = ch["dir"] * ch["step"]
        j = ch["segIdx"]
        if ch["kind"] == "from":
            old_v = cp["transFrom"][j]
            lo = max(from_lo[j], cp["transFrom"][j - 1] + 2.0 if j > 0 else from_lo[j])
            hi = min(from_hi[j], cp["transFrom"][j + 1] - 2.0 if j < K - 2 else from_hi[j])
            new_v = clamp(old_v + d_req, lo, hi)
            cp["transFrom"][j] = new_v
        elif ch["kind"] == "lat":
            old_v = cp["segL"][j]
            new_v = clamp(old_v + d_req, seg_lo[j], seg_hi[j])
            cp["segL"][j] = new_v
        elif ch["kind"] == "width":
            old_v = cp["transWidth"][j]
            new_v = clamp(old_v + d_req, width_lo[j], width_hi[j])
            cp["transWidth"][j] = new_v
        else:
            old_v = cp["passSpeed"]
            new_v = clamp(old_v + d_req, speed_lo, speed_hi)
            cp["passSpeed"] = new_v

        actual_d = new_v - old_v
        if abs(actual_d) < ch["minStep"] * 0.45:
            ch["exhausted"] = True
            continue
        norm_d = abs(actual_d) / ch["scale"]
        tr, pr = eval_cand(cp)
        gain, net_gain, side_eff = -1.0, -1.0, True
        if tr["valid"] and pr:
            if cur_best["valid"] and cur_prof:
                pid = cur_prof["primaryObs"]["id"] if cur_prof.get("primaryObs") else None
                new_p_same = pr["obsMap"][pid]["P"] if (pid is not None and pid in pr["obsMap"]) else pr["primaryP"]
                if cur_prof["curbP"] > cur_prof["primaryP"] and cur_prof["curbP"] > 0.02:
                    fc = cur_prof["curbP"] - pr["curbP"]
                elif cur_prof["ayP"] > cur_prof["primaryP"] and cur_prof["ayP"] > 0.02:
                    fc = cur_prof["ayP"] - pr["ayP"]
                else:
                    fc = cur_prof["primaryP"] - new_p_same
                gain = fc / norm_d
                net_gain = (cur_prof["totalP"] - pr["totalP"]) / norm_d
                obs_w = pr["maxOtherObsP"] > cur_prof["maxOtherObsP"] + 0.03
                nxt_b = cur_prof["nextObs"]["minGap"] if cur_prof.get("nextObs") else 99.0
                nxt_c = pr["obsMap"][cur_prof["nextObs"]["id"]]["minGap"] if (cur_prof.get("nextObs") and cur_prof["nextObs"]["id"] in pr["obsMap"]) else 99.0
                nxt_app = nxt_c < pr["obsTarget"] + 0.03 and nxt_c < nxt_b - 0.04
                curb_w = pr["curbP"] > cur_prof["curbP"] + 0.02 or (pr["effCurb"] < pr["curbTarget"] + 0.02 and pr["effCurb"] < cur_prof["effCurb"] - 0.03)
                ay_w = pr["ayP"] > cur_prof["ayP"] + 0.03
                side_eff = obs_w or nxt_app or curb_w or ay_w
            else:
                gain, net_gain, side_eff = 2.0, 2.0, False

        acc_ok, acc_rsn = _is_weave_variant_acceptable(tr, pr, cur_best, cur_prof, base_winner, base_prof, env_base, False)
        ch["tries"] += 1
        ch["prevGain"] = ch["lastGain"]
        ch["lastGain"] = gain
        ch["lastNetGain"] = net_gain
        ch["sideEffect"] = side_eff
        actions.append({
            "iter": rollouts, "kind": ch["kind"], "segIdx": j, "delta": round(actual_d, 3),
            "normDelta": round(norm_d, 3), "value": round(new_v, 3), "valid": bool(tr["valid"]),
            "rejectReason": tr.get("rejectReason", ""), "gain": round(gain, 3), "netGain": round(net_gain, 3),
            "primaryP": round(pr["primaryP"], 3) if pr else 1, "totalP": round(pr["totalP"], 3) if pr else 1,
            "minGap": round(tr.get("minGap", 0.0), 4), "curb": round(pr["effCurb"] if pr else tr.get("curb", 0.0), 4),
            "peakAy": round(tr.get("peak", 0.0), 3), "accepted": acc_ok, "note": acc_rsn,
        })
        if acc_ok:
            cur_best, cur_prof, cur_params = tr, pr, cp
            ch["noImproveStreak"] = 0
            dim = ch["prevGain"] is not None and ch["prevGain"] > 0.08 and gain < 0.45 * ch["prevGain"]
            if side_eff or dim:
                ch["step"] = max(ch["minStep"] * 0.9, ch["step"] * 0.55)
            if ch["step"] < ch["minStep"]:
                ch["exhausted"] = True
        else:
            ch["noImproveStreak"] += 1
            if not ch["flipped"] and ch["tries"] == 1 and gain < 0.0 and ch["kind"] in ("width", "from"):
                ch["dir"] = -ch["dir"]
                ch["flipped"] = True
                ch["step"] = max(ch["minStep"], ch["step"] * 0.75)
            else:
                ch["step"] *= 0.5
                if ch["step"] < ch["minStep"] or ch["noImproveStreak"] >= 2:
                    ch["exhausted"] = True

    if not stop_reason:
        stop_reason = "budget_exhausted" if rollouts >= budget else ("no_gain" if cur_best["valid"] else "no_feasible")
    if not cur_best or not cur_best["valid"]:
        return {"winner": base_winner, "v3Candidate": None, "weaveSpec": None, "diag": make_diag(base_ref, base_prof, rollouts, budget, actions, "no_feasible", False, rollouts > 0, warm_reused)}
    if base_winner and cur_best is base_winner:
        return {"winner": base_winner, "v3Candidate": None, "weaveSpec": None, "diag": make_diag(base_winner, base_prof, rollouts, budget, actions, stop_reason, False, rollouts > 0, warm_reused)}
    if base_winner:
        fin_ok, _ = _is_weave_variant_acceptable(cur_best, cur_prof, base_winner, base_prof, base_winner, base_prof, env_base, False)
        meaningful = (base_prof["totalP"] - cur_prof["totalP"] >= 0.05) or (base_prof["primaryP"] - cur_prof["primaryP"] >= 0.06)
        if not fin_ok or not meaningful:
            return {"winner": base_winner, "v3Candidate": None, "weaveSpec": None, "diag": make_diag(base_winner, base_prof, rollouts, budget, actions, "no_gain", False, rollouts > 0, warm_reused)}

    return {
        "winner": cur_best,
        "v3Candidate": cur_best,
        "weaveSpec": {
            "gateKey": base_gate_key,
            "segL": list(cur_params["segL"]),
            "transFrom": list(cur_params["transFrom"]),
            "transWidth": list(cur_params["transWidth"]),
            "passSpeed": cur_params["passSpeed"],
        },
        "diag": make_diag(cur_best, cur_prof, rollouts, budget, actions, stop_reason, True, False, warm_reused),
    }


# =========================================================================
# V4 Navigation & Consecutive Lane-Change Sequence
# =========================================================================
def analyze_route_trajectory(
    res: Dict[str, Any], turn_at: float, gate: float, p: Dict[str, Any], env_base: Dict[str, Any], x0: Sequence[float]
) -> Dict[str, Any]:
    X = res.get("X") or []
    t_grid = res.get("tGrid") or []
    if not X:
        return {
            "routeValid": False, "routeReject": res.get("rejectReason") or "EMPTY",
            "enteredRight": False, "visibilityVerified": env_base["end"] >= gate, "bayClearOk": False,
            "div1OccupyT": None, "div1ClearS": None, "div1ClearT": None,
            "div2OccupyT": None, "div2OccupyS": None, "div2ClearS": None, "div2ClearT": None, "div2ClearNose": None,
            "solidMargin": None, "reqSolidMargin": 0.25,
            "minGap": res.get("minGap", -99.0), "curb": res.get("curb", -99.0), "peakAy": res.get("peak", 99.0),
        }
    div1_occ_t = div2_occ_t = div2_occ_s = None
    last_above_div1 = last_above_div2 = -1
    bay_clear_ok = True
    check_bay = turn_at > float(p.get("nav_s", 180.0))
    bay_s = float(p.get("nav_s", 180.0)) + BAY_START
    started_above_div1 = body_bounds_at(X[0])["hi"] > AD_LANE_DIV_L
    for i, st in enumerate(X):
        b = body_bounds_at(st)
        t = t_grid[i] if i < len(t_grid) else 0.0
        if started_above_div1 and div1_occ_t is None and b["lo"] < AD_LANE_DIV_L:
            div1_occ_t = t
        if b["hi"] > AD_LANE_DIV_L:
            last_above_div1 = i
        if div2_occ_t is None and b["lo"] < AD_RIGHT_TURN_DIV_L:
            div2_occ_t = t
            div2_occ_s = st[0]
        if b["hi"] > AD_RIGHT_TURN_DIV_L:
            last_above_div2 = i
        if check_bay and b["tail"] < bay_s and b["lo"] < AD_RIGHT_TURN_DIV_L:
            bay_clear_ok = False
    cleared_div1 = last_above_div1 < len(X) - 1
    div1_idx = last_above_div1 + 1
    entered_right = last_above_div2 < len(X) - 1
    div2_idx = last_above_div2 + 1
    div2_clear_nose = body_bounds_at(X[div2_idx])["nose"] if entered_right else None
    entry_v = X[div2_idx][2] if entered_right else x0[2]
    solid_margin = (gate - div2_clear_nose) if (entered_right and div2_clear_nose is not None) else None
    req_solid_margin = clamp(0.25 + 0.05 * max(x0[2], entry_v), 0.25, 0.85)
    vis_ok = env_base["end"] >= gate
    route_reject = ""
    if not res["valid"]:
        route_reject = res.get("rejectReason") or "INVALID"
    elif not vis_ok:
        route_reject = "SIGHT_SHORT"
    elif not entered_right:
        route_reject = "INCOMPLETE_MERGE"
    elif not bay_clear_ok:
        route_reject = "BEFORE_BAY"
    elif solid_margin is None or solid_margin < req_solid_margin:
        route_reject = "ROUTE_SOLID_MARGIN"
    return {
        "routeValid": not route_reject, "routeReject": route_reject, "enteredRight": entered_right,
        "visibilityVerified": vis_ok, "bayClearOk": bay_clear_ok,
        "div1OccupyT": round(div1_occ_t, 3) if div1_occ_t is not None else None,
        "div1ClearS": round(X[div1_idx][0], 2) if cleared_div1 else None,
        "div1ClearT": round(t_grid[div1_idx], 3) if cleared_div1 else None,
        "div2OccupyT": round(div2_occ_t, 3) if div2_occ_t is not None else None,
        "div2OccupyS": round(div2_occ_s, 2) if div2_occ_s is not None else None,
        "div2ClearS": round(X[div2_idx][0], 2) if entered_right else None,
        "div2ClearT": round(t_grid[div2_idx], 3) if entered_right else None,
        "div2ClearNose": round(div2_clear_nose, 2) if div2_clear_nose is not None else None,
        "solidMargin": round(solid_margin, 3) if solid_margin is not None else None,
        "reqSolidMargin": round(req_solid_margin, 3),
        "minGap": round(res.get("minGap", 0.0), 4), "curb": round(res.get("curb", 0.0), 4),
        "peakAy": round(res.get("peak", 0.0), 3),
    }


def analyze_single_step_middle(mid_cand: Optional[Dict[str, Any]], gate: float) -> Optional[Dict[str, Any]]:
    if not mid_cand or not mid_cand.get("valid") or not mid_cand.get("X"):
        return None
    for st in mid_cand["X"]:
        if abs(st[1]) < 0.36 and abs(st[4]) < 0.055:
            b = body_bounds_at(st)
            rem = gate - b["nose"]
            need = max(10.0, 2.2 * st[2] + 3.5)
            return {"alignS": round(st[0], 2), "alignV": round(st[2], 2), "remAfterAlign": round(rem, 2), "needSecondLc": round(need, 2), "canReachAfterAlign": rem >= need}
    v_end = mid_cand["X"][-1][2]
    need = max(10.0, 2.2 * v_end + 3.5)
    return {"alignS": None, "alignV": None, "remAfterAlign": -1, "needSecondLc": round(need, 2), "canReachAfterAlign": False}


def run_route_sequence_v4(ctx: Dict[str, Any]) -> Dict[str, Any]:
    MAX_BUDGET = 8
    route_mode = ctx["routeMode"]
    route_meta = ctx["routeMeta"]
    q = ctx["q"]
    p = ctx["p"]
    x = ctx["x"]
    start = ctx["start"]
    initial = ctx["initial"]
    env_base = ctx["envBase"]
    k0, M = ctx["k0"], ctx["M"]
    gate, remaining = ctx["gate"], ctx["remaining"]
    due, two_lanes, aligned = ctx["due"], ctx["twoLanes"], ctx["aligned"]
    choice, score = ctx["choice"], ctx["score"]
    mid_cand, right_cand = ctx["midCand"], ctx["rightCand"]
    value, eval_term, nav_value, cost = ctx["value"], ctx["evaluateTerm"], ctx["navValue"], ctx["cost"]
    env_changed, fan_samples, decision = ctx["envChanged"], ctx["fanSamples"], ctx["decision"]
    is_cont_stage = ctx.get("isContinueStage", False)
    make_policy_fn = ctx["makePolicy"]
    build_grid_fn = ctx["buildRoadSpeedGrid"]
    rollout_fn = ctx["rollout"]
    guidance_active_ego = ctx["guidanceActiveEgo"]

    b_now = body_bounds_at(x)
    nav_active = bool(p.get("nav_right") and p.get("target") and q["index"] is not None and q["index"] < len(q["forks"]))
    rem_to_solid = (gate - b_now["nose"]) if nav_active else None
    base_diag = {
        "navActive": nav_active, "target": p.get("target") if nav_active else None,
        "exit": (q["index"] + 1) if nav_active else None, "gate": gate if nav_active else None,
        "remToSolid": round(rem_to_solid, 2) if rem_to_solid is not None else None,
        "phaseBefore": q["phase"], "baseStatus": "not_applicable", "triggered": False,
        "triggerReason": "not_left_or_mid" if nav_active else "no_nav",
        "alignEstimate": None, "budget": 0, "rollouts": 0, "tried": 0, "feasible": 0,
        "adopted": False, "withdrawn": False, "stopReason": "not_needed",
        "selectedSpec": None, "crossings": None, "trials": [],
    }
    if not nav_active or q["phase"] in ("escape", "bay") or start >= p["target"]:
        if route_mode == 2:
            q["routeSeq"] = None
        return {"choice": choice, "score": score, "diag": base_diag, "chosenCand": None, "chosenSpec": None}

    is_continuing = route_mode == 2 and q["phase"] == "right" and bool(q.get("routeSeq")) and q["routeSeq"]["target"] == p["target"]
    settled_in_right = (b_now["hi"] <= AD_RIGHT_TURN_DIV_L - 0.04 and x[1] <= -1.95 and abs(x[4]) <= 0.12) or start >= gate
    if is_cont_stage:
        if not is_continuing:
            return {"choice": choice, "score": score, "diag": base_diag, "chosenCand": None, "chosenSpec": None}
        if settled_in_right:
            q["routeSeq"] = None
            return {"choice": choice, "score": score, "diag": {**base_diag, "stopReason": "settled"}, "chosenCand": None, "chosenSpec": None}
    elif q["phase"] == "right":
        return {"choice": choice, "score": score, "diag": base_diag, "chosenCand": None, "chosenSpec": None}

    align_est = None
    if is_continuing:
        base_status, trig_reason, triggered = "continuing", "continue_transition", True
    else:
        in_left_mid = q["phase"] in ("left", "middle") or (q["phase"] == "follow" and not aligned and x[1] > 0.36)
        if not in_left_mid:
            return {"choice": choice, "score": score, "diag": {**base_diag, "triggerReason": "not_left_or_mid"}, "chosenCand": None, "chosenSpec": None}
        if remaining <= 0 or (rem_to_solid is not None and rem_to_solid <= 0):
            return {"choice": choice, "score": score, "diag": {**base_diag, "triggerReason": "solid_closed"}, "chosenCand": None, "chosenSpec": None}
        if not two_lanes:
            return {"choice": choice, "score": score, "diag": {**base_diag, "triggerReason": "gate_far"}, "chosenCand": None, "chosenSpec": None}
        if env_base["end"] < gate:
            return {"choice": choice, "score": score, "diag": {**base_diag, "triggerReason": "gate_not_visible"}, "chosenCand": None, "chosenSpec": None}
        mid_ref = mid_cand if (mid_cand and mid_cand["valid"]) else (choice if (choice and choice["valid"] and choice["env"].get("pass") == "middle") else None)
        align_est = analyze_single_step_middle(mid_ref, gate) if mid_ref else None
        if not choice:
            base_status, trig_reason, triggered = "no_feasible", "no_single_step", True
        elif choice["env"].get("pass") == "right":
            base_status, trig_reason, triggered = "target_reachable", "already_reachable", False
        elif align_est and align_est["canReachAfterAlign"] and choice is mid_ref:
            base_status, trig_reason, triggered = "target_reachable", "already_reachable", False
        elif align_est and not align_est["canReachAfterAlign"]:
            base_status, trig_reason, triggered = "straight_only", "tight_after_middle", True
        elif due or (rem_to_solid is not None and rem_to_solid <= max(24.0, 3.2 * max(x[2], 4.0) + 6.0)):
            base_status, trig_reason, triggered = "straight_only", "tight_in_left", True
        else:
            base_status, trig_reason, triggered = "target_reachable", "gate_far", False

    base_diag.update({"baseStatus": base_status, "triggerReason": trig_reason, "triggered": triggered, "alignEstimate": align_est})
    if not triggered:
        return {"choice": choice, "score": score, "diag": base_diag, "chosenCand": None, "chosenSpec": None}
    if route_mode == 1:
        return {"choice": choice, "score": score, "diag": {**base_diag, "stopReason": "observe_only"}, "chosenCand": None, "chosenSpec": None}
    if route_meta and route_meta.get("deferExtraSearch") and not is_continuing:
        return {"choice": choice, "score": score, "diag": {**base_diag, "triggerReason": "deferred", "stopReason": "deferred"}, "chosenCand": None, "chosenSpec": None}

    f = q["forks"][q["index"]]
    if is_continuing and right_cand and b_now["hi"] > AD_RIGHT_TURN_DIV_L and (f["bypass"] or not analyze_route_trajectory(right_cand, p["target"], gate, p, env_base, x)["routeValid"]):
        if choice is right_cand:
            choice = None
            score = -float("inf")
        right_cand = None
    native_direct = right_cand if (is_continuing and right_cand and not (abs(x[1]) < 2.05 and x[2] < 4.0) and right_cand["env"].get("entrySpeed") == p["v_cruise"]) else None
    turn_cfg = {**p, "target": p["target"], "turnAt": p["target"]}
    turn_grid = build_grid_fn(start, env_base["end"], turn_cfg)
    m = env_base["m"]
    obs_pref = min(m["hard"] + m["obsSpan"], m["hard"] + 0.48)

    def has_good(cand, an):
        return bool(cand and an and an["routeValid"] and cand["minGap"] >= min(obs_pref, m["hard"] + 0.30) and cand["curb"] >= m["hard"] + 0.12 and cand["peak"] <= 0.82 * p["ay_max"] and an["solidMargin"] >= max(1.5, an["reqSolidMargin"] + 0.7))

    def ca_for_tag(tag):
        if tag == "agile":
            return [0.22, 0.52, 0.78, 1.15, 1.35, 1.35, 2.2, 0.0, 0.25]
        if tag == "pre":
            return [0.20, 0.52, 0.78, 1.20, 1.40, 1.40, 2.4, 0.35, 0.22]
        return [0.55, 0.65, 0.78, 0.83, 1.0, 1.0, 1.4, 0.0, 0.26]

    rollouts = tried = feasible = 0
    best_cand = best_an = best_spec = warm_cand = first_fail = None
    tried_keys = set()
    trials_log = []
    search_cap = (MAX_BUDGET - 2) if (is_continuing and b_now["lo"] >= AD_RIGHT_TURN_DIV_L) else MAX_BUDGET

    def eval_cand(raw_sp, label, reuse_trial=None):
        nonlocal rollouts, tried, feasible, best_cand, best_an, best_spec, warm_cand, first_fail
        sp = {
            "kind": raw_sp.get("kind", "direct"), "caTag": raw_sp.get("caTag", "std"),
            "l0": raw_sp.get("l0", clamp(max(0.0, x[1]), 0.0, 2.5)),
            "lMid": raw_sp.get("lMid", 0.0), "lEnd": raw_sp.get("lEnd", -2.45),
            "s1": raw_sp.get("s1", start), "w1": raw_sp.get("w1", 5.5),
            "s2": raw_sp.get("s2", start + 4.5), "w2": raw_sp.get("w2", 5.5),
            "entrySpeed": clamp(raw_sp.get("entrySpeed", p["v_cruise"]), 1.6, p["v_cruise"]),
            "releaseS": raw_sp.get("releaseS", min(gate - 1.0, start + max(8.0, (rem_to_solid or 10.0) * 0.72))),
        }
        key = f"{sp['kind']}|{sp['caTag']}|{sp['entrySpeed']:.1f}|{sp['lEnd']:.2f}|" + (f"{sp['lMid']:.2f}|{sp['s1']:.1f}|{sp['w1']:.1f}|{sp['s2']:.1f}|{sp['w2']:.1f}" if sp["kind"] == "staged" else "-")
        if key in tried_keys or (not reuse_trial and rollouts >= search_cap):
            return None
        tried_keys.add(key)
        tried += 1
        trial = reuse_trial
        if not trial:
            pol = make_policy_fn(k0, [sp["lEnd"]] * M, [1.0] * M, ca_for_tag(sp["caTag"]), turn_grid, p["v_cruise"])
            pol["routeSeq"] = {**sp, "vCruise": p["v_cruise"]}
            if guidance_active_ego:
                pol["bend"] = turn_cfg["turnAt"]
            trial = rollout_fn(initial, {**env_base, "p": turn_cfg, "pol": pol, "brake": False, "pass": "right", "entrySpeed": sp["entrySpeed"], "laneSpeed": p["v_cruise"]}, False)
            trial["branchId"] = "ROUTE_SEQ"
            rollouts += 1
            fan_samples.append(trial)
        an = analyze_route_trajectory(trial, p["target"], gate, p, env_base, x)
        if an["routeValid"]:
            feasible += 1
            if not math.isfinite(trial.get("utility", float("nan"))):
                trial["utility"] = value(trial)
            if label == "warm":
                warm_cand = trial
            hyst = 0.35 if (best_cand and best_cand is warm_cand) else 0.0
            imp_m = bool(best_cand and not has_good(best_cand, best_an) and has_good(trial, an) and trial["utility"] >= best_cand["utility"] - 0.6)
            if not best_cand or trial["utility"] > best_cand["utility"] + hyst or imp_m:
                best_cand, best_an, best_spec = trial, an, sp
        else:
            if not first_fail:
                first_fail = {"reason": an["routeReject"], "fail": (trial.get("diag") or {}).get("fail"), "an": an, "sp": sp}
            if not reuse_trial and not trial["valid"]:
                decision["reject"] = trial["rejectReason"]
        trials_log.append({
            "label": label, "kind": sp["kind"], "entrySpeed": round(sp["entrySpeed"], 2),
            "valid": an["routeValid"], "rejectReason": an["routeReject"], "solidMargin": an["solidMargin"],
            "minGap": an["minGap"], "curb": an["curb"], "peakAy": an["peakAy"], "reused": bool(reuse_trial),
        })
        return trial, an

    stop_reason = "no_feasible"
    if not f["bypass"]:
        if is_continuing and q.get("routeSeq", {}).get("spec"):
            ws = q["routeSeq"]["spec"]
            can_reuse = bool(native_direct and ws["kind"] == "direct" and ws.get("caTag", "std") == "std" and ws["entrySpeed"] == p["v_cruise"] and ws["lEnd"] == -2.45)
            eval_cand(ws, "warm", right_cand if can_reuse else None)
        if not (best_cand and has_good(best_cand, best_an) and (not env_changed or best_cand["minGap"] > m["hard"] + 0.35)):
            eval_cand({"kind": "direct", "lEnd": -2.45, "entrySpeed": p["v_cruise"], "releaseS": gate, "caTag": "std"}, "direct", native_direct)
        if best_cand and has_good(best_cand, best_an) and (not env_changed or best_cand["minGap"] > m["hard"] + 0.35):
            stop_reason = "good_margin"
        elif rollouts < search_cap:
            rem = max(2.0, rem_to_solid or 2.0)
            l0_use = clamp(max(0.0, x[1]), 0.0, 2.5)
            bay_min_s = (p["nav_s"] + BAY_START + R_REAR + 0.6) if p["target"] > p["nav_s"] else -float("inf")
            base_w1 = clamp(rem * 0.36, 3.8, 9.0)
            base_w2 = clamp(rem * 0.40, 3.8, 9.5)
            s2_nat = max(bay_min_s, start + base_w1 * 0.72)
            rel_base = min(gate - 1.0, start + max(8.0, rem * 0.72))
            queue = []
            if best_cand:
                v_mod = clamp(min(p["v_cruise"] * 0.62, max(3.6, x[2] * 0.85)), 3.0, max(3.0, p["v_cruise"] - 0.8))
                queue.append(("mod_spd", {"kind": "direct", "lEnd": -2.45, "entrySpeed": v_mod, "releaseS": rel_base, "caTag": "std"}))
                queue.append(("staged_nat", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.45, "s1": start, "w1": base_w1, "s2": s2_nat, "w2": base_w2, "entrySpeed": clamp(min(p["v_cruise"] * 0.68, 6.8), 3.2, p["v_cruise"]), "releaseS": min(gate - 0.8, s2_nat + base_w2 * 0.75), "caTag": "std"}))
                if best_an["solidMargin"] < 2.2 or best_cand["curb"] < m["hard"] + 0.22:
                    queue.append(("agile_mod", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.35, "s1": start, "w1": clamp(rem * 0.32, 3.5, 7.5), "s2": max(bay_min_s, start + rem * 0.26), "w2": clamp(rem * 0.36, 3.5, 8.0), "entrySpeed": clamp(min(4.2, rem * 0.24), 2.4, 4.2), "releaseS": rel_base, "caTag": "agile"}))
            else:
                fr = first_fail["reason"] if first_fail else ""
                ff = first_fail["fail"] if first_fail else None
                if fr == "BEFORE_BAY" and math.isfinite(bay_min_s):
                    s2_b = max(bay_min_s - 0.8, start + 4.0)
                    w1_b = clamp((s2_b - start) * 0.65, 3.8, 9.0)
                    w2_b = clamp((gate - s2_b - P_FRONT) * 0.55, 3.8, 8.5)
                    queue.extend([
                        ("bay_hold_hi", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.45, "s1": start, "w1": w1_b, "s2": s2_b, "w2": w2_b, "entrySpeed": min(p["v_cruise"], 6.5), "releaseS": min(gate - 0.8, s2_b + w2_b * 0.7), "caTag": "std"}),
                        ("bay_hold_mid", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.45, "s1": start, "w1": w1_b, "s2": s2_b, "w2": w2_b, "entrySpeed": 3.8, "releaseS": min(gate - 0.8, s2_b + w2_b * 0.7), "caTag": "agile"}),
                        ("bay_hold_lo", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.35, "s1": start, "w1": w1_b, "s2": s2_b + 0.8, "w2": clamp(w2_b - 0.5, 3.5, 7.5), "entrySpeed": 2.8, "releaseS": min(gate - 0.8, s2_b + w2_b * 0.8), "caTag": "agile"}),
                    ])
                elif fr in ("OBB", "SOLID"):
                    if ff and ff.get("obsL") is not None and ff["obsL"] < -1.0 and ff.get("obsS") is not None and ff["obsS"] < gate - 5.5:
                        hit = next((o for o in env_base["obs"] if abs(o["s"] - ff["obsS"]) < 1.5 and abs(o["l"] - ff["obsL"]) < 1.2), None)
                        far_e = (hit["s"] + hit["aabbS"]) if hit else (ff["obsS"] + 2.5)
                        s2_a = max(bay_min_s, far_e + 0.8)
                        if s2_a > start + 2.5 and gate - s2_a > 5.0:
                            w1_h = clamp((s2_a - start) * 0.50, 3.5, 7.5)
                            w2_h = clamp((gate - s2_a - P_FRONT) * 0.55, 3.5, 7.0)
                            queue.append(("mid_hold_hi", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.45, "s1": start, "w1": w1_h, "s2": s2_a, "w2": w2_h, "entrySpeed": 5.0, "releaseS": min(gate - 0.8, s2_a + w2_h * 0.7), "caTag": "agile"}))
                            queue.append(("mid_hold_lo", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.35, "s1": start, "w1": w1_h, "s2": s2_a, "w2": w2_h, "entrySpeed": 3.0, "releaseS": min(gate - 0.8, s2_a + w2_h * 0.7), "caTag": "agile"}))
                    elif ff and ff.get("obsL") is not None and -1.0 <= ff["obsL"] <= 1.4 and ff.get("obsS") is not None and ff["obsS"] <= start + 10.5:
                        hit = next((o for o in env_base["obs"] if abs(o["s"] - ff["obsS"]) < 1.5 and abs(o["l"] - ff["obsL"]) < 1.2), None)
                        far_e = (hit["s"] + hit["aabbS"]) if hit else (ff["obsS"] + 2.2)
                        s1_d = start + clamp(far_e - start + 0.5, 2.2, max(2.2, rem * 0.35))
                        s2_d = max(bay_min_s, s1_d + 3.0)
                        queue.append(("delay_s1_hi", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.45, "s1": s1_d, "w1": clamp(rem * 0.28, 3.5, 6.5), "s2": s2_d, "w2": clamp(rem * 0.30, 3.5, 6.5), "entrySpeed": 4.2, "releaseS": rel_base, "caTag": "agile"}))
                        queue.append(("delay_s1_lo", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.35, "s1": s1_d, "w1": clamp(rem * 0.26, 3.5, 6.0), "s2": s2_d, "w2": clamp(rem * 0.28, 3.5, 6.0), "entrySpeed": 2.6, "releaseS": rel_base, "caTag": "agile"}))
                    queue.extend([
                        ("obb_ag_mid", {"kind": "direct", "lEnd": -2.45, "entrySpeed": clamp(min(4.8, rem * 0.25), 2.8, 4.8), "releaseS": rel_base, "caTag": "agile"}),
                        ("obb_staged", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.45, "s1": start, "w1": clamp(rem * 0.30, 3.5, 7.0), "s2": max(bay_min_s, start + min(4.2, rem * 0.26)), "w2": clamp(rem * 0.34, 3.5, 7.0), "entrySpeed": 4.5, "releaseS": rel_base, "caTag": "agile"}),
                        ("obb_ag_lo", {"kind": "direct", "lEnd": -2.45, "entrySpeed": 2.6, "releaseS": rel_base, "caTag": "agile"}),
                        ("obb_vlow", {"kind": "direct", "lEnd": -2.35, "entrySpeed": 1.8, "releaseS": rel_base, "caTag": "agile"}),
                        ("obb_stg_lo", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.35, "s1": start, "w1": 4.0, "s2": max(bay_min_s, start + 3.2), "w2": 4.5, "entrySpeed": 2.4, "releaseS": rel_base, "caTag": "agile"}),
                    ])
                else:
                    lt = -2.32 if (ff and ff.get("curbSide") == 1) else -2.45
                    queue.extend([
                        ("tight_mid", {"kind": "direct", "lEnd": lt, "entrySpeed": clamp(min(4.8, rem * 0.24), 2.8, 4.8), "releaseS": rel_base, "caTag": "agile"}),
                        ("tight_stg", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": lt, "s1": start, "w1": clamp(rem * 0.34, 3.8, 8.0), "s2": max(bay_min_s, start + rem * 0.28), "w2": clamp(rem * 0.36, 3.8, 8.0), "entrySpeed": clamp(min(5.2, rem * 0.26), 2.8, 5.2), "releaseS": rel_base, "caTag": "agile"}),
                        ("tight_lo", {"kind": "direct", "lEnd": lt, "entrySpeed": 2.6, "releaseS": rel_base, "caTag": "agile"}),
                        ("tight_vlow", {"kind": "direct", "lEnd": -2.35, "entrySpeed": 1.8, "releaseS": rel_base, "caTag": "agile"}),
                        ("tight_stg_lo", {"kind": "staged", "l0": l0_use, "lMid": 0.0, "lEnd": -2.32, "s1": start, "w1": 4.2, "s2": max(bay_min_s, start + 3.2), "w2": 4.5, "entrySpeed": 2.2, "releaseS": rel_base, "caTag": "agile"}),
                    ])
                    if x[2] < 0.6 and rem < 14.0:
                        queue.append(("tight_pre", {"kind": "direct", "lEnd": -2.35, "entrySpeed": 1.8, "releaseS": rel_base, "caTag": "pre"}))
            for lbl, sp in queue:
                if rollouts >= search_cap:
                    break
                eval_cand(sp, lbl, None)
                if best_cand and has_good(best_cand, best_an):
                    stop_reason = "good_margin"
                    break
        if stop_reason != "good_margin":
            stop_reason = "budget_exhausted" if rollouts >= search_cap else ("feasible" if best_cand else "no_feasible")

    adopted = withdrawn = False
    chosen_cand = None
    if is_continuing:
        if best_cand and not f["bypass"]:
            route_bonus = nav_value(1) * (1.0 - f["load"])
            if best_cand is right_cand and choice is right_cand:
                adopted, chosen_cand = True, best_cand
            else:
                cand_tot = best_cand["utility"] + eval_term("route", route_bonus)
                cont_bias = 0.35 if best_cand is warm_cand else 0.0
                if cand_tot + cont_bias > score:
                    best_cand["laneTerms"].update({"route": route_bonus, "switchCost": 0.0, "commitment": 0.0})
                    choice, score, adopted, chosen_cand = best_cand, cand_tot, True, best_cand
        elif f["remaining"] > 0 and b_now["lo"] >= AD_RIGHT_TURN_DIV_L:
            straight_cfg = {**p, "turnAt": None}
            straight_grid = build_grid_fn(start, env_base["end"], straight_cfg)
            w_best = None
            for w_side in ("middle", "left"):
                if rollouts >= MAX_BUDGET:
                    break
                w_ref = (2.35 + 0.15 * smooth_range(x[1], 1.95, 2.3)) if w_side == "left" else 0.0
                w_pol = make_policy_fn(k0, [w_ref] * M, [1.0] * M, [0.55, 0.65, 0.78, 0.83, 1.0, 1.0, 1.4, 0.0, 0.26], straight_grid, p["v_cruise"])
                w_tr = rollout_fn(initial, {**env_base, "p": straight_cfg, "pol": w_pol, "brake": False, "pass": w_side, "entrySpeed": p["v_cruise"], "laneSpeed": p["v_cruise"]}, False)
                w_tr["branchId"] = "LEFT" if w_side == "left" else "MIDDLE"
                rollouts += 1
                if w_tr["valid"]:
                    w_tr["utility"] = value(w_tr)
                    if not w_best or w_tr["utility"] > w_best["utility"]:
                        w_best = w_tr
            if w_best:
                w_best["_routeWithdraw"] = True
                w_best["laneTerms"].update({"route": 0.0, "switchCost": 0.0, "commitment": 0.0})
                choice, score, withdrawn, stop_reason = w_best, w_best["utility"], True, "withdrawn"
    elif best_cand and not f["bypass"]:
        route_bonus = nav_value(1) * (1.0 - f["load"])
        cand_tot = best_cand["utility"] + eval_term("route", route_bonus) - eval_term("switchCost", cost)
        unearned = eval_term("route", choice["laneTerms"]["route"]) if (base_status == "straight_only" and choice and (choice.get("laneTerms") or {}).get("route", 0.0) > 0.0) else 0.0
        if cand_tot > score - unearned:
            best_cand["laneTerms"].update({"route": route_bonus, "switchCost": cost, "commitment": 0.0})
            choice, score, adopted, chosen_cand = best_cand, cand_tot, True, best_cand

    return {
        "choice": choice, "score": score, "chosenCand": chosen_cand,
        "chosenSpec": dict(best_spec) if best_spec else None,
        "diag": {
            **base_diag, "budget": MAX_BUDGET, "rollouts": rollouts, "tried": tried, "feasible": feasible,
            "adopted": adopted, "withdrawn": withdrawn, "stopReason": stop_reason,
            "selectedSpec": {
                "kind": best_spec["kind"], "entrySpeed": round(best_spec["entrySpeed"], 2),
                "s1": round(best_spec["s1"], 1) if best_spec["kind"] == "staged" else None,
                "w1": round(best_spec["w1"], 1) if best_spec["kind"] == "staged" else None,
                "s2": round(best_spec["s2"], 1) if best_spec["kind"] == "staged" else None,
                "w2": round(best_spec["w2"], 1) if best_spec["kind"] == "staged" else None,
                "lMid": round(best_spec["lMid"], 2) if best_spec["kind"] == "staged" else None,
                "lEnd": round(best_spec["lEnd"], 2),
            } if best_spec else None,
            "crossings": {k: best_an[k] for k in ("div1OccupyT", "div1ClearS", "div1ClearT", "div2OccupyT", "div2OccupyS", "div2ClearS", "div2ClearT", "div2ClearNose", "solidMargin", "reqSolidMargin", "minGap", "curb", "peakAy", "bayClearOk", "visibilityVerified")} if best_an else None,
            "trials": trials_log,
        },
    }


# =========================================================================
# V5 Road Guidance Decomposition & Conditional Bay Use
# =========================================================================
def subtract_intervals(base_lo: float, base_hi: float, blocked: Sequence[Sequence[float]], min_w: float = 0.02) -> List[List[float]]:
    if base_hi - base_lo < min_w:
        return []
    segs = [[max(base_lo, b[0]), min(base_hi, b[1])] for b in blocked if min(base_hi, b[1]) > max(base_lo, b[0])]
    if not segs:
        return [[base_lo, base_hi]]
    segs.sort(key=lambda s: s[0])
    merged = [list(segs[0])]
    for s in segs[1:]:
        if s[0] <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(list(s))
    free = []
    cur = base_lo
    for lo, hi in merged:
        if lo - cur >= min_w:
            free.append([cur, lo])
        cur = max(cur, hi)
    if base_hi - cur >= min_w:
        free.append([cur, base_hi])
    return free


def intersect_intervals(la: Sequence[Sequence[float]], lb: Sequence[Sequence[float]], min_w: float = 0.02) -> List[List[float]]:
    out = []
    for a in la:
        for b in lb:
            lo, hi = max(a[0], b[0]), min(a[1], b[1])
            if hi - lo >= min_w:
                out.append([lo, hi])
    return out


def max_interval_width(lst: Sequence[Sequence[float]]) -> float:
    return max((iv[1] - iv[0] for iv in lst), default=0.0)


def interval_contains(lst: Sequence[Sequence[float]], val: float, pad: float = 0.0) -> bool:
    return any(iv[0] + pad <= val <= iv[1] - pad for iv in lst)


def analyze_guidance_scene(
    x: Sequence[float], env_base: Dict[str, Any], q: Dict[str, Any], p: Dict[str, Any],
    start: float, end: float, b_now: Dict[str, float], bay_allowed: bool,
) -> Dict[str, Any]:
    m = env_base["m"]
    L_FULL_LO = AD_ROAD_L_MIN + H_WID + m["hard"]
    L_FULL_HI = AD_ROAD_L_MAX - H_WID - m["hard"]
    L_STR_LO = AD_RIGHT_TURN_DIV_L + H_WID + m["hard"]
    obs_ahead = sorted(
        [{"o": o, "near": o["s"] - o["aabbS"], "far": o["s"] + o["aabbS"]} for o in env_base["obs"] if o["s"] + o["aabbS"] > start - R_REAR - 0.5 and o["s"] - o["aabbS"] <= end],
        key=lambda item: item["near"],
    )
    clusters: List[Dict[str, Any]] = []
    for item in obs_ahead:
        if clusters and item["near"] <= clusters[-1]["far"] + 2.0:
            clusters[-1]["far"] = max(clusters[-1]["far"], item["far"])
            clusters[-1]["obs"].append(item["o"])
        else:
            clusters.append({"near": item["near"], "far": item["far"], "obs": [item["o"]]})

    for cl in clusters:
        blocked = [[o["l"] - o["aabbL"] - H_WID - m["hard"], o["l"] + o["aabbL"] + H_WID + m["hard"]] for o in cl["obs"]]
        cl["straightFree"] = subtract_intervals(L_STR_LO, L_FULL_HI, blocked)
        cl["fullFree"] = subtract_intervals(L_FULL_LO, L_FULL_HI, blocked)
        cl["bayFree"] = subtract_intervals(L_FULL_LO, L_STR_LO + 0.05, blocked)
        cl["midCenterOpen"] = not any(b[0] <= 0.0 <= b[1] for b in blocked)
        cl["leftCenterOpen"] = not any(b[0] <= AD_LANE_WIDTH <= b[1] for b in blocked)
        cl["obsMinL"] = min(o["l"] - o["aabbL"] for o in cl["obs"])
        cl["obsMaxL"] = max(o["l"] + o["aabbL"] for o in cl["obs"])
        cl["straightBlocked"] = len(cl["straightFree"]) == 0
        cl["centersBlocked"] = (not cl["midCenterOpen"]) and (not cl["leftCenterOpen"])
        cl["fullBlocked"] = len(cl["fullFree"]) == 0

    primary_block = next((cl for cl in clusters if cl["straightBlocked"] or cl["centersBlocked"]), None)
    is_double_fork = bool(p.get("nav_right") and p.get("nav_s", 0) > 0 and p.get("nav_gap", 0) > 0)
    bay_zone = None
    entry_reachable = False
    if is_double_fork:
        e0, e1 = fork_map(p)
        ref_s = primary_block["near"] if primary_block else start
        if ref_s >= e0 - SOLID_LENGTH or start >= e0 - SOLID_LENGTH or (q.get("index") or 0) >= 1:
            bay_zone = {"start": e0 + BAY_START, "solidStart": e1 - SOLID_LENGTH, "exitAt": e1, "forkIdx": 1}
            entry_reachable = bay_zone["start"] <= end - 2.0 and (not primary_block or (bay_zone["start"] < primary_block["near"] + 2.5 and primary_block["far"] + P_FRONT + 2.0 < bay_zone["solidStart"]))
        elif start + P_FRONT < e0 - SOLID_LENGTH - 6.0 and (not primary_block or primary_block["far"] + P_FRONT + 2.0 < e0 - SOLID_LENGTH):
            bay_zone = {"start": max(0.0, start - R_REAR), "solidStart": e0 - SOLID_LENGTH, "exitAt": e0, "forkIdx": 0}
            entry_reachable = True

    before_free = [[L_STR_LO, L_FULL_HI]]
    at_block_free = [[L_STR_LO, L_FULL_HI]]
    after_free = [[L_STR_LO, L_FULL_HI]]
    next_bay_obs_near = float("inf")
    exit_visible = True
    if primary_block:
        for cl in clusters:
            if cl["far"] < primary_block["near"]:
                before_free = intersect_intervals(before_free, cl["straightFree"])
            elif cl is primary_block:
                at_block_free = cl["straightFree"] if cl["straightFree"] else cl["fullFree"]
            elif primary_block["far"] < cl["near"] <= min(end, bay_zone["solidStart"] if bay_zone else end):
                after_free = intersect_intervals(after_free, cl["straightFree"])
                for o in cl["obs"]:
                    if o["l"] - o["aabbL"] < AD_RIGHT_TURN_DIV_L + 0.35:
                        next_bay_obs_near = min(next_bay_obs_near, o["s"] - o["aabbS"])
        exit_visible = primary_block["far"] + R_REAR + 1.5 <= end
    else:
        for cl in clusters:
            before_free = intersect_intervals(before_free, cl["straightFree"])
            after_free = intersect_intervals(after_free, cl["straightFree"])
            for o in cl["obs"]:
                if o["l"] - o["aabbL"] < AD_RIGHT_TURN_DIV_L + 0.35:
                    next_bay_obs_near = min(next_bay_obs_near, o["s"] - o["aabbS"])

    lane_guidance = 1.0
    if primary_block:
        lane_guidance = 0.0 if primary_block["straightBlocked"] else (0.25 if primary_block["centersBlocked"] else 1.0)
    else:
        any_m = any(not cl["midCenterOpen"] for cl in clusters)
        any_l = any(not cl["leftCenterOpen"] for cl in clusters)
        if any_m and any_l:
            lane_guidance = 0.45
        elif any_m or any_l:
            lane_guidance = 0.72

    return_targets = []
    mid_in = interval_contains(after_free, 0.0, 0.02)
    left_in = interval_contains(after_free, AD_LANE_WIDTH, 0.02)
    mid_clr = min((min(0.0 - iv[0], iv[1]) for iv in after_free if iv[0] <= 0.0 <= iv[1]), default=-1.0) if mid_in else -1.0
    if mid_in and left_in:
        return_targets = [0.0, AD_LANE_WIDTH] if mid_clr >= 0.35 else [AD_LANE_WIDTH, 0.0]
    elif left_in:
        return_targets = [AD_LANE_WIDTH]
    elif mid_in:
        return_targets = [0.0]
    elif after_free:
        widest = max(after_free, key=lambda iv: iv[1] - iv[0])
        return_targets = [0.5 * (widest[0] + widest[1])]

    corridor_status = "clear"
    bay_exit_vis = (not primary_block) or (primary_block["far"] + 6.5 <= end)
    if primary_block:
        if not primary_block["straightBlocked"]:
            corridor_status = "straight_offcenter"
        elif not exit_visible:
            corridor_status = "exit_not_visible"
        elif primary_block["fullBlocked"]:
            corridor_status = "blocked"
        elif is_double_fork and bay_zone and entry_reachable and primary_block["bayFree"] and after_free:
            corridor_status = "bay_corridor_visible" if bay_exit_vis else "exit_not_visible"
        else:
            corridor_status = "blocked"

    peer_y = (env_base.get("peer") or {}).get("y")
    peer_vis = bool(peer_y and start - 15.0 <= peer_y[0] <= end + 8.0)
    right_traffic = bool(peer_vis and peer_y[1] < -0.5)
    primary_ret = return_targets[0] if return_targets else None
    peer_in_target = False
    peer_prox = 0.0
    if peer_y and primary_ret is not None:
        s_ref = (primary_block["far"] + 8.0) if primary_block else (start + 15.0)
        if abs(peer_y[1] - primary_ret) < 1.55 and start - 10.0 <= peer_y[0] <= end + 12.0:
            peer_in_target = True
            peer_prox = clamp(1.0 - smooth_range(abs(peer_y[0] - s_ref), 6.0, 38.0), 0.0, 1.0)
    peer_in_bay = bool(peer_y and peer_y[1] < AD_RIGHT_TURN_DIV_L + 0.5 and start - 6.0 <= peer_y[0] <= end + 6.0)

    return {
        "clusters": clusters, "primaryBlock": primary_block, "isDoubleFork": is_double_fork,
        "bayZone": bay_zone, "entryReachable": entry_reachable, "bayAllowed": bay_allowed,
        "beforeFree": before_free, "atBlockFree": at_block_free, "afterFree": after_free,
        "nextBayObsNear": next_bay_obs_near, "exitVisible": exit_visible,
        "laneGuidance": lane_guidance, "corridorStatus": corridor_status,
        "returnTargets": return_targets, "primaryReturnL": primary_ret,
        "straightBlocked": bool(primary_block and primary_block["straightBlocked"]),
        "centersBlocked": bool(primary_block and primary_block["centersBlocked"]),
        "fullBlocked": bool(primary_block and primary_block["fullBlocked"]),
        "straightWidth": max_interval_width(primary_block["straightFree"] if primary_block else before_free),
        "bayWidth": max_interval_width(primary_block["bayFree"]) if primary_block else 0.0,
        "afterWidth": max_interval_width(after_free),
        "sightRatio": clamp((end - start) / 55.0, 0.35, 1.0),
        "peerVis": peer_vis, "rightTrafficObserved": right_traffic,
        "peerInTargetChannel": peer_in_target, "peerTargetProximity": peer_prox, "peerInBay": peer_in_bay,
    }


def compute_guidance_signals(
    scene: Dict[str, Any], x: Sequence[float], env_base: Dict[str, Any], q: Dict[str, Any],
    p: Dict[str, Any], start: float, end: float, b_now: Dict[str, float],
    choice: Optional[Dict[str, Any]], env_changed: bool, step: int, last_branch_exec: str,
) -> Dict[str, Any]:
    if not q.get("guidanceState"):
        q["guidanceState"] = {
            "initialized": False, "lastStep": -1,
            "A": {k: 0.0 for k in ("reachability", "efficiency", "responsibility", "risk", "predictability")},
            "stallTime": 0.0, "bayDur": 0.0, "lastBranch": "", "switchLoad": 0.0,
        }
    st = q["guidanceState"]
    dt = max(0.0, (step - st["lastStep"]) * 0.005) if (st["initialized"] and step > st["lastStep"]) else 0.0
    m = env_base["m"]
    in_bay = b_now["lo"] < AD_RIGHT_TURN_DIV_L
    intr = max(0.0, AD_RIGHT_TURN_DIV_L - b_now["lo"])
    if dt > 0.0:
        st["stallTime"] = min(12.0, st["stallTime"] + dt) if (x[2] < 0.35 and (scene["straightBlocked"] or not choice)) else max(0.0, st["stallTime"] - 1.5 * dt)
        st["bayDur"] = min(10.0, st["bayDur"] + dt) if in_bay else max(0.0, st["bayDur"] - 0.8 * dt)

    c_reach = clamp((0.90 if scene["exitVisible"] else 0.42) * (0.78 if env_base.get("robust") else 1.0) * (0.65 + 0.35 * scene["sightRatio"]), 0.25, 0.96)
    nav_gate = (p["target"] - SOLID_LENGTH) if p.get("target") else float("inf")
    nav_rem = (nav_gate - b_now["nose"]) if math.isfinite(nav_gate) else float("inf")
    nav_tight = ((1.0 - smooth_range(nav_rem, 18.0, 55.0)) * 0.40) if math.isfinite(nav_rem) else 0.0
    if scene["straightBlocked"]:
        d_reach = 0.88 if scene["corridorStatus"] == "bay_corridor_visible" else 0.96
    elif scene["centersBlocked"]:
        d_reach = 0.65
    elif scene["straightWidth"] < 0.85:
        d_reach = clamp((0.85 - scene["straightWidth"]) / 0.85 * 0.55, 0.0, 0.55)
    else:
        d_reach = 0.0
    d_reach = clamp(max(d_reach, nav_tight), 0.0, 1.0)

    c_eff = clamp(0.45 + 0.50 * scene["sightRatio"] * (1.0 if scene["exitVisible"] else 0.65), 0.25, 0.95)
    v_ref = max(3.0, float(p.get("v_cruise", 10.0)))
    v_def = max(0.0, (0.78 * v_ref - x[2]) / max(1.0, 0.78 * v_ref))
    d_eff = clamp(0.65 * v_def + 0.45 * smooth_range(st["stallTime"], 0.25, 3.2), 0.0, 1.0)

    bay_cons = q["phase"] == "bay" or in_bay or (scene["corridorStatus"] == "bay_corridor_visible" and scene["bayAllowed"])
    c_resp = (0.86 if scene["rightTrafficObserved"] else 0.44) if bay_cons else (0.84 if scene["peerVis"] else 0.58)
    d_resp = clamp(max((0.22 if (q["phase"] == "bay" or in_bay) else 0.0) + 0.55 * smooth_range(intr, 0.0, 1.35) + 0.30 * smooth_range(st["bayDur"], 0.4, 4.5), 0.95 if scene["peerInBay"] else scene["peerTargetProximity"]), 0.0, 1.0)

    c_risk = clamp((0.88 if scene["exitVisible"] else 0.38) * (0.70 if env_base.get("robust") else 1.0) * (0.60 + 0.40 * scene["sightRatio"]), 0.22, 0.95)
    obs_pref = min(m["hard"] + m["obsSpan"], m["hard"] + 0.48)
    curb_pref = m["hard"] + 0.28
    mg_now = choice["minGap"] if choice else (max(0.0, scene["primaryBlock"]["near"] - P_FRONT - start) if scene["primaryBlock"] else 5.0)
    mc_now = choice["curb"] if choice else 0.8
    ay_now = max(x[2] * x[2] * abs(x[5]), choice["peak"] if choice else 0.0)
    gap_dev = smooth_range(obs_pref - mg_now, 0.0, max(0.15, obs_pref - m["hard"])) if choice else (0.52 if scene["straightBlocked"] else 0.0)
    curb_dev = smooth_range(curb_pref - mc_now, 0.0, max(0.12, curb_pref - m["hard"]))
    ay_dev = smooth_range(ay_now / max(1.0, p["ay_max"]), 0.72, 1.0)
    d_risk = clamp(max(gap_dev, curb_dev, ay_dev, 0.0 if scene["exitVisible"] else 0.65, 0.85 if scene["peerInBay"] else 0.65 * scene["peerTargetProximity"]), 0.0, 1.0)

    c_pred = 0.32 if env_changed else (0.92 if (q.get("guidanceBay") or {}).get("spec") else 0.65)
    cur_branch = last_branch_exec if step > 0 else ""
    if dt > 0.0:
        sw = 1.0 if (st["lastBranch"] and st["lastBranch"] != cur_branch) else 0.0
        st["switchLoad"] = attend(st["switchLoad"], sw, dt, 0.20, 0.90)
    st["lastBranch"] = cur_branch
    d_pred = clamp(max(0.55 if env_changed else 0.0, st["switchLoad"] * 0.75, 0.15 if (q["phase"] == "bay" and in_bay) else 0.0), 0.0, 1.0)

    risk_floor = 0.35 * (1.0 - c_risk)
    resp_floor = 0.26 * (1.0 - c_resp) if bay_cons else 0.0
    targets = {
        "reachability": clamp(d_reach * (0.55 + 0.45 * c_reach) + (1.0 - c_reach) * 0.12, 0.0, 1.0),
        "efficiency": clamp(d_eff * (0.50 + 0.50 * c_eff), 0.0, 1.0),
        "responsibility": clamp(max(d_resp * (0.55 + 0.45 * c_resp), resp_floor), 0.0, 1.0),
        "risk": clamp(max(d_risk * (0.55 + 0.45 * c_risk), risk_floor), 0.0, 1.0),
        "predictability": clamp(d_pred * (0.50 + 0.50 * c_pred) + (0.25 if env_changed else 0.0), 0.0, 1.0),
    }
    taus = {
        "reachability": (0.25, 0.70), "efficiency": (0.85, 1.40), "responsibility": (0.16, 0.95),
        "risk": (0.12, 0.85), "predictability": (0.30, 0.80),
    }
    if not st["initialized"]:
        for k, v in targets.items():
            st["A"][k] = v
        st["initialized"] = True
        st["lastStep"] = step
    elif dt > 0.0:
        for k, v in targets.items():
            st["A"][k] = attend(st["A"][k], v, dt, taus[k][0], taus[k][1])
        st["A"]["risk"] = max(st["A"]["risk"], risk_floor)
        if bay_cons:
            st["A"]["responsibility"] = max(st["A"]["responsibility"], resp_floor)
        st["lastStep"] = step

    return {
        "dt": round(dt, 4),
        "reachability": {"C": round(c_reach, 3), "D": round(d_reach, 3), "A": round(st["A"]["reachability"], 3)},
        "efficiency": {"C": round(c_eff, 3), "D": round(d_eff, 3), "A": round(st["A"]["efficiency"], 3)},
        "responsibility": {"C": round(c_resp, 3), "D": round(d_resp, 3), "A": round(st["A"]["responsibility"], 3)},
        "risk": {"C": round(c_risk, 3), "D": round(d_risk, 3), "A": round(st["A"]["risk"], 3)},
        "predictability": {"C": round(c_pred, 3), "D": round(d_pred, 3), "A": round(st["A"]["predictability"], 3)},
    }


def analyze_bay_trajectory(
    res: Dict[str, Any], bay_zone: Dict[str, Any], blk_far: Optional[float], req_exit_margin: float, require_pass: bool = True
) -> Dict[str, Any]:
    X = res.get("X") or []
    t_grid = res.get("tGrid") or []
    if not X:
        return {
            "bayValid": False, "bayReject": res.get("rejectReason") or "EMPTY",
            "enteredBay": False, "exitedBay": False, "enterTail": None, "exitNose": None,
            "exitMargin": None, "reqExitMargin": round(req_exit_margin, 2),
            "maxIntrusion": 0.0, "bayDuration": 0.0,
            "minGap": res.get("minGap", -99.0), "curb": res.get("curb", -99.0), "peakAy": res.get("peak", 99.0),
        }
    first_bay = last_bay = -1
    max_intr = 0.0
    before_bad = solid_bad = False
    for i, st in enumerate(X):
        b = body_bounds_at(st)
        if b["lo"] < AD_RIGHT_TURN_DIV_L:
            if first_bay < 0:
                first_bay = i
            last_bay = i
            max_intr = max(max_intr, AD_RIGHT_TURN_DIV_L - b["lo"])
            if b["tail"] < bay_zone["start"]:
                before_bad = True
            if b["nose"] >= bay_zone["solidStart"]:
                solid_bad = True
    entered = first_bay >= 0
    enter_tail = body_bounds_at(X[first_bay])["tail"] if entered else None
    exited = (not entered) or last_bay < len(X) - 1
    exit_idx = (last_bay + 1) if (entered and exited) else -1
    exit_nose = body_bounds_at(X[exit_idx])["nose"] if exit_idx >= 0 else None
    b_end = body_bounds_at(X[-1])
    exit_margin = (bay_zone["solidStart"] - exit_nose) if exit_nose is not None else ((bay_zone["solidStart"] - b_end["nose"]) if not entered else -1.0)
    bay_dur = (t_grid[exit_idx] - t_grid[first_bay]) if (entered and exit_idx >= 0) else ((t_grid[-1] - t_grid[first_bay]) if entered else 0.0)
    bay_reject = ""
    if not res["valid"]:
        bay_reject = res.get("rejectReason") or "INVALID"
    elif before_bad:
        bay_reject = "BEFORE_BAY"
    elif solid_bad:
        bay_reject = "SOLID"
    elif entered and (not exited or b_end["lo"] < AD_RIGHT_TURN_DIV_L):
        bay_reject = "NO_BAY_EXIT"
    elif entered and exit_margin < req_exit_margin:
        bay_reject = "BAY_SOLID_MARGIN"
    elif require_pass and blk_far is not None and X[-1][0] < blk_far + 1.0:
        bay_reject = "SHORT_PASS"
    return {
        "bayValid": not bay_reject, "bayReject": bay_reject, "enteredBay": entered, "exitedBay": exited,
        "enterTail": round(enter_tail, 2) if enter_tail is not None else None,
        "exitNose": round(exit_nose, 2) if exit_nose is not None else None,
        "exitMargin": round(exit_margin, 2) if exit_margin is not None else None,
        "reqExitMargin": round(req_exit_margin, 2), "maxIntrusion": round(max_intr, 3),
        "bayDuration": round(bay_dur, 3), "minGap": round(res.get("minGap", 0.0), 4),
        "curb": round(res.get("curb", 0.0), 4), "peakAy": round(res.get("peak", 0.0), 3),
    }


def evaluate_guidance_candidate(
    cand: Dict[str, Any], an: Optional[Dict[str, Any]], spec: Optional[Dict[str, Any]],
    signals: Dict[str, Any], env_base: Dict[str, Any], p: Dict[str, Any],
    prev_spec: Optional[Dict[str, Any]], ref_progress: float,
) -> Dict[str, Any]:
    m = env_base["m"]
    obs_pref = min(m["hard"] + m["obsSpan"], m["hard"] + 0.48)
    curb_pref = m["hard"] + 0.28
    exit_slack = (an["exitMargin"] - an["reqExitMargin"]) if (an and an.get("exitMargin") is not None) else 10.0
    d_reach = clamp(((1.0 - smooth_range(exit_slack, 0.0, 12.0)) * 0.45) if (an and an.get("enteredBay")) else 0.0, 0.0, 1.0)
    prog = (cand.get("laneTerms") or {}).get("progress", 0.0)
    prog_ref = max(10.0, ref_progress or prog)
    d_eff = clamp(max(0.0, (prog_ref - prog) / prog_ref), 0.0, 1.0)
    intr_dev = smooth_range(an["maxIntrusion"], 0.15, 1.55) if an else 0.0
    dur_dev = smooth_range(an["bayDuration"], 1.2, 6.0) if an else 0.0
    peer_dev = smooth_range(cand.get("interactionLoss", 0.0), 0.2, 4.0)
    d_resp = clamp(0.45 * intr_dev + 0.30 * dur_dev + 0.45 * peer_dev, 0.0, 1.0)
    gap_dev = smooth_range(obs_pref - cand["minGap"], 0.0, max(0.15, obs_pref - m["hard"]))
    curb_dev = smooth_range(curb_pref - cand["curb"], 0.0, max(0.12, curb_pref - m["hard"]))
    ay_dev = smooth_range(cand["peak"] / max(1.0, p["ay_max"]), 0.65, 1.0)
    d_risk = clamp(max(gap_dev, curb_dev, ay_dev), 0.0, 1.0)
    d_pred = 0.0
    if prev_spec and spec:
        d_pred = clamp(
            0.35 * abs(spec.get("destL", 0.0) - prev_spec.get("destL", 0.0)) / 1.2
            + 0.35 * abs(spec.get("returnL", 0.0) - prev_spec.get("returnL", 0.0)) / 2.5
            + 0.20 * abs(spec.get("b", 0.0) - prev_spec.get("b", 0.0)) / 8.0
            + 0.15 * abs(spec.get("speed", 4.0) - prev_spec.get("speed", 4.0)) / 3.0,
            0.0, 1.0,
        )
    aR, aSp, aRc, aE, aP = signals["risk"]["A"], signals["responsibility"]["A"], signals["reachability"]["A"], signals["efficiency"]["A"], signals["predictability"]["A"]
    safety_resp = (0.55 + aR) * d_risk + (0.50 + aSp) * d_resp
    tot_pen = 1.8 * (0.4 + aRc) * d_reach + 2.4 * (0.45 + aR) * d_risk + 2.0 * (0.45 + aSp) * d_resp + 1.1 * (0.4 + aP) * d_pred + 0.75 * (0.3 + aE) * d_eff
    in_band = d_risk <= 0.34 and d_resp <= 0.45 and d_reach <= 0.28 and cand["minGap"] >= min(obs_pref, m["hard"] + 0.22) and cand["curb"] >= m["hard"] + 0.14
    return {
        "dReach": round(d_reach, 3), "dEff": round(d_eff, 3), "dResp": round(d_resp, 3),
        "dRisk": round(d_risk, 3), "dPred": round(d_pred, 3),
        "safetyRespLoad": round(safety_resp, 4),
        "score": round(-tot_pen + 0.03 * cand.get("utility", 0.0), 4),
        "inBand": in_band,
    }


def is_better_guidance_cand(a_ev: Dict[str, Any], b_ev: Optional[Dict[str, Any]], a_warm: bool = False, b_warm: bool = False) -> bool:
    if not b_ev:
        return True
    b_hi = b_ev["dRisk"] > 0.26 or b_ev["dResp"] > 0.48
    a_hi = a_ev["dRisk"] > 0.26 or a_ev["dResp"] > 0.48
    if b_hi and not a_hi:
        return True
    if a_hi and not b_hi:
        return False
    if (a_hi or b_hi) and abs(a_ev["safetyRespLoad"] - b_ev["safetyRespLoad"]) > 0.10:
        return a_ev["safetyRespLoad"] < b_ev["safetyRespLoad"]
    hyst = 0.08 if b_warm else (-0.04 if a_warm else 0.0)
    return a_ev["score"] > b_ev["score"] + hyst


def run_guidance_v5(ctx: Dict[str, Any]) -> Dict[str, Any]:
    MAX_BUDGET = 12
    g_mode, bay_mode = ctx["guidanceMode"], ctx["bayUseMode"]
    g_meta, q, p, x, start = ctx["guidanceMeta"], ctx["q"], ctx["p"], ctx["x"], ctx["start"]
    initial, env_base, k0, M, rg = ctx["initial"], ctx["envBase"], ctx["k0"], ctx["M"], ctx["rg"]
    choice, score, value = ctx["choice"], ctx["score"], ctx["value"]
    env_changed, fan_samples, decision, step = ctx["envChanged"], ctx["fanSamples"], ctx["decision"], ctx["step"]
    make_policy_fn, set_exit_fn, rollout_fn = ctx["makePolicy"], ctx["setExitCorridor"], ctx["rollout"]
    last_branch_exec = ctx["lastBranchExec"]

    b_now = body_bounds_at(x)
    bay_allowed = bay_mode == 1
    scene = analyze_guidance_scene(x, env_base, q, p, start, env_base["end"], b_now, bay_allowed)
    signals = compute_guidance_signals(scene, x, env_base, q, p, start, env_base["end"], b_now, choice, env_changed, step, last_branch_exec)
    active_bay = q["phase"] == "bay" and bool(q.get("guidanceBay"))
    bz_show = q["guidanceBay"]["bayZone"] if active_bay else scene["bayZone"]
    base_diag = {
        "mode": g_mode, "bayUse": bay_mode, "dt": signals["dt"],
        "corridorStatus": scene["corridorStatus"], "laneGuidance": round(scene["laneGuidance"], 3),
        "rightTrafficObserved": scene["rightTrafficObserved"],
        "signals": {k: signals[k] for k in ("reachability", "efficiency", "responsibility", "risk", "predictability")},
        "channels": {
            "before": [[round(iv[0], 2), round(iv[1], 2)] for iv in scene["beforeFree"]],
            "atBlock": [[round(iv[0], 2), round(iv[1], 2)] for iv in scene["atBlockFree"]],
            "after": [[round(iv[0], 2), round(iv[1], 2)] for iv in scene["afterFree"]],
            "bayZone": dict(bz_show) if bz_show else None,
            "primaryBlock": {
                "near": round(scene["primaryBlock"]["near"], 2), "far": round(scene["primaryBlock"]["far"], 2),
                "obsMinL": round(scene["primaryBlock"]["obsMinL"], 2), "obsMaxL": round(scene["primaryBlock"]["obsMaxL"], 2),
            } if scene["primaryBlock"] else None,
            "returnL": round(scene["primaryReturnL"], 2) if scene["primaryReturnL"] is not None else None,
        },
        "bayMetrics": None, "waitMetrics": None, "selectedDeviations": None,
        "triggered": False, "triggerReason": "clear_straight", "stopReason": "not_needed",
        "budget": MAX_BUDGET, "rollouts": 0, "tried": 0, "feasible": 0,
        "adopted": False, "adoptedKind": "", "phaseBefore": q["phase"], "trials": [],
    }

    in_bay = b_now["lo"] < AD_RIGHT_TURN_DIV_L
    triggered = False
    trig_reason = "clear_straight"
    mode_act = "none"
    if active_bay:
        triggered, trig_reason, mode_act = True, "bay_continue", "bay_continue"
    elif choice and q["phase"] != "bay":
        triggered, trig_reason = False, ("already_solved" if scene["primaryBlock"] else "clear_straight")
    elif q["phase"] in ("right", "escape"):
        triggered, trig_reason = False, "already_solved"
    elif scene["corridorStatus"] == "straight_offcenter":
        triggered, trig_reason, mode_act = True, "offcenter_straight", "offcenter"
    elif scene["corridorStatus"] == "bay_corridor_visible":
        triggered = True
        trig_reason, mode_act = ("bay_bypass", "bay_bypass") if bay_allowed else ("bay_disabled", "advance_wait")
    elif scene["corridorStatus"] == "exit_not_visible":
        triggered, trig_reason, mode_act = True, "exit_not_visible", "advance_wait"
    elif scene["corridorStatus"] == "blocked":
        triggered, mode_act = True, "advance_wait"
        trig_reason = "bay_not_zone" if not scene["isDoubleFork"] else ("bay_disabled" if not bay_allowed else "bay_entry_blocked")

    base_diag["triggered"] = triggered
    base_diag["triggerReason"] = trig_reason
    if not triggered:
        return {"choice": choice, "score": score, "diag": base_diag, "chosenCand": None, "chosenSpec": None, "bayZoneUsed": None, "blkFarUsed": None}
    if g_mode == 1:
        return {"choice": choice, "score": score, "diag": {**base_diag, "stopReason": "observe_only"}, "chosenCand": None, "chosenSpec": None, "bayZoneUsed": None, "blkFarUsed": None}
    if g_meta and g_meta.get("deferExtraSearch") and not active_bay:
        return {"choice": choice, "score": score, "diag": {**base_diag, "triggerReason": "deferred", "stopReason": "deferred"}, "chosenCand": None, "chosenSpec": None, "bayZoneUsed": None, "blkFarUsed": None}

    rollouts = tried = feasible = 0
    trials_log: List[Dict[str, Any]] = []
    m = env_base["m"]
    bay_clear = 0.36 + clamp(m["obsSpan"] - 0.48, 0.0, 0.10)
    req_exit = clamp(1.5 + 0.06 * max(x[2], 3.0) + 1.2 * signals["risk"]["A"] + 0.8 * (1.0 - signals["risk"]["C"]), 1.5, 4.5)

    def make_str_probe(side: str, lane_ref: float):
        nonlocal rollouts, tried, feasible
        if rollouts >= MAX_BUDGET:
            return None
        pol = make_policy_fn(k0, [lane_ref] * M, [1.0] * M, [0.55, 0.65, 0.78, 0.83, 1.0, 1.0, 1.4, 0.0, 0.26], rg, p["v_cruise"])
        if side == "left" and (q.get("guidanceBay") or {}).get("enteredBay"):
            set_exit_fn(pol, env_base, start)
        tr = rollout_fn(initial, {**env_base, "pol": pol, "brake": False, "pass": side, "entrySpeed": p["v_cruise"], "laneSpeed": p["v_cruise"]}, False)
        tr["branchId"] = "LEFT" if side == "left" else "MIDDLE"
        rollouts += 1
        tried += 1
        fan_samples.append(tr)
        if tr["valid"]:
            feasible += 1
            tr["utility"] = value(tr)
        trials_log.append({"label": "handover_" + side, "kind": side, "valid": tr["valid"], "rejectReason": tr.get("rejectReason", ""), "minGap": round(tr.get("minGap", 0.0), 3), "curb": round(tr.get("curb", 0.0), 3)})
        return tr

    def eval_bay_spec(sp, label, bay_zone, require_pass=True):
        nonlocal rollouts, tried, feasible
        if rollouts >= MAX_BUDGET:
            return None
        pol = make_policy_fn(k0, [sp["returnL"]] * M, [1.0] * M, [0.15, 0.58, 0.78, 1.05, 1.45, 1.45, 2.8, 0.0, 0.20], rg, p["v_cruise"])
        pol.update({
            "gates": [
                {"L": sp["entryL"], "transFrom": sp["a"], "transWidth": sp["w1"]},
                {"L": sp["destL"], "far": sp["blkFar"], "transFrom": sp["b"], "transWidth": sp["w2"]},
                {"L": sp["returnL"]},
            ],
            "passSpeed": sp["speed"], "crawl": True, "offset": 0.0, "bayBypass": dict(sp),
        })
        tr = rollout_fn(initial, {**env_base, "pol": pol, "brake": False, "pass": "bay", "bayWindow": bay_zone, "entrySpeed": sp["speed"], "laneSpeed": p["v_cruise"]}, False)
        tr["branchId"] = "BAY_BYPASS"
        rollouts += 1
        tried += 1
        fan_samples.append(tr)
        an = analyze_bay_trajectory(tr, bay_zone, sp["blkFar"], req_exit, require_pass)
        if an["bayValid"]:
            feasible += 1
            tr["utility"] = value(tr)
        elif not tr["valid"]:
            decision["reject"] = tr["rejectReason"]
        trials_log.append({
            "label": label, "kind": "bay", "speed": round(sp["speed"], 2), "destL": round(sp["destL"], 2),
            "returnL": round(sp["returnL"], 2), "a": round(sp["a"], 1), "b": round(sp["b"], 1),
            "valid": an["bayValid"], "rejectReason": an["bayReject"],
            "minGap": an["minGap"], "curb": an["curb"], "peakAy": an["peakAy"], "exitMargin": an["exitMargin"],
        })
        return {"tr": tr, "an": an, "sp": sp}

    # Branch 1: Continuing active bay bypass
    if mode_act == "bay_continue":
        gb = q["guidanceBay"]
        bay_zone, blk_far = gb["bayZone"], gb["blkFar"]
        gb["enteredBay"] = gb.get("enteredBay") or in_bay
        clear_bay = b_now["lo"] >= AD_RIGHT_TURN_DIV_L + 0.08
        heading_out = x[4] >= -0.04 or b_now["lo"] >= AD_RIGHT_TURN_DIV_L + 0.25
        clr_before = (not gb["enteredBay"]) and clear_bay and (not scene["straightBlocked"])
        clr_after = gb["enteredBay"] and clear_bay and heading_out and (start - R_REAR >= blk_far - 0.3)
        if clr_before or clr_after:
            target_l = (gb.get("spec") or {}).get("returnL", scene["primaryReturnL"] if scene["primaryReturnL"] is not None else 0.0)
            want_left = target_l > AD_LANE_DIV_L
            spec_b = (gb.get("spec") or {}).get("b", blk_far)
            spec_w2 = (gb.get("spec") or {}).get("w2", 7.0)
            aligned_ho = clr_before or ((x[1] >= 1.15 or start >= spec_b + spec_w2 * 0.72) if want_left else (x[1] >= -0.40 and abs(x[4]) <= 0.16))
            if aligned_ho:
                h_side = "left" if want_left else "middle"
                h_ref = (2.35 + 0.15 * smooth_range(x[1], 1.95, 2.3)) if want_left else 0.0
                h_cand = make_str_probe(h_side, h_ref)
                if h_cand and h_cand["valid"] and h_cand["minGap"] >= m["hard"] + 0.14 and h_cand["curb"] >= m["hard"] + 0.10:
                    q["guidanceBay"] = None
                    q["guidancePass"] = bool(clr_after and want_left)
                    h_cand["laneTerms"].update({"route": 0.0, "switchCost": 0.0, "commitment": 0.0})
                    return {
                        "choice": h_cand, "score": h_cand["utility"], "chosenCand": h_cand, "chosenSpec": None,
                        "bayZoneUsed": bay_zone, "blkFarUsed": blk_far,
                        "diag": {
                            **base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible,
                            "adopted": False, "adoptedKind": "handover", "stopReason": "handover", "trials": trials_log,
                            "bayMetrics": {"inBayNow": in_bay, "enterTail": gb.get("firstEnterTail"), "exitNose": gb.get("lastExitNose"), "exitMargin": gb.get("lastExitMargin"), "reqExitMargin": round(req_exit, 2), "maxIntrusion": gb.get("maxIntrusion", 0.0), "bayDuration": round((q.get("guidanceState") or {}).get("bayDur", 0.0), 2), "minGap": round(h_cand["minGap"], 3), "curb": round(h_cand["curb"], 3), "peakAy": round(h_cand["peak"], 3)},
                        },
                    }

        prev_sp = gb.get("spec")
        best_bay = None
        stop_reason = "no_feasible"
        ref_prog = max(12.0, 5.0 * min(p["v_cruise"], 5.5))

        def try_rec(obj, is_warm=False):
            nonlocal best_bay
            if not obj or not obj["an"]["bayValid"]:
                return
            ev = evaluate_guidance_candidate(obj["tr"], obj["an"], obj["sp"], signals, env_base, p, prev_sp, ref_prog)
            if not best_bay or is_better_guidance_cand(ev, best_bay["ev"], is_warm, best_bay["isWarm"]):
                best_bay = {**obj, "ev": ev, "isWarm": is_warm}

        if prev_sp:
            ret_open = bool(scene["afterFree"]) and interval_contains(scene["afterFree"], prev_sp["returnL"], 0.02)
            w_obj = eval_bay_spec(prev_sp, "warm", bay_zone, start < blk_far - 1.0)
            if w_obj and w_obj["an"]["bayValid"] and ret_open:
                try_rec(w_obj, True)
                if not env_changed and best_bay and best_bay["ev"]["inBand"]:
                    stop_reason = "warm_band"

        if stop_reason != "warm_band" and rollouts < MAX_BUDGET:
            blk = scene["primaryBlock"] or {"near": blk_far - 4.8, "far": blk_far, "bayFree": [[AD_ROAD_L_MIN + H_WID + m["hard"], AD_RIGHT_TURN_DIV_L + H_WID + m["hard"]]]}
            bf = blk["bayFree"] if blk.get("bayFree") else [[AD_ROAD_L_MIN + H_WID + m["hard"], AD_RIGHT_TURN_DIV_L + H_WID + m["hard"]]]
            bay_lo, bay_hi = bf[0][0], bf[-1][1]
            dest_sh = clamp(bay_hi - (bay_clear + 0.14 * signals["risk"]["A"]), bay_lo + 0.40, -1.28)
            dest_md = clamp(dest_sh - 0.35, bay_lo + 0.25, -1.35)
            a_base = prev_sp["a"] if prev_sp else max(bay_zone["start"] + R_REAR + 0.35, min(start, blk["near"] - P_FRONT - 6.0))
            b_lim = min(bay_zone["solidStart"] - 10.0, scene["nextBayObsNear"] - 10.0)
            b_early = clamp(blk["far"] - 2.8, max(a_base + 5.5, blk["near"] - 1.5), b_lim)
            b_mid = clamp(blk["far"] - 0.6, b_early, b_lim)
            ret_list = scene["returnTargets"] if scene["returnTargets"] else ([prev_sp["returnL"]] if prev_sp else [AD_LANE_WIDTH, 0.0])
            hi_risk = signals["risk"]["A"] > 0.48 or signals["responsibility"]["A"] > 0.55 or signals["risk"]["C"] < 0.55
            speeds = (3.2, 4.0, 2.5) if hi_risk else (4.0, 5.0, 3.0)
            queue = []
            for rl in ret_list:
                w2_u = 7.0 if rl > AD_LANE_DIV_L else 5.8
                for sv in speeds:
                    su = min(p["v_cruise"], sv)
                    queue.append(("adapt_s", {"entryL": prev_sp["entryL"] if prev_sp else 0.0, "destL": dest_sh, "returnL": rl, "a": a_base, "w1": prev_sp["w1"] if prev_sp else 6.0, "b": b_early, "w2": w2_u, "blkFar": blk["far"], "speed": su}))
                    if abs(b_mid - b_early) > 0.8:
                        queue.append(("adapt_b", {"entryL": prev_sp["entryL"] if prev_sp else 0.0, "destL": dest_sh, "returnL": rl, "a": a_base, "w1": prev_sp["w1"] if prev_sp else 6.0, "b": b_mid, "w2": w2_u, "blkFar": blk["far"], "speed": su}))
                    if abs(dest_md - dest_sh) > 0.15:
                        queue.append(("adapt_d", {"entryL": prev_sp["entryL"] if prev_sp else 0.0, "destL": dest_md, "returnL": rl, "a": a_base, "w1": prev_sp["w1"] if prev_sp else 6.0, "b": b_early, "w2": w2_u, "blkFar": blk["far"], "speed": su}))
            exit_bud = min(2, len(scene["returnTargets"]) or 2)
            for lbl, sp in queue:
                if rollouts >= MAX_BUDGET - (0 if best_bay else exit_bud):
                    break
                if prev_sp and abs(sp["destL"] - prev_sp["destL"]) < 0.05 and abs(sp["returnL"] - prev_sp["returnL"]) < 0.05 and abs(sp["b"] - prev_sp["b"]) < 0.4 and abs(sp["speed"] - prev_sp["speed"]) < 0.25:
                    continue
                try_rec(eval_bay_spec(sp, lbl, bay_zone, start < blk["far"] - 1.0), False)
                if best_bay and best_bay["ev"]["inBand"]:
                    stop_reason = "in_band"
                    break
            if stop_reason != "in_band":
                stop_reason = "budget_exhausted" if rollouts >= MAX_BUDGET else ("feasible" if best_bay else "no_feasible")

        if best_bay:
            best_bay["tr"]["laneTerms"].update({"route": 0.0, "switchCost": 0.0, "commitment": 0.0})
            if best_bay["an"]["enterTail"] is not None and gb.get("firstEnterTail") is None:
                gb["firstEnterTail"] = best_bay["an"]["enterTail"]
            if best_bay["an"]["exitNose"] is not None:
                gb["lastExitNose"] = best_bay["an"]["exitNose"]
            if best_bay["an"]["exitMargin"] is not None:
                gb["lastExitMargin"] = best_bay["an"]["exitMargin"]
            gb["maxIntrusion"] = max(gb.get("maxIntrusion", 0.0), best_bay["an"].get("maxIntrusion", 0.0))
            return {
                "choice": best_bay["tr"], "score": best_bay["tr"]["utility"],
                "chosenCand": best_bay["tr"], "chosenSpec": best_bay["sp"],
                "bayZoneUsed": bay_zone, "blkFarUsed": best_bay["sp"]["blkFar"],
                "diag": {
                    **base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible,
                    "adopted": True, "adoptedKind": "bay", "stopReason": stop_reason,
                    "selectedDeviations": best_bay["ev"], "trials": trials_log,
                    "bayMetrics": {"inBayNow": in_bay, **best_bay["an"]},
                },
            }

        best_exit = None
        for rl in (scene["returnTargets"] or [0.0, AD_LANE_WIDTH]):
            if rollouts >= MAX_BUDGET:
                break
            if not in_bay:
                ex = make_str_probe("left" if rl > AD_LANE_DIV_L else "middle", rl)
                if ex and ex["valid"] and (not best_exit or ex["utility"] > best_exit["utility"]):
                    best_exit = ex
            else:
                ex_sp = {"entryL": clamp(x[1], -2.8, 0.0), "destL": clamp(x[1], -2.8, -1.25), "returnL": rl, "a": start, "w1": 4.0, "b": start, "w2": 5.5, "blkFar": start, "speed": min(p["v_cruise"], max(2.2, min(x[2], 3.5)))}
                ex_o = eval_bay_spec(ex_sp, "emerg_exit", bay_zone, False)
                if ex_o and ex_o["an"]["bayValid"] and (not best_exit or ex_o["tr"]["utility"] > best_exit["utility"]):
                    best_exit = ex_o["tr"]
        if best_exit:
            if best_exit["env"].get("pass") != "bay":
                q["guidanceBay"] = None
            best_exit["laneTerms"].update({"route": 0.0, "switchCost": 0.0, "commitment": 0.0})
            return {
                "choice": best_exit, "score": best_exit["utility"],
                "chosenCand": best_exit, "chosenSpec": (best_exit["env"].get("pol") or {}).get("bayBypass"),
                "bayZoneUsed": bay_zone, "blkFarUsed": blk_far,
                "diag": {**base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible, "adopted": True, "adoptedKind": "exit", "stopReason": "withdrawn", "trials": trials_log},
            }
        if not in_bay:
            q["guidanceBay"] = None
        return {"choice": None, "score": -float("inf"), "chosenCand": None, "chosenSpec": None, "bayZoneUsed": bay_zone, "blkFarUsed": blk_far, "diag": {**base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible, "adopted": False, "stopReason": "no_feasible", "trials": trials_log}}

    # Branch 2: Straight-only off-center pass
    if mode_act == "offcenter" and scene["primaryBlock"] and scene["primaryBlock"]["straightFree"]:
        blk = scene["primaryBlock"]
        widest = max(blk["straightFree"], key=lambda iv: iv[1] - iv[0])
        pass_l = 0.5 * (widest[0] + widest[1])
        ret_l = scene["primaryReturnL"] if scene["primaryReturnL"] is not None else (AD_LANE_WIDTH if pass_l > AD_LANE_DIV_L else 0.0)
        a_off = max(start, blk["near"] - P_FRONT - 9.0)
        b_off = blk["far"] - 1.5
        best_off = None
        speeds = [min(p["v_cruise"], v) for v in ((3.2, 4.2, 2.4) if signals["risk"]["A"] > 0.45 else (4.5, 3.5, 2.5))]
        for sv in speeds:
            if rollouts >= MAX_BUDGET:
                break
            pol = make_policy_fn(k0, [ret_l] * M, [1.0] * M, [0.15, 0.58, 0.78, 1.05, 1.45, 1.45, 2.8, 0.0, 0.20], rg, p["v_cruise"])
            pol.update({"gates": [{"L": clamp(x[1], 0.0, 2.5), "transFrom": a_off, "transWidth": 5.5}, {"L": pass_l, "far": blk["far"], "transFrom": b_off, "transWidth": 6.0}, {"L": ret_l}], "passSpeed": sv, "crawl": True, "offset": 0.0})
            side = "left" if ret_l > AD_LANE_DIV_L else "middle"
            tr = rollout_fn(initial, {**env_base, "pol": pol, "brake": False, "pass": side, "entrySpeed": sv, "laneSpeed": p["v_cruise"]}, False)
            tr["branchId"] = "GUIDANCE_STR"
            rollouts += 1
            tried += 1
            fan_samples.append(tr)
            trials_log.append({"label": "offcenter", "kind": "straight", "speed": round(sv, 2), "passL": round(pass_l, 2), "valid": tr["valid"], "rejectReason": tr.get("rejectReason", ""), "minGap": round(tr.get("minGap", 0.0), 3), "curb": round(tr.get("curb", 0.0), 3)})
            if tr["valid"]:
                feasible += 1
                tr["utility"] = value(tr)
                ev = evaluate_guidance_candidate(tr, None, {"destL": pass_l, "returnL": ret_l, "b": b_off, "speed": sv}, signals, env_base, p, None, 25.0)
                if not best_off or is_better_guidance_cand(ev, best_off["ev"], False, False):
                    best_off = {"tr": tr, "ev": ev}
                if best_off["ev"]["inBand"]:
                    break
        if best_off:
            best_off["tr"]["laneTerms"].update({"route": 0.0, "switchCost": 0.0, "commitment": 0.0})
            return {"choice": best_off["tr"], "score": best_off["tr"]["utility"], "chosenCand": best_off["tr"], "chosenSpec": None, "bayZoneUsed": None, "blkFarUsed": blk["far"], "diag": {**base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible, "adopted": True, "adoptedKind": "offcenter", "stopReason": "in_band" if best_off["ev"]["inBand"] else "feasible", "selectedDeviations": best_off["ev"], "trials": trials_log}}
        mode_act = "advance_wait"

    # Branch 3: Conditional temporary bay-use entry
    if mode_act == "bay_bypass" and bay_allowed and scene["bayZone"] and scene["entryReachable"] and scene["primaryBlock"] and scene["primaryBlock"]["bayFree"] and scene["returnTargets"]:
        blk = scene["primaryBlock"]
        bay_zone = scene["bayZone"]
        bay_lo, bay_hi = blk["bayFree"][0][0], blk["bayFree"][-1][1]
        dest_sh = clamp(bay_hi - (bay_clear + 0.14 * signals["risk"]["A"]), bay_lo + 0.40, -1.28)
        dest_md = clamp(dest_sh - 0.35, bay_lo + 0.25, -1.35)
        a_min = max(bay_zone["start"] + R_REAR + 0.35, start - 0.5)
        a_max = max(a_min, blk["near"] - P_FRONT - 5.5)
        a_list = [a_min]
        if a_max - a_min >= 1.8:
            a_list.append(min(a_max, a_min + 2.5))
        b_lim = min(bay_zone["solidStart"] - 10.0, scene["nextBayObsNear"] - 10.0)
        b_early = clamp(blk["far"] - 2.8, max(a_min + 6.0, blk["near"] - 1.5), b_lim)
        b_late = clamp(blk["far"] - 0.4, b_early, b_lim)
        entry_l = clamp(x[1], -0.20, 0.35)
        w1_u = clamp((blk["near"] - P_FRONT - a_min) * 0.60, 4.8, 6.8)

        last_edge = -float("inf")
        for o in env_base["obs"]:
            far = o["s"] + o["aabbS"]
            if far >= blk["near"] or far < a_min or o["l"] - o["aabbL"] > AD_RIGHT_TURN_DIV_L:
                continue
            last_edge = max(last_edge, far)
        late = clamp(last_edge + R_REAR - 0.8 * w1_u, a_min, a_max)
        if late > a_list[-1] + 0.2:
            a_list.insert(0, late)

        hi_caut = signals["risk"]["A"] > 0.45 or signals["responsibility"]["A"] > 0.50 or signals["risk"]["C"] < 0.55 or scene["peerInTargetChannel"]
        spd_lad = (3.2, 4.0, 2.5) if hi_caut else ((4.2, 5.0, 3.2) if signals["efficiency"]["A"] > 0.35 else (4.0, 3.2, 5.0))
        queue = []
        for rl in scene["returnTargets"][:2]:
            w2_u = 7.0 if rl > AD_LANE_DIV_L else 5.8
            for sv in spd_lad:
                su = min(p["v_cruise"], sv)
                for av in a_list:
                    queue.append(("bay_shallow", {"entryL": entry_l, "destL": dest_sh, "returnL": rl, "a": av, "w1": w1_u, "b": b_early, "w2": w2_u, "blkFar": blk["far"], "speed": su}))
                    if abs(b_late - b_early) > 0.9:
                        queue.append(("bay_late_b", {"entryL": entry_l, "destL": dest_sh, "returnL": rl, "a": av, "w1": w1_u, "b": b_late, "w2": w2_u, "blkFar": blk["far"], "speed": su}))
            if abs(dest_md - dest_sh) > 0.14:
                for sv in spd_lad[:2]:
                    su = min(p["v_cruise"], sv)
                    queue.append(("bay_med", {"entryL": entry_l, "destL": dest_md, "returnL": rl, "a": a_list[0], "w1": w1_u, "b": b_early, "w2": w2_u, "blkFar": blk["far"], "speed": su}))
                    if abs(b_late - b_early) > 0.9:
                        queue.append(("bay_med_b", {"entryL": entry_l, "destL": dest_md, "returnL": rl, "a": a_list[0], "w1": w1_u, "b": b_late, "w2": w2_u, "blkFar": blk["far"], "speed": su}))

        best_bay = None
        stop_reason = "no_feasible"
        ref_prog = max(12.0, 5.0 * min(p["v_cruise"], 5.5))
        cap = (MAX_BUDGET - 1) if (not in_bay and blk["near"] - P_FRONT - start > 8.5) else MAX_BUDGET
        for lbl, sp in queue:
            if rollouts >= cap:
                break
            obj = eval_bay_spec(sp, lbl, bay_zone, True)
            if obj and obj["an"]["bayValid"]:
                ev = evaluate_guidance_candidate(obj["tr"], obj["an"], sp, signals, env_base, p, None, ref_prog)
                if not best_bay or is_better_guidance_cand(ev, best_bay["ev"], False, False):
                    best_bay = {**obj, "ev": ev}
                if best_bay["ev"]["inBand"]:
                    stop_reason = "in_band"
                    break
        if stop_reason != "in_band":
            stop_reason = "budget_exhausted" if rollouts >= MAX_BUDGET else ("feasible" if best_bay else "no_feasible")
        if best_bay:
            best_bay["tr"]["laneTerms"].update({"route": 0.0, "switchCost": 0.0, "commitment": 0.0})
            return {
                "choice": best_bay["tr"], "score": best_bay["tr"]["utility"],
                "chosenCand": best_bay["tr"], "chosenSpec": best_bay["sp"],
                "bayZoneUsed": bay_zone, "blkFarUsed": blk["far"],
                "diag": {**base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible, "adopted": True, "adoptedKind": "bay", "stopReason": stop_reason, "selectedDeviations": best_bay["ev"], "trials": trials_log, "bayMetrics": {"inBayNow": in_bay, **best_bay["an"]}},
            }
        mode_act = "advance_wait"

    # Branch 4: Certified Advance-to-Wait along original straight lane
    if mode_act == "advance_wait" and scene["primaryBlock"] and not in_bay and b_now["lo"] >= AD_RIGHT_TURN_DIV_L + 0.02 and rollouts < MAX_BUDGET:
        blk = scene["primaryBlock"]
        wait_m = clamp(5.8 + 1.8 * signals["risk"]["A"] + 0.8 * (1.0 - signals["risk"]["C"]), 5.5, 9.2)
        stop_s = blk["near"] - P_FRONT - wait_m
        cur_brk = x[2] * x[2] / 5.0 + x[2] * 0.35
        min_rm = max(0.8, cur_brk + 0.25) if x[2] > 0.35 else max(2.6, cur_brk + 1.2)
        if stop_s - start >= min_rm:
            cur_lane_l = AD_LANE_WIDTH if x[1] >= AD_LANE_DIV_L else 0.0
            wait_pass = "left" if cur_lane_l > AD_LANE_DIV_L else None
            v_base = clamp(3.4 - 0.9 * signals["risk"]["A"] - 0.5 * (1.0 - signals["risk"]["C"]), 1.8, min(p["v_cruise"], 3.6))
            try_sp = [v_base]
            v2 = max(1.6, v_base - 0.9)
            if abs(v2 - v_base) > 0.3:
                try_sp.append(v2)
            for v_app in try_sp:
                if rollouts >= MAX_BUDGET:
                    break
                pol = make_policy_fn(k0, [cur_lane_l] * M, [1.0] * M, [0.55, 0.65, 0.78, 0.83, 1.0, 1.0, 1.4, 0.0, 0.26], rg, p["v_cruise"])
                pol["stopLine"] = {"laneL": cur_lane_l, "stopS": stop_s, "approachSpeed": v_app, "decel": 1.65}
                cert_stop = {"minStopS": max(start + 0.5, stop_s - 4.0), "maxS": min(blk["near"] - P_FRONT - 3.5, stop_s + 1.2)}
                tr = rollout_fn(initial, {**env_base, "pol": pol, "brake": False, "pass": wait_pass, "certifiedStop": cert_stop, "entrySpeed": v_app, "laneSpeed": v_app}, False)
                tr["branchId"] = "ADVANCE_WAIT"
                rollouts += 1
                tried += 1
                fan_samples.append(tr)
                peak_v = 0.0
                brk_ok = True
                for st_x in tr["X"]:
                    peak_v = max(peak_v, st_x[2])
                    if blk["near"] - P_FRONT - st_x[0] < st_x[2] * st_x[2] / 5.0 + st_x[2] * 0.4 + 2.5:
                        brk_ok = False
                        break
                wait_ok = bool(tr["valid"] and brk_ok and tr["X"][-1][2] <= 0.08 and tr["X"][-1][0] <= cert_stop["maxS"] and tr["minGap"] >= m["hard"] + 0.35)
                trials_log.append({"label": f"wait_{v_app:.1f}", "kind": "wait", "speed": round(v_app, 2), "stopS": round(stop_s, 1), "valid": wait_ok, "rejectReason": "" if wait_ok else (tr.get("rejectReason") or ("STOP_CHECK" if brk_ok else "BRAKE_RESERVE")), "minGap": round(tr.get("minGap", 0.0), 3), "curb": round(tr.get("curb", 0.0), 3)})
                if wait_ok:
                    feasible += 1
                    tr["utility"] = value(tr)
                    tr["laneTerms"].update({"route": 0.0, "switchCost": 0.0, "commitment": 0.0})
                    return {
                        "choice": tr, "score": tr["utility"], "chosenCand": tr, "chosenSpec": None,
                        "bayZoneUsed": None, "blkFarUsed": None,
                        "diag": {
                            **base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible,
                            "adopted": True, "adoptedKind": "wait", "stopReason": "in_band", "trials": trials_log,
                            "waitMetrics": {"stopS": round(tr["X"][-1][0], 2), "distToObs": round(blk["near"] - P_FRONT - tr["X"][-1][0], 2), "peakV": round(peak_v, 2), "minGap": round(tr["minGap"], 3)},
                        },
                    }

    return {"choice": choice, "score": score, "chosenCand": None, "chosenSpec": None, "bayZoneUsed": None, "blkFarUsed": None, "diag": {**base_diag, "rollouts": rollouts, "tried": tried, "feasible": feasible, "adopted": False, "stopReason": "budget_exhausted" if rollouts >= MAX_BUDGET else "no_feasible", "trials": trials_log}}
