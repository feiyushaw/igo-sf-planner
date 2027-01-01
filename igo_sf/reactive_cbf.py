"""Single-loop reactive Chapter-6 Dual-CBF Nested Saturation Forwarding baseline (`satfwd_cbf`)."""

import math
from typing import Any, Dict, List, Sequence, Tuple

from .geometry import prep_world_obs
from .prng import clamp, sat, sat_c2, wrap_angle
from .road import RoadRefCache, eval_road_kappa
from .specs import (
    AD_ROAD_L_MAX,
    AD_ROAD_L_MIN,
    DEFAULT_OBS_SAFE_MARGIN,
    SAMPLE_SPEC,
    curvature_limit,
)


def smooth_bump(s: float, s_start: float, s_end: float, lead: float, trail: float) -> float:
    if s <= s_start - lead or s >= s_end + trail:
        return 0.0
    if s_start <= s <= s_end:
        return 1.0
    if s < s_start:
        u = (s - (s_start - lead)) / lead
        return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
    u = 1.0 - (s - s_end) / trail
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def eval_raw_avoidance_l(
    s: float, obs_list: Sequence[Dict[str, Any]], p: Dict[str, Any], margin: float = DEFAULT_OBS_SAFE_MARGIN
) -> float:
    if not obs_list:
        return 0.0
    ego_hw = SAMPLE_SPEC.half_wid
    ego_hl = SAMPLE_SPEC.half_len
    v_nom = max(8.0, float(p.get("v_cruise", 10.0)))
    d_lead = max(24.0, 2.5 * v_nom)
    d_trail = max(16.0, 1.8 * v_nom)
    best_pos = 0.0
    best_neg = 0.0
    for obs in obs_list:
        yaw = math.radians(obs["yawDeg"])
        half_s = 0.5 * (obs["len"] * abs(math.cos(yaw)) + obs["wid"] * abs(math.sin(yaw)))
        half_l = 0.5 * (obs["len"] * abs(math.sin(yaw)) + obs["wid"] * abs(math.cos(yaw)))
        req_clear = half_l + ego_hw + margin
        if abs(obs["l"]) >= req_clear:
            continue
        w = smooth_bump(s, obs["s"] - half_s - ego_hl - 14.0, obs["s"] + half_s + ego_hl + 2.5, d_lead, d_trail)
        if w <= 1e-6:
            continue
        l_left = obs["l"] + req_clear
        l_right = obs["l"] - req_clear
        left_ok = l_left <= AD_ROAD_L_MAX - ego_hw - 0.1
        right_ok = l_right >= AD_ROAD_L_MIN + ego_hw + 0.1
        if left_ok and right_ok:
            target_l = l_right if (abs(l_right) + 0.45 < abs(l_left)) else l_left
        elif left_ok:
            target_l = l_left
        elif right_ok:
            target_l = l_right
        else:
            target_l = AD_ROAD_L_MAX - ego_hw
        shift = w * target_l
        if shift > best_pos:
            best_pos = shift
        if shift < best_neg:
            best_neg = shift
    return best_pos if abs(best_pos) >= abs(best_neg) else best_neg


def compute_ad_avoidance_ref(
    s: float, obs_list: Sequence[Dict[str, Any]], p: Dict[str, Any], margin: float = DEFAULT_OBS_SAFE_MARGIN
) -> Tuple[float, float]:
    if not obs_list:
        return 0.0, 0.0
    h = 0.5
    lm = eval_raw_avoidance_l(s - h, obs_list, p, margin)
    l0 = eval_raw_avoidance_l(s, obs_list, p, margin)
    lp = eval_raw_avoidance_l(s + h, obs_list, p, margin)
    return l0, math.atan((lp - lm) / (2.0 * h))


def eval_ad_collision_risk(
    obs_state4: Sequence[float],
    obs_list: Sequence[Dict[str, Any]],
    p: Dict[str, Any],
    margin: float = DEFAULT_OBS_SAFE_MARGIN,
) -> Dict[str, Any]:
    k_lim = curvature_limit(p)
    s_rear, l_rear, psi, kap = obs_state4
    v = max(5.0, float(p.get("v_cruise", 10.0)))
    k_cbf = float(p.get("cbf_gain", 1.2))
    if k_cbf <= 1e-4:
        return {
            "urgency": 0.0, "penUrg": 0.0, "ttc": float("inf"), "hMin": float("inf"),
            "uCbf": 0.0, "lTargetOverride": None, "dir": 0, "curbActive": False,
        }
    ego_hw = SAMPLE_SPEC.half_wid
    s_front = s_rear + SAMPLE_SPEC.front_reach
    l_front = l_rear + SAMPLE_SPEC.front_reach * math.sin(psi)
    e_max = float(p.get("eps", 0.18))
    max_urgency = 0.0
    max_pen_urg = 0.0
    min_ttc = float("inf")
    min_h = float("inf")
    urgent_target_l = None
    best_dir = 0
    u_obs_cbf = 0.0

    for obs in obs_list:
        yaw = math.radians(obs["yawDeg"])
        half_s = 0.5 * (obs["len"] * abs(math.cos(yaw)) + obs["wid"] * abs(math.sin(yaw)))
        half_l = 0.5 * (obs["len"] * abs(math.sin(yaw)) + obs["wid"] * abs(math.cos(yaw)))
        if s_rear > obs["s"] + half_s + 0.8:
            continue
        ds_front = (obs["s"] - half_s) - s_front
        ttc = max(0.08, ds_front / v)
        if ttc > 2.35:
            continue
        req_clear = half_l + ego_hw + margin
        l_left = obs["l"] + req_clear
        l_right = obs["l"] - req_clear
        left_ok = l_left <= AD_ROAD_L_MAX - ego_hw - 0.05
        right_ok = l_right >= AD_ROAD_L_MIN + ego_hw + 0.05
        if left_ok and right_ok:
            target_l = l_right if (abs(l_right) + 0.45 < abs(l_left)) else l_left
        elif left_ok:
            target_l = l_left
        elif right_ok:
            target_l = l_right
        else:
            target_l = AD_ROAD_L_MAX - ego_hw
        direction = 1 if target_l >= obs["l"] else -1
        t_arrive = max(0.0, min(1.4, ds_front / v))
        kap_eff = kap * 0.5
        l_pred_r = l_rear + v * math.sin(psi) * t_arrive + 0.5 * v * v * kap_eff * t_arrive * t_arrive
        l_pred_f = l_pred_r + SAMPLE_SPEC.front_reach * math.sin(psi + v * kap_eff * t_arrive)
        h_eff = (
            min(direction * (l_pred_r - obs["l"]), direction * (l_pred_f - obs["l"])) - req_clear
            if ds_front > 0.0
            else min(direction * (l_rear - obs["l"]), direction * (l_front - obs["l"])) - req_clear
        )
        if h_eff < min_h:
            min_h = h_eff
        pen = max(0.0, -h_eff)
        lat_def = max(0.0, direction * (target_l - l_rear) - 0.1)
        t_urg = clamp((2.25 - ttc) / 1.45, 0.0, 1.0)
        if pen <= 0.02 and lat_def <= 0.20:
            continue
        pen_urg = min(1.0, k_cbf * t_urg * min(1.4, pen / 0.7))
        urg = min(1.0, max(pen_urg, k_cbf * t_urg * (0.2 + 0.3 * min(1.0, lat_def / 1.8))))
        if urg > max_urgency:
            max_urgency = urg
            min_ttc = min(min_ttc, ttc)
            urgent_target_l = target_l
            best_dir = direction
        if pen_urg > max_pen_urg:
            max_pen_urg = pen_urg
        if pen > 0.04 and ds_front > -obs["len"] * 0.15 and direction * psi < 0.34:
            t_eff = max(0.28, t_arrive)
            kap_b = min(k_lim * 0.9, (2.4 * pen) / (v * v * t_eff * t_eff))
            k_err = kap_b - direction * kap
            if k_err > 0.0:
                u_obs_cbf += direction * sat(
                    k_cbf * (0.75 + 2.4 * t_urg) * k_err / max(0.16, t_eff * 0.36), 1.3 * e_max
                )

    u_curb_cbf = 0.0
    curb_active = False
    l_safe_max = AD_ROAD_L_MAX - ego_hw - 0.1
    l_safe_min = AD_ROAD_L_MIN + ego_hw + 0.1
    l_stop = l_rear + v * math.sin(psi) * 0.95 + 0.35 * v * v * kap * 0.9025
    if l_stop > l_safe_max and (psi > 0.02 or kap > 0.005):
        u_b = sat(k_cbf * 2.2 * (-min(k_lim, 0.04 + 0.065 * (l_stop - l_safe_max)) - kap), 1.35 * e_max)
        if u_b < 0.0:
            u_curb_cbf += (0.35 if max_pen_urg > 0.5 else 1.0) * u_b
            curb_active = True
    elif l_stop < l_safe_min and (psi < -0.02 or kap < -0.005):
        u_b = sat(k_cbf * 2.2 * (min(k_lim, 0.04 + 0.065 * (l_safe_min - l_stop)) - kap), 1.35 * e_max)
        if u_b > 0.0:
            u_curb_cbf += (0.35 if max_pen_urg > 0.5 else 1.0) * u_b
            curb_active = True

    return {
        "urgency": min(1.0, max_urgency),
        "penUrg": min(1.0, max_pen_urg),
        "ttc": min_ttc,
        "hMin": min_h,
        "uCbf": sat(u_obs_cbf + u_curb_cbf, 1.35 * e_max),
        "lTargetOverride": urgent_target_l,
        "dir": best_dir,
        "curbActive": curb_active,
    }


def eval_satfwd_cbf(
    obs_state: Sequence[float],
    obs_list: Sequence[Dict[str, Any]],
    p: Dict[str, Any],
    road_type: str,
    road: RoadRefCache,
    emg_stop_reserve: float,
    margin: float = DEFAULT_OBS_SAFE_MARGIN,
) -> Dict[str, Any]:
    s_obs, l, v_raw, a, epsi, kap = obs_state
    v = max(0.0, v_raw)
    j_brk = float(p.get("j_brk", 12.0))
    j_plus = float(p.get("j_max", 8.0))
    a_min = float(p.get("a_min", -8.5))
    eps = float(p.get("eps", 0.18))
    v_cruise = float(p.get("v_cruise", 10.0))
    ay_max = float(p.get("ay_max", 4.5))
    road_kappa = float(p.get("road_kappa", 0.0))

    road.ensure(road_type, road_kappa, s_obs)
    near_w = prep_world_obs(
        [o for o in obs_list if s_obs - 6.0 < o["s"] < s_obs + float(p.get("sight_dist", 50.0)) + 12.0],
        road,
    )
    kr = eval_road_kappa(s_obs, road_type, road_kappa)
    l_ref, psi_ref = compute_ad_avoidance_ref(s_obs, obs_list, p, margin)
    risk = eval_ad_collision_risk([s_obs, l, epsi, kap - kr], obs_list, p, margin)
    l_target = l_ref
    psi_target = 0.65 * psi_ref
    if risk["lTargetOverride"] is not None and risk["urgency"] > 0.05:
        if risk["dir"] > 0:
            l_target = max(l_target, risk["lTargetOverride"])
        else:
            l_target = min(l_target, risk["lTargetOverride"])
        psi_target *= 1.0 - min(1.0, risk["urgency"])

    road_blocked = any(s_obs + 2.0 < o["s"] < s_obs + 30.0 and abs(o["l"]) < 1.2 for o in near_w) and any(
        s_obs + 2.0 < o["s"] < s_obs + 30.0 and o["l"] > 1.5 for o in near_w
    )
    if road_blocked or v_cruise <= 0.05:
        v_des = 0.0
        j_cmd = (-j_brk if a > a_min + 0.02 else 0.0) if v > 0.04 else (min(j_plus, -a / 0.05) if a < -0.05 else 0.0)
        w_cmd = sat(-2.0 * (kap - kr) - 1.2 * epsi, eps) if v > 0.04 else 0.0
    else:
        k_ahead = max(abs(kr), abs(eval_road_kappa(s_obs + 14.0, road_type, road_kappa)))
        v_des = min(v_cruise, math.sqrt((0.85 * ay_max) / k_ahead)) if k_ahead > 1e-4 else v_cruise
        if risk["urgency"] > 0.35:
            v_des = min(v_des, v_cruise * (1.0 - 0.55 * risk["urgency"]))
        a_des = clamp(1.3 * (v_des - v), a_min, 2.2)
        j_cmd = clamp(3.0 * (a_des - a), -j_brk, j_plus)
        vn = max(4.0, v)
        e_l = l - l_target
        e_psi = wrap_angle(epsi - psi_target)
        e_kap = kap - kr
        b0 = float(p.get("beta", 0.45))
        urg = risk["urgency"]
        pen_urg = risk["penUrg"]
        active_urg = max(urg, 0.75) if risk["curbActive"] else urg
        lam = float(p.get("lam", 1.25)) * (1.0 + 0.90 * active_urg)
        b_eff = b0 + (0.94 - b0) * min(1.0, max(pen_urg * 1.15, 0.85 if risk["curbActive"] else 0.0))
        x1 = e_l / (vn * vn)
        x2 = e_psi / vn
        x3 = e_kap
        y1 = lam * lam * x1 + 2.0 * lam * x2 + x3
        y2 = lam * x2 + x3
        y3 = x3
        s1 = sat_c2(lam * y1, b_eff * b_eff * eps)
        s2 = sat_c2(lam * y2 + s1, b_eff * eps)
        w_cmd = -sat_c2(lam * y3 + s2 - risk["uCbf"], eps)

    return {
        "u": w_cmd,
        "jCmd": j_cmd,
        "tau": w_cmd,
        "y_obs": [l_target, v_des, emg_stop_reserve, 0.0],
        "satInfo": [
            {"name": "σ₃(κ̇限幅)", "arg": w_cmd, "lim": eps},
            {"name": "急刹 j_cmd", "arg": j_cmd, "lim": j_brk if j_cmd < 0 else j_plus},
            {"name": "CBF急打", "arg": risk["uCbf"], "lim": max(1e-3, eps)},
            {"name": "a_y=v²κ", "arg": v * v * kap, "lim": ay_max},
        ],
        "lRef": l_target,
        "vRef": v_des,
    }
