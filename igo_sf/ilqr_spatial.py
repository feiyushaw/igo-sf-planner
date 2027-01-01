"""Full Spatial-Domain (s-Domain) Dual-Loop 6D iLQR + AEB Arbitration (`ilqr_satfwd` & `ilqr_hardclip`)."""

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .geometry import exact_obb_sat_gap_world, prep_world_obs, soft_sat_gap_and_grad
from .plant import GL_C, GL_W
from .prng import clamp, loss_h, loss_h1, loss_h2, sat, sat_c2, wrap_angle
from .road import RoadRefCache, RoadSample, eval_road_kappa
from .specs import (
    AD_CURB_RESERVE,
    AD_ROAD_L_MAX,
    AD_ROAD_L_MIN,
    DEFAULT_OBS_SAFE_MARGIN,
    SAMPLE_SPEC,
    curvature_limit,
)


def eval_phi_delta(v0: float, a0: float, j: float, k0: float, w0: float, g: float, t: float) -> float:
    v2 = 0.5 * j
    k2 = 0.5 * g
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t
    return (
        v0 * k0 * t
        + (v0 * w0 + a0 * k0) * 0.5 * t2
        + (v0 * k2 + a0 * w0 + v2 * k0) * (t3 / 3.0)
        + (a0 * k2 + v2 * w0) * 0.25 * t4
        + v2 * k2 * 0.2 * t5
    )


def shoot_spatial_edge(
    z: Sequence[float],
    u: Sequence[float],
    r_i: RoadSample,
    r_n: RoadSample,
    h_hint: float,
    need_jac: bool = False,
) -> Dict[str, Any]:
    l0, e0, k0, v0, a0, w0 = z
    j, g = u[0], u[1]
    p0x = r_i.X + l0 * r_i.Nx
    p0y = r_i.Y + l0 * r_i.Ny
    phi0 = r_i.th + e0
    tx, ty, nx, ny = r_n.Tx, r_n.Ty, r_n.Nx, r_n.Ny

    t_max = 6.0
    if abs(j) < 1e-9:
        if a0 < -1e-9:
            t_max = min(t_max, -v0 / a0)
    else:
        disc = a0 * a0 - 2.0 * j * v0
        if disc >= 0.0:
            sd = math.sqrt(disc)
            r1 = (-a0 - sd) / j
            r2 = (-a0 + sd) / j
            if 1e-6 < r1 < t_max:
                t_max = r1
            if 1e-6 < r2 < t_max:
                t_max = r2
    if v0 <= 1e-4 and a0 <= 0.0 and j <= 0.0:
        return {"ok": False}

    def eval_f(h: float) -> Tuple[float, float, float, float, float, float]:
        sx = sy = phx = phy = 0.0
        for q in range(3):
            t = GL_C[q] * h
            bw = GL_W[q]
            vt = v0 + a0 * t + 0.5 * j * t * t
            at = a0 + j * t
            kt = k0 + w0 * t + 0.5 * g * t * t
            phi = phi0 + eval_phi_delta(v0, a0, j, k0, w0, g, t)
            cp = math.cos(phi)
            sp = math.sin(phi)
            fx = vt * cp
            fy = vt * sp
            sx += bw * fx
            sy += bw * fy
            phx += bw * (fx + t * (at * cp - vt * vt * kt * sp))
            phy += bw * (fy + t * (at * sp + vt * vt * kt * cp))
        px = p0x + h * sx
        py = p0y + h * sy
        return px, py, tx * (px - r_n.X) + ty * (py - r_n.Y), tx * phx + ty * phy, phx, phy

    if tx * (p0x - r_n.X) + ty * (p0y - r_n.Y) >= 0.0:
        return {"ok": False}
    lo = 0.0
    hi = min(t_max, max(0.02, (h_hint or 0.25) * 1.15))
    ev_hi = eval_f(hi)
    for _ in range(10):
        if ev_hi[2] >= 0.0 or hi >= t_max - 1e-6:
            break
        lo = hi
        hi = min(t_max, hi * 1.9)
        ev_hi = eval_f(hi)
    if ev_hi[2] < 0.0:
        return {"ok": False}

    h = 0.5 * (lo + hi)
    ev = eval_f(h)
    for _ in range(20):
        if abs(ev[2]) < 1e-6:
            break
        if ev[2] < 0.0:
            lo = h
        else:
            hi = h
        h_n = (h - ev[2] / ev[3]) if ev[3] > 1e-5 else 0.5 * (lo + hi)
        if not (lo < h_n < hi):
            h_n = 0.5 * (lo + hi)
        h = h_n
        ev = eval_f(h)
    if abs(ev[2]) > 1e-4 or ev[3] <= 1e-4:
        return {"ok": False}

    vn = v0 + a0 * h + 0.5 * j * h * h
    an = a0 + j * h
    kn = k0 + w0 * h + 0.5 * g * h * h
    wn = w0 + g * h
    phin = phi0 + eval_phi_delta(v0, a0, j, k0, w0, g, h)
    ln = nx * (ev[0] - r_n.X) + ny * (ev[1] - r_n.Y)
    en = wrap_angle(phin - r_n.th)
    if vn < -1e-5 or math.cos(en) <= 0.25 or (1.0 - r_n.k * ln) <= 0.22:
        return {"ok": False}
    z_next = [ln, en, kn, max(0.0, vn), an, wn]
    if not need_jac:
        return {"ok": True, "h": h, "zNext": z_next}

    d_px = [0.0] * 8
    d_py = [0.0] * 8
    d_px[0] = r_i.Nx
    d_py[0] = r_i.Ny

    def d_phi(t: float) -> List[float]:
        t2 = t * t
        t3 = t2 * t
        t4 = t3 * t
        t5 = t4 * t
        v2 = 0.5 * j
        k2 = 0.5 * g
        return [
            0.0,
            1.0,
            v0 * t + a0 * 0.5 * t2 + v2 * (t3 / 3.0),
            k0 * t + w0 * 0.5 * t2 + k2 * (t3 / 3.0),
            k0 * 0.5 * t2 + w0 * (t3 / 3.0) + k2 * 0.25 * t4,
            v0 * 0.5 * t2 + a0 * (t3 / 3.0) + v2 * 0.25 * t4,
            0.5 * (k0 * (t3 / 3.0) + w0 * 0.25 * t4 + k2 * 0.2 * t5),
            0.5 * (v0 * (t3 / 3.0) + a0 * 0.25 * t4 + v2 * 0.2 * t5),
        ]

    for q in range(3):
        t = GL_C[q] * h
        wt = GL_W[q] * h
        vt = v0 + a0 * t + 0.5 * j * t * t
        phi = phi0 + eval_phi_delta(v0, a0, j, k0, w0, g, t)
        cp = math.cos(phi)
        sp = math.sin(phi)
        dpq = d_phi(t)
        for c in range(8):
            dv = 1.0 if c == 3 else (t if c == 4 else (0.5 * t * t if c == 6 else 0.0))
            d_px[c] += wt * (dv * cp - vt * sp * dpq[c])
            d_py[c] += wt * (dv * sp + vt * cp * dpq[c])

    dpe = d_phi(h)
    A = [0.0] * 36
    B = [0.0] * 12
    inv_df = 1.0 / ev[3]
    for c in range(8):
        dh = -(tx * d_px[c] + ty * d_py[c]) * inv_df
        dln = nx * (d_px[c] + ev[4] * dh) + ny * (d_py[c] + ev[5] * dh)
        den = dpe[c] + vn * kn * dh
        dkn = (1.0 if c == 2 else (h if c == 5 else (0.5 * h * h if c == 7 else 0.0))) + wn * dh
        dvn = (1.0 if c == 3 else (h if c == 4 else (0.5 * h * h if c == 6 else 0.0))) + an * dh
        dan = (1.0 if c == 4 else (h if c == 6 else 0.0)) + j * dh
        dwn = (1.0 if c == 5 else (h if c == 7 else 0.0)) + g * dh
        if c < 6:
            A[c] = dln
            A[6 + c] = den
            A[12 + c] = dkn
            A[18 + c] = dvn
            A[24 + c] = dan
            A[30 + c] = dwn
        else:
            uc = c - 6
            B[uc] = dln
            B[2 + uc] = den
            B[4 + uc] = dkn
            B[6 + uc] = dvn
            B[8 + uc] = dan
            B[10 + uc] = dwn
    return {"ok": True, "h": h, "zNext": z_next, "A": A, "B": B}


def eval_emergency_stop_profile(
    x0: Sequence[float],
    near_obs: Sequence[Dict[str, Any]],
    p: Dict[str, Any],
    road_type: str,
    road: RoadRefCache,
    margin: float = DEFAULT_OBS_SAFE_MARGIN,
) -> Dict[str, Any]:
    s0, l0, v0, a0, e0, k0 = x0
    B_lim = abs(float(p.get("a_min", -8.5)))
    J_lim = float(p.get("j_brk", 12.0))
    a_eff = clamp(a0, -B_lim, 3.0)
    tr = max(0.0, (a_eff + B_lim) / J_lim)
    disc = max(0.0, a_eff * a_eff + 2.0 * J_lim * max(0.0, v0))
    tz = (2.0 * max(0.0, v0)) / (math.sqrt(disc) - a_eff + 1e-12) if a_eff < 0.0 else (a_eff + math.sqrt(disc)) / J_lim
    t1 = min(tr, tz)
    vr = max(0.0, v0 + a_eff * t1 - 0.5 * J_lim * t1 * t1)
    d_min = v0 * t1 + 0.5 * a_eff * t1 * t1 - (J_lim * t1 * t1 * t1) / 6.0 + ((vr * vr) / (2.0 * B_lim) if tz > tr else 0.0)

    dt = 0.04
    X: List[List[float]] = []
    U: List[List[float]] = []
    t_grid: List[float] = []
    s, l, v, a, e, k, t = s0, l0, max(0.0, v0), a_eff, e0, k0, 0.0
    min_gap = float("inf")
    conflict_s = float("inf")
    first_hit_dist = float("inf")
    k_lim = curvature_limit(p)
    eps = float(p.get("eps", 0.18))
    road_kappa = float(p.get("road_kappa", 0.0))

    for _ in range(90):
        X.append([s, l, v, a, e, k])
        t_grid.append(t)
        wx, wy, wyaw, _, _ = road.frenet_to_world(s, l, e)
        for o in near_obs:
            g = exact_obb_sat_gap_world(wx, wy, wyaw, o)
            if g < min_gap:
                min_gap = g
            if g < 0.0 and first_hit_dist == float("inf"):
                first_hit_dist = s - s0
            if g < margin and conflict_s == float("inf"):
                conflict_s = o["s"] - o["aabbS"]
        if v <= 0.02:
            U.append([0.0, 0.0])
            break
        j_cmd = -J_lim if a > -B_lim else 0.0
        kr = eval_road_kappa(s, road_type, road_kappa)
        w_cmd = sat(-2.0 * (k - kr) - 1.2 * e, eps)
        U.append([j_cmd, w_cmd])
        h_step = (-v / a) if (a < -1e-4 and v + a * dt < 0.0) else dt
        m = max(0.25, 1.0 - kr * l)
        s_dot = (v * math.cos(e)) / m
        s += s_dot * h_step
        l += v * math.sin(e) * h_step
        v = max(0.0, v + a * h_step + 0.5 * j_cmd * h_step * h_step)
        a = clamp(a + j_cmd * h_step, -B_lim, 3.0)
        if v <= 0.0:
            v = 0.0
            a = 0.0
        e = wrap_angle(e + (v * k - kr * s_dot) * h_step)
        k = sat(k + w_cmd * h_step, k_lim)
        t += h_step

    if first_hit_dist < float("inf"):
        stop_reserve = first_hit_dist - d_min
    elif math.isfinite(conflict_s):
        stop_reserve = conflict_s - SAMPLE_SPEC.front_reach - s0 - d_min
    else:
        stop_reserve = 99.0
    return {"X": X, "U": U, "tGrid": t_grid, "dMin": d_min, "stopS": s, "minGap": min_gap, "stopReserve": stop_reserve}


def build_spatial_grid(s0: float, s_sight: float) -> List[float]:
    s_near = min(20.0, 0.45 * s_sight)
    n1 = max(8, round(s_near / 1.55))
    n2 = clamp(round((s_sight - s_near) / 3.0), 8, 22)
    grid = [s0 + (s_near * i) / n1 for i in range(n1 + 1)]
    for i in range(1, n2 + 1):
        grid.append(s0 + s_near + ((s_sight - s_near) * i) / n2)
    return grid


def run_spatial_dp_2nd(
    s_grid: Sequence[float],
    l0: float,
    e0: float,
    near_obs: Sequence[Dict[str, Any]],
    margin: float,
    bias_mode: str,
    road: RoadRefCache,
) -> Dict[str, Any]:
    N = len(s_grid) - 1
    s0 = s_grid[0]
    S = s_grid[N] - s0
    s_near = min(20.0, 0.45 * S)
    m1 = 7
    m2 = int(clamp(round((S - s_near) / 4.2), 6, 15))
    M = m1 + m2 + 1
    dp_s = [s0 + (s_near * i) / m1 for i in range(m1 + 1)]
    for i in range(1, m2 + 1):
        dp_s.append(s0 + s_near + ((S - s_near) * i) / m2)

    half_w = SAMPLE_SPEC.half_wid
    l_min = AD_ROAD_L_MIN + half_w + AD_CURB_RESERVE
    l_max = AD_ROAD_L_MAX - half_w - AD_CURB_RESERVE
    l_bins: List[float] = []
    lv = l_min
    while lv <= l_max + 1e-6:
        l_bins.append(round(clamp(lv, l_min, l_max), 3))
        lv += 0.34
    if not any(abs(v) < 0.08 for v in l_bins):
        l_bins.append(0.0)
    l_bins.sort()
    K = len(l_bins)
    dp = [[1e12] * K for _ in range(M)]
    par = [[0] * K for _ in range(M)]
    m_frames = [road.sample(dp_s[i]) for i in range(M)]
    mid_frames = [m_frames[0]] + [road.sample(0.5 * (dp_s[i - 1] + dp_s[i])) for i in range(1, M)]

    def cell_cost(i: int, l_val: float, e_approx: float) -> float:
        c = 0.14 * l_val * l_val
        if bias_mode == "LEFT" and l_val < -0.15:
            c += 12.0 * (-l_val)
        if bias_mode == "RIGHT" and l_val > 0.20:
            c += 12.0 * l_val
        rf = m_frames[i]
        px = rf.X + l_val * rf.Nx
        py = rf.Y + l_val * rf.Ny
        phi = rf.th + e_approx
        for o in near_obs:
            g = exact_obb_sat_gap_world(px, py, phi, o)
            if g < margin + 0.15:
                c += 75.0 * loss_h((margin + 0.15 - g) / 0.20)
        return c

    for j in range(K):
        dl = l_bins[j] - l0
        dp[0][j] = 16.0 * dl * dl + cell_cost(0, l_bins[j], e0)
    p0 = max(0.3, 1.0 - m_frames[0].k * l0) * math.tan(clamp(e0, -0.8, 0.8))

    for i in range(1, M):
        d_si = dp_s[i] - dp_s[i - 1]
        d_sprev = d_si if i == 1 else (dp_s[i - 1] - dp_s[i - 2])
        mid_f = mid_frames[i]
        for j in range(K):
            lj = l_bins[j]
            best = 1e12
            best_p = 0
            for pj in range(K):
                lp = l_bins[pj]
                slope = (lj - lp) / d_si
                if abs(slope) > 0.72:
                    continue
                p_prev = p0 if i == 1 else (lp - l_bins[par[i - 1][pj]]) / d_sprev
                q_curv = (slope - p_prev) / (0.5 * (d_si + d_sprev))
                e_approx = math.atan2(slope, max(0.35, 1.0 - m_frames[i].k * lj))
                lm = 0.5 * (lj + lp)
                mid_obs = 0.0
                m_px = mid_f.X + lm * mid_f.Nx
                m_py = mid_f.Y + lm * mid_f.Ny
                m_phi = mid_f.th + e_approx
                for o in near_obs:
                    g = exact_obb_sat_gap_world(m_px, m_py, m_phi, o)
                    if g < margin + 0.10:
                        mid_obs += 75.0 * loss_h((margin + 0.10 - g) / 0.20)
                cand = dp[i - 1][pj] + d_si * (1.8 * slope * slope + 14.0 * q_curv * q_curv + cell_cost(i, lj, e_approx) + 0.8 * mid_obs)
                if cand < best:
                    best = cand
                    best_p = pj
            dp[i][j] = best
            par[i][j] = best_p

    best_j = 0
    best_c = 1e12
    d_slast = dp_s[M - 1] - dp_s[M - 2]
    for j in range(K):
        p_end = (l_bins[j] - l_bins[par[M - 1][j]]) / d_slast
        c = dp[M - 1][j] + 3.0 * p_end * p_end
        if c < best_c:
            best_c = c
            best_j = j

    path_l = [0.0] * M
    cur = best_j
    for i in range(M - 1, -1, -1):
        path_l[i] = l_bins[cur]
        cur = par[i][cur]

    l_ref = [0.0] * (N + 1)
    mi = 0
    for k in range(N + 1):
        sk = s_grid[k]
        while mi < M - 2 and dp_s[mi + 1] < sk:
            mi += 1
        a = clamp((sk - dp_s[mi]) / max(1e-6, dp_s[mi + 1] - dp_s[mi]), 0.0, 1.0)
        l_ref[k] = clamp(path_l[mi] + a * (path_l[mi + 1] - path_l[mi]), l_min, l_max)
    for _ in range(3):
        tmp = list(l_ref)
        for k in range(1, N):
            l_ref[k] = 0.25 * tmp[k - 1] + 0.5 * tmp[k] + 0.25 * tmp[k + 1]
    return {"lRef": l_ref, "dpCost": best_c}


def solve_box_qp2(
    q00: float, q01: float, q11: float, g0: float, g1: float,
    lo0: float, hi0: float, lo1: float, hi1: float,
) -> Optional[Dict[str, Any]]:
    det = q00 * q11 - q01 * q01
    if q00 <= 1e-8 or q11 <= 1e-8 or det <= 1e-10:
        return None
    d0u = -(q11 * g0 - q01 * g1) / det
    d1u = -(-q01 * g0 + q00 * g1) / det
    if lo0 <= d0u <= hi0 and lo1 <= d1u <= hi1:
        return {"d0": d0u, "d1": d1u, "free0": True, "free1": True, "inv00": q11 / det, "inv01": -q01 / det, "inv11": q00 / det}
    best_val = float("inf")
    best = None

    def try_c(d0: float, d1: float, f0: bool, f1: bool) -> None:
        nonlocal best_val, best
        if d0 < lo0 - 1e-9 or d0 > hi0 + 1e-9 or d1 < lo1 - 1e-9 or d1 > hi1 + 1e-9:
            return
        val = g0 * d0 + g1 * d1 + 0.5 * (q00 * d0 * d0 + 2.0 * q01 * d0 * d1 + q11 * d1 * d1)
        if val < best_val:
            best_val = val
            best = {"d0": clamp(d0, lo0, hi0), "d1": clamp(d1, lo1, hi1), "free0": f0, "free1": f1}

    for d0 in (lo0, hi0):
        try_c(d0, -(g1 + q01 * d0) / q11, False, True)
    for d1 in (lo1, hi1):
        try_c(-(g0 + q01 * d1) / q00, d1, True, False)
    for d0 in (lo0, hi0):
        for d1 in (lo1, hi1):
            try_c(d0, d1, False, False)
    return best


def solve_spatial_dual_loop(
    x0: Sequence[float],
    obs_list: Sequence[Dict[str, Any]],
    p: Dict[str, Any],
    mode_flag: str,
    memo: Dict[str, Any],
    road_type: str,
    road: RoadRefCache,
    margin: float = DEFAULT_OBS_SAFE_MARGIN,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    s_sight = clamp(float(p.get("sight_dist", 50.0)), 25.0, 90.0)
    s0, l0, v0_raw, a0, e0, k0 = x0
    v0 = max(0.0, v0_raw)
    w0 = float(memo.get("lastAppliedW", 0.0))
    s_grid = build_spatial_grid(s0, s_sight)
    N = len(s_grid) - 1
    r_frames = [road.sample(s_grid[i]) for i in range(N + 1)]

    v_cruise = float(p.get("v_cruise", 10.0))
    ay_max = float(p.get("ay_max", 4.5))
    eps = float(p.get("eps", 0.18))
    k_max = curvature_limit(p)
    a_min = float(p.get("a_min", -8.5))
    a_max = 3.0
    j_brk = float(p.get("j_brk", 12.0))
    j_plus = float(p.get("j_max", 8.0))
    g_max = 3.20
    w_obs_base = float(p.get("w_obs", 65.0))
    m_out = int(clamp(round(float(p.get("outer_iters", 2))), 1, 4))
    k_in = int(clamp(round(float(p.get("inner_iters", 4))), 1, 8))
    road_kappa = float(p.get("road_kappa", 0.0))
    half_w = SAMPLE_SPEC.half_wid
    l_curb_max = AD_ROAD_L_MAX - half_w - AD_CURB_RESERVE
    l_curb_min = AD_ROAD_L_MIN + half_w + AD_CURB_RESERVE

    near_obs = prep_world_obs([o for o in obs_list if s0 - 6.0 < o["s"] < s0 + s_sight + 14.0], road)
    emg = eval_emergency_stop_profile(x0, near_obs, p, road_type, road, margin)
    brake_cand = {
        "branchId": "BRAKE",
        "valid": emg["minGap"] >= 0.0,
        "rejectReason": "emg_contact" if emg["minGap"] < 0.0 else "",
        "sGrid": [r[0] for r in emg["X"]],
        "tGrid": emg["tGrid"],
        "X": emg["X"],
        "U": emg["U"],
        "minGap": emg["minGap"],
        "maxObsPen": max(0.0, margin - emg["minGap"]),
        "branchScore": 1e6,
        "stopS": emg["stopS"],
        "dMin": emg["dMin"],
        "initCost": 0.0,
        "finalCost": 0.0,
    }
    if v_cruise <= 0.05:
        return {
            "best": brake_cand,
            "candidates": [brake_cand],
            "solveMs": (time.perf_counter() - t_start) * 1000.0,
            "stopReserve": emg["stopReserve"],
            "sSight": s_sight,
        }

    v_start = max(v0, 0.85)
    z_shoot0 = [l0, e0, k0, v_start, max(a0, 1.2) if v0 < 0.3 else a0, w0]

    def curve_v_lim(sk: float) -> float:
        k_peak = 0.0
        for d in range(0, 21, 4):
            k_peak = max(k_peak, abs(eval_road_kappa(sk + d, road_type, road_kappa)))
        return v_cruise if k_peak < 1e-4 else min(v_cruise, math.sqrt((0.90 * ay_max) / k_peak))

    has_ahead = any(o["s"] + o["aabbS"] > s0 - 1.0 for o in near_obs)
    raw_modes = ["DP", "LEFT", "RIGHT"] if has_ahead else ["DP"]
    topos: List[Dict[str, Any]] = []
    for mode in raw_modes:
        dp = run_spatial_dp_2nd(s_grid, l0, e0, near_obs, margin, mode, road)
        if any(max(abs(prev["lRef"][i] - dp["lRef"][i]) for i in range(N + 1)) < 0.40 for prev in topos):
            continue
        e_ref = [0.0] * (N + 1)
        k_ref = [0.0] * (N + 1)
        v_ref = [0.0] * (N + 1)
        for i in range(N + 1):
            im, ip = max(0, i - 1), min(N, i + 1)
            slope = (dp["lRef"][ip] - dp["lRef"][im]) / max(0.2, s_grid[ip] - s_grid[im])
            e_ref[i] = math.atan2(slope, max(0.35, 1.0 - r_frames[i].k * dp["lRef"][i]))
        for i in range(N + 1):
            im, ip = max(0, i - 1), min(N, i + 1)
            de_ds = (e_ref[ip] - e_ref[im]) / max(0.2, s_grid[ip] - s_grid[im])
            k_ref[i] = sat((de_ds + r_frames[i].k) * math.cos(e_ref[i]) / max(0.35, 1.0 - r_frames[i].k * dp["lRef"][i]), k_max * 0.95)
            v_lat = math.sqrt((0.86 * ay_max) / abs(k_ref[i])) if abs(k_ref[i]) > 1e-3 else v_cruise
            v_ref[i] = min(curve_v_lim(s_grid[i]), v_lat, v_cruise)
        a_bwd = min(5.5, abs(a_min) * 0.72)
        for i in range(N - 1, -1, -1):
            v_max_b = math.sqrt(v_ref[i + 1] * v_ref[i + 1] + 2.0 * a_bwd * (s_grid[i + 1] - s_grid[i]))
            if v_ref[i] > v_max_b:
                v_ref[i] = v_max_b
        topos.append({"branchId": mode, "lRef": dp["lRef"], "eRef": e_ref, "kRef": k_ref, "vRef": v_ref})

    def certify(Z: List[List[float]], U: List[List[float]], h_arr: List[float]) -> Dict[str, Any]:
        min_gap = float("inf")
        max_curb_pen = 0.0
        max_ay = 0.0
        max_k = 0.0
        for i in range(N + 1):
            l, e, k, v, a, w = Z[i]
            if not math.isfinite(l) or not math.isfinite(v) or v < 0.05:
                return {"valid": False, "reason": "stopped", "minGap": -1.0, "maxObsPen": 9.0, "maxAy": max_ay}
            ay = abs(v * v * k)
            max_ay = max(max_ay, ay)
            max_k = max(max_k, abs(k))
            if l > l_curb_max + 0.06:
                max_curb_pen = max(max_curb_pen, l - l_curb_max)
            if l < l_curb_min - 0.06:
                max_curb_pen = max(max_curb_pen, l_curb_min - l)
            rf = r_frames[i]
            px = rf.X + l * rf.Nx
            py = rf.Y + l * rf.Ny
            phi = rf.th + e
            for o in near_obs:
                min_gap = min(min_gap, exact_obb_sat_gap_world(px, py, phi, o))
            if i < N:
                hm = 0.5 * h_arr[i]
                j, g_u = U[i]
                vm = v + a * hm + 0.5 * j * hm * hm
                km = k + w * hm + 0.5 * g_u * hm * hm
                peak_t = 0.0 if g_u == 0.0 else -w / g_u
                if 0.0 < peak_t < h_arr[i]:
                    max_k = max(max_k, abs(k + 0.5 * w * peak_t))
                max_ay = max(max_ay, abs(vm * vm * km))
                phi_m = phi + eval_phi_delta(v, a, j, k, w, g_u, hm)
                px_m = px + hm * 0.5 * (v * math.cos(phi) + vm * math.cos(phi_m))
                py_m = py + hm * 0.5 * (v * math.sin(phi) + vm * math.sin(phi_m))
                for o in near_obs:
                    min_gap = min(min_gap, exact_obb_sat_gap_world(px_m, py_m, phi_m, o))
        max_obs_pen = max(0.0, margin - min_gap)
        if min_gap < 0.08:
            return {"valid": False, "reason": "obs_hit", "minGap": min_gap, "maxObsPen": max_obs_pen, "maxAy": max_ay}
        if max_curb_pen > 0.14:
            return {"valid": False, "reason": "curb", "minGap": min_gap, "maxObsPen": max_obs_pen, "maxAy": max_ay}
        if max_ay > ay_max + 0.70:
            return {"valid": False, "reason": "ay_lim", "minGap": min_gap, "maxObsPen": max_obs_pen, "maxAy": max_ay}
        if max_k > min(k_max + 0.015, SAMPLE_SPEC.k_vehicle + 1e-9):
            return {"valid": False, "reason": "k_lim", "minGap": min_gap, "maxObsPen": max_obs_pen, "maxAy": max_ay}
        return {"valid": True, "reason": "", "minGap": min_gap, "maxObsPen": max_obs_pen, "maxAy": max_ay}

    def build_seed(topo: Dict[str, Any], speed_scale: float, use_warm: bool) -> Dict[str, Any]:
        prev_by = memo.get("prevByBranch") or {}
        if use_warm and not memo.get("dirty") and topo["branchId"] in prev_by:
            prev = prev_by[topo["branchId"]]
            Z = [list(z_shoot0)]
            U = []
            h_arr = []
            ok = True
            for i in range(N):
                pi = 0
                while pi < len(prev["sGrid"]) - 2 and prev["sGrid"][pi + 1] < s_grid[i]:
                    pi += 1
                u_src = prev["U"][min(len(prev["U"]) - 1, pi)]
                ui = [clamp(u_src[0], -j_brk, j_plus), sat(u_src[1], g_max)]
                sh = shoot_spatial_edge(Z[i], ui, r_frames[i], r_frames[i + 1], (s_grid[i + 1] - s_grid[i]) / max(1.5, Z[i][3]), False)
                if not sh["ok"]:
                    ok = False
                    break
                U.append(ui)
                Z.append(sh["zNext"])
                h_arr.append(sh["h"])
            if ok:
                return {"ok": True, "Z": Z, "U": U, "hArr": h_arr}

        Z = [list(z_shoot0)]
        U = []
        h_arr = []
        b = 0.82 if speed_scale < 0.9 else float(p.get("beta", 0.45))
        lam = 1.55 if speed_scale < 0.9 else float(p.get("lam", 1.25))
        for i in range(N):
            l, e, k, v, a, w = Z[i]
            ds_e = s_grid[i + 1] - s_grid[i]
            h_est = clamp(ds_e / max(1.5, v), 0.06, 1.2)
            v_tgt = (speed_scale if (s_grid[i] - s0 < 24.0 or topo["vRef"][i] < 0.94 * v_cruise) else 1.0) * topo["vRef"][i]
            a_des = clamp((3.2 if speed_scale < 0.9 else 1.8) * (v_tgt - v), a_min * 0.94, a_max * 0.85)
            j_cmd = clamp((a_des - a) / max(0.18, h_est), -j_brk, j_plus)
            if a + j_cmd * h_est < a_min:
                j_cmd = (a_min - a) / h_est
            if a + j_cmd * h_est > a_max:
                j_cmd = (a_max - a) / h_est
            if v + a * h_est + 0.5 * j_cmd * h_est * h_est < 1.2:
                j_cmd = clamp(2.0 * (1.5 - v - a * h_est) / (h_est * h_est), -j_brk, j_plus)
            v_lat = max(4.0, v)
            i_look = min(N, i + (1 if ds_e > 2.1 else 2))
            hi_step = ds_e > 2.4 and v > 5.0
            lam_s = min(lam, 0.96) if hi_step else lam
            b_s = min(b, 0.50) if hi_step else b
            x1 = (l - topo["lRef"][i_look]) / (v_lat * v_lat)
            x2 = (e - topo["eRef"][i]) / v_lat
            x3 = k - topo["kRef"][i]
            y1 = lam_s * lam_s * x1 + 2.0 * lam_s * x2 + x3
            y2 = lam_s * x2 + x3
            y3 = x3
            w_ff = sat((topo["kRef"][min(N, i + 1)] - topo["kRef"][i]) / max(0.16, h_est), eps * 0.85)
            w_des = sat_c2(w_ff - (lam_s * y3 + sat_c2(lam_s * y2 + sat_c2(lam_s * y1, b_s * b_s * eps), b_s * eps)), eps)
            g_cmd = sat((w_des - w) / max(0.18, h_est), g_max)
            if w + g_cmd * h_est > eps:
                g_cmd = (eps - w) / h_est
            if w + g_cmd * h_est < -eps:
                g_cmd = (-eps - w) / h_est
            ui = [j_cmd, g_cmd]
            sh = shoot_spatial_edge(Z[i], ui, r_frames[i], r_frames[i + 1], h_est, False)
            if not sh["ok"]:
                return {"ok": False}
            U.append(ui)
            Z.append(sh["zNext"])
            h_arr.append(sh["h"])
        return {"ok": True, "Z": Z, "U": U, "hArr": h_arr}

    j_prev_app = float(memo.get("lastAppliedJ", 0.0))
    g_prev_app = float(memo.get("lastAppliedG", 0.0))

    def optimize_topology(topo: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        seeds = []
        for sc, warm in ([(1.0, True), (1.0, False)] + ([(0.70, False), (0.44, False)] if has_ahead else [])):
            sd = build_seed(topo, sc, warm)
            if sd["ok"]:
                seeds.append(sd)
        if not seeds:
            return None

        mult = {"obs": w_obs_base, "curb": 140.0, "ay": 240.0, "lim": 90.0}

        def eval_merit(Z: List[List[float]], U: List[List[float]], m_cur: Dict[str, float]) -> Dict[str, float]:
            cost = max_obs_r = max_curb_r = max_ay_r = max_lim_r = 0.0
            for i in range(N + 1):
                l, e, k, v, a, w = Z[i]
                wt = 0.30 if i == N else (s_grid[i + 1] - s_grid[i]) / 50.0
                dl = (l - topo["lRef"][i]) / 0.6
                de = (e - topo["eRef"][i]) / 0.18
                dk = (k - topo["kRef"][i]) / 0.055
                dv = (v - topo["vRef"][i]) / 3.0
                da = a / 3.0
                dw = w / eps
                cost += 0.5 * wt * (3.0 * dl * dl + 1.5 * de * de + dk * dk + 1.2 * dv * dv + 0.20 * da * da + 0.16 * dw * dw)
                for rc in ((l - l_curb_max) / 0.12, (l_curb_min - l) / 0.12):
                    if rc > 0.0:
                        cost += wt * m_cur["curb"] * loss_h(rc)
                        max_curb_r = max(max_curb_r, rc)
                ay = v * v * k
                for ra in ((ay - 0.85 * ay_max) / 0.30, (-ay - 0.85 * ay_max) / 0.30):
                    if ra > 0.0:
                        cost += wt * m_cur["ay"] * loss_h(ra)
                        max_ay_r = max(max_ay_r, ra)
                for rl in ((0.8 - v) / 0.5, (v - (v_cruise + 0.5)) / 0.5, (a_min - a) / 0.4, (a - a_max) / 0.4, (-k_max - k) / 0.01, (k - k_max) / 0.01, (-eps - w) / 0.02, (w - eps) / 0.02):
                    if rl > 0.0:
                        cost += wt * m_cur["lim"] * loss_h(rl)
                        max_lim_r = max(max_lim_r, rl)
                for o in near_obs:
                    sg = soft_sat_gap_and_grad(l, e, r_frames[i], o)
                    if sg is not None:
                        ro = (margin - sg[0]) / 0.20
                        if ro > 0.0:
                            cost += wt * m_cur["obs"] * loss_h(ro)
                            max_obs_r = max(max_obs_r, ro)
                if i < N:
                    j, g_u = U[i]
                    cost += 0.5 * wt * (0.08 * (j / 8.0) ** 2 + 0.55 * g_u * g_u)
                    if i == 0:
                        dj0 = (j - j_prev_app) / 8.0
                        dg0 = g_u - g_prev_app
                        cost += 0.5 * (0.12 * dj0 * dj0 + 0.95 * dg0 * dg0)
            return {"cost": cost, "maxObsR": max_obs_r, "maxCurbR": max_curb_r, "maxAyR": max_ay_r, "maxLimR": max_lim_r}

        best_inc = None
        best_si = 0
        best_sm = float("inf")
        for si, sd in enumerate(seeds):
            ev = eval_merit(sd["Z"], sd["U"], mult)
            cert = certify(sd["Z"], sd["U"], sd["hArr"])
            if cert["valid"] and (best_inc is None or ev["cost"] < best_inc["merit"]):
                best_inc = {"Z": sd["Z"], "U": sd["U"], "hArr": sd["hArr"], "cert": cert, "merit": ev["cost"]}
            if ev["cost"] < best_sm:
                best_sm = ev["cost"]
                best_si = si
        Z = seeds[best_si]["Z"]
        U = seeds[best_si]["U"]
        h_arr = seeds[best_si]["hArr"]
        init_cost = best_sm

        d_arr = [[0.0, 0.0] for _ in range(N)]
        K_arr = [[0.0] * 12 for _ in range(N)]
        A_arr: List[List[float]] = [[] for _ in range(N)]
        B_arr: List[List[float]] = [[] for _ in range(N)]

        def fill_derivs(i: int, z: Sequence[float], u: Optional[Sequence[float]], m_cur: Dict[str, float]):
            lx = [0.0] * 6
            lu = [0.0, 0.0]
            lxx = [0.0] * 36
            luu = [0.0] * 4
            l, e, k, v, a, w = z
            wt = 0.30 if i == N else (s_grid[i + 1] - s_grid[i]) / 50.0
            wL = wt * 3.0 / 0.36
            wE = wt * 1.5 / 0.0324
            wK = wt * 1.0 / 0.003025
            wV = wt * 1.2 / 9.0
            wA = wt * 0.20 / 9.0
            wW = wt * 0.16 / (eps * eps)
            lx[0] += wL * (l - topo["lRef"][i]); lxx[0] += wL
            lx[1] += wE * (e - topo["eRef"][i]); lxx[7] += wE
            lx[2] += wK * (k - topo["kRef"][i]); lxx[14] += wK
            lx[3] += wV * (v - topo["vRef"][i]); lxx[21] += wV
            lx[4] += wA * a; lxx[28] += wA
            lx[5] += wW * w; lxx[35] += wW

            def add_l(c: int, r: float, dr: float, wc: float) -> None:
                if r <= 0.0:
                    return
                lx[c] += wt * wc * loss_h1(r) * dr
                lxx[c * 6 + c] += wt * wc * loss_h2(r) * dr * dr

            add_l(0, (l - l_curb_max) / 0.12, 1.0 / 0.12, m_cur["curb"])
            add_l(0, (l_curb_min - l) / 0.12, -1.0 / 0.12, m_cur["curb"])
            add_l(3, (0.8 - v) / 0.5, -1.0 / 0.5, m_cur["lim"])
            add_l(3, (v - (v_cruise + 0.5)) / 0.5, 1.0 / 0.5, m_cur["lim"])
            add_l(4, (a_min - a) / 0.4, -1.0 / 0.4, m_cur["lim"])
            add_l(4, (a - a_max) / 0.4, 1.0 / 0.4, m_cur["lim"])
            add_l(2, (-k_max - k) / 0.01, -1.0 / 0.01, m_cur["lim"])
            add_l(2, (k - k_max) / 0.01, 1.0 / 0.01, m_cur["lim"])
            add_l(5, (-eps - w) / 0.02, -1.0 / 0.02, m_cur["lim"])
            add_l(5, (w - eps) / 0.02, 1.0 / 0.02, m_cur["lim"])
            ay = v * v * k
            for sgn in (1.0, -1.0):
                r_ay = (sgn * ay - 0.85 * ay_max) / 0.30
                if r_ay > 0.0:
                    h1, h2 = loss_h1(r_ay), loss_h2(r_ay)
                    gk = (sgn * v * v) / 0.30
                    gv = (sgn * 2.0 * v * k) / 0.30
                    lx[2] += wt * m_cur["ay"] * h1 * gk
                    lx[3] += wt * m_cur["ay"] * h1 * gv
                    lxx[14] += wt * m_cur["ay"] * h2 * gk * gk
                    lxx[15] += wt * m_cur["ay"] * h2 * gk * gv
                    lxx[20] += wt * m_cur["ay"] * h2 * gv * gk
                    lxx[21] += wt * m_cur["ay"] * h2 * gv * gv
            for o in near_obs:
                sg = soft_sat_gap_and_grad(l, e, r_frames[i], o)
                if sg is not None:
                    ro = (margin - sg[0]) / 0.20
                    if ro > 0.0:
                        h1, h2 = loss_h1(ro), loss_h2(ro)
                        rl, re = -sg[1] / 0.20, -sg[2] / 0.20
                        lx[0] += wt * m_cur["obs"] * h1 * rl
                        lx[1] += wt * m_cur["obs"] * h1 * re
                        lxx[0] += wt * m_cur["obs"] * h2 * rl * rl
                        lxx[1] += wt * m_cur["obs"] * h2 * rl * re
                        lxx[6] += wt * m_cur["obs"] * h2 * re * rl
                        lxx[7] += wt * m_cur["obs"] * h2 * re * re
            if u is not None:
                j_u, g_u = u[0], u[1]
                lu[0] = wt * (0.08 / 64.0) * j_u
                luu[0] = wt * (0.08 / 64.0)
                lu[1] = wt * 0.55 * g_u
                luu[3] = wt * 0.55
                if i == 0:
                    lu[0] += (0.12 / 64.0) * (j_u - j_prev_app)
                    luu[0] += 0.12 / 64.0
                    lu[1] += 0.95 * (g_u - g_prev_app)
                    luu[3] += 0.95
            return lx, lu, lxx, luu

        cur_ev = eval_merit(Z, U, mult)
        jac_fresh = False
        for _ in range(m_out):
            reg = 1e-3
            for _ in range(k_in):
                if not jac_fresh:
                    all_ok = True
                    for i in range(N):
                        sh = shoot_spatial_edge(Z[i], U[i], r_frames[i], r_frames[i + 1], h_arr[i], True)
                        if not sh["ok"]:
                            all_ok = False
                            break
                        A_arr[i] = sh["A"]
                        B_arr[i] = sh["B"]
                    if not all_ok:
                        break
                    jac_fresh = True
                lx_n, _, lxx_n, _ = fill_derivs(N, Z[N], None, mult)
                Vx = list(lx_n)
                Vxx = list(lxx_n)
                bp_ok = True
                for i in range(N - 1, -1, -1):
                    A = A_arr[i]
                    B = B_arr[i]
                    lx, lu, lxx, luu = fill_derivs(i, Z[i], U[i], mult)
                    AtV = [sum(A[k * 6 + r] * Vxx[k * 6 + c] for k in range(6)) for r in range(6) for c in range(6)]
                    BtV = [sum(B[k * 2 + r] * Vxx[k * 6 + c] for k in range(6)) for r in range(2) for c in range(6)]
                    Qx = [lx[r] + sum(A[k * 6 + r] * Vx[k] for k in range(6)) for r in range(6)]
                    Qu = [lu[r] + sum(B[k * 2 + r] * Vx[k] for k in range(6)) for r in range(2)]
                    Qxx = [lxx[r * 6 + c] + sum(AtV[r * 6 + k] * A[k * 6 + c] for k in range(6)) for r in range(6) for c in range(6)]
                    Qux = [sum(BtV[r * 6 + k] * A[k * 6 + c] for k in range(6)) for r in range(2) for c in range(6)]
                    Quu = [luu[r * 2 + c] + (reg if r == c else 0.0) + sum(BtV[r * 6 + k] * B[k * 2 + c] for k in range(6)) for r in range(2) for c in range(2)]
                    h_nom = max(0.04, h_arr[i])
                    a_i, w_i = Z[i][4], Z[i][5]
                    j_lo = max(-j_brk, (a_min - a_i) / h_nom)
                    j_hi = min(j_plus, (a_max - a_i) / h_nom)
                    g_lo = max(-g_max, (-eps - w_i) / h_nom)
                    g_hi = min(g_max, (eps - w_i) / h_nom)
                    q00, q01, q11 = Quu[0], 0.5 * (Quu[1] + Quu[2]), Quu[3]
                    qp = solve_box_qp2(q00, q01, q11, Qu[0], Qu[1], j_lo - U[i][0], j_hi - U[i][0], g_lo - U[i][1], g_hi - U[i][1])
                    if qp is None:
                        bp_ok = False
                        break
                    dt_i = [qp["d0"], qp["d1"]]
                    Kt = [0.0] * 12
                    if qp["free0"] and qp["free1"]:
                        for c in range(6):
                            Kt[c] = -(qp["inv00"] * Qux[c] + qp["inv01"] * Qux[6 + c])
                            Kt[6 + c] = -(qp["inv01"] * Qux[c] + qp["inv11"] * Qux[6 + c])
                    elif qp["free0"]:
                        for c in range(6):
                            Kt[c] = -Qux[c] / q00
                    elif qp["free1"]:
                        for c in range(6):
                            Kt[6 + c] = -Qux[6 + c] / q11
                    d_arr[i] = dt_i
                    K_arr[i] = Kt
                    qd0 = q00 * dt_i[0] + q01 * dt_i[1]
                    qd1 = q01 * dt_i[0] + q11 * dt_i[1]
                    Vx = [Qx[r] + Kt[r] * (Qu[0] + qd0) + Kt[6 + r] * (Qu[1] + qd1) + Qux[r] * dt_i[0] + Qux[6 + r] * dt_i[1] for r in range(6)]
                    Vxx_new = [0.0] * 36
                    for r in range(6):
                        k0r, k1r = Kt[r], Kt[6 + r]
                        qk0 = q00 * k0r + q01 * k1r
                        qk1 = q01 * k0r + q11 * k1r
                        for c in range(6):
                            Vxx_new[r * 6 + c] = Qxx[r * 6 + c] + k0r * Qux[c] + k1r * Qux[6 + c] + Qux[r] * Kt[c] + Qux[6 + r] * Kt[6 + c] + qk0 * Kt[c] + qk1 * Kt[6 + c]
                    Vxx = Vxx_new
                if not bp_ok:
                    reg = min(1e6, reg * 10.0)
                    continue
                accepted = False
                for alpha in (1.0, 0.5, 0.25, 0.125):
                    Zn = [list(z_shoot0)]
                    Un = []
                    hn = []
                    fp_ok = True
                    for i in range(N):
                        dz = [Zn[i][c] - Z[i][c] for c in range(6)]
                        dt_i = d_arr[i]
                        Kt = K_arr[i]
                        u0 = U[i][0] + alpha * dt_i[0] + sum(Kt[c] * dz[c] for c in range(6))
                        u1 = U[i][1] + alpha * dt_i[1] + sum(Kt[6 + c] * dz[c] for c in range(6))
                        h_nom = max(0.04, h_arr[i])
                        u0 = clamp(u0, max(-j_brk, (a_min - Zn[i][4]) / h_nom), min(j_plus, (a_max - Zn[i][4]) / h_nom))
                        u1 = clamp(u1, max(-g_max, (-eps - Zn[i][5]) / h_nom), min(g_max, (eps - Zn[i][5]) / h_nom))
                        Un.append([u0, u1])
                        sh = shoot_spatial_edge(Zn[i], [u0, u1], r_frames[i], r_frames[i + 1], h_arr[i], False)
                        if not sh["ok"]:
                            fp_ok = False
                            break
                        Zn.append(sh["zNext"])
                        hn.append(sh["h"])
                    if not fp_ok:
                        continue
                    ev = eval_merit(Zn, Un, mult)
                    if ev["cost"] < cur_ev["cost"] - 1e-4:
                        Z, U, h_arr, cur_ev = Zn, Un, hn, ev
                        jac_fresh = False
                        reg = max(1e-5, reg * 0.5)
                        cert = certify(Z, U, h_arr)
                        if cert["valid"] and (best_inc is None or ev["cost"] < best_inc["merit"]):
                            best_inc = {"Z": Z, "U": U, "hArr": h_arr, "cert": cert, "merit": ev["cost"]}
                        accepted = True
                        break
                if not accepted:
                    reg *= 8.0
                    if reg > 1e5:
                        break
            any_v = False
            if cur_ev["maxObsR"] > 0.04:
                mult["obs"] = min(w_obs_base * 64.0, mult["obs"] * 4.0); any_v = True
            if cur_ev["maxCurbR"] > 0.04:
                mult["curb"] = min(140.0 * 64.0, mult["curb"] * 4.0); any_v = True
            if cur_ev["maxAyR"] > 0.04:
                mult["ay"] = min(240.0 * 64.0, mult["ay"] * 4.0); any_v = True
            if cur_ev["maxLimR"] > 0.04:
                mult["lim"] = min(90.0 * 64.0, mult["lim"] * 4.0); any_v = True
            if not any_v:
                break
            cur_ev = eval_merit(Z, U, mult)

        final_cert = certify(Z, U, h_arr)
        if not final_cert["valid"] and best_inc is not None:
            Z, U, h_arr, final_cert = best_inc["Z"], best_inc["U"], best_inc["hArr"], best_inc["cert"]

        t_grid = [0.0] * (N + 1)
        X = []
        for i in range(N + 1):
            if i > 0:
                t_grid[i] = t_grid[i - 1] + h_arr[i - 1]
            X.append([s_grid[i], Z[i][0], Z[i][3], Z[i][4], Z[i][1], Z[i][2]])
        t_win = 3.0
        s_goal = min(s_sight, v_cruise * t_win)
        s_at_t = s_grid[N]
        for i in range(N):
            if t_grid[i + 1] >= t_win:
                s_at_t = s_grid[i] + ((t_win - t_grid[i]) / max(1e-6, h_arr[i])) * (s_grid[i + 1] - s_grid[i])
                break
        P_prog = clamp((s_at_t - s0) / max(1.0, s_goal), 0.0, 1.0)
        avg_t = t_sum = 0.0
        for i in range(N):
            if t_grid[i] >= t_win:
                break
            h_i = min(h_arr[i], t_win - t_grid[i])
            l_i, _, _, v_i, a_i, w_i = Z[i]
            j_i, g_i = U[i]
            dv_i = (v_i - topo["vRef"][i]) / max(2.0, v_cruise)
            avg_t += h_i * (0.20 * (a_i / 4.0) ** 2 + 0.10 * (j_i / 8.0) ** 2 + 0.22 * (w_i / eps) ** 2 + 0.12 * g_i * g_i + 0.12 * (l_i / 3.0) ** 2 + 0.25 * dv_i * dv_i)
            t_sum += h_i
        v_end_d = (Z[N][3] - topo["vRef"][N]) / max(2.0, v_cruise)
        hyst = -0.25 if memo.get("prevBranchId") == topo["branchId"] else 0.0
        score = 6.0 * (1.0 - P_prog) ** 2 + 0.8 * v_end_d * v_end_d + (avg_t / t_sum if t_sum > 1e-4 else 0.0) + 0.20 * math.exp(-max(0.0, final_cert["minGap"] - margin) / 0.25) + hyst
        return {
            "branchId": topo["branchId"],
            "valid": final_cert["valid"],
            "rejectReason": final_cert["reason"],
            "sGrid": s_grid,
            "tGrid": t_grid,
            "hArr": h_arr,
            "Z": Z,
            "U": U,
            "K0": K_arr[0],
            "KAll": K_arr,
            "X": X,
            "minGap": final_cert["minGap"],
            "maxObsPen": final_cert["maxObsPen"],
            "maxAy": final_cert["maxAy"],
            "initCost": init_cost,
            "finalCost": cur_ev["cost"],
            "branchScore": score if final_cert["valid"] else 1e5 + final_cert["maxObsPen"] * 1000.0,
        }

    pass_cands = [res for topo in topos if (res := optimize_topology(topo)) is not None]
    valid_pass = sorted([c for c in pass_cands if c["valid"]], key=lambda c: c["branchScore"])
    all_cands = pass_cands + [brake_cand]

    retained = None
    lp = memo.get("lastValidPass")
    if not valid_pass and not memo.get("dirty") and lp is not None and lp["sGrid"][-1] > s0 + 10.0:
        ok_ret = True
        r_min_gap = float("inf")
        for st_x in lp["X"]:
            if st_x[0] < s0 - 0.5:
                continue
            wx, wy, wyaw, _, _ = road.frenet_to_world(st_x[0], st_x[1], st_x[4])
            for o in near_obs:
                g = exact_obb_sat_gap_world(wx, wy, wyaw, o)
                r_min_gap = min(r_min_gap, g)
                if g < 0.08:
                    ok_ret = False
                    break
            if not ok_ret:
                break
        if ok_ret and abs(l0 - lp["X"][0][1]) < 1.2:
            retained = dict(lp)
            retained["valid"] = True
            retained["minGap"] = r_min_gap

    if valid_pass:
        best = valid_pass[0]
        memo["lastValidPass"] = best
        all_cands.sort(key=lambda c: (-1e9 if c is best else c["branchScore"]))
    elif retained is not None:
        best = retained
        all_cands.insert(0, retained)
    else:
        best = brake_cand
        memo["lastValidPass"] = None
        all_cands.sort(key=lambda c: (-1e9 if c is brake_cand else c["branchScore"]))

    memo["prevBranchId"] = best["branchId"]
    memo.setdefault("prevByBranch", {})
    for c in pass_cands:
        if c["valid"]:
            memo["prevByBranch"][c["branchId"]] = {"sGrid": c["sGrid"], "U": c["U"]}
    return {
        "best": best,
        "candidates": all_cands,
        "solveMs": (time.perf_counter() - t_start) * 1000.0,
        "stopReserve": emg["stopReserve"],
        "sSight": s_sight,
    }


def eval_ilqr_ctrl(
    obs_state: Sequence[float],
    plan: Dict[str, Any],
    p: Dict[str, Any],
    ctrl: str,
    memo: Dict[str, Any],
    road_type: str,
) -> Dict[str, Any]:
    s_obs, l, v_raw, a, epsi, kap = obs_state
    v = max(0.0, v_raw)
    j_brk = float(p.get("j_brk", 12.0))
    j_plus = float(p.get("j_max", 8.0))
    a_min = float(p.get("a_min", -8.5))
    eps = float(p.get("eps", 0.18))
    ay_max = float(p.get("ay_max", 4.5))
    road_kappa = float(p.get("road_kappa", 0.0))
    best = plan["best"]

    if best["branchId"] == "BRAKE":
        l_ref, v_ref = l, 0.0
        if v > 0.04:
            j_cmd = -j_brk if a > a_min + 0.02 else 0.0
            kr = eval_road_kappa(s_obs, road_type, road_kappa)
            w_cmd = sat(-2.0 * (kap - kr) - 1.2 * epsi, eps)
        else:
            j_cmd = min(j_plus, -a / 0.05) if a < -0.05 else 0.0
            w_cmd = 0.0
        sat_info = [
            {"name": "AEB急刹 j", "arg": j_cmd, "lim": j_brk},
            {"name": "减速度 a", "arg": a, "lim": abs(a_min)},
            {"name": "κ̇ 稳向", "arg": w_cmd, "lim": eps},
            {"name": "a_y=v²κ", "arg": v * v * kap, "lim": ay_max},
        ]
    else:
        ei = 0
        s_grid = best["sGrid"]
        while ei < len(s_grid) - 2 and s_grid[ei + 1] < s_obs:
            ei += 1
        ds_e = max(1e-4, s_grid[ei + 1] - s_grid[ei])
        fr = clamp((s_obs - s_grid[ei]) / ds_e, 0.0, 1.0)
        zA, zB = best["Z"][ei], best["Z"][ei + 1]
        l_ref = zA[0] + fr * (zB[0] - zA[0])
        e_ref = zA[1] + fr * (zB[1] - zA[1])
        k_ref = zA[2] + fr * (zB[2] - zA[2])
        v_ref = zA[3] + fr * (zB[3] - zA[3])
        a_ref = zA[4] + fr * (zB[4] - zA[4])
        j_ff, g_ff = best["U"][ei][0], best["U"][ei][1]
        h_edge = best["hArr"][ei] if best.get("hArr") else 0.12
        w_ff = sat(zA[5] + g_ff * min(h_edge, fr * h_edge), eps)
        memo["lastAppliedG"] = g_ff

        if ctrl == "ilqr_satfwd":
            j_raw = j_ff + 2.2 * (v_ref - v) + 3.2 * (a_ref - a)
            j_cmd = clamp(j_raw, -j_brk, j_plus)
            vc = max(4.0, v)
            x1 = (l - l_ref) / (vc * vc)
            x2 = wrap_angle(epsi - e_ref) / vc
            x3 = kap - k_ref
            b = float(p.get("beta", 0.45))
            lam = float(p.get("lam", 1.25))
            y1 = lam * lam * x1 + 2.0 * lam * x2 + x3
            y2 = lam * x2 + x3
            y3 = x3
            s1 = sat_c2(lam * y1, b * b * eps)
            s2 = sat_c2(lam * y2 + s1, b * eps)
            a3 = lam * y3 + s2 - w_ff
            w_cmd = -sat_c2(a3, eps)
            sat_info = [
                {"name": "σ₃(κ̇ C²)", "arg": a3, "lim": eps},
                {"name": "纵向 j_cmd", "arg": j_raw, "lim": j_brk if j_raw < 0 else j_plus},
                {"name": "a_y=v²κ", "arg": v * v * kap, "lim": ay_max},
                {"name": "σ₂(前推层)", "arg": lam * y2 + s1, "lim": b * eps},
            ]
        else:
            Ki = best["KAll"][ei] if best.get("KAll") else best["K0"]
            dz = [l - l_ref, wrap_angle(epsi - e_ref), kap - k_ref, v - v_ref, a - a_ref, float(memo.get("lastAppliedW", 0.0)) - w_ff]
            j_raw = j_ff + sum(Ki[c] * dz[c] for c in range(6))
            g_corr = sum(Ki[6 + c] * dz[c] for c in range(6))
            j_cmd = clamp(j_raw, -j_brk, j_plus)
            w_raw = w_ff + g_corr * min(0.08, h_edge * 0.5)
            w_cmd = sat(w_raw, eps)
            sat_info = [
                {"name": "硬截断 κ̇", "arg": w_raw, "lim": eps},
                {"name": "纵向 j_cmd", "arg": j_raw, "lim": j_brk if j_raw < 0 else j_plus},
                {"name": "a_y=v²κ", "arg": v * v * kap, "lim": ay_max},
                {"name": "Riccati g", "arg": g_corr, "lim": 3.2},
            ]

    memo["lastAppliedJ"] = j_cmd
    memo["lastAppliedW"] = w_cmd
    return {
        "u": w_cmd,
        "jCmd": j_cmd,
        "tau": w_cmd,
        "y_obs": [l_ref, v_ref, plan["stopReserve"], 0.0],
        "satInfo": sat_info,
        "lRef": l_ref,
        "vRef": v_ref,
    }
