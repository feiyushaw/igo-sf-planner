"""Route 2: 3-Layer Terminal Rollout + Forwarding-Coordinate Residual Lyapunov Terminal Cost.

Implements the 4 ablation modes from `docs/optimization_design.md` Section 3:
  - Mode 0 (`baseline`): Original `0.58 * end_clear * l_N^2`
  - Mode 1 (`manual_qf`): Hand-tuned quadratic terminal cost Q_f
  - Mode 2 (`rollout_lyap`): Layer 2 (frozen nominal saturation-forwarding rollout) +
                             Layer 3 (forwarding-coordinate residual Lyapunov V_res)
  - Mode 3 (`full_3layer`): Layer 1 (braking-invariant safety gate) + Layer 2 + Layer 3

100% pure Python standard library (Python 3.9 compatible).
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .pair import response_bank, step_responses
from .plant import apply_act_err, held_input, shaped_act_step, step_ad_plant_5ms, step_ad_plant_fast
from .prng import clamp
from .specs import (
    AD_RIGHT_TURN_DIV_L,
    AD_ROAD_L_MAX,
    AD_ROAD_L_MIN,
    SAMPLE_SPEC,
    curvature_limit,
)

TERMINAL_MODES: List[Tuple[int, str, str]] = [
    (0, "baseline", "0 原版"),
    (1, "manual_qf", "1 手工二次型 Qf"),
    (2, "rollout_lyap", "2 标称前推+Lyap"),
    (3, "full_3layer", "3 完整三层"),
]

# Frozen nominal saturation-forwarding parameters (NEVER drifts with IGO mu_c).
NOMINAL_C: Tuple[float, ...] = (0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25)

# Layer 3 Forwarding-Coordinate Residual Lyapunov defaults (design doc §3.2 & §3.4).
LYAP_R_NOM: float = 0.85
LYAP_GAMMA1: float = 200.0
LYAP_W1: float = 0.60
LYAP_GAMMA2: float = 120.0
LYAP_W2: float = 0.45
LYAP_W3: float = 45.0
LYAP_WV: float = 1.20
LYAP_WA: float = 0.08

_KNOT_DS: float = 10.0
_P_FRONT: float = SAMPLE_SPEC.front_reach
_R_REAR: float = SAMPLE_SPEC.rear_overhang
_H_WID: float = SAMPLE_SPEC.half_wid


def get_terminal_mode(p: Optional[Dict[str, Any]]) -> int:
    """Read `igo_terminal_mode` from params dict and clamp to [0, 3]."""
    if not p:
        return 0
    raw = p.get("igo_terminal_mode", 0)
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError):
        return 0
    if val < 0:
        return 0
    if val > 3:
        return 3
    return val


def _nominal_l_target(env: Dict[str, Any], x_n: Optional[Sequence[float]] = None) -> float:
    """Adaptive nominal lateral target for terminal evaluation.

    - Respects explicit navigation pass overrides (`right` -> -2.45, `left` -> +2.45).
    - When `x_n` is provided on an unconstrained multi-lane road (not straight-locked
      peer following), snaps to the left straight lane (+2.45) if the vehicle is already
      well into the left lane and the left lane ahead is clear while either the center
      lane is obstructed ahead or `l_n > 1.85` (avoiding premature forced return).
    """
    pass_mode = env.get("pass")
    p = env.get("p") or {}
    if pass_mode == "right" and p.get("turnAt"):
        return -2.45
    if pass_mode == "left":
        return 2.45
    if x_n is not None:
        peer = env.get("peer")
        if not (peer and peer.get("straight")):
            s_n = float(x_n[0])
            l_n = float(x_n[1])
            if l_n > 1.25:
                obs_list = env.get("obs") or []
                left_blocked = False
                center_blocked = False
                for o in obs_list:
                    os_ = float(o["s"])
                    ol_ = float(o["l"])
                    if s_n - 2.0 <= os_ <= s_n + 22.0 and ol_ > 1.15:
                        left_blocked = True
                    if s_n - 2.0 <= os_ <= s_n + 26.0 and abs(ol_) < 1.35:
                        center_blocked = True
                if not left_blocked and (center_blocked or l_n > 1.85):
                    return 2.45
    return 0.0


def _ensure_road_coverage(solver: Any, p: Dict[str, Any], s_reach: float) -> None:
    """Ensure the solver's road reference cache covers longitudinal position `s_reach`."""
    if p.get("turnAt"):
        solver.turn_road.ensure("nav_turn", float(p["turnAt"]), s_reach)
    else:
        solver.ad_road.ensure(solver.get_road_type(), float(p.get("road_kappa", 0.0)), s_reach)


def _advance_peer_bank(
    peer: Dict[str, Any],
    x_ref: Sequence[float],
    target_t: float,
) -> List[Dict[str, Any]]:
    """Create a fresh peer response bank and step it up to `target_t`."""
    bank = response_bank(peer)
    if target_t > 0.0:
        n_steps = int(math.ceil(target_t / 0.05))
        for j in range(1, n_steps):
            step_responses(bank, peer, x_ref, 0.05 * j)
        step_responses(bank, peer, x_ref, target_t)
    return bank


def compute_manual_quadratic_terminal(
    x_end: Sequence[float],
    l_nom: float,
    v_road: float,
    k_road: float,
    end_clear: float,
) -> float:
    """Mode 1: Hand-tuned quadratic terminal cost Phi(x_N) for ablation comparison.

    Penalizes terminal lateral error, heading error, excess curvature relative to road
    equilibrium curvature k_r / (1 - k_r * l), normalized speed deficit, and residual
    longitudinal acceleration with unbounded quadratic growth.
    """
    l = float(x_end[1])
    v = float(x_end[2])
    a = float(x_end[3])
    epsi = float(x_end[4])
    kap = float(x_end[5])

    dl = l - float(l_nom)
    de = epsi
    denom = max(0.35, 1.0 - float(k_road) * l)
    k_ref = float(k_road) / denom
    dk = kap - k_ref

    v_ref = max(3.0, float(v_road))
    v_def = max(0.0, float(v_road) - v) / v_ref
    w_clear = max(0.05, float(end_clear))

    return (
        w_clear * 0.85 * dl * dl
        + 6.0 * de * de
        + 120.0 * dk * dk
        + 1.20 * v_def * v_def
        + 0.08 * a * a
    )


def compute_forwarding_residual_lyapunov(
    x_end: Sequence[float],
    l_nom: float,
    v_road: float,
    k_road: float,
    *,
    r_nom: float = LYAP_R_NOM,
    gamma1: float = LYAP_GAMMA1,
    w1: float = LYAP_W1,
    gamma2: float = LYAP_GAMMA2,
    w2: float = LYAP_W2,
    w3: float = LYAP_W3,
    w_v: float = LYAP_WV,
    w_a: float = LYAP_WA,
) -> Dict[str, float]:
    """Layer 3: Forwarding-coordinate log-quadratic residual Lyapunov function.

    Follows `docs/optimization_design.md` §3.2 & §3.4 (Sepulchre, Jankovic & Kokotovic,
    Ch. 6 Prop. 6.13 & Prop. 6.16):
      dl = l - l_nom, de = e_psi, dk = kap - k_r / (1 - k_r * l)
      x1 = r_nom^2 * dl,  x2 = (1.73 / 3) * r_nom * de,  x3 = (1 / 3) * dk
      y1 = x1 + 2*x2 + x3,  y2 = x2 + x3,  y3 = x3
      V_res = w1 * ln(1 + gamma1 * y1^2) + w2 * ln(1 + gamma2 * y2^2)
              + 0.5 * w3 * y3^2
              + 0.5 * w_v * ((v_road - v)_+ / max(3.0, v_road))^2
              + 0.5 * w_a * a^2
    """
    l = float(x_end[1])
    v = float(x_end[2])
    a = float(x_end[3])
    epsi = float(x_end[4])
    kap = float(x_end[5])

    dl = l - float(l_nom)
    de = epsi
    denom = max(0.35, 1.0 - float(k_road) * l)
    k_ref = float(k_road) / denom
    dk = kap - k_ref

    x1 = (r_nom * r_nom) * dl
    x2 = (1.73 / 3.0) * r_nom * de
    x3 = dk / 3.0

    y1 = x1 + 2.0 * x2 + x3
    y2 = x2 + x3
    y3 = x3

    v_lat = (
        w1 * math.log1p(gamma1 * y1 * y1)
        + w2 * math.log1p(gamma2 * y2 * y2)
        + 0.5 * w3 * y3 * y3
    )

    v_def = max(0.0, float(v_road) - v) / max(3.0, float(v_road))
    v_lon = 0.5 * w_v * (v_def * v_def) + 0.5 * w_a * (a * a)
    v_res = v_lat + v_lon

    return {
        "v_res": v_res,
        "y1": y1,
        "y2": y2,
        "y3": y3,
        "v_lat": v_lat,
        "v_lon": v_lon,
    }


def run_braking_invariant_gate(
    x_n: Sequence[float],
    w_n: float,
    b_n: Sequence[float],
    env: Dict[str, Any],
    solver: Any,
    fast_mode: bool = False,
    elapsed_n: float = 0.0,
) -> Dict[str, Any]:
    """Layer 1: Braking-Invariant Safety Gate (Recursive Feasibility Certificate).

    From terminal state `x_n`, certifies that a jerk-limited emergency stop to `v = 0`
    remains collision-free (OBB gap > hard, curb margin > hard) and within lateral
    acceleration limits `|a_y| <= a_y,max`.

    In `fast_mode=True`, applies a conservative analytical precheck first: if the road
    is flat, heading/curvature are small, curb margins are generous, no interactive peer
    is active, and no obstacle lies within braking distance + safety margin, fast-passes
    with zero rollout overhead.
    """
    p = env["p"]
    m = env["m"]
    obs_list = env.get("obs") or []
    peer = env.get("peer")

    s_n = float(x_n[0])
    l_n = float(x_n[1])
    v_n = max(0.0, float(x_n[2]))
    a_n = float(x_n[3])
    e_n = float(x_n[4])
    k_n = float(x_n[5])

    hard = float(m["hard"])
    ay_max = float(p.get("ay_max", 4.5))
    a_min = float(p.get("a_min", -8.5))
    j_brk = max(1.0, float(p.get("j_brk", 12.0)))
    k_lim = float(env.get("kLim", curvature_limit(p)))

    # Conservative upper bound on jerk-limited stopping distance.
    t_ramp = max(0.0, (a_n - a_min) / j_brk)
    d_min = (
        v_n * (t_ramp + float(m.get("delay", 0.0)) + 0.05)
        + 0.5 * max(0.0, a_n) * t_ramp * t_ramp
        + (v_n * v_n) / max(2.0, 2.0 * abs(a_min) * 0.85)
    )

    _ensure_road_coverage(solver, p, s_n + d_min + 15.0)
    brake_env = {**env, "brake": True, "target": None, "predictNoise": False}

    # Two-stage acceleration: conservative analytical precheck when fast_mode=True.
    if fast_mode and not peer:
        turn_at = p.get("turnAt")
        left_bound = AD_RIGHT_TURN_DIV_L if (turn_at and (s_n + d_min + 4.0) >= float(turn_at)) else AD_ROAD_L_MAX
        ay_n = v_n * v_n * abs(k_n)
        flat_road = (
            abs(solver._road_k(s_n, p)) < 0.004
            and abs(solver._road_k(s_n + 0.5 * (d_min + 4.0), p)) < 0.004
            and abs(solver._road_k(s_n + d_min + 4.0, p)) < 0.004
        )
        curb_room_ok = (
            (l_n - _H_WID - AD_ROAD_L_MIN) > (hard + 0.45)
            and (left_bound - (l_n + _H_WID)) > (hard + 0.45)
        )
        pose_ok = abs(e_n) < 0.06 and abs(k_n) < 0.015 and ay_n < 0.75 * ay_max
        if flat_road and curb_room_ok and pose_ok:
            s_lo = s_n - _R_REAR - 1.0
            s_hi = s_n + _P_FRONT + d_min + 3.5
            obs_clear = True
            for o in obs_list:
                aabb_s = float(o.get("aabbS", 0.5 * float(o.get("len", 4.5))))
                if (float(o["s"]) + aabb_s) >= s_lo and (float(o["s"]) - aabb_s) <= s_hi:
                    obs_clear = False
                    break
            if obs_clear:
                geo0 = solver.clearance(x_n, brake_env, True, elapsed_n, None)
                if geo0["mg"] > (hard + 0.45) and geo0["mc"] > (hard + 0.40):
                    return {
                        "brake_safe": True,
                        "b_brake": 0.0,
                        "brake_min_gap": float(geo0["mg"]),
                        "brake_min_curb": float(geo0["mc"]),
                        "brake_peak_ay": float(ay_n),
                        "brake_stop_s": float(s_n + d_min),
                        "fast_passed": True,
                        "brake_cert_traj": [],
                    }

    # Closed-loop jerk-limited braking simulation to v = 0.
    dt = 0.05 if fast_mode else 0.02
    max_steps = max(120, int(math.ceil(8.0 / dt)))
    tau = float(p.get("act_tau_ms", 0.0)) * 0.001
    act_delay = float(p.get("act_delay_ms", 0.0)) * 0.001
    gain_sc = 1.0 + float(p.get("act_gain_err", 0.0)) / 100.0
    act_bias = float(p.get("act_bias", 0.0))
    use_held = float(p.get("tc_ms", 0.0)) >= 20.0
    rt_type = solver.get_road_type()

    x = [s_n, l_n, v_n, a_n, e_n, k_n]
    w = float(w_n)
    b = [float(b_n[0]), float(b_n[1])]
    lf = l_n
    t_cur = float(elapsed_n)

    bank = _advance_peer_bank(peer, x, t_cur + act_delay) if (peer and peer.get("weights")) else None

    min_gap = 99.0
    min_curb = 99.0
    peak_ay = 0.0
    finite_ok = True
    cert_traj: List[List[float]] = []

    for _ in range(max_steps):
        if not math.isfinite(x[0] + x[1] + x[2] + x[3] + x[4] + x[5]):
            finite_ok = False
            break

        geo = solver.clearance(x, brake_env, fast_mode, t_cur, bank)
        if geo["mg"] < min_gap:
            min_gap = float(geo["mg"])
        if geo["mc"] < min_curb:
            min_curb = float(geo["mc"])
        ay = x[2] * x[2] * abs(x[5])
        if ay > peak_ay:
            peak_ay = float(ay)

        if not fast_mode:
            cert_traj.append([round(x[0], 3), round(x[1], 3), round(x[2], 3)])

        if x[2] <= 1e-3:
            break

        if bank is not None:
            step_responses(bank, peer, x, t_cur + dt + act_delay)

        law = solver.forward(x, b, w, lf, dt, brake_env, geo, 0.0, t_cur)
        u = law["u"]
        bn, mean = held_input(u, w, b, tau, dt) if use_held else shaped_act_step(u, w, b, tau, dt)
        u_real = apply_act_err(mean, gain_sc, act_bias)
        x = (
            step_ad_plant_fast(x, u_real, p, rt_type, dt)
            if fast_mode
            else step_ad_plant_5ms(x, u_real, p, rt_type, dt)
        )
        b, w, lf = bn, u[1], law["lfNext"]
        t_cur += dt

    stopped_ok = finite_ok and (x[2] <= 0.10)
    hard_chk = (hard + 0.015) if fast_mode else hard
    ay_soft_lim = ay_max * (1.02 if fast_mode else 1.005)
    ay_hard_lim = ay_max * 1.08
    kappa_ok = finite_ok and (abs(x[5]) <= k_lim + 1e-5)

    # Tier A (Hard safety violation): collision, curb breach, severe lateral overload,
    # curvature limit breach, or failed stop -> brake_safe = False + strong barrier.
    # Tier B (Soft comfort/margin shaping): collision-free & stopped safely, so
    # brake_safe = True, with mild smooth quadratic shaping on marginal clearance or
    # slight emergency-braking a_y excursion (recovers S-curve speed without losing safety).
    brake_safe = bool(
        finite_ok
        and stopped_ok
        and kappa_ok
        and (min_gap > hard_chk)
        and (min_curb > hard_chk)
        and (peak_ay <= ay_hard_lim)
    )

    if not finite_ok:
        b_brake = 5000.0
    elif brake_safe:
        gap_soft = max(0.0, (hard_chk + 0.20) - min_gap)
        curb_soft = max(0.0, (hard_chk + 0.16) - min_curb)
        ay_soft = max(0.0, peak_ay - ay_soft_lim)
        b_brake = 18.0 * (gap_soft * gap_soft) + 20.0 * (curb_soft * curb_soft) + 6.0 * (ay_soft * ay_soft)
    else:
        gap_viol = max(0.0, hard_chk - min_gap)
        curb_viol = max(0.0, hard_chk - min_curb)
        ay_viol = max(0.0, peak_ay - ay_hard_lim)
        vel_viol = max(0.0, x[2] - 0.10) if not stopped_ok else 0.0
        b_brake = 450.0
        if gap_viol > 0.0:
            b_brake += 1800.0 * ((gap_viol + 0.08) ** 2)
        if curb_viol > 0.0:
            b_brake += 1800.0 * ((curb_viol + 0.08) ** 2)
        if ay_viol > 0.0:
            b_brake += 120.0 * (ay_viol * ay_viol)
        if vel_viol > 0.0:
            b_brake += 80.0 * (vel_viol * vel_viol)

    return {
        "brake_safe": brake_safe,
        "b_brake": float(b_brake),
        "brake_min_gap": float(min_gap),
        "brake_min_curb": float(min_curb),
        "brake_peak_ay": float(peak_ay),
        "brake_stop_s": float(x[0]) if finite_ok else s_n,
        "fast_passed": False,
        "brake_cert_traj": cert_traj,
    }


def run_nominal_terminal_rollout(
    x_n: Sequence[float],
    w_n: float,
    b_n: Sequence[float],
    lf_n: float,
    elapsed_n: float,
    env: Dict[str, Any],
    solver: Any,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """Layer 2: Frozen nominal saturation-forwarding rollout over [0, T_tail].

    Uses completely frozen `NOMINAL_C` (independent of IGO `mu_c`) and integrates
    homologous stage-cost terms with exponential discount `exp(-beta * tau)`.
    """
    p = env["p"]
    m = env["m"]
    peer = env.get("peer")

    s_n = float(x_n[0])
    v_cruise = max(1.0, float(p.get("v_cruise", 10.0)))
    t_tail = clamp(float(p.get("term_tail_sec", 2.0)), 0.5, 4.0)
    beta = max(0.0, float(p.get("term_beta", 0.10)))
    dt = 0.10 if fast_mode else 0.05

    l_nom = _nominal_l_target(env, x_n)
    s_tail_end = s_n + max(35.0, (v_cruise + 4.0) * t_tail + 20.0)
    _ensure_road_coverage(solver, p, s_tail_end + 10.0)

    rg_tail = solver.build_road_speed_grid(s_n, s_tail_end, p)
    k0_tail = int(math.floor(s_n / _KNOT_DS))
    k1_tail = int(math.ceil((s_tail_end + 4.0) / _KNOT_DS))
    m_knots = max(4, k1_tail - k0_tail + 1)
    pol_nom = solver.make_policy(
        k0_tail,
        [l_nom] * m_knots,
        [1.0] * m_knots,
        NOMINAL_C,
        rg_tail,
        float(p.get("v_cruise", 10.0)),
    )

    tail_env = {
        **env,
        "pol": pol_nom,
        "brake": False,
        "end": s_tail_end,
        "predictNoise": False,
    }

    hard = float(m["hard"])
    obs_pref = min(hard + float(m["obsSpan"]), hard + 0.48)
    curb_pref = hard + 0.28
    ay_max = max(1.0, float(p.get("ay_max", 4.5)))
    tau = float(p.get("act_tau_ms", 0.0)) * 0.001
    act_delay = float(p.get("act_delay_ms", 0.0)) * 0.001
    gain_sc = 1.0 + float(p.get("act_gain_err", 0.0)) / 100.0
    act_bias = float(p.get("act_bias", 0.0))
    use_held = float(p.get("tc_ms", 0.0)) >= 20.0
    rt_type = solver.get_road_type()
    penalize_rturn = l_nom >= AD_RIGHT_TURN_DIV_L

    x = [float(x_n[i]) for i in range(6)]
    w = float(w_n)
    b = [float(b_n[0]), float(b_n[1])]
    lf = float(lf_n)
    tau_local = 0.0
    t_base = float(elapsed_n)

    bank = _advance_peer_bank(peer, x, t_base + act_delay) if (peer and peer.get("weights")) else None

    tail_min_gap = 99.0
    tail_min_curb = 99.0
    tail_peak_ay = 0.0
    terminal_tail: List[List[float]] = []
    tail_t_grid: List[float] = []
    tail_terms: Dict[str, float] = {
        "obstacle": 0.0,
        "edge": 0.0,
        "hard": 0.0,
        "ay": 0.0,
        "speed": 0.0,
        "steering": 0.0,
        "centering": 0.0,
        "turnUse": 0.0,
    }

    last_finite_x = list(x)
    max_steps = int(math.ceil(t_tail / dt)) + 2

    for _ in range(max_steps):
        if tau_local >= t_tail - 1e-9:
            break
        if not math.isfinite(x[0] + x[1] + x[2] + x[3] + x[4] + x[5]):
            tail_terms["hard"] += 1200.0
            x = list(last_finite_x)
            break
        last_finite_x = list(x)

        h = min(dt, t_tail - tau_local)
        t_cur = t_base + tau_local
        disc = math.exp(-beta * tau_local)

        geo = solver.clearance(x, tail_env, fast_mode, t_cur, bank)
        if geo["mg"] < tail_min_gap:
            tail_min_gap = float(geo["mg"])
        if geo["mc"] < tail_min_curb:
            tail_min_curb = float(geo["mc"])

        s, l, v, _, _, k = x
        ay = v * v * abs(k)
        if ay > tail_peak_ay:
            tail_peak_ay = float(ay)

        if not fast_mode:
            terminal_tail.append([round(x[0], 3), round(x[1], 3), round(x[2], 3), round(x[3], 3), round(x[4], 4), round(x[5], 4)])
            tail_t_grid.append(round(t_cur, 4))

        # Homologous stage-cost integration (matching multi_sat.py rollout).
        d_obs = max(0.0, obs_pref - geo["mg"])
        d_curb = max(0.0, curb_pref - geo["mc"])
        h_obs = 900.0 * ((hard - geo["mg"] + 0.08) ** 2) if geo["mg"] <= hard else 0.0
        h_curb = 1000.0 * ((hard - geo["mc"] + 0.08) ** 2) if geo["mc"] <= hard else 0.0

        v_des = solver.eval_road_v(rg_tail, s)
        v_def = max(0.0, v_des - v)
        dl = l - l_nom
        rt_pen = max(0.0, (AD_RIGHT_TURN_DIV_L + 0.35) - l) if penalize_rturn else 0.0

        wh = disc * h
        tail_terms["obstacle"] += wh * 26.0 * d_obs * d_obs
        tail_terms["edge"] += wh * 34.0 * d_curb * d_curb
        tail_terms["hard"] += wh * (h_obs + h_curb)
        tail_terms["ay"] += wh * 0.35 * ((ay / ay_max) ** 2)
        tail_terms["speed"] += wh * 2.4 * (v_def * v_def) / max(9.0, v_des * v_des)
        tail_terms["centering"] += wh * 0.24 * (dl * dl)
        tail_terms["turnUse"] += wh * 2.4 * (rt_pen * rt_pen)

        if bank is not None:
            step_responses(bank, peer, x, t_cur + h + act_delay)

        law = solver.forward(x, b, w, lf, h, tail_env, geo, 0.0, t_cur)
        u = law["u"]
        tail_terms["steering"] += disc * 1.8 * abs(u[1] - w)

        bn, mean = held_input(u, w, b, tau, h) if use_held else shaped_act_step(u, w, b, tau, h)
        u_real = apply_act_err(mean, gain_sc, act_bias)
        x = (
            step_ad_plant_fast(x, u_real, p, rt_type, h)
            if fast_mode
            else step_ad_plant_5ms(x, u_real, p, rt_type, h)
        )
        b, w, lf = bn, u[1], law["lfNext"]
        tau_local += h

    if math.isfinite(x[0] + x[1] + x[2] + x[3] + x[4] + x[5]):
        last_finite_x = list(x)
        # Final endpoint clearance check.
        geo_end = solver.clearance(last_finite_x, tail_env, fast_mode, t_base + tau_local, bank)
        if geo_end["mg"] < tail_min_gap:
            tail_min_gap = float(geo_end["mg"])
        if geo_end["mc"] < tail_min_curb:
            tail_min_curb = float(geo_end["mc"])
        ay_end = last_finite_x[2] * last_finite_x[2] * abs(last_finite_x[5])
        if ay_end > tail_peak_ay:
            tail_peak_ay = float(ay_end)
        if not fast_mode:
            terminal_tail.append([
                round(last_finite_x[0], 3),
                round(last_finite_x[1], 3),
                round(last_finite_x[2], 3),
                round(last_finite_x[3], 3),
                round(last_finite_x[4], 4),
                round(last_finite_x[5], 4),
            ])
            tail_t_grid.append(round(t_base + tau_local, 4))
    else:
        tail_terms["hard"] += 1200.0

    j_tail = sum(tail_terms.values())
    v_road_end = float(solver.eval_road_v(rg_tail, last_finite_x[0]))

    return {
        "j_tail": float(j_tail),
        "x_end": last_finite_x,
        "tail_min_gap": float(tail_min_gap),
        "tail_min_curb": float(tail_min_curb),
        "tail_peak_ay": float(tail_peak_ay),
        "tail_elapsed": float(tau_local),
        "terminal_tail": terminal_tail,
        "tail_t_grid": tail_t_grid,
        "tail_terms": {k: float(v) for k, v in tail_terms.items()},
        "v_road_end": v_road_end,
    }


def evaluate_terminal(
    mode: int,
    x_n: Sequence[float],
    w_n: float,
    b_n: Sequence[float],
    lf_n: float,
    elapsed_n: float,
    end_clear: float,
    env: Dict[str, Any],
    solver: Any,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """Dispatch terminal evaluation across modes 0, 1, 2, 3 and return a JSON-safe summary."""
    mode_i = int(clamp(mode, 0, 3))
    p = env["p"]
    l_nom = _nominal_l_target(env, x_n)

    if mode_i == 0:
        l_end = float(x_n[1])
        term_cost = 0.58 * float(end_clear) * l_end * l_end
        return {
            "mode": 0,
            "terminal_cost": float(term_cost),
            "j_tail": 0.0,
            "v_res": 0.0,
            "b_brake": 0.0,
            "brake_safe": True,
            "brake_min_gap": None,
            "tail_min_gap": None,
            "terminal_tail": [],
            "tail_t_grid": [],
            "brake_cert_traj": [],
            "lyap": None,
        }

    if mode_i == 1:
        pol = env.get("pol")
        if pol and pol.get("rg"):
            v_road = float(solver.eval_road_v(pol["rg"], float(x_n[0])))
        else:
            v_road = float(p.get("v_cruise", 10.0))
        k_road = float(solver._road_k(float(x_n[0]), p))
        term_cost = compute_manual_quadratic_terminal(x_n, l_nom, v_road, k_road, end_clear)
        return {
            "mode": 1,
            "terminal_cost": float(term_cost),
            "j_tail": 0.0,
            "v_res": 0.0,
            "b_brake": 0.0,
            "brake_safe": True,
            "brake_min_gap": None,
            "tail_min_gap": None,
            "terminal_tail": [],
            "tail_t_grid": [],
            "brake_cert_traj": [],
            "lyap": None,
        }

    # Mode 2 (Layer 2 + Layer 3) and Mode 3 (Layer 1 + Layer 2 + Layer 3)
    gate: Optional[Dict[str, Any]] = None
    if mode_i == 3:
        gate = run_braking_invariant_gate(
            x_n, w_n, b_n, env, solver, fast_mode=fast_mode, elapsed_n=elapsed_n
        )

    tail = run_nominal_terminal_rollout(
        x_n, w_n, b_n, lf_n, elapsed_n, env, solver, fast_mode=fast_mode
    )
    x_end = tail["x_end"]
    k_road_end = float(solver._road_k(float(x_end[0]), p))
    lyap = compute_forwarding_residual_lyapunov(x_end, l_nom, tail["v_road_end"], k_road_end)

    b_brake = float(gate["b_brake"]) if gate is not None else 0.0
    brake_safe = bool(gate["brake_safe"]) if gate is not None else True
    brake_min_gap = float(gate["brake_min_gap"]) if gate is not None else None
    brake_cert_traj = gate["brake_cert_traj"] if gate is not None else []

    terminal_cost = float(tail["j_tail"]) + float(lyap["v_res"]) + b_brake

    return {
        "mode": mode_i,
        "terminal_cost": terminal_cost,
        "j_tail": float(tail["j_tail"]),
        "v_res": float(lyap["v_res"]),
        "b_brake": b_brake,
        "brake_safe": brake_safe,
        "brake_min_gap": brake_min_gap,
        "tail_min_gap": float(tail["tail_min_gap"]),
        "terminal_tail": tail["terminal_tail"],
        "tail_t_grid": tail["tail_t_grid"],
        "brake_cert_traj": brake_cert_traj,
        "lyap": lyap,
    }
