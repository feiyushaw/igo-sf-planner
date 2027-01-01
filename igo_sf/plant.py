"""6D curved-road Frenet plant dynamics + 4-layer sensor/actuator loop matching HTML demo 1:1."""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .prng import clamp, randn, sat
from .road import road_k
from .specs import curvature_limit

_SQRT35 = math.sqrt(3.0 / 5.0)
GL_C = (0.5 * (1.0 - _SQRT35), 0.5, 0.5 * (1.0 + _SQRT35))
GL_W = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)


def plant_deriv(
    state: Sequence[float],
    act_real: Sequence[float],
    p: Dict[str, Any],
    road_type: str = "straight",
    ext_force: Optional[Dict[str, float]] = None,
) -> List[float]:
    s, l, v, a, epsi, kap = state
    v_cl = v if v > 0.0 else 0.0
    kr = road_k(s, p, road_type)
    one_minus_kl = max(0.25, 1.0 - kr * l)
    a_min = float(p.get("a_min", -8.5))
    k_lim = curvature_limit(p)
    j = float(act_real[0])
    dkap = float(act_real[1])

    if a >= 3.0 and j > 0.0:
        j = 0.0
    elif a <= a_min and j < 0.0:
        j = 0.0
    if kap >= k_lim and dkap > 0.0:
        dkap = 0.0
    elif kap <= -k_lim and dkap < 0.0:
        dkap = 0.0

    fx = ext_force["fx"] if ext_force else 0.0
    fy = ext_force["fy"] if ext_force else 0.0
    dv = a + 0.35 * fx
    if v <= 0.0 and dv < 0.0:
        dv = 0.0
    dl_ext = 0.42 * fy
    dpsi_ext = (0.28 * fy) / v_cl if v_cl > 0.5 else 0.0
    dkap_ext = 0.012 * fy

    ds = (v_cl * math.cos(epsi)) / one_minus_kl
    dl = v_cl * math.sin(epsi) + dl_ext
    ay_drift = float(p.get("ay_drift", 0.0))
    depsi = v_cl * kap - kr * ds + ((ay_drift / v_cl) if v_cl > 0.5 and ay_drift != 0.0 else 0.0) + dpsi_ext
    return [ds, dl, dv, j, depsi, dkap + dkap_ext]


def step_ad_plant_5ms(
    x: Sequence[float],
    u: Sequence[float],
    p: Dict[str, Any],
    road_type: str = "straight",
    h: float = 0.005,
    ext_force: Optional[Dict[str, float]] = None,
) -> List[float]:
    k_lim = curvature_limit(p)
    a_min = float(p.get("a_min", -8.5))
    a = plant_deriv(x, u, p, road_type, ext_force)
    xb = [x[i] + 0.5 * h * a[i] for i in range(6)]
    b = plant_deriv(xb, u, p, road_type, ext_force)
    xc = [x[i] + 0.5 * h * b[i] for i in range(6)]
    c = plant_deriv(xc, u, p, road_type, ext_force)
    xd = [x[i] + h * c[i] for i in range(6)]
    d = plant_deriv(xd, u, p, road_type, ext_force)
    y = [x[i] + (h / 6.0) * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]) for i in range(6)]
    y[2] = max(0.0, y[2])
    y[3] = clamp(y[3], a_min, 3.0)
    y[5] = sat(y[5], k_lim)
    if y[2] == 0.0 and y[3] < 0.0:
        y[3] = 0.0
    return y


def step_ad_plant_fast(
    x: Sequence[float],
    u: Sequence[float],
    p: Dict[str, Any],
    road_type: str,
    h: float,
) -> List[float]:
    k_lim = curvature_limit(p)
    a_min = float(p.get("a_min", -8.5))
    k1 = plant_deriv(x, u, p, road_type, None)
    xm = [
        x[0] + 0.5 * h * k1[0],
        x[1] + 0.5 * h * k1[1],
        max(0.0, x[2] + 0.5 * h * k1[2]),
        clamp(x[3] + 0.5 * h * k1[3], a_min, 3.0),
        x[4] + 0.5 * h * k1[4],
        sat(x[5] + 0.5 * h * k1[5], k_lim),
    ]
    k2 = plant_deriv(xm, u, p, road_type, None)
    y = [
        x[0] + h * k2[0],
        x[1] + h * k2[1],
        max(0.0, x[2] + h * k2[2]),
        clamp(x[3] + h * k2[3], a_min, 3.0),
        x[4] + h * k2[4],
        sat(x[5] + h * k2[5], k_lim),
    ]
    if y[2] == 0.0 and y[3] < 0.0:
        y[3] = 0.0
    return y


def apply_act_err(val: Sequence[float], gain_scale: float, act_bias: float) -> List[float]:
    return [val[0] * gain_scale, val[1] * gain_scale + act_bias]


def shaped_act_step(
    u_cur: Sequence[float],
    prev_w: float,
    act_last: Sequence[float],
    tau: float,
    dt_step: float = 0.005,
) -> Tuple[List[float], List[float]]:
    u0, u1 = float(u_cur[0]), float(u_cur[1])
    if tau <= 1e-6:
        return [u0, u1], [u0, 0.5 * (prev_w + u1)]
    d = -math.expm1(-dt_step / tau)
    r_end = 1.0 - d
    r_avg = (d * tau) / dt_step
    end = [u0 + (act_last[0] - u0) * r_end, u1 + (act_last[1] - u1) * r_end]
    avg = [u0 + (act_last[0] - u0) * r_avg, u1 + (act_last[1] - u1) * r_avg]
    h = dt_step / tau
    corr = 0.0
    for gi in range(3):
        r = GL_C[gi]
        w = GL_W[gi]
        corr += w * math.exp(-h * (1.0 - r)) * (1.0 - r * r * (3.0 - 2.0 * r))
    end[1] += h * (prev_w - u1) * corr
    avg[1] = 0.5 * (prev_w + u1) - (end[1] - act_last[1]) / h
    return end, avg


def held_input(
    u: Sequence[float],
    w: float,
    b: Sequence[float],
    tau: float,
    h: float,
) -> Tuple[List[float], List[float]]:
    dt = 0.005
    end, mean = shaped_act_step(u, w, b, tau, dt)
    hold = h - dt
    if hold <= 0.0:
        return end, mean
    alpha = -math.expm1(-hold / tau) if tau > 1e-6 else 1.0
    for i in range(2):
        d = end[i] - u[i]
        mean[i] = (mean[i] * dt + u[i] * hold + d * tau * alpha) / h
        end[i] = u[i] + d * (1.0 - alpha)
    return end, mean


def rk4_coupled_step(
    s: Sequence[float],
    act_state: Sequence[float],
    v_delayed: Sequence[float],
    tau_a: float,
    gain_scale: float,
    act_bias: float,
    ext_force: Optional[Dict[str, float]],
    dt: float,
    plant_params: Dict[str, Any],
    road_type: str,
) -> Tuple[List[float], List[float]]:
    k_lim = curvature_limit(plant_params)
    a_min = float(plant_params.get("a_min", -8.5))
    if tau_a <= 1e-6:
        real_val = apply_act_err(v_delayed, gain_scale, act_bias)
        k1 = plant_deriv(s, real_val, plant_params, road_type, ext_force)
        s2 = [s[i] + 0.5 * dt * k1[i] for i in range(6)]
        k2 = plant_deriv(s2, real_val, plant_params, road_type, ext_force)
        s3 = [s[i] + 0.5 * dt * k2[i] for i in range(6)]
        k3 = plant_deriv(s3, real_val, plant_params, road_type, ext_force)
        s4 = [s[i] + dt * k3[i] for i in range(6)]
        k4 = plant_deriv(s4, real_val, plant_params, road_type, ext_force)
        s_next = [clamp(s[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]), -1e6, 1e6) for i in range(6)]
        s_next[2] = max(0.0, s_next[2])
        s_next[3] = clamp(s_next[3], a_min, 3.0)
        s_next[5] = sat(s_next[5], k_lim)
        if s_next[2] == 0.0 and s_next[3] < 0.0:
            s_next[3] = 0.0
        return s_next, [v_delayed[0], v_delayed[1]]

    def a_dot(a_val: Sequence[float]) -> List[float]:
        return [(v_delayed[0] - a_val[0]) / tau_a, (v_delayed[1] - a_val[1]) / tau_a]

    ka1 = a_dot(act_state)
    k1 = plant_deriv(s, apply_act_err(act_state, gain_scale, act_bias), plant_params, road_type, ext_force)

    a2 = [act_state[0] + 0.5 * dt * ka1[0], act_state[1] + 0.5 * dt * ka1[1]]
    ka2 = a_dot(a2)
    s2 = [s[i] + 0.5 * dt * k1[i] for i in range(6)]
    k2 = plant_deriv(s2, apply_act_err(a2, gain_scale, act_bias), plant_params, road_type, ext_force)

    a3 = [act_state[0] + 0.5 * dt * ka2[0], act_state[1] + 0.5 * dt * ka2[1]]
    ka3 = a_dot(a3)
    s3 = [s[i] + 0.5 * dt * k2[i] for i in range(6)]
    k3 = plant_deriv(s3, apply_act_err(a3, gain_scale, act_bias), plant_params, road_type, ext_force)

    a4 = [act_state[0] + dt * ka3[0], act_state[1] + dt * ka3[1]]
    ka4 = a_dot(a4)
    s4 = [s[i] + dt * k3[i] for i in range(6)]
    k4 = plant_deriv(s4, apply_act_err(a4, gain_scale, act_bias), plant_params, road_type, ext_force)

    s_next = [clamp(s[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]), -1e6, 1e6) for i in range(6)]
    s_next[2] = max(0.0, s_next[2])
    s_next[3] = clamp(s_next[3], a_min, 3.0)
    s_next[5] = sat(s_next[5], k_lim)
    if s_next[2] == 0.0 and s_next[3] < 0.0:
        s_next[3] = 0.0
    act_next = [
        act_state[0] + (dt / 6.0) * (ka1[0] + 2.0 * ka2[0] + 2.0 * ka3[0] + ka4[0]),
        act_state[1] + (dt / 6.0) * (ka1[1] + 2.0 * ka2[1] + 2.0 * ka3[1] + ka4[1]),
    ]
    return s_next, act_next


def observe_vehicle(delayed_true: Sequence[float], p: Dict[str, Any], rng: Callable[[], float]) -> List[float]:
    gs = 1.0 + float(p.get("obs_gain_err", 0.0)) / 100.0
    sig_l = float(p.get("sig_l", 0.0))
    sig_psi = float(p.get("sig_psi", 0.0))
    bias_psi = float(p.get("bias_psi", 0.0))
    return [
        delayed_true[0],
        gs * delayed_true[1] + (sig_l * randn(rng) if sig_l else 0.0),
        max(0.0, delayed_true[2] + (sig_l * 0.5 * randn(rng) if sig_l else 0.0)),
        delayed_true[3],
        gs * delayed_true[4] + bias_psi + (sig_psi * randn(rng) if sig_psi else 0.0),
        delayed_true[5] + (sig_psi * 0.25 * randn(rng) if sig_psi else 0.0),
    ]
