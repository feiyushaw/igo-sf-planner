"""Exact world-frame 4-axis OBB SAT, differentiable Soft-SAT (iLQR), and 4-corner curb checks."""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prng import clamp
from .road import RoadRefCache, RoadSample
from .specs import (
    AD_RIGHT_TURN_DIV_L,
    AD_ROAD_L_MAX,
    AD_ROAD_L_MIN,
    SAMPLE_SPEC,
)


def prep_world_obs(obs_list: Sequence[Dict[str, Any]], road: RoadRefCache) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for o in obs_list:
        yaw_r = math.radians(o["yawDeg"])
        wx, wy, yaw_w, _, _ = road.frenet_to_world(o["s"], o["l"], yaw_r)
        cy = abs(math.cos(yaw_r))
        sy = abs(math.sin(yaw_r))
        length = float(o["len"])
        wid = float(o["wid"])
        aabb_s = 0.5 * (length * cy + wid * sy)
        aabb_l = 0.5 * (length * sy + wid * cy)
        wo = dict(o)
        wo.update({
            "wx": wx,
            "wy": wy,
            "yawW": yaw_w,
            "bx": math.cos(yaw_w),
            "by": math.sin(yaw_w),
            "rBound": math.hypot(length * 0.5, wid * 0.5),
            "aabbS": aabb_s,
            "aabbL": aabb_l,
        })
        out.append(wo)
    return out


def vehicle_box(s: float, l: float, v: float, e: float) -> Dict[str, Any]:
    """Straight-road peer vehicle OBB matching `vehicleBox` in HTML demo."""
    bx = math.cos(e)
    by = math.sin(e)
    return {
        "wx": s + SAMPLE_SPEC.com_offset * bx,
        "wy": l + SAMPLE_SPEC.com_offset * by,
        "bx": bx,
        "by": by,
        "len": SAMPLE_SPEC.length,
        "wid": SAMPLE_SPEC.width,
        "rBound": math.hypot(SAMPLE_SPEC.length, SAMPLE_SPEC.width) * 0.5,
        "s": s,
        "l": l,
        "v": v,
        "e": e,
    }


def state_box(x: Sequence[float]) -> Dict[str, Any]:
    return vehicle_box(x[0], x[1], x[2], x[4])


def exact_obb_sat_gap_world(px: float, py: float, phi: float, obs: Dict[str, Any]) -> float:
    bx = math.cos(phi)
    by = math.sin(phi)
    bpx = -by
    bpy = bx
    com = SAMPLE_SPEC.com_offset
    dx = (px + com * bx) - obs["wx"]
    dy = (py + com * by) - obs["wy"]
    h_l = SAMPLE_SPEC.half_len
    h_w = SAMPLE_SPEC.half_wid
    o_l = obs["len"] * 0.5
    o_w = obs["wid"] * 0.5
    c_dist2 = dx * dx + dy * dy
    r_sum = h_l + h_w + obs["rBound"] + 3.0
    if c_dist2 > r_sum * r_sum:
        return math.sqrt(c_dist2) - (math.hypot(h_l, h_w) + obs["rBound"])

    box = obs["bx"]
    boy = obs["by"]
    bopx = -boy
    bopy = box
    p00 = abs(bx * box + by * boy)
    p01 = abs(bx * bopx + by * bopy)
    p10 = abs(bpx * box + bpy * boy)
    p11 = abs(bpx * bopx + bpy * bopy)

    g0 = abs(bx * dx + by * dy) - (h_l + o_l * p00 + o_w * p01)
    g1 = abs(bpx * dx + bpy * dy) - (h_w + o_l * p10 + o_w * p11)
    g2 = abs(box * dx + boy * dy) - (o_l + h_l * p00 + h_w * p10)
    g3 = abs(bopx * dx + bopy * dy) - (o_w + h_l * p01 + h_w * p11)
    return max(g0, g1, g2, g3)


def soft_sat_gap_and_grad(
    l: float, e: float, r_frame: RoadSample, obs: Dict[str, Any]
) -> Optional[Tuple[float, float, float, float]]:
    """Differentiable 4-axis Soft-SAT gap + analytical gradients (G, Gl, Ge, Gexact) for iLQR."""
    phi = r_frame.th + e
    bx = math.cos(phi)
    by = math.sin(phi)
    bpx = -by
    bpy = bx
    px = r_frame.X + l * r_frame.Nx
    py = r_frame.Y + l * r_frame.Ny
    c_off = SAMPLE_SPEC.com_offset
    h_l = SAMPLE_SPEC.half_len
    h_w = SAMPLE_SPEC.half_wid
    dx = (px + c_off * bx) - obs["wx"]
    dy = (py + c_off * by) - obs["wy"]
    o_l = obs["len"] * 0.5
    o_w = obs["wid"] * 0.5
    box = obs["bx"]
    boy = obs["by"]
    bopx = -boy
    bopy = box
    r_cull = math.hypot(h_l, h_w) + obs["rBound"] + 2.2
    if dx * dx + dy * dy > r_cull * r_cull:
        return None

    clx, cly = r_frame.Nx, r_frame.Ny
    cex, cey = c_off * bpx, c_off * bpy
    delta = 0.0002
    sig = 0.015
    g_buf = [0.0] * 8
    gl_buf = [0.0] * 8
    ge_buf = [0.0] * 8
    g_max = -1e9

    def add_axis(bi: int, nx: float, ny: float, nxe: float, nye: float, sum_ext: float, sum_ext_e: float) -> None:
        nonlocal g_max
        dot_c = nx * dx + ny * dy
        dot_cl = nx * clx + ny * cly
        dot_ce = nxe * dx + nye * dy + nx * cex + ny * cey
        gp = dot_c - sum_ext
        gm = -dot_c - sum_ext
        g_buf[bi] = gp
        gl_buf[bi] = dot_cl
        ge_buf[bi] = dot_ce - sum_ext_e
        g_buf[bi + 1] = gm
        gl_buf[bi + 1] = -dot_cl
        ge_buf[bi + 1] = -dot_ce - sum_ext_e
        if gp > g_max:
            g_max = gp
        if gm > g_max:
            g_max = gm

    # Axis 0: Ego longitudinal
    p1 = bx * box + by * boy
    p1e = bpx * box + bpy * boy
    a1 = math.sqrt(p1 * p1 + delta * delta)
    p2 = bx * bopx + by * bopy
    p2e = bpx * bopx + bpy * bopy
    a2 = math.sqrt(p2 * p2 + delta * delta)
    add_axis(0, bx, by, bpx, bpy, h_l + o_l * a1 + o_w * a2, o_l * (p1 * p1e / a1) + o_w * (p2 * p2e / a2))

    # Axis 1: Ego lateral
    p1 = bpx * box + bpy * boy
    p1e = -bx * box - by * boy
    a1 = math.sqrt(p1 * p1 + delta * delta)
    p2 = bpx * bopx + bpy * bopy
    p2e = -bx * bopx - by * bopy
    a2 = math.sqrt(p2 * p2 + delta * delta)
    add_axis(2, bpx, bpy, -bx, -by, h_w + o_l * a1 + o_w * a2, o_l * (p1 * p1e / a1) + o_w * (p2 * p2e / a2))

    # Axis 2: Obs longitudinal
    p1 = box * bx + boy * by
    p1e = box * bpx + boy * bpy
    a1 = math.sqrt(p1 * p1 + delta * delta)
    p2 = box * bpx + boy * bpy
    p2e = -box * bx - boy * by
    a2 = math.sqrt(p2 * p2 + delta * delta)
    add_axis(4, box, boy, 0.0, 0.0, o_l + h_l * a1 + h_w * a2, h_l * (p1 * p1e / a1) + h_w * (p2 * p2e / a2))

    # Axis 3: Obs lateral
    p1 = bopx * bx + bopy * by
    p1e = bopx * bpx + bopy * bpy
    a1 = math.sqrt(p1 * p1 + delta * delta)
    p2 = bopx * bpx + bopy * bpy
    p2e = -bopx * bx - bopy * by
    a2 = math.sqrt(p2 * p2 + delta * delta)
    add_axis(6, bopx, bopy, 0.0, 0.0, o_w + h_l * a1 + h_w * a2, h_l * (p1 * p1e / a1) + h_w * (p2 * p2e / a2))

    w_buf = [math.exp((g_buf[i] - g_max) / sig) for i in range(8)]
    sum_exp = sum(w_buf)
    gl = 0.0
    ge = 0.0
    for i in range(8):
        pr = w_buf[i] / sum_exp
        gl += pr * gl_buf[i]
        ge += pr * ge_buf[i]
    return g_max + sig * math.log(sum_exp / 8.0), gl, ge, g_max


def eval_curb_margin4(
    s: float,
    l: float,
    e: float,
    road: RoadRefCache,
    split: float = float("inf"),
    n_iter: int = 5,
) -> float:
    p_front = SAMPLE_SPEC.front_reach
    r_rear = SAMPLE_SPEC.rear_overhang
    h_w = SAMPLE_SPEC.half_wid
    rx, ry, yaw, _, _ = road.frenet_to_world(s, l, e)
    c = math.cos(yaw)
    sn = math.sin(yaw)
    m = 99.0
    is_straight = road._is_straight
    for dx_c in (-r_rear, p_front):
        for dy_c in (-h_w, h_w):
            X = rx + c * dx_c - sn * dy_c
            Y = ry + sn * dx_c + c * dy_c
            if is_straight:
                z = X
                L_val = Y
            else:
                z = s + dx_c
                L_val = 0.0
                for n in range(n_iter):
                    fx, fy, _, tx, ty, nx, ny, fk = road.sample_tuple(z)
                    ddx = X - fx
                    ddy = Y - fy
                    L_val = ddx * nx + ddy * ny
                    if n < n_iter - 1:
                        z += clamp((ddx * tx + ddy * ty) / max(0.15, 1.0 - L_val * fk), -2.0, 2.0)
            left_bound = AD_RIGHT_TURN_DIV_L if z >= split else AD_ROAD_L_MAX
            m = min(m, left_bound - L_val, L_val - AD_ROAD_L_MIN)
    return m


def body_bounds_at(st: Sequence[float]) -> Dict[str, float]:
    s, l, e = st[0], st[1], st[4]
    sn = math.sin(e)
    half = SAMPLE_SPEC.half_wid * abs(math.cos(e))
    r_rear = SAMPLE_SPEC.rear_overhang
    p_front = SAMPLE_SPEC.front_reach
    return {
        "lo": l - half - max(r_rear * sn, -p_front * sn),
        "hi": l + half + max(-r_rear * sn, p_front * sn),
        "nose": s + p_front + SAMPLE_SPEC.half_wid * abs(sn),
        "tail": s - r_rear - SAMPLE_SPEC.half_wid * abs(sn),
    }
