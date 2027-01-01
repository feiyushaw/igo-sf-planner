"""Cooperative & Non-Cooperative Dual-Car Protocol + Behavioral Flow Disturbances (1:1 HTML port)."""

import math
from typing import Any, Callable, Dict, List, Optional, Sequence

from .geometry import exact_obb_sat_gap_world, vehicle_box
from .prng import clamp, make_rng, sat_c2, smooth_range
from .specs import SAMPLE_SPEC

RESPONSE_MODES = (
    (2.5, 0.85, 0.04, 0.25),
    (0.0, 0.95, 0.00, 0.45),
    (-1.3, 1.15, -0.08, 0.30),
    (-3.8, 0.80, 0.03, 0.18),
    (0.6, 1.35, -0.14, 0.65),
    (-0.6, 1.40, 0.15, 0.55),
)

PAIR_BROAD_LIMIT = 2.0 * SAMPLE_SPEC.com_offset + math.hypot(SAMPLE_SPEC.length, SAMPLE_SPEC.width)


def follow_limit(s: float, v: float, front_s: float, front_v: float, headway: float) -> float:
    ds = front_s - s - SAMPLE_SPEC.length - 1.3 - headway * v
    return max(0.0, front_v + sat_c2(0.65 * ds, 3.8))


def make_behavior_flow(seed: int) -> Callable[[int, Dict[str, Any]], Optional[Dict[str, float]]]:
    def make_channel(index: int) -> Callable[[float, float, int], float]:
        rng = make_rng((0x61A90000 + 8 * int(seed) + index) & 0xFFFFFFFF)
        start = 0.0
        end = 0.0
        frm = 0.0
        to = 0.0

        def eval_ch(t: float, scale: float, mode: int) -> float:
            nonlocal start, end, frm, to
            while t >= end:
                start = end
                end += scale * (0.75 + 0.50 * rng())
                frm = to
                u = rng()
                if mode == 1:
                    to = 2.0 * u - 1.0
                elif mode == 2:
                    to = -1.0 if u < 0.5 else 1.0
                else:
                    to = -1.0 if u < 0.15 else (1.0 if u > 0.85 else 0.0)
            z = (t - start) / max(1e-9, end - start)
            return frm + (to - frm) * z * z * z * (10.0 + z * (-15.0 + 6.0 * z))

        return eval_ch

    channels = [make_channel(i) for i in range(5)]
    last_mode = 0
    last_step = 0
    gains: Optional[List[float]] = None

    def eval_flow(step: int, p: Dict[str, Any]) -> Optional[Dict[str, float]]:
        nonlocal last_mode, last_step, gains
        mode = int(p.get("flow_mode", 0))
        scale = float(p.get("flow_scale", 2.0))
        target = [float(p.get("flow_l", 0.1)), float(p.get("flow_v", 0.45)), float(p.get("flow_tau", 0.12)), float(p.get("flow_gap", 0.06))] if mode else [0.0, 0.0, 0.0, 0.0]
        mix = -math.expm1(-(step - last_step) * 0.005 / 0.20)
        last_step = step
        if gains is None:
            gains = list(target)
        else:
            for i in range(4):
                gains[i] += mix * (target[i] - gains[i])
        if mode:
            last_mode = mode
        if not last_mode or (not mode and all(g < 1e-6 for g in gains)):
            return None
        vals = [fn(step * 0.005, scale, last_mode) for fn in channels]
        return {
            "l": vals[0] * gains[0],
            "v": vals[1] * gains[1],
            "lead": vals[2] * gains[2],
            "vLead": vals[3] * gains[2],
            "gap": vals[4] * gains[3],
        }

    return eval_flow


def observe_style(value: float, bound: float, rng: Callable[[], float]) -> float:
    return value + bound * (2.0 * rng() - 1.0)


def estimate_style(track: List[Dict[str, float]], raw: float, bound: float) -> Dict[str, Any]:
    sample = {"lo": max(0.0, raw - bound), "hi": min(1.0, raw + bound)}
    track.append(sample)
    if len(track) > 16:
        track.pop(0)
    lo, hi = sample["lo"], sample["hi"]
    for i in range(len(track) - 2, -1, -1):
        nl = max(lo, track[i]["lo"])
        nh = min(hi, track[i]["hi"])
        if nl > nh + 1e-10:
            del track[: i + 1]
            break
        lo = nl
        hi = max(nl, nh)
    return {"raw": raw, "mean": 0.5 * (lo + hi), "radius": 0.5 * (hi - lo), "samples": len(track)}


def style_headway(own: float, estimate: float, radius: float) -> float:
    return 0.40 + 0.14 * (1.0 - own) + 0.05 * estimate + 0.10 * radius


def new_driver(seed: int, slow: bool) -> Dict[str, Any]:
    return {
        "slow": slow,
        "rng": make_rng((71003 + 17 * int(seed)) & 0xFFFFFFFF),
        "history": [],
        "updates": 0,
        "last": None,
        "due": 0,
        "period": 10,
        "pending": None,
        "recovery": False,
    }


def sense_driver(state: Sequence[float], style: float, noise: float, d: Dict[str, Any]) -> Dict[str, Any]:
    rng = d["rng"]

    def err(b: float) -> float:
        return b * (2.0 * rng() - 1.0)

    return {
        "motion": [
            state[0] + err(0.04),
            state[1] + err(0.025),
            max(0.0, state[2] + err(0.10)),
            state[3] + err(0.18),
            state[4] + err(0.006),
        ],
        "style": observe_style(style, noise, rng),
        "noise": noise,
    }


def mobility(y: Sequence[float], prev: Optional[Dict[str, Any]], step: int) -> Dict[str, float]:
    v = smooth_range(y[2], 0.12, 1.65)
    a = smooth_range(y[3], 0.22, 1.15)
    target = v + (1.0 - v) * a
    if not prev:
        return {"move": target, "filtered": target}
    dt = 0.005 * (step - prev["step"])
    tau = 0.26 - 0.12 * smooth_range(target - prev["move"], 0.0, 0.12)
    u = dt / tau
    decay = math.exp(-u)
    return {
        "filtered": target + (prev["filtered"] - target) * decay,
        "move": target + ((prev["move"] - target) + u * (prev["filtered"] - target)) * decay,
    }


def advance_response(
    b: Dict[str, float],
    m: Sequence[float],
    h: float,
    peer: Dict[str, Any],
    lag: float,
    follow: float,
    aim: float,
) -> None:
    wants = peer["cruise"] + 0.6 * (peer["belief"]["mean"] - 0.5)
    normal = clamp(1.5 * (wants - b["v"]), -2.8, 2.0)
    demand = min(peer["move"] * (m[0] + lag * (normal - m[0])), follow)
    da = clamp(demand - b["a"], -9.0 * h, 8.0 * h)
    v = max(0.0, b["v"] + h * (b["a"] + 0.5 * da))
    ds = 0.5 * (b["v"] + v) * h
    vl = clamp(1.4 * (aim - b["l"]), -1.45, 1.45)
    turning = smooth_range(abs(peer["y"][4]), 0.04, 0.16) if peer.get("straight") else 0.0
    cone = 0.32 + 0.12 * turning
    angle = math.asin(clamp(vl / max(v, 2.0), -cone, cone))
    phi = min((0.24 + 0.22 * turning) * h, SAMPLE_SPEC.k_vehicle * ds)
    b["e"] += clamp(angle - b["e"], -phi, phi)
    b["s"] += ds * math.cos(b["e"])
    b["l"] += ds * math.sin(b["e"])
    b["v"] = v
    b["a"] += da


def response_bank(peer: Dict[str, Any]) -> List[Dict[str, Any]]:
    s, l, v, a, e = peer["y"]
    init = {"s": s, "l": l, "v": v * smooth_range(v, 0.12, 0.30), "a": a * peer["move"], "e": e}
    return [
        {
            "mode": mode,
            "weight": peer["weights"][j],
            **init,
            "free": dict(init),
            "t": 0.0,
            "move": peer["move"],
        }
        for j, mode in enumerate(RESPONSE_MODES)
    ]


def step_responses(bank: List[Dict[str, Any]], peer: Dict[str, Any], x: Sequence[float], target_time: float) -> None:
    for b in bank:
        h = target_time - b["t"]
        if h <= 0.0:
            continue
        m = b["mode"]
        gap = x[0] - b["s"]
        lag = clamp((b["t"] - m[1]) / 0.65, 0.0, 1.0)
        cap = float("inf")
        if (peer["first"] and b["t"] >= m[3]) or (gap > 0.0 and abs(x[1] - b["l"]) < 1.55):
            hw = 0.78 - 0.28 * peer["belief"]["mean"] + 0.25 * m[3]
            f_lim = follow_limit(b["s"], b["v"], x[0], x[2], hw)
            cap = clamp(2.0 * (f_lim - b["v"]), -3.6, 2.0)
        clear = (gap if peer["first"] else -gap) + 0.5 * ((x[2] - b["v"]) if peer["first"] else (b["v"] - x[2]))
        room = min(clear, gap if peer["first"] else -gap)
        blend = clamp((room - 3.8) / 3.0, 0.0, 1.0)
        tip = peer["y"][1] + SAMPLE_SPEC.front_reach * math.sin(peer["y"][4])
        sgn_tip = 1.0 if tip > 0.0 else (-1.0 if tip < 0.0 else 0.0)
        parallel = sgn_tip * smooth_range(abs(tip), 0.28, 0.68) if peer.get("straight") else 0.0
        aim = parallel * 2.5 + min(peer["otherLane"] * (1.0 - blend * blend * (3.0 - 2.0 * blend)), max(0.0, peer["y"][1])) + m[2]
        advance_response(b["free"], m, h, peer, lag, float("inf"), parallel * 2.5 + m[2])
        advance_response(b, m, h, peer, lag, cap, aim)
        b["t"] = target_time


def multi_clearance(bank: List[Dict[str, Any]], rx: float, ry: float, yaw: float, t_sec: float) -> Dict[str, Any]:
    gap = float("inf")
    expected = 0.0
    worst = 0.0
    s = v = l = disturbance = 0.0
    for b in bank:
        far = abs(rx - b["s"]) - PAIR_BROAD_LIMIT
        g = far if far > 2.2 else exact_obb_sat_gap_world(rx, ry, yaw, vehicle_box(b["s"], b["l"], b["v"], b["e"]))
        d = max(0.0, 1.15 - g)
        loss = d * d
        if g < gap:
            gap = g
        w = b["weight"]
        expected += w * loss
        if loss > worst:
            worst = loss
        s += w * b["s"]
        v += w * b["v"]
        l += w * b["l"]
        dv = max(0.0, b["free"]["v"] - b["v"])
        brk = max(0.0, b["free"]["a"] - b["a"])
        lag_t = max(0.0, b["free"]["s"] - b["s"]) / max(2.0, b["free"]["v"])
        disturbance += w * (0.4 * dv * dv + 0.15 * brk * brk + 0.8 * (b["l"] - b["free"]["l"]) ** 2 + 0.3 * lag_t * lag_t)
    return {
        "gap": gap,
        "loss": (14.0 * expected + 10.0 * worst) / (1.0 + 0.20 * t_sec * t_sec),
        "disturbance": disturbance,
        "box": {"s": s, "v": v, "l": l},
    }


def project_responses(peer: Dict[str, Any], plan: Dict[str, Any], delay: float) -> List[List[List[float]]]:
    bank = response_bank(peer)
    paths = [[[b["s"], b["l"]]] for b in bank]
    i = 0
    t_grid = plan["tGrid"]
    X = plan["X"]
    for k in range(1, 31):
        t = 0.1 * k
        while i + 1 < len(t_grid) and t_grid[i + 1] + delay <= t - 0.1:
            i += 1
        step_responses(bank, peer, X[i], t)
        for j, b in enumerate(bank):
            paths[j].append([b["s"], b["l"]])
    return paths


def local_decision(
    d: Dict[str, Any],
    self_s: Sequence[float],
    sample: Dict[str, Any],
    own: float,
    cruise: float,
    step: int,
) -> Dict[str, Any]:
    y = list(sample["motion"])
    prev = d["last"]
    belief = estimate_style(d["history"], sample["style"], sample["noise"])
    prior = [0.12 + 0.12 * belief["mean"], 0.30, 0.24 - 0.12 * belief["mean"], 0.07, 0.14, 0.13]
    weights = list(prior)
    error = float("inf")
    if prev:
        dt = 0.005 * (step - prev["step"])
        predicted = response_bank(prev)
        k_st = 1
        while k_st <= step - prev["step"]:
            step_responses(predicted, prev, prev["self"], min(dt, (k_st + 9) * 0.005))
            k_st += 10
        ps = sum(z["weight"] * z["s"] for z in predicted)
        pl = sum(z["weight"] * z["l"] for z in predicted)
        error = math.hypot(y[0] - ps, y[1] - pl)
        for j, z in enumerate(predicted):
            err = ((y[2] - z["v"]) / 0.26) ** 2 + ((y[3] - z["a"]) / 0.75) ** 2 + ((y[1] - z["l"]) / 0.16) ** 2
            weights[j] = (0.82 * prev["weights"][j] + 0.18 * prior[j]) * math.exp(-min(5.0, 0.5 * err))
    w_sum = sum(weights) or 1.0
    weights = [0.76 * w / w_sum + 0.24 * pr for w, pr in zip(weights, prior)]

    lane = prev["lane"] if prev else (2.5 if self_s[1] > 1.25 else 0.0)
    other_lane = prev["otherLane"] if prev else (2.5 if y[1] > 1.25 else 0.0)
    lead = self_s[0] - y[0]
    closing = (-1.0 if lane else 1.0) * (self_s[2] - y[2])
    room = SAMPLE_SPEC.length + 1.3 + 0.40 * (y[2] if lane else self_s[2]) + 0.25 + max(0.0, closing) + 0.45 * clamp(closing, -1.0, 0.0)
    available = (lead if lane else -lead) - room
    if prev:
        first = prev["first"]
    elif lane == other_lane:
        first = lead > 0.0
    else:
        first = (available > 0.0) if lane else (available <= 0.0)

    separated = abs(self_s[1] - y[1]) > 1.85
    if prev and separated and lane != other_lane:
        margin = available + (own - belief["mean"]) * (1.0 if lane else -1.0) * 0.45
        nxt = (bool(lane) if margin > 1.0 else ((not bool(lane)) if margin < -1.0 else first))
        if nxt != first:
            if d["pending"] is None:
                d["pending"] = step
            if step - d["pending"] >= 60:
                first = nxt
                d["pending"] = None
        else:
            d["pending"] = None
    else:
        d["pending"] = None
        if (lane == other_lane or abs(self_s[1] - y[1]) < 1.7) and abs(lead) > SAMPLE_SPEC.length + 0.5:
            first = lead > 0.0

    headway = style_headway(own, belief["mean"], belief["radius"]) + 0.18
    mob = mobility(y, prev, step)
    if prev:
        follow_f = 1.0 - (1.0 - mob["move"]) * math.exp(-0.005 * (step - prev["step"]) / 0.18)
        for idx_i in (0, 1, 4):
            y[idx_i] = prev["y"][idx_i] + follow_f * (y[idx_i] - prev["y"][idx_i])

    peer = {
        "y": y,
        "step": step,
        "lane": lane,
        "otherLane": other_lane,
        "first": first,
        "own": own,
        "belief": belief,
        "weights": weights,
        "cruise": cruise,
        "headway": headway,
        "slow": d["slow"],
        "sourceStep": -1,
        "period": d["period"],
        "self": list(self_s),
        "straight": (lane == 0.0 and other_lane == 0.0),
        "error": error,
        **mob,
    }
    d["last"] = peer
    d["updates"] += 1
    return peer


def propose(
    self_s: Sequence[float],
    other_s: Sequence[float],
    own: float,
    belief: Dict[str, Any],
    through: bool,
    previous: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    dv = self_s[2] - other_s[2]
    progress = self_s[0] - other_s[0] + 1.4 * dv
    score = progress + 6.0 * (own - belief["mean"])
    jump = bool(previous and abs(dv - previous["dv"]) > 1.0)
    reset = jump or (not previous) or abs(previous["own"] - own) > 0.2 or belief["samples"] == 1
    filtered = score if reset else (previous["filtered"] + 0.35 * sat_c2(score - previous["filtered"], 3.0))
    band = max(1.2 if (previous and not jump) else 0.0, 6.0 * belief["radius"])
    claim = (previous["first"] if (previous and not jump) else through) if abs(filtered) <= band else (filtered > 0.0)
    target = style_headway(own, belief["mean"], belief["radius"])
    headway = target if not previous else (previous["headway"] + 0.25 * sat_c2(target - previous["headway"], 0.08))
    return {
        "own": own,
        "belief": belief,
        "headway": headway,
        "claim": claim,
        "filtered": filtered,
        "dv": dv,
        "jump": jump,
    }


def resolve_claim(local: Dict[str, Any], remote_claim: bool, through: bool, previous: Optional[Dict[str, Any]]) -> bool:
    if local["claim"] != remote_claim:
        return local["claim"]
    return previous["first"] if (previous and not local["jump"]) else through


def response_coop(
    self_s: Sequence[float],
    other_s: Sequence[float],
    decision: Dict[str, Any],
    first: bool,
    through: bool,
    previous: Optional[Dict[str, Any]],
    plan: Optional[Dict[str, Any]],
    age: float,
    p: Dict[str, Any],
    cur_step: int,
) -> Dict[str, Any]:
    if decision["jump"] or (previous and previous["first"] != first):
        plan = None
    exp_hw = style_headway(decision["belief"]["mean"], decision["own"], decision["belief"]["radius"])
    X = plan["X"] if plan else None
    times = plan["tGrid"] if plan else None
    shift = age - float(p.get("act_delay_ms", 0.0)) * 0.001
    v_cruise = float(p.get("v_cruise", 10.0))
    j_brk = float(p.get("j_brk", 12.0))
    j_max = float(p.get("j_max", 8.0))
    path: List[Dict[str, Any]] = []
    i = 0
    s, v, a0 = other_s[0], other_s[2], other_s[3]
    for k in range(161):
        t = k * 0.05
        q = t + shift
        if not X or k == 0 or q < 0.0:
            path.append(vehicle_box(s, other_s[1], v, other_s[4]))
            dv = self_s[2] - v_cruise
            front_v = v_cruise + dv * math.exp(-t)
            front_s = self_s[0] + t * v_cruise + (self_s[2] - front_v)
            goal = follow_limit(s, v, front_s, front_v, exp_hw) if first else v_cruise
            accel = clamp(2.1 * (min(goal, v_cruise) - v), -2.8, 3.0)
            a0 += 0.05 * clamp(4.6 * (accel - a0), -j_brk, j_max)
            s += 0.05 * max(0.0, v + 0.025 * a0)
            v = max(0.0, v + 0.05 * a0)
            continue
        while i + 1 < len(times) and times[i + 1] < q:
            i += 1
        a = X[i]
        b = X[i + 1] if i + 1 < len(X) else None
        if not b:
            path.append(vehicle_box(a[0] + a[2] * (q - times[i]), a[1], a[2], a[4]))
        else:
            u = clamp((q - times[i]) / max(1e-9, times[i + 1] - times[i]), 0.0, 1.0)
            path.append(vehicle_box(
                a[0] + u * (b[0] - a[0]),
                a[1] + u * (b[1] - a[1]),
                a[2] + u * (b[2] - a[2]),
                a[4] + u * (b[4] - a[4]),
            ))
    return {
        **decision,
        "path": path,
        "lane": 0.0 if through else 2.5,
        "first": first,
        "sourceStep": (cur_step - round(age * 200)) if plan else -1,
    }


def peer_at(peer: Dict[str, Any], t: float) -> Dict[str, Any]:
    path = peer["path"]
    z = t * 20.0
    k = int(math.floor(z))
    if k >= len(path) - 1:
        a = path[-1]
        return vehicle_box(a["s"] + a["v"] * (t - 8.0), a["l"], a["v"], a["e"])
    if k < 0:
        a = path[0]
        return vehicle_box(a["s"], a["l"], a["v"], a["e"])
    a = path[k]
    b = path[k + 1]
    f = z - k
    return vehicle_box(
        a["s"] + f * (b["s"] - a["s"]),
        a["l"] + f * (b["l"] - a["l"]),
        a["v"] + f * (b["v"] - a["v"]),
        a["e"] + f * (b["e"] - a["e"]),
    )
