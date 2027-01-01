"""Deterministic PRNG (Mulberry32) and core scalar math helpers matching HTML demo 1:1."""

import math
from typing import Callable

SIM_SEEDS = {
    "plant": 1001,
    "traffic": 1002,
    "perception": 1003,
}


def make_rng(seed: int) -> Callable[[], float]:
    """Exact Mulberry32 PRNG matching `makeRng(seed)` in `自动驾驶避障试验台.html`."""
    a = seed & 0xFFFFFFFF

    def _next() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((a ^ (a >> 15)) * (1 | a)) & 0xFFFFFFFF
        t = (t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF)) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return _next


def randn(rng: Callable[[], float]) -> float:
    u = 0.0
    v = 0.0
    while u == 0.0:
        u = rng()
    while v == 0.0:
        v = rng()
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def sat(x: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    if x > d:
        return d
    if x < -d:
        return -d
    return x


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def sat_c2(x: float, b: float) -> float:
    """Odd C^2 smooth saturation with 5% quartic shoulder."""
    if b <= 1e-9:
        return 0.0
    r = abs(x)
    if r <= 0.95 * b:
        return x
    if r >= 1.05 * b:
        return b if x >= 0.0 else -b
    h = 0.10 * b
    z = (r - 0.95 * b) / h
    val = 0.95 * b + h * (z - z * z * z + 0.5 * z * z * z * z)
    return val if x >= 0.0 else -val


def soft_unit(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    y = x if x < 1.0 - x else 1.0 - x
    t = y / 0.12
    if t >= 1.0:
        return x
    z = y * t * t * (6.0 - 8.0 * t + 3.0 * t * t)
    return z if x < 0.5 else 1.0 - z


def smooth_range(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    u = clamp((x - lo) / (hi - lo), 0.0, 1.0)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def stop_fraction(t: float, restart: float) -> float:
    out = 1.0 - smooth_range(t, 1.0, 8.0)
    if t > restart:
        out += smooth_range(t, restart, restart + 7.0)
    return out


def loss_h(r: float) -> float:
    if r <= 0.0:
        return 0.0
    b = 0.5
    return (r * r * r) / (6.0 * b) if r < b else 0.5 * r * r - 0.5 * b * r + (b * b) / 6.0


def loss_h1(r: float) -> float:
    if r <= 0.0:
        return 0.0
    b = 0.5
    return (r * r) / (2.0 * b) if r < b else r - 0.5 * b


def loss_h2(r: float) -> float:
    if r <= 0.0:
        return 0.0
    b = 0.5
    return r / b if r < b else 1.0


def attend(w: float, target: float, dt: float, rise: float, fall: float) -> float:
    tau = rise if target > w else fall
    return w + (target - w) * (-math.expm1(-dt / max(1e-6, tau)))
