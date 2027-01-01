"""Curved-road curvature profiles (including `nav_turn`) and RK4 reference-line cache."""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Tuple

from .prng import clamp
from .specs import SOLID_LENGTH, TURN_ARC


@dataclass
class RoadSample:
    s: float
    X: float
    Y: float
    th: float
    Tx: float
    Ty: float
    Nx: float
    Ny: float
    k: float


def eval_road_kappa(s: float, road_type: str, k_amp: float) -> float:
    """Exact match to `evalRoadKappa` in `自动驾驶避障试验台.html`."""
    if road_type == "nav_turn":
        u = (s - k_amp) / TURN_ARC
        if u <= 0.0 or u >= 1.0:
            return 0.0
        sn = math.sin(math.pi * u)
        return (-math.pi / TURN_ARC) * sn * sn
    if road_type == "const_curve":
        return k_amp
    if road_type == "s_curve":
        return k_amp * math.sin((2.0 * math.pi * s) / 110.0)
    if road_type == "right_angle":
        k_abs = abs(k_amp)
        if k_abs < 1e-4:
            return 0.0
        sgn = 1.0 if k_amp >= 0.0 else -1.0
        sig = min(20.0, math.sqrt(math.pi) / (2.0 * max(0.04, k_abs)))
        period = max(82.0, 5.5 * sig + 28.0)
        s0c = 38.0
        n_base = math.floor((s - s0c) / period)
        total = 0.0
        for dn in (-1, 0, 1, 2):
            idx = n_base + dn
            if idx < 0:
                continue
            d = (s - (s0c + period * idx)) / sig
            alt = -1.0 if (idx & 1) else 1.0
            total += alt * math.exp(-d * d)
        return sgn * k_abs * total
    return 0.0


def fork_map(p: Dict[str, Any]) -> Tuple[float, float]:
    nav_s = float(p.get("nav_s", 180.0))
    nav_gap = float(p.get("nav_gap", 160.0))
    return nav_s, nav_s + nav_gap


def on_solid(p: Dict[str, Any], front: float, rear: float) -> bool:
    nav_s = p.get("nav_s", 0.0)
    if not nav_s:
        return False
    nav_gap = float(p.get("nav_gap", 160.0))
    return (
        (front >= nav_s - SOLID_LENGTH and rear <= nav_s)
        or (front >= nav_s + nav_gap - SOLID_LENGTH and rear <= nav_s + nav_gap)
    )


def road_k(s: float, p: Dict[str, Any], road_type: str = "straight") -> float:
    turn_at = p.get("turnAt")
    if turn_at:
        return eval_road_kappa(s, "nav_turn", float(turn_at))
    return eval_road_kappa(s, road_type, float(p.get("road_kappa", 0.0)))


class RoadRefCache:
    """RK4 spatially integrated road reference line (ds = 0.15 m)."""

    def __init__(self, ds: float = 0.15) -> None:
        self.key: str = ""
        self.ds: float = ds
        self.s_min: float = -40.0
        self.s_max: float = 400.0
        self._is_straight: bool = False
        self._s: List[float] = []
        self._X: List[float] = []
        self._Y: List[float] = []
        self._th: List[float] = []
        self._k: List[float] = []
        self._n: int = 0

    def ensure(self, road_type: str, k_amp: float, s_center: float = 0.0) -> None:
        key = f"{road_type}:{k_amp:.5f}"
        if self.key == key and s_center <= self.s_max - 120.0 and self._n > 0:
            return

        self.key = key
        self.s_min = -40.0
        self.s_max = max(400.0, math.ceil(s_center + 260.0))
        if road_type == "straight" or (road_type != "nav_turn" and abs(k_amp) < 1e-9):
            self._is_straight = True
            self._s = []
            self._X = []
            self._Y = []
            self._th = []
            self._k = []
            self._n = 1
            return

        self._is_straight = False
        ds = self.ds
        n = int(math.ceil((self.s_max - self.s_min) / ds)) + 1
        s_arr = [0.0] * n
        x_arr = [0.0] * n
        y_arr = [0.0] * n
        th_arr = [0.0] * n
        k_arr = [0.0] * n

        z = int(round((0.0 - self.s_min) / ds))
        s_arr[z] = 0.0
        x_arr[z] = 0.0
        y_arr[z] = 0.0
        th_arr[z] = 0.0
        k_arr[z] = eval_road_kappa(0.0, road_type, k_amp)

        for i in range(z + 1, n):
            sp = s_arr[i - 1]
            thp = th_arr[i - 1]
            k0 = k_arr[i - 1]
            km = eval_road_kappa(sp + 0.5 * ds, road_type, k_amp)
            k1 = eval_road_kappa(sp + ds, road_type, k_amp)
            thm = thp + 0.25 * ds * (k0 + km)
            thn = thp + (ds / 6.0) * (k0 + 4.0 * km + k1)
            s_arr[i] = sp + ds
            x_arr[i] = x_arr[i - 1] + (ds / 6.0) * (
                math.cos(thp) + 4.0 * math.cos(thm) + math.cos(thn)
            )
            y_arr[i] = y_arr[i - 1] + (ds / 6.0) * (
                math.sin(thp) + 4.0 * math.sin(thm) + math.sin(thn)
            )
            th_arr[i] = thn
            k_arr[i] = k1

        for i in range(z - 1, -1, -1):
            sn = s_arr[i + 1]
            thn = th_arr[i + 1]
            k0 = k_arr[i + 1]
            km = eval_road_kappa(sn - 0.5 * ds, road_type, k_amp)
            k1 = eval_road_kappa(sn - ds, road_type, k_amp)
            thm = thn - 0.25 * ds * (k0 + km)
            thp = thn - (ds / 6.0) * (k0 + 4.0 * km + k1)
            s_arr[i] = sn - ds
            x_arr[i] = x_arr[i + 1] - (ds / 6.0) * (
                math.cos(thn) + 4.0 * math.cos(thm) + math.cos(thp)
            )
            y_arr[i] = y_arr[i + 1] - (ds / 6.0) * (
                math.sin(thn) + 4.0 * math.sin(thm) + math.sin(thp)
            )
            th_arr[i] = thp
            k_arr[i] = k1

        self._s = s_arr
        self._X = x_arr
        self._Y = y_arr
        self._th = th_arr
        self._k = k_arr
        self._n = n
        self.s_min = s_arr[0]
        self.s_max = s_arr[-1]

    def sample_tuple(self, s: float) -> Tuple[float, float, float, float, float, float, float, float]:
        if self._is_straight:
            return s, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0
        f = (s - self.s_min) / self.ds
        n_lim = self._n - 2
        i0 = int(f) if f >= 0.0 else 0
        if i0 < 0:
            i0 = 0
        elif i0 > n_lim:
            i0 = n_lim
        a = f - i0
        if a < 0.0:
            a = 0.0
        elif a > 1.0:
            a = 1.0
        i1 = i0 + 1
        th = self._th[i0] + a * (self._th[i1] - self._th[i0])
        tx = math.cos(th)
        ty = math.sin(th)
        X = self._X[i0] + a * (self._X[i1] - self._X[i0])
        Y = self._Y[i0] + a * (self._Y[i1] - self._Y[i0])
        k = self._k[i0] + a * (self._k[i1] - self._k[i0])
        return X, Y, th, tx, ty, -ty, tx, k

    def sample(self, s: float) -> RoadSample:
        X, Y, th, tx, ty, nx, ny, k = self.sample_tuple(s)
        return RoadSample(s=s, X=X, Y=Y, th=th, Tx=tx, Ty=ty, Nx=nx, Ny=ny, k=k)

    def frenet_to_world(self, s: float, l: float, e: float = 0.0) -> Tuple[float, float, float, float, float]:
        rx, ry, th, _, _, nx, ny, k = self.sample_tuple(s)
        return rx + l * nx, ry + l * ny, th + e, k, th

    def world_to_frenet(self, wx: float, wy: float, s_hint: float) -> Tuple[float, float]:
        if self._is_straight:
            return wx, wy
        s_start = max(self.s_min, s_hint - 35.0)
        s_end = min(self.s_max, s_hint + 95.0)
        best_s = s_hint
        best_d2 = float("inf")
        st = s_start
        while st <= s_end:
            rx, ry, _, _, _, _, _, _ = self.sample_tuple(st)
            dx = wx - rx
            dy = wy - ry
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best_s = st
            st += 0.5
        rx, ry, th, _, _, _, _, _ = self.sample_tuple(best_s)
        dx = wx - rx
        dy = wy - ry
        return best_s, -dx * math.sin(th) + dy * math.cos(th)
