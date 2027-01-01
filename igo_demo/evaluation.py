"""Dynamic per-criterion attention & cycle observer matching `makeMultiSat` evaluation filter 1:1."""

import math
from typing import Any, Dict, List, Optional, Sequence

from .prng import clamp

CRITERIA: Dict[str, tuple] = {
    "obstacle": (2.0, 0.14, 0.55),
    "edge": (1.0, 0.18, 0.60),
    "gapRisk": (1.0, 0.12, 0.50),
    "curbRisk": (0.6, 0.16, 0.55),
    "response": (2.0, 0.23, 0.74),
    "order": (3.0, 0.44, 0.95),
    "followDrop": (1.0, 0.25, 0.75),
    "uncertainty": (1.0, 0.26, 0.85),
    "pressure": (1.0, 0.30, 0.92),
    "noiseAccel": (0.5, 0.40, 0.90),
    "noiseJerk": (0.5, 0.50, 1.00),
    "duration": (4.0, 1.00, 1.40),
    "speed": (3.0, 0.68, 1.20),
    "acceleration": (1.0, 0.46, 0.90),
    "steering": (1.0, 0.50, 1.10),
    "lateral": (1.0, 0.68, 1.20),
    "centering": (1.0, 1.10, 1.65),
    "deviation": (2.0, 0.85, 1.40),
    "terminal": (1.0, 0.95, 1.60),
    "turnUse": (1.0, 0.45, 1.00),
    "turnEnd": (1.0, 0.55, 1.00),
    "ay": (1.0, 0.35, 0.90),
    "peak": (1.0, 0.22, 0.80),
    "pathChange": (0.4, 0.60, 1.00),
    "steerChange": (0.1, 0.45, 0.90),
    "previewChange": (0.05, 0.70, 1.30),
    "anchorL": (0.5, 0.48, 1.00),
    "anchorYaw": (0.1, 0.38, 0.95),
    "anchorV": (0.5, 0.64, 1.15),
    "progress": (25.0, 0.85, 1.45),
    "laneAccel": (1.0, 0.55, 1.00),
    "laneAy": (1.0, 0.43, 0.92),
    "lanePeer": (1.0, 0.28, 0.75),
    "laneGap": (1.0, 0.14, 0.56),
    "laneEdge": (0.5, 0.18, 0.60),
    "route": (20.0, 1.15, 1.85),
    "switchCost": (5.0, 0.64, 1.25),
    "commitment": (5.0, 0.55, 1.15),
}

CRITERIA_KEYS = list(CRITERIA.keys())
_NOISE_KEYS = {"uncertainty", "pressure", "noiseAccel", "noiseJerk"}


class EvaluationTracker:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.cycles: Dict[str, Dict[str, Any]] = {}
        self.previous_evaluation: Optional[Dict[str, Any]] = None
        self.score_frame: Optional[Dict[str, Any]] = None

    def observe_cycle(self, k: str, t: float, z: float) -> float:
        s = self.cycles.get(k)
        if s is None:
            s = {"top": z, "low": z, "rising": False, "peaks": [], "period": 0.0, "time": t}
            self.cycles[k] = s
        if not s["rising"]:
            s["low"] = min(s["low"], z)
            if z - s["low"] >= 0.06:
                s["rising"] = True
                s["top"] = z
                s["time"] = t
        elif z > s["top"]:
            s["top"] = z
            s["time"] = t
        elif s["top"] - z >= 0.06:
            s["rising"] = False
            s["low"] = z
            peaks = s["peaks"]
            peaks.append(s["time"])
            if len(peaks) > 3:
                peaks.pop(0)
            if len(peaks) == 3:
                a = peaks[1] - peaks[0]
                b = peaks[2] - peaks[1]
                if min(a, b) >= 0.20 - 1e-6 and max(a, b) <= 4.0 and abs(a - b) <= 0.2 * max(a, b):
                    s["period"] = 0.5 * (a + b)
                else:
                    s["period"] = 0.0
        if s["period"] and s["peaks"] and t - s["peaks"][-1] > 1.75 * s["period"]:
            s["period"] = 0.0
        return s["period"]

    def begin_evaluation(self, step: int, p: Dict[str, Any], updates: Sequence[Dict[str, Any]]) -> None:
        prev = self.previous_evaluation
        dt = max(0, step - prev["step"]) * 0.005 if prev is not None else 0.0
        gain = float(p.get("eval_gain", 0.25))
        time_scale = float(p.get("eval_time", 1.0))
        eval_scales = p.get("eval_scales") or {}
        period = 0.0
        for u in updates:
            if u.get("period", 0.0) > 0.0:
                period = max(period, min(4.0, float(u["period"])))
        rates: Dict[str, Dict[str, float]] = {}
        prior = prev["attention"] if prev is not None else {}
        prev_cycles = prev["cycles"] if prev is not None else {}
        for k, (scale, rise, fall) in CRITERIA.items():
            extra = period if k in _NOISE_KEYS else 0.0
            cycle = float(prev_cycles.get(k, 0.0))
            horizon = max(cycle, extra)
            mult = time_scale * float(eval_scales.get(k, 1.0))
            up = max(rise, 0.25 * horizon) * mult
            down = max(fall, 0.50 * horizon) * mult
            rates[k] = {
                "scale": scale,
                "up": up,
                "down": down,
                "cycle": cycle,
                "a": -math.expm1(-dt / up) if dt > 0.0 else 0.0,
                "b": -math.expm1(-dt / down) if dt > 0.0 else 0.0,
            }
        self.score_frame = {
            "step": step,
            "dt": dt,
            "gain": gain,
            "rates": rates,
            "prior": prior,
            "period": period,
        }

    def project_term(self, k: str, c: float) -> float:
        sf = self.score_frame
        assert sf is not None
        r = sf["rates"][k]
        old = float(sf["prior"].get(k, 0.0))
        target = c / (c + r["scale"]) if (c + r["scale"]) > 0.0 else 0.0
        max_step = 2.0 * sf["dt"]
        return old + clamp((target - old) * (r["a"] if target > old else r["b"]), -max_step, max_step)

    def project_cost(self, k: str, c: float) -> float:
        sf = self.score_frame
        assert sf is not None
        prev_f = self.previous_evaluation["filtered"] if self.previous_evaluation is not None else None
        base = float(prev_f[k]) if prev_f is not None else c
        r = sf["rates"][k]
        return base + (c - base) * (r["a"] if c > base else r["b"])

    def evaluate_term(self, k: str, c: float) -> float:
        sf = self.score_frame
        if sf is None or not c or not sf["gain"] or not sf["dt"]:
            return c
        r = sf["rates"][k]
        a = r["a"]
        if a <= 1e-12:
            return c
        incremental = (self.project_cost(k, c) - self.project_cost(k, 0.0)) / a
        gain = sf["gain"]
        prior_k = float(sf["prior"].get(k, 0.0))
        return (1.0 + gain * prior_k) * ((1.0 - gain) * c + gain * incremental)

    def evaluate_terms(self, terms: Dict[str, float]) -> float:
        return sum(self.evaluate_term(k, v) for k, v in terms.items())

    def commit_evaluation(
        self, best: Dict[str, Any], anchor: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        sf = self.score_frame
        assert sf is not None
        step = sf["step"]
        if self.previous_evaluation is not None and self.previous_evaluation["step"] == step:
            return self.previous_evaluation
        raw: Dict[str, float] = {}
        raw.update(best.get("terms") or {})
        raw.update(best.get("laneTerms") or {})
        if anchor:
            raw.update(anchor)
        attention: Dict[str, float] = {}
        normalized: Dict[str, float] = {}
        filtered: Dict[str, float] = {}
        weights: Dict[str, float] = {}
        periods: Dict[str, float] = {}
        gain = sf["gain"]
        rates = sf["rates"]
        for k in CRITERIA_KEYS:
            cost = float(raw.get(k, 0.0))
            r = rates[k]
            raw[k] = cost
            norm = cost / (cost + r["scale"]) if (cost + r["scale"]) > 0.0 else 0.0
            normalized[k] = norm
            periods[k] = self.observe_cycle(k, step * 0.005, norm)
            att = self.project_term(k, cost)
            attention[k] = att
            weights[k] = 1.0 + gain * att
            filtered[k] = self.project_cost(k, cost)
        self.previous_evaluation = {
            "step": step,
            "dt": sf["dt"],
            "gain": gain,
            "period": sf["period"],
            "raw": raw,
            "normalized": normalized,
            "attention": attention,
            "filtered": filtered,
            "weights": weights,
            "rates": rates,
            "cycles": periods,
        }
        return self.previous_evaluation
