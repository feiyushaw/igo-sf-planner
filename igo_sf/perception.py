"""Obstacle perception noise simulator, periodicity detector, and track envelope estimator."""

import math
from typing import Any, Dict, List, Sequence

from .prng import SIM_SEEDS, clamp, make_rng, sat_c2
from .specs import OBS_L_BOUND


def measure_obstacles(list_obs: Sequence[Dict[str, Any]], p: Dict[str, Any], step: int) -> List[Dict[str, Any]]:
    amp = clamp(float(p.get("obs_amp", 0.0)), 0.0, OBS_L_BOUND)
    if not amp:
        return list(list_obs)
    t = step * 0.005
    period = clamp(float(p.get("obs_period", 0.6)), 0.2, 2.0)
    mix = clamp(float(p.get("obs_mix", 0.0)), 0.0, 1.0)
    out: List[Dict[str, Any]] = []
    for o in list_obs:
        ni = int(o.get("noiseIndex", 0))
        phase = 2.0 * math.pi * (t / period + ni * 0.381966)
        jitter = make_rng((SIM_SEEDS["perception"] + 65537 * step + 7919 * ni) & 0xFFFFFFFF)()
        err = amp * ((1.0 - mix) * math.sin(phase) + mix * (2.0 * jitter - 1.0))
        d = dict(o)
        d["l"] = o["l"] + err
        d["errorBound"] = OBS_L_BOUND
        out.append(d)
    return out


def obs_period(samples: Sequence[float], swing: float) -> int:
    if swing < 0.01:
        return 0
    n = len(samples)

    def loss(lag: int) -> float:
        count = min(n - lag, max(8, lag))
        if count < max(6, math.ceil(lag * 0.6)):
            return float("inf")
        err = 0.0
        for j in range(n - count, n):
            d = samples[j] - samples[j - lag]
            err += d * d
        return err / count

    for lag in range(4, min(40, n - 6) + 1):
        e = loss(lag)
        if e < 0.10 * swing * swing and e <= loss(lag - 1) and e <= loss(lag + 1):
            return lag
    return 0


def update_obstacle_track(tracks: Dict[int, Dict[str, Any]], z: Dict[str, Any], step: int) -> Dict[str, Any]:
    bound = float(z["errorBound"])
    shape = f"{z['id']}/{z['s']}/{z['len']}/{z['wid']}/{z['yawDeg']}"
    tr = tracks.get(z["id"])
    if (
        tr is None
        or tr["shape"] != shape
        or step - tr["step"] > 10
        or z["l"] < tr["lo"] - bound - 1e-8
        or z["l"] > tr["hi"] + bound + 1e-8
    ):
        tr = {
            "shape": shape,
            "generation": step,
            "step": step,
            "samples": [],
            "center": z["l"],
            "lo": z["l"] - bound,
            "hi": z["l"] + bound,
            "result": None,
        }
        tracks[z["id"]] = tr
    if step == tr["step"] and tr["samples"] and tr["result"] is not None and z["l"] == tr["result"]["raw"]:
        return tr["result"]
    if step - tr["step"] < 10 and tr["samples"]:
        tr["samples"].clear()
    tr["step"] = step
    values = tr["samples"]
    values.append(z["l"])
    if len(values) > 80:
        values.pop(0)
    recent = values[-40:]
    swing = (max(recent) - min(recent)) * 0.5
    lag = obs_period(values, swing)
    win = values[-max(8, lag or 40):]
    high = max(win)
    low = min(win)
    amp = (high - low) * 0.5
    mid = (high + low) * 0.5
    phase = 0.0
    omega = 0.0
    residual = 0.0
    if lag:
        cycle = values[-lag:]
        mean = sum(cycle) / lag
        c_sum = 0.0
        s_sum = 0.0
        energy = 0.0
        for i, val in enumerate(cycle):
            ph = 2.0 * math.pi * i / lag
            d = val - mean
            c_sum += d * math.cos(ph)
            s_sum += d * math.sin(ph)
            energy += d * d
        fundamental = 2.0 * math.hypot(c_sum, s_sum) / lag
        if energy > 1e-8 and 0.5 * lag * fundamental * fundamental >= 0.98 * energy:
            amp = min(bound, fundamental)
            mid = mean
            omega = 40.0 * math.pi / lag
            phase = -math.atan2(s_sum, c_sum) - 2.0 * math.pi / lag
            residual = max(0.0, energy / lag - 0.5 * fundamental * fundamental)
    period = lag / 20.0
    tr["lo"] = high - bound
    tr["hi"] = max(tr["lo"], low + bound)
    samples_per_cycle = lag or 12
    limit = max(0.002, 2.0 * amp / samples_per_cycle)
    tr["center"] = clamp(tr["center"] + sat_c2(mid - tr["center"], limit), tr["lo"], tr["hi"])
    radius = max(tr["center"] - tr["lo"], tr["hi"] - tr["center"])
    yaw = math.radians(z["yawDeg"])
    if not omega:
        residual = sum((val - tr["center"]) ** 2 for val in win) / len(win)
    prediction = {
        "phase": phase,
        "omega": omega,
        "amp": amp,
        "period": period,
        "variance": residual,
        "cold": bound * max(0.0, 1.0 - (len(values) - 1) / 10.0),
    }
    obs = dict(z)
    obs.update({
        "l": tr["center"],
        "prediction": prediction,
        "len": z["len"] + 2.0 * radius * abs(math.sin(yaw)),
        "wid": z["wid"] + 2.0 * radius * abs(math.cos(yaw)),
        "trackKey": f"{shape}/{tr['generation']}",
    })
    intensity = sat_c2(amp / 0.20, 1.0) * (0.5 + 0.5 * 12.0 / (12.0 + samples_per_cycle))
    tr["result"] = {
        "obs": obs,
        "id": z["id"],
        "raw": z["l"],
        "center": tr["center"],
        "radius": radius,
        "amp": amp,
        "period": period,
        "limit": limit,
        "intensity": intensity,
    }
    return tr["result"]


def forecast_reserve(o: Dict[str, Any], arrival: float, duration: float) -> float:
    f = o["prediction"]
    variance = f["variance"]
    if f["omega"]:
        z = f["omega"] * duration
        phase = 2.0 * (f["phase"] + f["omega"] * arrival) + z
        coherent = math.exp(-arrival / (2.0 * f["period"]))
        sinc = (math.sin(z) / z) if abs(z) > 1e-9 else 1.0
        variance += 0.5 * (f["amp"] ** 2) * (1.0 + coherent * math.cos(phase) * sinc)
    return min(o["errorBound"], 1.65 * math.sqrt(max(0.0, variance)) + f["cold"])
