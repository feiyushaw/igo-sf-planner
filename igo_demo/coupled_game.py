"""Stage B: Multi-Agent Coupled Stackelberg Game & Online Per-Vehicle Bayesian Intent Inference.

For every dynamic interactive vehicle j in the scene:
  1. Online Bayesian Intent Tracker (`MultiAgentIntentTracker`):
     Maintains a 3-intent posterior P(m_j | H_t) over:
       - H0 (`yield`   / 礼让, politeness = 0.85)
       - H1 (`neutral` / 中性, politeness = 0.45)
       - H2 (`assert`  / 激进, politeness = 0.05)
     Updates beliefs every replan frame from closed-loop prediction residuals against
     actual observed (s_j, l_j, vx_j).
  2. Coupled Stackelberg Follower Step (`step_coupled_follower`):
     Couples every dynamic vehicle's longitudinal IDM braking & lateral cut-in abort/yield
     directly into Ego's rollout loop (mirrored identically in C `_fast_rollout.c` and
     Apple M6 Metal GPU `_metal_rollout.m`).
  3. Social Interaction Disturbance Cost:
     Penalizes excess braking and forced lateral abort induced on surrounding vehicles so
     Ego negotiates cooperatively rather than bullying polite traffic.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prng import clamp

INTENT_POLITENESS: Tuple[float, float, float] = (0.85, 0.45, 0.05)
INTENT_LABELS: Tuple[str, str, str] = ("礼让", "中性", "激进")
INTENT_IDS: Tuple[str, str, str] = ("yield", "neutral", "assert")


def get_igo_game_mode(p: Optional[Dict[str, Any]]) -> int:
    if not p:
        return 0
    try:
        return 1 if int(round(float(p.get("igo_game_mode", 0)))) >= 1 else 0
    except (TypeError, ValueError):
        return 0


def step_coupled_follower(
    s_o: float,
    l_o: float,
    vx_o: float,
    v_des: float,
    origin_l: float,
    target_l: float,
    is_cut_in: bool,
    politeness: float,
    ego_s: float,
    ego_l: float,
    ego_v: float,
    h: float,
) -> Tuple[float, float, float, float, float, float]:
    """One coupled Stackelberg follower step in response to Ego's state (ego_s, ego_l, ego_v).

    Returns:
      (s_next, l_next, vx_next, vy_cur, a_cur, social_rate)
    """
    # 1. Longitudinal free-flow + politeness-weighted IDM reaction to Ego ahead in overlapping lane
    a_free = clamp(1.4 * (v_des - vx_o), -3.5, 2.0)
    a_cmd = a_free
    if abs(ego_l - l_o) < 1.85:
        ds = ego_s - s_o - 4.3
        if 0.0 < ds < 22.0:
            dv = vx_o - ego_v
            s_star = 2.2 + (0.65 + 0.85 * politeness) * vx_o + max(0.0, vx_o * dv) / 3.5
            if ds < s_star:
                ratio = s_star / max(0.8, ds)
                idm_brake = -(0.35 + 0.65 * politeness) * 3.8 * min(2.2, ratio * ratio - 1.0)
                a_cmd = min(a_cmd, idm_brake)
    a_cmd = clamp(a_cmd, -5.5, 2.0)
    vx_next = clamp(vx_o + a_cmd * h, 0.0, max(v_des, 14.0))
    s_next = s_o + 0.5 * (vx_o + vx_next) * h

    # 2. Lateral cut-in reaction: polite/neutral follower yields/aborts if Ego claims gap
    vy = 0.0
    abort_pen = 0.0
    if is_cut_in:
        rel_s = ego_s - s_o
        ego_claims_gap = (-5.0 < rel_s < 7.0) and (ego_v > vx_o - 0.8) and (abs(ego_l - target_l) < 1.55)
        if ego_claims_gap and politeness > 0.28:
            # Yield / abort cut-in smoothly toward origin lane
            dl_back = origin_l - l_o
            vy = clamp(0.85 * politeness * dl_back, -0.95, 0.95)
            abort_pen = abs(target_l - l_o)
        elif (s_o - ego_s) < 40.0 and (s_o - ego_s) > -6.0:
            dl_go = target_l - l_o
            if abs(dl_go) > 0.03:
                vy = clamp(0.85 * dl_go, -1.05, 1.05)
    l_next = clamp(l_o + vy * h, -3.4, 3.4)

    # 3. Instantaneous social disturbance rate induced on this follower
    brk_excess = max(0.0, -a_cmd - 0.4)
    social_rate = 0.28 * brk_excess * brk_excess + 0.35 * abort_pen * abort_pen
    return s_next, l_next, vx_next, vy, a_cmd, social_rate


class MultiAgentIntentTracker:
    """Online per-vehicle 3-intent Bayesian posterior tracker across replanning frames."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._last_ego: Optional[Tuple[float, float, float]] = None
        self._last_t: Optional[float] = None

    def update_and_annotate(
        self,
        obs_list: Sequence[Dict[str, Any]],
        ego_state: Sequence[float],
        sim_t: float,
    ) -> List[Dict[str, Any]]:
        """Update per-vehicle intent posteriors from observed motion and annotate each dynamic obstacle."""
        ego_s, ego_l, ego_v = float(ego_state[0]), float(ego_state[1]), float(ego_state[2])
        dt = (sim_t - self._last_t) if self._last_t is not None else 0.0
        active_ids = set()
        summaries: List[Dict[str, Any]] = []

        for o in obs_list:
            vx = float(o.get("vx", 0.0))
            dyn_mode = str(o.get("dynMode", "static"))
            if dyn_mode == "static" and abs(vx) <= 1e-3:
                continue
            oid = int(o["id"])
            active_ids.add(oid)
            s_cur = float(o["s"])
            l_cur = float(o["l"])
            v_des = float(o.get("vDes", vx))
            origin_l = float(o.get("originL", l_cur))
            target_l = float(o.get("targetL", l_cur))
            is_cut_in = dyn_mode == "cut_in"

            tr = self._tracks.get(oid)
            if tr is None:
                tr = {
                    "probs": [0.34, 0.33, 0.33],
                    "prev_s": s_cur,
                    "prev_l": l_cur,
                    "prev_vx": vx,
                    "origin_l": origin_l,
                    "updates": 0,
                }
                self._tracks[oid] = tr
            elif dt > 0.015 and self._last_ego is not None:
                es0, el0, ev0 = self._last_ego
                # Roll forward each of the 3 intent hypotheses over dt and score against actual obs
                n_sub = max(1, min(10, int(round(dt / 0.025))))
                h_sub = dt / n_sub
                new_unnorm: List[float] = []
                for m_idx, pol in enumerate(INTENT_POLITENESS):
                    sp, lp, vxp = tr["prev_s"], tr["prev_l"], tr["prev_vx"]
                    for _ in range(n_sub):
                        sp, lp, vxp, _, _, _ = step_coupled_follower(
                            sp, lp, vxp, v_des, tr["origin_l"], target_l, is_cut_in, pol,
                            es0, el0, ev0, h_sub,
                        )
                    err2 = (s_cur - sp) ** 2 + 6.0 * (l_cur - lp) ** 2 + 0.30 * (vx - vxp) ** 2
                    prior = 0.94 * tr["probs"][m_idx] + 0.02
                    lik = math.exp(-min(30.0, err2 / (2.0 * 0.16 * 0.16)))
                    new_unnorm.append(prior * lik)
                sm = sum(new_unnorm)
                if sm > 1e-12:
                    tr["probs"] = [p / sm for p in new_unnorm]
                tr["updates"] += 1

            tr["prev_s"] = s_cur
            tr["prev_l"] = l_cur
            tr["prev_vx"] = vx

            probs = tr["probs"]
            exp_pol = sum(probs[m] * INTENT_POLITENESS[m] for m in range(3))
            top_m = max(range(3), key=lambda m: probs[m])

            # Annotate obstacle dict in-place so rollout (Python/C/Metal) & publisher use inferred politeness
            o["originL"] = tr["origin_l"]
            o["politeness"] = round(exp_pol, 4)
            o["intentProbs"] = [round(p, 3) for p in probs]
            o["intentLabel"] = INTENT_LABELS[top_m]
            o["intentId"] = INTENT_IDS[top_m]
            summaries.append({
                "id": oid,
                "dynMode": dyn_mode,
                "politeness": round(exp_pol, 3),
                "intentProbs": [round(p, 3) for p in probs],
                "intentLabel": INTENT_LABELS[top_m],
                "intentId": INTENT_IDS[top_m],
                "topProb": round(probs[top_m], 3),
                "updates": tr["updates"],
            })

        for stale_id in [k for k in self._tracks if k not in active_ids]:
            self._tracks.pop(stale_id, None)

        self._last_ego = (ego_s, ego_l, ego_v)
        self._last_t = sim_t
        return summaries
