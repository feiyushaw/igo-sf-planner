"""Stage B+: Belief-Space Risk-Sensitive Multi-Agent Coupled Stackelberg Game & Bayesian Intent Inference.

For every dynamic interactive vehicle j in the scene:
  1. Online Bayesian Intent Tracker (`MultiAgentIntentTracker`):
     Maintains a 3-intent posterior P(m_j | H_t) over:
       - H0 (`yield`   / 礼让, politeness = 0.85)
       - H1 (`neutral` / 中性, politeness = 0.45)
       - H2 (`assert`  / 激进, politeness = 0.05)
     Projects the posterior onto 2 exact belief-space rollout branches:
       - Yield branch  (p = 0.85, weight w_Y = P(yield) + 0.5 * P(neutral))
       - Assert branch (p = 0.05, weight w_A = P(assert) + 0.5 * P(neutral))
     Eliminating the Certainty-Equivalence "average politeness trap"!
  2. Smooth C1 Coupled Stackelberg Follower Step (`step_coupled_follower`):
     Smooth logistic gap-claim coupling + inter-agent IDM spacing directly coupled into
     Ego's rollout loop (mirrored bit-identically in C `_fast_rollout.c` and
     Apple M6 Metal GPU `_metal_rollout.m`).
  3. Risk-Sensitive CVaR & Social Disturbance Cost:
     Enforces hard OBB clearance on every active branch with posterior mass >= 0.15,
     adds assertive-branch CVaR tail risk, and penalizes expected social disturbance
     w_Y * soc_Y + w_A * soc_A.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .prng import clamp

INTENT_POLITENESS: Tuple[float, float, float] = (0.85, 0.45, 0.05)
INTENT_LABELS: Tuple[str, str, str] = ("礼让", "中性", "激进")
INTENT_IDS: Tuple[str, str, str] = ("yield", "neutral", "assert")

POL_YIELD: float = 0.85
POL_ASSERT: float = 0.05
BELIEF_BRANCH_MIN_W: float = 0.15


def _sig(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-clamp(z, -20.0, 20.0)))


def get_igo_game_mode(p: Optional[Dict[str, Any]]) -> int:
    if not p:
        return 0
    try:
        return 1 if int(round(float(p.get("igo_game_mode", 0)))) >= 1 else 0
    except (TypeError, ValueError):
        return 0


def belief_weights_from_obs(o: Dict[str, Any]) -> Tuple[float, float]:
    """Return (w_yield, w_assert) summing to 1.0 from obstacle annotation or politeness fallback."""
    if o.get("wYield") is not None and o.get("wAssert") is not None:
        wy = clamp(float(o["wYield"]), 0.0, 1.0)
        wa = clamp(float(o["wAssert"]), 0.0, 1.0)
        sm = wy + wa
        if sm > 1e-9:
            return wy / sm, wa / sm
    pol = float(o.get("politeness", 0.45))
    wy = clamp((pol - POL_ASSERT) / (POL_YIELD - POL_ASSERT), 0.0, 1.0)
    return wy, 1.0 - wy


def is_dynamic_obs(o: Dict[str, Any]) -> bool:
    if str(o.get("dynMode", "static")) == "cut_in":
        return True
    v_des = float(o.get("vDes", o.get("vx", 0.0)))
    vx = float(o.get("vx", 0.0))
    return abs(v_des) > 1e-4 or abs(vx) > 1e-4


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
    other_agents: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    len_o: float = 4.3,
) -> Tuple[float, float, float, float, float, float]:
    """One smooth C1 coupled Stackelberg follower step in response to Ego & surrounding traffic.

    Returns:
      (s_next, l_next, vx_next, vy_cur, a_cur, social_rate)
    """
    # 1. Longitudinal free-flow + smooth lateral-overlap politeness-weighted IDM reaction to Ego
    a_cmd = clamp(1.4 * (v_des - vx_o), -3.5, 2.0)
    dl_ego = abs(ego_l - l_o)
    if dl_ego < 2.6:
        ds = ego_s - s_o - 4.3
        if 0.0 < ds < 22.0:
            dv = vx_o - ego_v
            s_star = 2.2 + (0.65 + 0.85 * politeness) * vx_o + max(0.0, vx_o * dv) / 3.5
            if ds < s_star:
                lat_ov = _sig(3.2 * (1.85 - dl_ego))
                ratio = s_star / max(0.8, ds)
                idm_brake = -lat_ov * (0.35 + 0.65 * politeness) * 3.8 * min(2.2, ratio * ratio - 1.0)
                a_cmd = min(a_cmd, idm_brake)

    # Inter-agent IDM coupling (prevents followers in a convoy from overlapping each other)
    if other_agents:
        for s_k, l_k, vx_k, len_k in other_agents:
            if abs(l_k - l_o) < 1.85:
                ds_k = s_k - s_o - (0.5 * (len_k + len_o) + 0.3)
                if 0.0 < ds_k < 22.0:
                    dv_k = vx_o - vx_k
                    s_star_k = 2.2 + 1.15 * vx_o + max(0.0, vx_o * dv_k) / 3.5
                    if ds_k < s_star_k:
                        ratio_k = s_star_k / max(0.8, ds_k)
                        idm_k = -3.4 * min(2.2, ratio_k * ratio_k - 1.0)
                        a_cmd = min(a_cmd, idm_k)

    a_cmd = clamp(a_cmd, -5.5, 2.0)
    vx_next = clamp(vx_o + a_cmd * h, 0.0, max(v_des, 14.0))
    s_next = s_o + 0.5 * (vx_o + vx_next) * h

    # 2. Smooth C1 lateral cut-in vs yield-back reaction (zero hard threshold discontinuities)
    vy = 0.0
    abort_pen = 0.0
    if is_cut_in:
        rel_s = ego_s - s_o
        alpha_s = _sig(0.8 * (rel_s + 5.0)) * _sig(0.8 * (7.0 - rel_s))
        alpha_l = _sig(2.4 * (1.55 - abs(ego_l - target_l)))
        alpha_v = _sig(1.5 * (ego_v - vx_o + 0.8))
        alpha_claim = alpha_s * alpha_l * alpha_v
        yield_blend = clamp(politeness * alpha_claim, 0.0, 1.0)
        go_win = _sig(0.35 * (40.0 - (s_o - ego_s))) * _sig(0.5 * ((s_o - ego_s) + 6.0))
        vy_go = clamp(0.85 * (target_l - l_o), -1.05, 1.05) * go_win
        vy_back = clamp(0.85 * (origin_l - l_o), -0.95, 0.95)
        vy = (1.0 - yield_blend) * vy_go + yield_blend * vy_back
        abort_pen = yield_blend * abs(target_l - l_o)
    l_next = clamp(l_o + vy * h, -3.4, 3.4)

    # 3. Instantaneous social disturbance rate induced on this follower
    brk_excess = max(0.0, -a_cmd - 0.4)
    social_rate = 0.28 * brk_excess * brk_excess + 0.35 * abort_pen * abort_pen
    return s_next, l_next, vx_next, vy, a_cmd, social_rate


def step_belief_branch_list(
    obs_branch: List[Dict[str, Any]],
    pol_const: float,
    ego_s: float,
    ego_l: float,
    ego_v: float,
    roll_road: Any,
    h: float,
) -> List[float]:
    """Step all dynamic obstacles in a single belief branch (Yield or Assert) synchronously with inter-agent IDM."""
    n = len(obs_branch)
    snap = [(float(o["s"]), float(o["l"]), float(o.get("vx", 0.0)), float(o.get("len", 4.3))) for o in obs_branch]
    soc_rates: List[float] = [0.0] * n
    for i, lo in enumerate(obs_branch):
        if not is_dynamic_obs(lo):
            continue
        v_des_o = float(lo.get("vDes", lo.get("vx", 0.0)))
        is_ci = str(lo.get("dynMode", "static")) == "cut_in"
        others = [snap[j] for j in range(n) if j != i]
        sn_o, ln_o, vxn_o, vyn_o, _, sr_o = step_coupled_follower(
            snap[i][0], snap[i][1], snap[i][2], v_des_o,
            float(lo.get("originL", snap[i][1])), float(lo.get("targetL", snap[i][1])),
            is_ci, pol_const, ego_s, ego_l, ego_v, h,
            other_agents=others, len_o=snap[i][3],
        )
        yaw_rel = clamp(math.atan2(vyn_o, max(2.5, vxn_o)), -0.32, 0.32) if abs(vyn_o) > 1e-4 else 0.0
        owx, owy, oyaw, _, _ = roll_road.frenet_to_world(sn_o, ln_o, yaw_rel)
        lo["s"], lo["l"], lo["vx"], lo["vy"] = sn_o, ln_o, vxn_o, vyn_o
        lo["wx"], lo["wy"], lo["bx"], lo["by"] = owx, owy, math.cos(oyaw), math.sin(oyaw)
        soc_rates[i] = sr_o
    return soc_rates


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
        # Snapshot previous positions for inter-agent IDM coupling inside likelihood scoring
        prev_snap = {
            int(o["id"]): (
                float(self._tracks[int(o["id"])]["prev_s"]) if int(o["id"]) in self._tracks else float(o["s"]),
                float(self._tracks[int(o["id"])]["prev_l"]) if int(o["id"]) in self._tracks else float(o["l"]),
                float(self._tracks[int(o["id"])]["prev_vx"]) if int(o["id"]) in self._tracks else float(o.get("vx", 0.0)),
                float(o.get("len", 4.3)),
            )
            for o in obs_list
        }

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
            len_o = float(o.get("len", 4.3))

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
                others_i = [v for k, v in prev_snap.items() if k != oid]
                # Roll forward each of the 3 intent hypotheses over dt and score against actual obs
                n_sub = max(1, min(10, int(round(dt / 0.025))))
                h_sub = dt / n_sub
                new_unnorm: List[float] = []
                for m_idx, pol in enumerate(INTENT_POLITENESS):
                    sp, lp, vxp = tr["prev_s"], tr["prev_l"], tr["prev_vx"]
                    for _ in range(n_sub):
                        sp, lp, vxp, _, _, _ = step_coupled_follower(
                            sp, lp, vxp, v_des, tr["origin_l"], target_l, is_cut_in, pol,
                            es0, el0, ev0, h_sub, other_agents=others_i, len_o=len_o,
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
            w_yield = clamp(probs[0] + 0.5 * probs[1], 0.0, 1.0)
            w_assert = clamp(probs[2] + 0.5 * probs[1], 0.0, 1.0)
            top_m = max(range(3), key=lambda m: probs[m])

            # Annotate obstacle dict in-place so rollout (Python/C/Metal) & publisher use full belief-space weights
            o["originL"] = tr["origin_l"]
            o["politeness"] = round(exp_pol, 4)
            o["wYield"] = round(w_yield, 4)
            o["wAssert"] = round(w_assert, 4)
            o["intentProbs"] = [round(p, 3) for p in probs]
            o["intentLabel"] = INTENT_LABELS[top_m]
            o["intentId"] = INTENT_IDS[top_m]
            summaries.append({
                "id": oid,
                "dynMode": dyn_mode,
                "politeness": round(exp_pol, 3),
                "wYield": round(w_yield, 3),
                "wAssert": round(w_assert, 3),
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
