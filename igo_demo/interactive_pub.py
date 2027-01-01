"""Route 1: Interactive Other-Vehicle Trajectory Publishing & Immutable Per-Frame Plan Snapshots.

100% pure Python stdlib (Python 3.9+ compatible). Implements the contracts from
`docs/optimization_design.md` Section 2:
  - `AgentTrajectoryOut` and `PlanSnapshot` dataclasses with compact JSON-safe `.to_dict()`.
  - `RESPONSE_MODE_LABELS`: human-readable labels for the 6 behavioral modes in `RESPONSE_MODES`.
  - `interpolate_traj_at_tau`: linear state interpolation at relative horizon time `tau`.
  - `publish_interactive_agents`: structured trajectory publisher for both non-cooperative
    (6-mode conditional rollout + free-flow disturbance) and cooperative dual-IGO pair modes.
  - `build_plan_snapshot`: freezes an immutable per-frame snapshot for the dual-axis (`t x tau`)
    replay scrubber so historical scrubbing never leaks live obstacles or live plans.
"""

import bisect
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .coupled_game import (
    BELIEF_BRANCH_MIN_W,
    POL_ASSERT,
    POL_YIELD,
    belief_weights_from_obs,
    get_igo_game_mode,
    step_coupled_follower,
)
from .geometry import exact_obb_sat_gap_world, vehicle_box
from .pair import RESPONSE_MODES, peer_at, response_bank, step_responses
from .prng import clamp

RESPONSE_MODE_LABELS: Tuple[str, ...] = (
    "Accelerate / Assert",
    "Cruise Hold",
    "Gentle Yield",
    "Hard Brake",
    "Right Nudge",
    "Left Nudge",
)
assert len(RESPONSE_MODE_LABELS) == len(RESPONSE_MODES)

CONFLICT_GAP_THRESHOLD: float = 1.5
HORIZON_MAX_SEC: float = 3.5
HORIZON_DT_SEC: float = 0.1


def _safe_float(val: Any, ndigits: int = 4, default: Optional[float] = 0.0) -> Optional[float]:
    """Convert to a finite rounded float, or return `default` when non-finite."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return round(f, ndigits)


def _sanitize_json(obj: Any, ndigits: int = 4) -> Any:
    """Deep-copy into fresh JSON-safe Python primitives (no NaN/Inf, no shared mutable refs)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return round(obj, ndigits) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, ndigits) for v in obj]
    if hasattr(obj, "to_dict"):
        return _sanitize_json(obj.to_dict(), ndigits)
    return str(obj)


@dataclass
class AgentTrajectoryOut:
    """Structured planning output for a single interactive peer vehicle."""

    agent_id: int
    role: str  # "yield" | "assert" | "follow" | "independent"
    yield_prob: float
    t_grid: List[float]
    expected_states: List[List[float]]  # [k] -> [s, l, v, a, epsi, kap]
    mode_weights: List[float]
    modal_paths: List[List[List[float]]]  # [m][k] -> [s, l, v, epsi]
    min_obb_gap: float
    conflict_window: Optional[Tuple[float, float]]
    interaction_cost: float
    mode_labels: List[str] = field(default_factory=list)
    free_flow_states: List[List[float]] = field(default_factory=list)  # [k] -> [s, l, v, epsi]
    pred_residual: Optional[float] = None
    mode: str = "non_cooperative"
    current_state: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        cw: Optional[List[float]] = None
        if self.conflict_window is not None and len(self.conflict_window) >= 2:
            t0 = _safe_float(self.conflict_window[0], 3, None)
            t1 = _safe_float(self.conflict_window[1], 3, None)
            if t0 is not None and t1 is not None:
                cw = [t0, t1]
        return {
            "agentId": int(self.agent_id),
            "role": str(self.role),
            "yieldProb": _safe_float(clamp(float(self.yield_prob), 0.0, 1.0), 4, 0.0),
            "tGrid": [_safe_float(t, 3, 0.0) for t in self.t_grid],
            "expectedStates": [
                [_safe_float(v, 3, 0.0) for v in st]
                for st in self.expected_states
            ],
            "freeFlowStates": [
                [_safe_float(v, 3, 0.0) for v in st]
                for st in self.free_flow_states
            ],
            "modeWeights": [_safe_float(w, 4, 0.0) for w in self.mode_weights],
            "modeLabels": [str(lbl) for lbl in self.mode_labels],
            "modalPaths": [
                [[_safe_float(v, 3, 0.0) for v in pt] for pt in path]
                for path in self.modal_paths
            ],
            "minObbGap": _safe_float(self.min_obb_gap, 3, 99.0),
            "conflictWindow": cw,
            "interactionCost": _safe_float(max(0.0, float(self.interaction_cost)), 4, 0.0),
            "predResidual": _safe_float(self.pred_residual, 4, None) if self.pred_residual is not None else None,
            "mode": str(self.mode),
            "currentState": [_safe_float(v, 3, 0.0) for v in self.current_state],
        }


@dataclass
class PlanSnapshot:
    """Immutable per-frame planning snapshot for the dual-axis (`t x tau`) scrubber."""

    frame_id: int
    sim_time: float
    ego_state: List[float]
    obstacles: List[Dict[str, Any]]
    ext_force: Optional[Any]
    ego_traj: List[List[float]]
    ego_t_grid: List[float]
    ego_controls: List[List[float]]
    terminal_tail: Optional[List[List[float]]] = None
    brake_cert_traj: Optional[List[List[float]]] = None
    interactive_agents: List[Any] = field(default_factory=list)
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    cost_terms: Dict[str, float] = field(default_factory=dict)
    manifold_summary: Dict[str, Any] = field(default_factory=dict)
    terminal_diag: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        agents_out: List[Dict[str, Any]] = []
        for agent in self.interactive_agents:
            if hasattr(agent, "to_dict"):
                agents_out.append(_sanitize_json(agent.to_dict(), 4))
            elif isinstance(agent, dict):
                agents_out.append(_sanitize_json(agent, 4))

        cost_out: Dict[str, float] = {}
        for k, v in (self.cost_terms or {}).items():
            sv = _safe_float(v, 4, None)
            if sv is not None:
                cost_out[str(k)] = sv

        return {
            "frameId": int(self.frame_id),
            "simTime": _safe_float(self.sim_time, 4, 0.0),
            "egoState": [_safe_float(v, 4, 0.0) for v in self.ego_state],
            "obstacles": _sanitize_json(self.obstacles, 3),
            "extForce": _sanitize_json(self.ext_force, 4),
            "egoTraj": [
                [_safe_float(v, 3, 0.0) for v in pt]
                for pt in self.ego_traj
            ],
            "egoTGrid": [_safe_float(t, 3, 0.0) for t in self.ego_t_grid],
            "egoControls": [
                [_safe_float(v, 4, 0.0) for v in u]
                for u in self.ego_controls
            ],
            "terminalTail": (
                [[_safe_float(v, 3, 0.0) for v in pt] for pt in self.terminal_tail]
                if self.terminal_tail is not None
                else None
            ),
            "brakeCertTraj": (
                [[_safe_float(v, 3, 0.0) for v in pt] for pt in self.brake_cert_traj]
                if self.brake_cert_traj is not None
                else None
            ),
            "interactiveAgents": agents_out,
            "candidates": _sanitize_json(self.candidates, 3),
            "costTerms": cost_out,
            "manifoldSummary": _sanitize_json(self.manifold_summary, 4),
            "terminalDiag": _sanitize_json(self.terminal_diag, 4) if self.terminal_diag is not None else None,
        }


def interpolate_traj_at_tau(
    X: Sequence[Sequence[float]],
    t_grid: Sequence[float],
    tau: float,
) -> Optional[List[float]]:
    """Linearly interpolate state vector along `(X, t_grid)` at relative horizon time `tau`."""
    if not X or not t_grid:
        return None
    n = min(len(X), len(t_grid))
    if n <= 0:
        return None
    if not math.isfinite(tau):
        return None
    if n == 1 or tau <= float(t_grid[0]):
        return [float(v) for v in X[0]]
    if tau >= float(t_grid[n - 1]):
        return [float(v) for v in X[n - 1]]

    idx = bisect.bisect_right(t_grid, tau, 0, n) - 1
    if idx < 0:
        idx = 0
    elif idx >= n - 1:
        idx = n - 2

    t0 = float(t_grid[idx])
    t1 = float(t_grid[idx + 1])
    dt = t1 - t0
    u = 0.0 if dt <= 1e-12 else clamp((tau - t0) / dt, 0.0, 1.0)
    x0 = X[idx]
    x1 = X[idx + 1]
    dim = min(len(x0), len(x1))
    return [float(x0[j]) + u * (float(x1[j]) - float(x0[j])) for j in range(dim)]


def _build_horizon_grid(ego_t_grid: Sequence[float]) -> List[float]:
    t_end = float(ego_t_grid[-1]) if ego_t_grid else 0.0
    if not math.isfinite(t_end) or t_end <= 0.0:
        return [0.0]
    horizon = min(HORIZON_MAX_SEC, t_end)
    n_steps = int(math.floor(horizon / HORIZON_DT_SEC + 1e-9))
    return [round(k * HORIZON_DT_SEC, 3) for k in range(n_steps + 1)]


def _ego_world_pose(ego_state: Sequence[float], ego_road: Any) -> Tuple[float, float, float]:
    s = float(ego_state[0])
    l = float(ego_state[1])
    epsi = float(ego_state[4]) if len(ego_state) > 4 else 0.0
    if ego_road is not None and hasattr(ego_road, "frenet_to_world"):
        rx, ry, yaw, _, _ = ego_road.frenet_to_world(s, l, epsi)
        return float(rx), float(ry), float(yaw)
    return s, l, epsi


def _compute_pred_residual(
    cur_s: float,
    cur_l: float,
    prev_published: Optional[Sequence[Any]],
    dt_since_prev: float,
) -> Optional[float]:
    if not prev_published or not math.isfinite(dt_since_prev) or dt_since_prev <= 0.0:
        return None
    prev0 = prev_published[0]
    if isinstance(prev0, AgentTrajectoryOut):
        prev_X = prev0.expected_states
        prev_t = prev0.t_grid
    elif isinstance(prev0, dict):
        prev_X = prev0.get("expectedStates") or prev0.get("expected_states")
        prev_t = prev0.get("tGrid") or prev0.get("t_grid")
    else:
        return None
    if not prev_X or not prev_t:
        return None
    pred_st = interpolate_traj_at_tau(prev_X, prev_t, dt_since_prev)
    if pred_st is None or len(pred_st) < 2:
        return None
    err = math.hypot(cur_s - pred_st[0], cur_l - pred_st[1])
    return err if math.isfinite(err) else None


def _infer_role(peer: Optional[Dict[str, Any]]) -> str:
    if not peer:
        return "independent"
    if peer.get("first"):
        return "yield"
    if peer.get("straight"):
        return "follow"
    return "assert"


def _step_bank_to_target(
    bank: List[Dict[str, Any]],
    peer: Dict[str, Any],
    ego_X: Sequence[Sequence[float]],
    ego_t_grid: Sequence[float],
    target_bank_t: float,
    act_delay_sec: float,
) -> None:
    """Advance `bank` up to `target_bank_t` in <= 0.05 s substeps along ego trajectory."""
    cur_t = bank[0]["t"] if bank else 0.0
    if target_bank_t <= cur_t + 1e-12:
        return
    sub_dt = 0.05
    t_now = cur_t
    while t_now < target_bank_t - 1e-12:
        t_next = min(target_bank_t, t_now + sub_dt)
        ego_tau = max(0.0, t_now - act_delay_sec)
        x_ego = interpolate_traj_at_tau(ego_X, ego_t_grid, ego_tau)
        if x_ego is None:
            x_ego = list(ego_X[-1])
        step_responses(bank, peer, x_ego, t_next)
        t_now = t_next


def _publish_non_cooperative(
    ego_X: Sequence[Sequence[float]],
    ego_t_grid: Sequence[float],
    t_grid: List[float],
    pair_state: Dict[str, Any],
    ad_planner_peer: Dict[str, Any],
    ego_road: Any,
    act_delay_sec: float,
    prev_published: Optional[Sequence[Any]],
    dt_since_prev: float,
) -> Dict[str, Any]:
    bank = response_bank(ad_planner_peer)
    n_modes = len(bank)
    raw_weights = [max(0.0, float(b["weight"])) for b in bank]
    w_sum = sum(raw_weights)
    norm_weights = [w / w_sum for w in raw_weights] if w_sum > 1e-12 else [1.0 / max(1, n_modes)] * n_modes

    # If actuator delay > 0, align bank to t = act_delay_sec at tau = 0.0
    delay = max(0.0, float(act_delay_sec)) if math.isfinite(act_delay_sec) else 0.0
    if delay > 1e-9:
        _step_bank_to_target(bank, ad_planner_peer, ego_X, ego_t_grid, delay, delay)

    modal_paths: List[List[List[float]]] = [[] for _ in range(n_modes)]
    expected_states: List[List[float]] = []
    free_flow_states: List[List[float]] = []

    min_obb_gap = float("inf")
    conflict_taus: List[float] = []
    interaction_cost = 0.0
    prev_tau = 0.0

    for k, tau in enumerate(t_grid):
        if k > 0:
            _step_bank_to_target(bank, ad_planner_peer, ego_X, ego_t_grid, tau + delay, delay)

        x_ego = interpolate_traj_at_tau(ego_X, ego_t_grid, tau)
        if x_ego is None:
            x_ego = list(ego_X[-1])
        rx, ry, yaw = _ego_world_pose(x_ego, ego_road)

        exp_s = exp_l = exp_v = exp_a = exp_e = 0.0
        ff_s = ff_l = ff_v = ff_e = 0.0
        step_gap = float("inf")
        disturbance = 0.0

        for m_idx, b in enumerate(bank):
            w = norm_weights[m_idx]
            bs, bl, bv, ba, be = b["s"], b["l"], b["v"], b["a"], b["e"]
            modal_paths[m_idx].append([bs, bl, bv, be])

            exp_s += w * bs
            exp_l += w * bl
            exp_v += w * bv
            exp_a += w * ba
            exp_e += w * be

            bf = b["free"]
            ff_s += w * bf["s"]
            ff_l += w * bf["l"]
            ff_v += w * bf["v"]
            ff_e += w * bf["e"]

            g = exact_obb_sat_gap_world(rx, ry, yaw, vehicle_box(bs, bl, bv, be))
            if g < step_gap:
                step_gap = g

            dv = max(0.0, bf["v"] - bv)
            brk = max(0.0, bf["a"] - ba)
            dl = bl - bf["l"]
            lag_t = max(0.0, bf["s"] - bs) / max(2.0, bf["v"])
            disturbance += w * (0.4 * dv * dv + 0.15 * brk * brk + 0.8 * dl * dl + 0.3 * lag_t * lag_t)

        expected_states.append([exp_s, exp_l, exp_v, exp_a, exp_e, 0.0])
        free_flow_states.append([ff_s, ff_l, ff_v, ff_e])

        if step_gap < min_obb_gap:
            min_obb_gap = step_gap
        if step_gap < CONFLICT_GAP_THRESHOLD:
            conflict_taus.append(tau)

        if k > 0:
            dt = max(0.0, tau - prev_tau)
            interaction_cost += dt * disturbance / (1.0 + 0.2 * tau * tau)
        prev_tau = tau

    conflict_window: Optional[Tuple[float, float]] = None
    if conflict_taus:
        conflict_window = (conflict_taus[0], conflict_taus[-1])

    role = _infer_role(ad_planner_peer)
    belief_mean = clamp(float((ad_planner_peer.get("belief") or {}).get("mean", 0.5)), 0.0, 1.0)
    # Yielding probability combines modal posterior mass on yielding/decel modes with belief & role
    w_yield_modes = (
        (norm_weights[2] if n_modes > 2 else 0.0)
        + (norm_weights[3] if n_modes > 3 else 0.0)
        + 0.5 * (norm_weights[5] if n_modes > 5 else 0.0)
        + 0.25 * (norm_weights[1] if n_modes > 1 else 0.0)
    )
    if role == "yield":
        yield_prob = clamp(0.55 + 0.30 * w_yield_modes + 0.15 * (1.0 - belief_mean), 0.0, 1.0)
    else:
        yield_prob = clamp(0.45 * w_yield_modes + 0.15 * (1.0 - belief_mean), 0.0, 1.0)

    car_state = (pair_state.get("car") or {}).get("s")
    if car_state and len(car_state) >= 5:
        cur_s, cur_l = float(car_state[0]), float(car_state[1])
        cur_state = [float(v) for v in car_state[:6]]
    else:
        py = ad_planner_peer["y"]
        cur_s, cur_l = float(py[0]), float(py[1])
        cur_state = [float(py[0]), float(py[1]), float(py[2]), float(py[3]), float(py[4]), 0.0]

    pred_residual = _compute_pred_residual(cur_s, cur_l, prev_published, dt_since_prev)

    labels = list(RESPONSE_MODE_LABELS[:n_modes])
    while len(labels) < n_modes:
        labels.append(f"Mode {len(labels)}")

    out = AgentTrajectoryOut(
        agent_id=1,
        role=role,
        yield_prob=yield_prob,
        t_grid=t_grid,
        expected_states=expected_states,
        mode_weights=norm_weights,
        modal_paths=modal_paths,
        min_obb_gap=min_obb_gap if math.isfinite(min_obb_gap) else 99.0,
        conflict_window=conflict_window,
        interaction_cost=interaction_cost,
        mode_labels=labels,
        free_flow_states=free_flow_states,
        pred_residual=pred_residual,
        mode="non_cooperative",
        current_state=cur_state,
    )
    return out.to_dict()


def _publish_cooperative(
    ego_X: Sequence[Sequence[float]],
    ego_t_grid: Sequence[float],
    t_grid: List[float],
    pair_state: Dict[str, Any],
    ad_planner_peer: Optional[Dict[str, Any]],
    params: Dict[str, Any],
    ego_road: Any,
    prev_published: Optional[Sequence[Any]],
    dt_since_prev: float,
) -> Dict[str, Any]:
    peer_memo = pair_state.get("memo") or {}
    peer_plan = peer_memo.get("lastPlan") or {}
    peer_best = peer_plan.get("best") or {}
    peer_X = peer_best.get("X")
    peer_t_grid = peer_best.get("tGrid")

    car_state = (pair_state.get("car") or {}).get("s") or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    cur_state = [float(v) for v in car_state[:6]]
    while len(cur_state) < 6:
        cur_state.append(0.0)

    v_cruise = float(params.get("v_cruise", 10.0))

    expected_states: List[List[float]] = []
    modal_path: List[List[float]] = []
    free_flow_states: List[List[float]] = []

    min_obb_gap = float("inf")
    conflict_taus: List[float] = []
    interaction_cost = 0.0

    # Free-flow reference starts from peer's initial state at tau = 0
    init_peer = interpolate_traj_at_tau(peer_X, peer_t_grid, 0.0) if (peer_X and peer_t_grid) else None
    if init_peer is None:
        init_peer = list(cur_state)
    while len(init_peer) < 6:
        init_peer.append(0.0)

    ff_s = float(init_peer[0])
    ff_l = float(init_peer[1])
    ff_v = float(init_peer[2])
    ff_a = float(init_peer[3])
    ff_e = 0.0
    prev_tau = 0.0

    for k, tau in enumerate(t_grid):
        dt = max(0.0, tau - prev_tau) if k > 0 else 0.0

        if peer_X and peer_t_grid:
            p_st = interpolate_traj_at_tau(peer_X, peer_t_grid, tau)
        elif ad_planner_peer and ad_planner_peer.get("path"):
            pb = peer_at(ad_planner_peer, tau)
            p_st = [pb["s"], pb["l"], pb["v"], 0.0, pb["e"], 0.0]
        else:
            p_st = [
                cur_state[0] + cur_state[2] * tau,
                cur_state[1],
                cur_state[2],
                0.0,
                cur_state[4],
                0.0,
            ]
        assert p_st is not None
        while len(p_st) < 6:
            p_st.append(0.0)

        if k > 0 and dt > 0.0:
            # Simple free-flow cruise reference along peer's initial lane
            a_cmd = clamp(1.5 * (v_cruise - ff_v), -2.8, 2.0)
            da = clamp(a_cmd - ff_a, -9.0 * dt, 8.0 * dt)
            v_next = max(0.0, ff_v + dt * (ff_a + 0.5 * da))
            ff_s += 0.5 * (ff_v + v_next) * dt
            ff_v = v_next
            ff_a += da

        expected_states.append([p_st[0], p_st[1], p_st[2], p_st[3], p_st[4], p_st[5]])
        modal_path.append([p_st[0], p_st[1], p_st[2], p_st[4]])
        free_flow_states.append([ff_s, ff_l, ff_v, ff_e])

        x_ego = interpolate_traj_at_tau(ego_X, ego_t_grid, tau)
        if x_ego is None:
            x_ego = list(ego_X[-1])
        rx, ry, yaw = _ego_world_pose(x_ego, ego_road)

        g = exact_obb_sat_gap_world(rx, ry, yaw, vehicle_box(p_st[0], p_st[1], p_st[2], p_st[4]))
        if g < min_obb_gap:
            min_obb_gap = g
        if g < CONFLICT_GAP_THRESHOLD:
            conflict_taus.append(tau)

        if k > 0 and dt > 0.0:
            dv = max(0.0, ff_v - p_st[2])
            brk = max(0.0, ff_a - p_st[3])
            dl = p_st[1] - ff_l
            lag_t = max(0.0, ff_s - p_st[0]) / max(2.0, ff_v)
            dist = 0.4 * dv * dv + 0.15 * brk * brk + 0.8 * dl * dl + 0.3 * lag_t * lag_t
            interaction_cost += dt * dist / (1.0 + 0.2 * tau * tau)

        prev_tau = tau

    conflict_window: Optional[Tuple[float, float]] = None
    if conflict_taus:
        conflict_window = (conflict_taus[0], conflict_taus[-1])

    role = _infer_role(ad_planner_peer)
    belief = (ad_planner_peer or {}).get("belief") or {}
    belief_mean = clamp(float(belief.get("mean", 0.5)), 0.0, 1.0)
    belief_rad = clamp(float(belief.get("radius", 0.0)), 0.0, 0.5)
    if role == "yield":
        yield_prob = clamp(0.85 - 0.20 * belief_rad + 0.10 * (1.0 - belief_mean), 0.0, 1.0)
    else:
        yield_prob = clamp(0.15 + 0.20 * belief_rad - 0.10 * belief_mean, 0.0, 1.0)

    pred_residual = _compute_pred_residual(cur_state[0], cur_state[1], prev_published, dt_since_prev)

    out = AgentTrajectoryOut(
        agent_id=1,
        role=role,
        yield_prob=yield_prob,
        t_grid=t_grid,
        expected_states=expected_states,
        mode_weights=[1.0],
        modal_paths=[modal_path],
        min_obb_gap=min_obb_gap if math.isfinite(min_obb_gap) else 99.0,
        conflict_window=conflict_window,
        interaction_cost=interaction_cost,
        mode_labels=["Cooperative IGO Plan"],
        free_flow_states=free_flow_states,
        pred_residual=pred_residual,
        mode="cooperative",
        current_state=cur_state,
    )
    return out.to_dict()


def _publish_dynamic_obstacles(
    ego_X: Sequence[Sequence[float]],
    ego_t_grid: Sequence[float],
    t_grid: List[float],
    obs_list: Sequence[Dict[str, Any]],
    ego_road: Any,
    prev_published: Optional[Sequence[Any]] = None,
    dt_since_prev: float = 0.0,
    coupled_game: bool = False,
) -> List[Dict[str, Any]]:
    """Publish moving obstacle vehicles (open-loop or Stackelberg coupled closed-loop reaction)."""
    if not obs_list or not ego_X or not ego_t_grid:
        return []
    prev_by_id: Dict[int, Any] = {}
    if prev_published:
        for item in prev_published:
            aid = item.agent_id if isinstance(item, AgentTrajectoryOut) else (item.get("agentId") if isinstance(item, dict) else None)
            if aid is not None:
                prev_by_id[int(aid)] = item

    out_list: List[Dict[str, Any]] = []
    ego_s0 = float(ego_X[0][0])
    # Collect active dynamic obstacles for synchronized belief-space publishing
    dyn_entries: List[Dict[str, Any]] = []
    for o in obs_list:
        vx = float(o.get("vx", 0.0))
        vy = float(o.get("vy", 0.0))
        dyn_mode = str(o.get("dynMode", "static"))
        if abs(vx) <= 1e-3 and abs(vy) <= 1e-3 and dyn_mode == "static":
            continue
        s0 = float(o["s"])
        if s0 < ego_s0 - 15.0 or s0 > ego_s0 + 110.0:
            continue
        dyn_entries.append(o)

    if not dyn_entries:
        return []

    n_dyn = len(dyn_entries)
    # Initialize per-agent Yield (p=0.85) and Assert (p=0.05) belief-space branch states
    st_y = [[float(o["s"]), float(o["l"]), float(o.get("vx", 0.0)), float(o.get("vy", 0.0))] for o in dyn_entries]
    st_a = [[float(o["s"]), float(o["l"]), float(o.get("vx", 0.0)), float(o.get("vy", 0.0))] for o in dyn_entries]
    w_pairs = [belief_weights_from_obs(o) for o in dyn_entries]
    exp_trajs: List[List[List[float]]] = [[] for _ in range(n_dyn)]
    y_trajs: List[List[List[float]]] = [[] for _ in range(n_dyn)]
    a_trajs: List[List[List[float]]] = [[] for _ in range(n_dyn)]
    ff_trajs: List[List[List[float]]] = [[] for _ in range(n_dyn)]
    min_gaps: List[float] = [float("inf")] * n_dyn
    cw_taus: List[List[float]] = [[] for _ in range(n_dyn)]
    soc_costs: List[float] = [0.0] * n_dyn

    prev_tau = 0.0
    for idx_t, tau in enumerate(t_grid):
        dt_step = max(0.0, tau - prev_tau)
        ego_st = interpolate_traj_at_tau(ego_X, ego_t_grid, tau)
        if coupled_game and idx_t > 0 and dt_step > 1e-6 and ego_st is not None:
            snap_y = [(st_y[j][0], st_y[j][1], st_y[j][2], float(dyn_entries[j].get("len", 4.6))) for j in range(n_dyn)]
            snap_a = [(st_a[j][0], st_a[j][1], st_a[j][2], float(dyn_entries[j].get("len", 4.6))) for j in range(n_dyn)]
            for idx_d, o in enumerate(dyn_entries):
                v_des = float(o.get("vDes", o.get("vx", 0.0)))
                origin_l = float(o.get("originL", o["l"]))
                target_l = float(o.get("targetL", o["l"]))
                is_ci = str(o.get("dynMode", "static")) == "cut_in"
                len_o = float(o.get("len", 4.6))
                oth_y = [snap_y[j] for j in range(n_dyn) if j != idx_d]
                oth_a = [snap_a[j] for j in range(n_dyn) if j != idx_d]
                sy, ly, vxy, vyy, _, sry = step_coupled_follower(
                    snap_y[idx_d][0], snap_y[idx_d][1], snap_y[idx_d][2], v_des, origin_l, target_l,
                    is_ci, POL_YIELD, float(ego_st[0]), float(ego_st[1]), float(ego_st[2]), dt_step,
                    other_agents=oth_y, len_o=len_o,
                )
                sa, la, vxa, vya, _, sra = step_coupled_follower(
                    snap_a[idx_d][0], snap_a[idx_d][1], snap_a[idx_d][2], v_des, origin_l, target_l,
                    is_ci, POL_ASSERT, float(ego_st[0]), float(ego_st[1]), float(ego_st[2]), dt_step,
                    other_agents=oth_a, len_o=len_o,
                )
                st_y[idx_d] = [sy, ly, vxy, vyy]
                st_a[idx_d] = [sa, la, vxa, vya]
                wy, wa = w_pairs[idx_d]
                soc_costs[idx_d] += dt_step * (wy * sry + wa * sra) / (1.0 + 0.2 * tau * tau)

        ex = ey = eyaw = 0.0
        if ego_st is not None:
            ex, ey, eyaw = _ego_world_pose(ego_st, ego_road)

        for idx_d, o in enumerate(dyn_entries):
            s0 = float(o["s"])
            l0 = float(o["l"])
            vx0 = float(o.get("vx", 0.0))
            vy0 = float(o.get("vy", 0.0))
            v_des = float(o.get("vDes", vx0))
            target_l = float(o.get("targetL", l0))
            wy, wa = w_pairs[idx_d]

            if coupled_game:
                sy, ly, vxy, vyy = st_y[idx_d]
                sa, la, vxa, vya = st_a[idx_d]
                yaw_y = clamp(math.atan2(vyy, max(2.5, vxy)), -0.32, 0.32) if abs(vyy) > 1e-4 else 0.0
                yaw_a = clamp(math.atan2(vya, max(2.5, vxa)), -0.32, 0.32) if abs(vya) > 1e-4 else 0.0
                y_trajs[idx_d].append([sy, ly, vxy, yaw_y])
                a_trajs[idx_d].append([sa, la, vxa, yaw_a])
                st_o = wy * sy + wa * sa
                lt_o = wy * ly + wa * la
                v_o = wy * vxy + wa * vxa
                yaw_rel = wy * yaw_y + wa * yaw_a
                exp_trajs[idx_d].append([st_o, lt_o, v_o, 0.0, yaw_rel])
            else:
                st_o = s0 + vx0 * tau
                lt_o = l0 + (clamp(target_l - l0, -abs(vy0) * tau, abs(vy0) * tau) if abs(vy0) > 1e-4 else 0.0)
                v_o = vx0
                yaw_rel = clamp(math.atan2(vy0, max(2.5, vx0)), -0.32, 0.32) if (abs(vy0) > 1e-4 and abs(target_l - lt_o) > 0.05) else math.radians(float(o.get("yawDeg", 0.0)))
                exp_trajs[idx_d].append([st_o, lt_o, v_o, 0.0, yaw_rel])
            ff_trajs[idx_d].append([s0 + v_des * tau, l0, v_des, 0.0, 0.0])

            if ego_st is not None:
                o_len = float(o.get("len", 4.6))
                o_wid = float(o.get("wid", 1.95))
                r_b = math.hypot(o_len * 0.5, o_wid * 0.5)

                def _gap_at(s_q: float, l_q: float, yaw_q: float) -> float:
                    if ego_road is not None and hasattr(ego_road, "frenet_to_world"):
                        owx, owy, oyaw, _, _ = ego_road.frenet_to_world(s_q, l_q, yaw_q)
                    else:
                        owx, owy, oyaw = s_q, l_q, yaw_q
                    return exact_obb_sat_gap_world(ex, ey, eyaw, {
                        "wx": owx, "wy": owy, "bx": math.cos(oyaw), "by": math.sin(oyaw),
                        "len": o_len, "wid": o_wid, "rBound": r_b,
                    })

                if coupled_game:
                    g_eff = float("inf")
                    if wy >= BELIEF_BRANCH_MIN_W:
                        g_eff = min(g_eff, _gap_at(st_y[idx_d][0], st_y[idx_d][1], y_trajs[idx_d][-1][3]))
                    if wa >= BELIEF_BRANCH_MIN_W:
                        g_eff = min(g_eff, _gap_at(st_a[idx_d][0], st_a[idx_d][1], a_trajs[idx_d][-1][3]))
                    g = g_eff
                else:
                    g = _gap_at(st_o, lt_o, yaw_rel)

                if g < min_gaps[idx_d]:
                    min_gaps[idx_d] = g
                if g < CONFLICT_GAP_THRESHOLD:
                    cw_taus[idx_d].append(tau)
        prev_tau = tau

    for idx_d, o in enumerate(dyn_entries):
        s0 = float(o["s"])
        l0 = float(o["l"])
        vx0 = float(o.get("vx", 0.0))
        dyn_mode = str(o.get("dynMode", "static"))
        politeness = float(o.get("politeness", 0.45))
        intent_label = str(o.get("intentLabel", "中性"))
        intent_probs = o.get("intentProbs")
        wy, wa = w_pairs[idx_d]
        aid = 100 + int(o.get("id", 0))
        conflict_window = (cw_taus[idx_d][0], cw_taus[idx_d][-1]) if cw_taus[idx_d] else None
        prev_item = prev_by_id.get(aid)
        pred_res = _compute_pred_residual(s0, l0, [prev_item], dt_since_prev) if prev_item is not None else None
        role_str = "yield" if wy >= 0.62 else ("assert" if wa >= 0.62 else "uncertain")
        modal_paths = [y_trajs[idx_d], a_trajs[idx_d]] if coupled_game else [exp_trajs[idx_d]]
        mode_weights = [round(wy, 4), round(wa, 4)] if coupled_game else (list(intent_probs) if intent_probs else [1.0])
        mode_labels = (
            [f"礼让分支 (p=0.85, w={wy:.2f})", f"激进分支 (p=0.05, w={wa:.2f})"]
            if coupled_game
            else [f"Dynamic {dyn_mode} ({intent_label}, p={politeness:.2f})"]
        )
        out = AgentTrajectoryOut(
            agent_id=aid,
            role=role_str,
            yield_prob=wy,
            t_grid=t_grid,
            expected_states=exp_trajs[idx_d],
            mode_weights=mode_weights,
            modal_paths=modal_paths,
            min_obb_gap=min_gaps[idx_d] if math.isfinite(min_gaps[idx_d]) else 99.0,
            conflict_window=conflict_window,
            interaction_cost=soc_costs[idx_d],
            mode_labels=mode_labels,
            free_flow_states=ff_trajs[idx_d],
            pred_residual=pred_res,
            mode=f"{'coupled' if coupled_game else 'dynamic'}_{dyn_mode}",
            current_state=[s0, l0, vx0, 0.0, math.radians(float(o.get("yawDeg", 0.0)))],
        )
        d_out = out.to_dict()
        d_out["politeness"] = round(politeness, 3)
        d_out["wYield"] = round(wy, 3)
        d_out["wAssert"] = round(wa, 3)
        d_out["intentLabel"] = intent_label
        if intent_probs:
            d_out["intentProbs"] = [round(float(x), 3) for x in intent_probs]
        out_list.append(d_out)
    return out_list


def publish_interactive_agents(
    ego_plan_best: Optional[Dict[str, Any]],
    pair_state: Optional[Dict[str, Any]],
    ad_planner_peer: Optional[Dict[str, Any]],
    params: Dict[str, Any],
    ego_road: Any,
    act_delay_sec: float = 0.0,
    prev_published: Optional[Sequence[Any]] = None,
    dt_since_prev: float = 0.0,
    obs_list: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Publish structured interactive peer & dynamic-vehicle trajectories alongside the ego plan."""
    if ego_plan_best is None:
        return []
    ego_X = ego_plan_best.get("X")
    ego_t_grid = ego_plan_best.get("tGrid")
    if not ego_X or not ego_t_grid:
        return []

    t_grid = _build_horizon_grid(ego_t_grid)
    agents: List[Dict[str, Any]] = []

    if pair_state is not None:
        if pair_state.get("drivers"):
            if ad_planner_peer and ad_planner_peer.get("weights"):
                agents.append(
                    _publish_non_cooperative(
                        ego_X=ego_X,
                        ego_t_grid=ego_t_grid,
                        t_grid=t_grid,
                        pair_state=pair_state,
                        ad_planner_peer=ad_planner_peer,
                        ego_road=ego_road,
                        act_delay_sec=act_delay_sec,
                        prev_published=prev_published,
                        dt_since_prev=dt_since_prev,
                    )
                )
        else:
            agents.append(
                _publish_cooperative(
                    ego_X=ego_X,
                    ego_t_grid=ego_t_grid,
                    t_grid=t_grid,
                    pair_state=pair_state,
                    ad_planner_peer=ad_planner_peer,
                    params=params,
                    ego_road=ego_road,
                    prev_published=prev_published,
                    dt_since_prev=dt_since_prev,
                )
            )

    if obs_list:
        agents.extend(
            _publish_dynamic_obstacles(
                ego_X=ego_X,
                ego_t_grid=ego_t_grid,
                t_grid=t_grid,
                obs_list=obs_list,
                ego_road=ego_road,
                prev_published=prev_published,
                dt_since_prev=dt_since_prev,
                coupled_game=get_igo_game_mode(params) == 1,
            )
        )
    return agents


def _freeze_obstacle(obs: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "id": int(obs.get("id", 0)),
        "s": _safe_float(obs.get("s", 0.0), 3, 0.0),
        "l": _safe_float(obs.get("l", 0.0), 3, 0.0),
        "yawDeg": _safe_float(obs.get("yawDeg", 0.0), 2, 0.0),
        "len": _safe_float(obs.get("len", 4.4), 2, 4.4),
        "wid": _safe_float(obs.get("wid", 1.9), 2, 1.9),
        "kind": str(obs.get("kind", "car")),
        "collided": bool(obs.get("collided", False)),
    }
    if abs(float(obs.get("vx", 0.0))) > 1e-4 or str(obs.get("dynMode", "static")) != "static":
        out["vx"] = _safe_float(obs.get("vx", 0.0), 2, 0.0)
        out["vy"] = _safe_float(obs.get("vy", 0.0), 2, 0.0)
        out["dynMode"] = str(obs.get("dynMode", "static"))
    return out


def _freeze_ext_force(ext_force: Optional[Any]) -> Optional[Any]:
    if ext_force is None:
        return None
    if isinstance(ext_force, dict):
        fx = _safe_float(ext_force.get("fx", 0.0), 4, 0.0)
        fy = _safe_float(ext_force.get("fy", 0.0), 4, 0.0)
        raw_mag = ext_force.get("mag")
        mag = _safe_float(raw_mag, 4, None) if raw_mag is not None else _safe_float(math.hypot(fx or 0.0, fy or 0.0), 4, 0.0)
        ang = _safe_float(ext_force.get("angle", 0.0), 4, 0.0)
        return {"fx": fx, "fy": fy, "mag": mag, "angle": ang}
    if isinstance(ext_force, (list, tuple)) and len(ext_force) >= 2:
        return [_safe_float(ext_force[0], 4, 0.0), _safe_float(ext_force[1], 4, 0.0)]
    return None


def _estimate_t_grid_from_traj(traj: Sequence[Sequence[float]]) -> List[float]:
    if not traj:
        return []
    out = [0.0]
    t = 0.0
    for i in range(1, len(traj)):
        p0 = traj[i - 1]
        p1 = traj[i]
        ds = abs(float(p1[0]) - float(p0[0])) if len(p0) > 0 and len(p1) > 0 else 0.0
        dl = abs(float(p1[1]) - float(p0[1])) if len(p0) > 1 and len(p1) > 1 else 0.0
        dist = math.hypot(ds, dl)
        v0 = float(p0[2]) if len(p0) > 2 and math.isfinite(float(p0[2])) else 5.0
        v1 = float(p1[2]) if len(p1) > 2 and math.isfinite(float(p1[2])) else v0
        v_avg = max(0.5, 0.5 * (abs(v0) + abs(v1)))
        t += dist / v_avg
        out.append(round(t, 3))
    return out


def _freeze_candidate(cand: Dict[str, Any]) -> Dict[str, Any]:
    raw_X = cand.get("X") or []
    pts = [[_safe_float(v, 3, 0.0) for v in pt[:3]] for pt in raw_X]
    c_env = cand.get("env") or {}
    c_p = c_env.get("p") or {}
    score = _safe_float(cand.get("branchScore", 0.0), 2, 9999.0)
    return {
        "branchId": str(cand.get("branchId", "")),
        "valid": bool(cand.get("valid", False)),
        "rejectReason": str(cand.get("rejectReason", "")),
        "branchScore": score,
        "igoElite": bool(cand.get("igoElite", False)),
        "igoAltMode": bool(cand.get("igoAltMode", False)),
        "igoFade": _safe_float(cand.get("igoFade", 1.0), 3, 1.0),
        "env": {
            "brake": bool(c_env.get("brake", False)),
            "decel": bool(c_env.get("decel", False)),
            "predictNoise": bool(c_env.get("predictNoise", False)),
            "p": {"turnAt": _safe_float(c_p.get("turnAt"), 3, None) if c_p.get("turnAt") is not None else None},
        },
        "X": pts,
    }


def build_plan_snapshot(
    frame_id: int,
    sim_time: float,
    ego_state: Sequence[float],
    obs_list: Sequence[Dict[str, Any]],
    ext_force: Optional[Any],
    serialized_plan: Optional[Dict[str, Any]],
    interactive_agents: Sequence[Any],
    cost_terms: Optional[Dict[str, Any]] = None,
    terminal_diag: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Freeze a compact, JSON-safe, immutable snapshot dict for the dual-axis (`t x tau`) scrubber."""
    frozen_ego = [_safe_float(v, 4, 0.0) for v in ego_state]
    frozen_obs = [_freeze_obstacle(o) for o in (obs_list or [])]
    frozen_ext = _freeze_ext_force(ext_force)

    ego_traj: List[List[float]] = []
    ego_t_grid: List[float] = []
    ego_controls: List[List[float]] = []
    frozen_cands: List[Dict[str, Any]] = []
    manifold_summary: Dict[str, Any] = {}
    extracted_terms: Dict[str, float] = {}

    if serialized_plan:
        best = serialized_plan.get("best") or {}
        raw_X = best.get("X") or []
        ego_traj = [[_safe_float(v, 3, 0.0) for v in pt] for pt in raw_X]

        raw_t = best.get("tGrid")
        if raw_t:
            ego_t_grid = [_safe_float(t, 3, 0.0) for t in raw_t]
        elif ego_traj:
            ego_t_grid = _estimate_t_grid_from_traj(ego_traj)

        raw_U = best.get("U") or []
        ego_controls = [[_safe_float(v, 4, 0.0) for v in u] for u in raw_U]

        frozen_cands = [_freeze_candidate(c) for c in (serialized_plan.get("candidates") or [])]

        ch = best.get("channels") or {}
        manifold_summary = {
            "solveMs": _safe_float(serialized_plan.get("solveMs", 0.0), 2, 0.0),
            "sSight": _safe_float(serialized_plan.get("sSight", 50.0), 2, 50.0),
            "branchId": str(best.get("branchId", "")),
            "valid": bool(best.get("valid", False)),
            "rejectReason": str(best.get("rejectReason", "")),
            "branchScore": _safe_float(best.get("branchScore", 0.0), 2, 9999.0),
            "nModes": int(ch.get("nModes", 1)) if ch else 1,
            "mfFrames": int(ch.get("mfFrames", 1)) if ch else 1,
            "tauLead": _safe_float(ch.get("tauLead", 0.0), 3, 0.0) if ch else 0.0,
            "leadMean": _safe_float(ch.get("leadMean", 0.0), 3, 0.0) if ch else 0.0,
            "leadCap": _safe_float(ch.get("leadCap", 0.0), 3, 0.0) if ch else 0.0,
            "sat1Mul": _safe_float(ch.get("sat1Mul", 1.0), 3, 1.0) if ch else 1.0,
            "sat2Mul": _safe_float(ch.get("sat2Mul", 1.0), 3, 1.0) if ch else 1.0,
            "b3Cap": _safe_float(ch.get("b3Cap", 0.064), 4, 0.064) if ch else 0.064,
            "C3": _safe_float(ch.get("C3", 0.0), 2, 0.0) if ch else 0.0,
            "liveObs": _safe_float(ch.get("liveObs", 0.0), 3, 0.0) if ch else 0.0,
        }
        if isinstance(best.get("terms"), dict):
            for k, v in best["terms"].items():
                sv = _safe_float(v, 4, None)
                if sv is not None:
                    extracted_terms[str(k)] = sv

    if cost_terms is not None:
        final_terms: Dict[str, float] = {}
        for k, v in cost_terms.items():
            sv = _safe_float(v, 4, None)
            if sv is not None:
                final_terms[str(k)] = sv
    else:
        final_terms = extracted_terms

    terminal_tail: Optional[List[List[float]]] = None
    brake_cert_traj: Optional[List[List[float]]] = None
    frozen_term_diag: Optional[Dict[str, Any]] = None
    if terminal_diag is not None:
        frozen_term_diag = _sanitize_json(terminal_diag, 4)
        raw_tail = terminal_diag.get("terminalTail")
        if raw_tail is None:
            raw_tail = terminal_diag.get("terminal_tail")
        if raw_tail is not None:
            terminal_tail = [[_safe_float(v, 3, 0.0) for v in pt] for pt in raw_tail]
        raw_brake = terminal_diag.get("brakeCertTraj")
        if raw_brake is None:
            raw_brake = terminal_diag.get("brake_cert_traj")
        if raw_brake is not None:
            brake_cert_traj = [[_safe_float(v, 3, 0.0) for v in pt] for pt in raw_brake]

    snap = PlanSnapshot(
        frame_id=int(frame_id),
        sim_time=float(sim_time),
        ego_state=frozen_ego,
        obstacles=frozen_obs,
        ext_force=frozen_ext,
        ego_traj=ego_traj,
        ego_t_grid=ego_t_grid,
        ego_controls=ego_controls,
        terminal_tail=terminal_tail,
        brake_cert_traj=brake_cert_traj,
        interactive_agents=list(interactive_agents or []),
        candidates=frozen_cands,
        cost_terms=final_terms,
        manifold_summary=manifold_summary,
        terminal_diag=frozen_term_diag,
    )
    return snap.to_dict()
