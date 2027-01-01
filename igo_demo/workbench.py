"""Complete 1:1 Workbench Simulation Engine managing all 4 controllers, 33 presets, 67 params, and V1-V5."""

import math
from typing import Any, Dict, List, Optional, Sequence

from .coupled_game import MultiAgentIntentTracker, get_igo_game_mode, step_coupled_follower
from .geometry import exact_obb_sat_gap_world, prep_world_obs, state_box
from .ilqr_spatial import eval_emergency_stop_profile, eval_ilqr_ctrl, solve_spatial_dual_loop
from .interactive_pub import build_plan_snapshot, publish_interactive_agents
from .multi_sat import MultiSatSolver
from .pair import (
    local_decision,
    make_behavior_flow,
    new_driver,
    peer_at,
    project_responses,
    propose,
    resolve_claim,
    response_coop,
    sense_driver,
    estimate_style,
    observe_style,
)
from .perception import measure_obstacles
from .plant import apply_act_err, observe_vehicle, rk4_coupled_step, shaped_act_step
from .prng import SIM_SEEDS, clamp, make_rng, sat
from .reactive_cbf import compute_ad_avoidance_ref, eval_satfwd_cbf
from .road import RoadRefCache, eval_road_kappa, fork_map
from .specs import (
    ALL_PRESETS,
    BAY_START,
    CONTROLLERS,
    DEFAULT_OBS_SAFE_MARGIN,
    FLOW_KEYS,
    INIT_PARAM_KEYS,
    PARAMS_DEF,
    SAMPLE_SPEC,
    STOP_SCENES,
    curvature_limit,
    default_params,
    independent_mode,
    is_follow_scene,
    is_pair_mode,
)
from .v1_v5_stats import (
    create_focus_stats,
    create_guidance_stats,
    create_moderation_stats,
    create_route_stats,
    create_weave_stats,
    get_igo_bay_use_mode,
    get_igo_focus_mode,
    get_igo_guidance_mode,
    get_igo_moderation_mode,
    get_igo_route_mode,
    get_igo_weave_mode,
    snapshot_focus_stats,
    snapshot_guidance_stats,
    snapshot_moderation_stats,
    snapshot_route_stats,
    snapshot_weave_stats,
)

MAX_HIST_SEC = 26.0
REC_INTERVAL = 0.02


class WorkbenchEngine:
    """Complete 1:1 Python port of the runtime & state machine in `自动驾驶避障试验台.html`."""

    def __init__(self, preset_index: int = 0) -> None:
        self.ad_road = RoadRefCache()
        self.turn_road = RoadRefCache()
        self.fork_roads = [RoadRefCache(), RoadRefCache()]

        self.current_ctrl: str = "multi_sat_fwd"
        self.current_preset_idx: int = 0
        self.params: Dict[str, Any] = default_params()
        self.obs_safe_margin: float = DEFAULT_OBS_SAFE_MARGIN

        self.ad_obs_state: Dict[str, Any] = {
            "mode": "sudden", "roadType": "straight", "autoSpawn": True,
            "nextId": 1, "noiseIndex": 0, "list": [],
            "avoided": 0, "collisions": 0, "curMinDist": float("inf"),
            "collidingNow": False, "rng": make_rng(SIM_SEEDS["traffic"]),
            "demoCar": None,
        }
        self.ad_planner: Dict[str, Any] = self._new_planner_memo(is_ego=True)
        self.rt: Dict[str, Any] = self._new_vehicle_rt([0.0] * 6, SIM_SEEDS["plant"])
        self.pair: Optional[Dict[str, Any]] = None
        self.sim_data: List[Dict[str, Any]] = []
        self._rec_seq: int = 0
        self.ext_force: Optional[Dict[str, float]] = None  # {"fx": .., "fy": .., "mag": .., "angle": ..}
        self._pub_plan_step: int = -999
        self._published_agents: List[Dict[str, Any]] = []
        self._prev_published_agents: List[Dict[str, Any]] = []
        self._prev_published_t: float = 0.0
        self._cached_plan_key: Any = None
        self._cached_plan_ui: Optional[Dict[str, Any]] = None
        self._snap_seq: int = 0
        self._last_snap_sig: Any = None
        self.intent_tracker = MultiAgentIntentTracker()
        self._intent_summaries: List[Dict[str, Any]] = []

        self.ad_multi_sat = MultiSatSolver(
            get_runtime=lambda: self.rt,
            get_road_type=lambda: self.ad_obs_state["roadType"],
            ad_road=self.ad_road,
            turn_road=self.turn_road,
            get_obs_safe_margin=lambda: self.obs_safe_margin,
            planner_params_fn=self.planner_params,
            is_ego_solver=True,
        )

        self.load_preset(preset_index)

    def _new_planner_memo(self, is_ego: bool = False) -> Dict[str, Any]:
        memo: Dict[str, Any] = {
            "lastPlan": None, "lastPlanStep": -999, "lastCtrl": "",
            "prevBranchId": "", "prevByBranch": {}, "lastValidPass": None,
            "lastAppliedJ": 0.0, "lastAppliedW": 0.0, "lastAppliedG": 0.0,
            "dirty": True, "cmdHist": [], "actHist": [], "histBase": 0,
            "lastDelayedW": 0.0, "peer": None,
        }
        if is_ego:
            memo["moderationStats"] = create_moderation_stats(get_igo_moderation_mode(self.params))
            memo["focusStats"] = create_focus_stats(get_igo_focus_mode(self.params))
            memo["weaveStats"] = create_weave_stats(get_igo_weave_mode(self.params))
            memo["routeStats"] = create_route_stats(get_igo_route_mode(self.params))
            memo["guidanceStats"] = create_guidance_stats(get_igo_guidance_mode(self.params), get_igo_bay_use_mode(self.params))
        return memo

    def _new_vehicle_rt(self, state: Sequence[float], seed: int) -> Dict[str, Any]:
        return {
            "t": 0.0, "step": 0, "nextRecT": REC_INTERVAL,
            "s": list(state), "obs": list(state), "ctrlOut": None,
            "cmdVal": [0.0, 0.0], "actState": [0.0, 0.0],
            "delayBuf": [], "delayPtr": 0,
            "obsDelayBuf": [], "obsDelayPtr": 0,
            "rng": make_rng(seed),
        }

    def ego_road(self) -> RoadRefCache:
        lp = self.ad_planner.get("lastPlan")
        if lp and (lp["best"].get("env") or {}).get("p", {}).get("turnAt"):
            return self.turn_road
        return self.ad_road

    def as_world(self, x: Sequence[float]) -> List[float]:
        if self.ego_road() is self.ad_road:
            return list(x)
        wx, wy, wyaw, _, _ = self.turn_road.frenet_to_world(x[0], x[1], x[4])
        return [wx, wy, x[2], x[3], wyaw, x[5]]

    def planner_params(self, p: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(p)
        if not self.pair:
            return out
        for k in ("ego_aggr", "agent_aggr", "aggr_noise", "aggr_seed", *FLOW_KEYS):
            out.pop(k, None)
        if self.pair.get("drivers"):
            for k in ("peer_s", "peer_v", "think_iters", "think_ms", "think_noise"):
                out.pop(k, None)
        return out

    def _get_init_state(self, p: Dict[str, Any]) -> List[float]:
        s0 = float(p.get("s_0", 0.0))
        k0 = eval_road_kappa(s0, self.ad_obs_state["roadType"], float(p.get("road_kappa", 0.0)))
        k_lim = curvature_limit(p)
        return [
            s0,
            float(p.get("l_0", 0.0)),
            float(p.get("v_0", 10.0)),
            float(p.get("a_0", 0.0)),
            math.radians(float(p.get("psi_0", 0.0))),
            sat(k0 + float(p.get("kap_0", 0.0)), k_lim),
        ]

    # ---- Obstacles ----
    def add_obstacle(
        self,
        s: float,
        l: float,
        yaw_deg: float,
        length: float,
        wid: float,
        kind: str = "custom",
        vx: float = 0.0,
        target_l: Optional[float] = None,
        dyn_mode: str = "static",
        true_politeness: float = 0.45,
    ) -> Dict[str, Any]:
        o = {
            "id": self.ad_obs_state["nextId"],
            "noiseIndex": self.ad_obs_state["noiseIndex"],
            "s": float(s), "l": float(l), "yawDeg": float(yaw_deg),
            "len": float(length), "wid": float(wid), "kind": kind,
            "vx": float(vx), "vy": 0.0,
            "vDes": float(vx),
            "originL": float(l),
            "targetL": float(l if target_l is None else target_l),
            "dynMode": str(dyn_mode),
            "truePoliteness": float(clamp(true_politeness, 0.0, 1.0)),
            "politeness": 0.45,
            "intentProbs": [0.34, 0.33, 0.33],
            "intentLabel": "中性",
            "passed": False, "collided": False,
        }
        self.ad_obs_state["nextId"] += 1
        self.ad_obs_state["noiseIndex"] += 1
        self.ad_obs_state["list"].append(o)
        self.ad_planner["dirty"] = True
        if self.pair:
            self.pair["memo"]["dirty"] = True
        return o

    def add_dynamic_cutin_car(self) -> Dict[str, Any]:
        s_pos = self.rt["s"][0]
        l_ego = self.rt["s"][1]
        from_l = 2.45 if l_ego < 1.2 else 0.0
        to_l = 0.0 if from_l > 1.2 else 2.45
        return self.add_obstacle(
            s_pos + 24.0, from_l, 0.0, 4.5, 1.90, "car",
            vx=6.5, target_l=to_l, dyn_mode="cut_in",
        )

    def spawn_random_obstacle(self, base_s: Optional[float] = None) -> Dict[str, Any]:
        r = self.ad_obs_state["rng"]
        s_use = base_s if base_s is not None else (self.rt["s"][0] + 36.0 + r() * 14.0)
        lane_roll = r()
        kind_roll = r()
        if kind_roll < 0.25:
            kind, length, wid, yaw_deg = "truck", 5.8 + r() * 1.0, 2.0 + r() * 0.2, (r() - 0.5) * 14.0
        elif kind_roll < 0.45:
            kind, length, wid, yaw_deg = "cone", 2.0 + r() * 0.6, 1.3 + r() * 0.3, (r() - 0.5) * 30.0
        else:
            kind, length, wid, yaw_deg = "car", 4.3 + r() * 0.6, 1.8 + r() * 0.2, (r() - 0.5) * 20.0
        nav_s = float(self.params.get("nav_s", 180.0))
        nav_gap = float(self.params.get("nav_gap", 160.0))
        l_obs = -0.25 + r() * 0.65
        if lane_roll > 0.80 and (not is_follow_scene(self.ad_obs_state["mode"]) or s_use < nav_s or (nav_s + BAY_START < s_use < nav_s + nav_gap)):
            l_obs = -2.70 + r() * 0.50
        elif lane_roll > 0.55:
            l_obs = 2.15 + r() * 0.55
        return self.add_obstacle(s_use, l_obs, yaw_deg, length, wid, kind)

    def add_sudden_obstacle(self) -> Dict[str, Any]:
        s_pos = self.rt["s"][0]
        return self.add_obstacle(s_pos + 16.0, 0.0, 0.0, 4.4, 1.90, "custom")

    def add_roadblock(self) -> None:
        s_pos = self.rt["s"][0]
        self.add_obstacle(s_pos + 15.5, -0.05, 0.0, 4.6, 1.95, "truck")
        self.add_obstacle(s_pos + 16.5, 2.45, 4.0, 4.8, 2.05, "custom")
        self.add_obstacle(s_pos + 16.0, -2.45, -3.0, 4.6, 2.00, "car")

    def clear_obstacles(self) -> None:
        self.ad_obs_state["list"].clear()
        self.ad_obs_state["collidingNow"] = False
        self.ad_obs_state["curMinDist"] = float("inf")
        self.ad_planner["dirty"] = True
        if self.pair:
            self.pair["memo"]["dirty"] = True

    def click_add_obstacle(
        self,
        wx: float,
        wy: float,
        yaw_deg: float,
        length: float,
        wid: float,
    ) -> Dict[str, Any]:
        s_pos = self.rt["s"][0]
        self.ad_road.ensure(self.ad_obs_state["roadType"], float(self.params.get("road_kappa", 0.0)), s_pos)
        s_obs, l_obs = self.ad_road.world_to_frenet(wx, wy, s_pos)
        l_obs = clamp(l_obs, -4.2, 4.2)
        return self.add_obstacle(s_obs, l_obs, yaw_deg, length, wid, "custom")

    def delete_obstacle_near(self, wx: float, wy: float, max_dist: float = 3.8) -> Optional[int]:
        s_pos = self.rt["s"][0]
        self.ad_road.ensure(self.ad_obs_state["roadType"], float(self.params.get("road_kappa", 0.0)), s_pos)
        best_idx = -1
        best_d = max_dist
        for i, o in enumerate(self.ad_obs_state["list"]):
            ox, oy, _, _, _ = self.ad_road.frenet_to_world(o["s"], o["l"], 0.0)
            d = math.hypot(wx - ox, wy - oy)
            if d < best_d:
                best_d = d
                best_idx = i
        if best_idx >= 0:
            removed = self.ad_obs_state["list"].pop(best_idx)
            self.ad_planner["dirty"] = True
            if self.pair:
                self.pair["memo"]["dirty"] = True
            return int(removed["id"])
        return None

    def set_auto_spawn(self, on: bool) -> None:
        self.ad_obs_state["autoSpawn"] = bool(on)

    def set_obs_safe_margin(self, margin: float) -> None:
        self.obs_safe_margin = clamp(float(margin), 0.10, 1.50)
        self.ad_planner["dirty"] = True
        if self.pair:
            self.pair["memo"]["dirty"] = True

    def set_ext_force(self, fx: float, fy: float, mag: float = 0.0, angle: float = 0.0) -> None:
        self.ext_force = {
            "fx": float(fx),
            "fy": float(fy),
            "mag": float(mag) if mag else math.hypot(fx, fy),
            "angle": float(angle),
        }

    def clear_ext_force(self) -> None:
        self.ext_force = None

    def init_obstacles_for_mode(self, mode: str, preserve_auto: bool = False) -> None:
        st = self.ad_obs_state
        st["noiseIndex"] = 0
        st["mode"] = mode or "sudden"
        st["list"] = []
        st["avoided"] = 0
        st["collisions"] = 0
        st["curMinDist"] = float("inf")
        st["collidingNow"] = False
        st["rng"] = make_rng(SIM_SEEDS["traffic"])
        st["demoCar"] = None
        self.ad_planner = self._new_planner_memo(is_ego=True)
        self.ad_multi_sat.reset()
        self.intent_tracker.reset()
        self._intent_summaries = []

        p = self.params
        if is_pair_mode(st["mode"]):
            if not preserve_auto:
                st["autoSpawn"] = False
            if mode == "local_route_seq":
                self.add_obstacle(124.4, 1.68, 10, 4.6, 2.0, "custom")
            if mode == "local_weave_360":
                self.add_obstacle(331.95, 2.22, 10, 4.6, 2.0, "custom")
                self.add_obstacle(360.45, 0.19, 10, 4.6, 2.0, "custom")
                self.add_obstacle(390.55, 2.61, 10, 4.6, 2.0, "custom")
            if mode == "local_solid_delay":
                self.add_obstacle(103.2, 3.13, 10, 4.6, 2.0, "custom")
                self.add_obstacle(107.0, -2.5, 0, 4.4, 1.9, "car")
                self.add_obstacle(143.4, -0.99, 10, 4.6, 2.0, "custom")
                self.add_obstacle(174.6, 3.14, 10, 4.6, 2.0, "custom")
            detour = mode in ("local_fork_detour", "local_reblock", "local_stagger", "local_guidance_bay")
            if mode == "local_closed" or detour:
                o = self.add_obstacle(float(p.get("nav_s", 120)) - 13.0, -2.5, 0, 4.4, 1.9, "car")
                if mode == "local_reblock":
                    st["demoCar"] = o["id"]
            if detour:
                at = float(p.get("nav_s", 120))
                if mode == "local_stagger":
                    self.add_obstacle(at + 54.6, 3.14, 10, 4.6, 2.0, "custom")
                if mode == "local_guidance_bay":
                    self.add_obstacle(at + 48.4, 1.25, 10, 4.6, 2.0, "custom")
                self.add_obstacle(at + 71.2, -2.30, 0, 6.4, 2.0, "truck")
                self.add_obstacle(at + 74.8, 0.38, 0, 6.3, 2.0, "truck")
            if mode == "local_block":
                self.add_obstacle(59.0, 2.5, 0, 4.4, 1.9, "car")
            if not is_follow_scene(mode):
                self.add_obstacle(48.0, 2.5, 0, 4.4, 1.9, "car")
        elif mode == "roadblock":
            if not preserve_auto:
                st["autoSpawn"] = False
            self.add_obstacle(15.5, -0.05, 0, 4.6, 1.95, "truck")
            self.add_obstacle(16.5, 2.45, 4, 4.8, 2.05, "custom")
            self.add_obstacle(16.0, -2.45, -3, 4.6, 2.00, "car")
        elif mode == "noise_speed":
            if not preserve_auto:
                st["autoSpawn"] = False
            self.add_obstacle(27.0, 0.0, 0, 4.4, 1.9, "car")
        elif mode == "preview":
            if not preserve_auto:
                st["autoSpawn"] = False
            self.add_obstacle(50.0, 0.0, 0, 4.4, 1.9, "car")
        elif mode == "dual_straight_block":
            if not preserve_auto:
                st["autoSpawn"] = True
            self.add_obstacle(24.0, 0.05, 0, 4.6, 1.95, "truck")
            self.add_obstacle(24.5, 2.45, 3, 4.6, 1.95, "custom")
            self.add_obstacle(58.0, -2.45, -6, 4.4, 1.90, "car")
        elif mode == "slalom_s":
            if not preserve_auto:
                st["autoSpawn"] = True
            self.add_obstacle(24.0, 0.05, 0, 4.4, 1.85, "car")
            self.add_obstacle(46.0, 2.45, -6, 4.6, 1.95, "truck")
            self.add_obstacle(58.0, -2.45, 4, 4.3, 1.85, "car")
            self.add_obstacle(70.0, -0.10, 8, 4.5, 1.85, "car")
        elif mode == "right_angle_obs":
            if not preserve_auto:
                st["autoSpawn"] = True
            self.add_obstacle(56.0, 0.05, 0, 4.4, 1.90, "custom")
            self.add_obstacle(74.0, -2.45, -4, 4.3, 1.85, "car")
            self.add_obstacle(96.0, 0.10, 6, 4.6, 1.90, "car")
        elif mode == "dyn_cutin":
            if not preserve_auto:
                st["autoSpawn"] = False
            self.add_obstacle(22.0, 2.45, 0.0, 4.5, 1.90, "car", vx=6.5, target_l=0.0, dyn_mode="cut_in")
            self.add_obstacle(48.0, 0.0, 0.0, 4.6, 1.95, "car", vx=8.0, target_l=0.0, dyn_mode="cruise")
            self.add_obstacle(72.0, 2.45, 0.0, 4.8, 1.95, "car", vx=6.0, target_l=0.0, dyn_mode="cut_in")
        elif mode == "dyn_convoy":
            if not preserve_auto:
                st["autoSpawn"] = False
            self.add_obstacle(22.0, 0.0, 0.0, 5.8, 2.00, "truck", vx=4.5, target_l=0.0, dyn_mode="slow_truck")
            self.add_obstacle(42.0, 2.45, 0.0, 5.6, 2.00, "truck", vx=5.5, target_l=2.45, dyn_mode="slow_truck")
            self.add_obstacle(64.0, 0.0, 0.0, 4.6, 1.90, "car", vx=5.8, target_l=0.0, dyn_mode="cruise")
            self.add_obstacle(86.0, 2.45, 0.0, 5.8, 2.00, "truck", vx=4.8, target_l=0.0, dyn_mode="cut_in")
        elif mode == "gmm_symmetric":
            if not preserve_auto:
                st["autoSpawn"] = False
            # Symmetric centered obstacles where left & right homotopy costs are nearly tied
            self.add_obstacle(22.0, 0.0, 0.0, 4.6, 2.00, "car")
            self.add_obstacle(50.0, 0.0, 0.0, 4.8, 2.05, "truck")
            self.add_obstacle(78.0, 0.0, 0.0, 4.6, 2.00, "car")
        elif mode == "game_multi_cutin":
            if not preserve_auto:
                st["autoSpawn"] = False
            # Car 1: polite cut-in (truePoliteness=0.85 -> yields/aborts if Ego claims gap)
            self.add_obstacle(20.0, 2.45, 0.0, 4.5, 1.90, "car", vx=6.5, target_l=0.0, dyn_mode="cut_in", true_politeness=0.85)
            # Car 2: assertive cut-in (truePoliteness=0.05 -> presses cut-in, Ego must infer & yield/evade)
            self.add_obstacle(46.0, 2.45, 0.0, 4.6, 1.92, "car", vx=6.2, target_l=0.0, dyn_mode="cut_in", true_politeness=0.05)
            # Car 3: neutral cruise car ahead
            self.add_obstacle(74.0, 0.0, 0.0, 4.7, 1.95, "car", vx=7.8, target_l=0.0, dyn_mode="cruise", true_politeness=0.45)
        elif mode == "sudden":
            if not preserve_auto:
                st["autoSpawn"] = True
            self.add_obstacle(15.5, 0.0, 0, 4.4, 1.90, "custom")
            self.add_obstacle(36.0, -2.45, -5, 4.3, 1.85, "car")
            self.add_obstacle(56.0, 0.15, -10, 4.6, 1.95, "truck")
        else:
            if not preserve_auto:
                st["autoSpawn"] = True
            self.add_obstacle(28.0, 0.0, 0, 4.5, 1.90, "car")
            self.add_obstacle(72.0, 0.15, -12, 5.0, 2.0, "truck")

    # ---- Pair & Dual-Car Protocol ----
    def _resize_delay_buf(self, new_steps: int, veh: Dict[str, Any]) -> None:
        if new_steps <= 0:
            veh["delayBuf"], veh["delayPtr"] = [], 0
        else:
            fill = list(veh["cmdVal"])
            veh["delayBuf"] = [list(fill) for _ in range(new_steps)]
            veh["delayPtr"] = 0

    def _resize_obs_delay_buf(self, new_steps: int, veh: Dict[str, Any]) -> None:
        if new_steps <= 0:
            veh["obsDelayBuf"], veh["obsDelayPtr"] = [], 0
        else:
            veh["obsDelayBuf"] = [list(veh["s"]) for _ in range(new_steps)]
            veh["obsDelayPtr"] = 0

    def _plan_vehicle(self, car: Dict[str, Any], memo: Dict[str, Any], solver: MultiSatSolver) -> None:
        self.ad_road.ensure(self.ad_obs_state["roadType"], float(self.params.get("road_kappa", 0.0)), car["obs"][0])
        if solver.is_ego_solver:
            self._intent_summaries = self.intent_tracker.update_and_annotate(
                self.ad_obs_state["list"], car["obs"], self.rt["t"]
            )
        if solver.is_ego_solver and self._published_agents:
            max_res = 0.0
            first_cw = None
            for ag in self._published_agents:
                pr = ag.get("predResidual")
                if pr is not None and float(pr) > max_res:
                    max_res = float(pr)
                cw = ag.get("conflictWindow")
                if cw and first_cw is None:
                    first_cw = cw
            memo["interactiveFeedback"] = {"predResidual": max_res, "conflictWindow": first_cw}
        else:
            memo["interactiveFeedback"] = None
        obs_meas = measure_obstacles(self.ad_obs_state["list"], self.params, car["step"])
        memo["lastPlan"] = solver.plan(car["obs"], obs_meas, self.params, car["step"], memo)
        memo["lastPlanStep"] = car["step"]
        memo["lastCtrl"] = self.current_ctrl
        memo["dirty"] = False

    def _prepare_local(self) -> None:
        assert self.pair is not None
        tick = self.rt["step"]
        car, memo, drivers = self.pair["car"], self.pair["memo"], self.pair["drivers"]
        if tick < drivers[0]["due"] and tick < drivers[1]["due"] and not memo["dirty"] and not self.ad_planner["dirty"]:
            return
        p = self.params
        mode = self.ad_obs_state["mode"]

        def refresh(d, me, other, own, remote, cache):
            if tick < d["due"] and not cache["dirty"]:
                return
            sample = sense_driver(self.as_world(other["s"]) if d["slow"] else other["s"], remote, float(p["aggr_noise"]), d)
            d["period"] = max(20, round(float(p["think_ms"]) * 0.2 * (0.80 + 0.40 * d["clock"]()))) if d["slow"] else 10
            d["due"] = tick + d["period"]
            info = local_decision(d, me["s"], sample, own, float(p["v_cruise"]), tick)
            if is_follow_scene(mode):
                info["straight"] = True
                info["lane"] = info["otherLane"] = 0.0
            if info["straight"] and not info["first"]:
                last = ((cache.get("lastPlan") or {}).get("best") or {}).get("channels", {}).get("C3")
                if info["move"] < 0.98:
                    d["recovery"] = True
                if d["recovery"] and last is not None and math.isfinite(last):
                    info["previousLimit"] = last
                    info["recoveryCap"] = last + 3.0 * 0.005
                    if info["recoveryCap"] >= float(p["v_cruise"]) and info["move"] >= 0.98:
                        d["recovery"] = False
            if d["slow"]:
                info["iterCap"] = int(p["think_iters"])
                if mode in STOP_SCENES:
                    info["stopDemo"] = STOP_SCENES[mode]
            cache["peer"] = info
            if d["slow"] and tick >= d["nextMood"]:
                d["nextMood"] = tick + round(200.0 * (0.7 + 1.2 * d["mood"]()))
                u = d["mood"]()
                d["offset"] = -2.4 if u < 0.16 else (-1.0 if u < 0.43 else (0.0 if u < 0.76 else 0.5))

        old = self.ad_planner.get("peer")
        refresh(drivers[0], self.rt, car, float(p["ego_aggr"]), float(p["agent_aggr"]), self.ad_planner)
        if old and old["first"] != self.ad_planner["peer"]["first"]:
            self.pair["flips"] += 1
        refresh(drivers[1], car, self.rt, float(p["agent_aggr"]), float(p["ego_aggr"]), memo)
        if memo["peer"]["step"] == tick:
            d = drivers[1]
            d["bias"] = d.get("bias", 0.0) + clamp(min(0.0, d["offset"]) * float(p["think_noise"]) - d.get("bias", 0.0), -d["period"] * 0.005 * 2.4, d["period"] * 0.005 * 2.4)
            memo["peer"]["speedBias"] = d["bias"]
        self.pair["conflict"] = "独立判断冲突" if self.ad_planner["peer"]["first"] == memo["peer"]["first"] else ""
        if self.pair["conflict"]:
            self.pair["conflicts"] += 1

    def _prepare_pair(self) -> None:
        assert self.pair is not None
        if self.pair.get("drivers"):
            self._prepare_local()
            return
        car, memo, observers = self.pair["car"], self.pair["memo"], self.pair["observers"]
        announced = lambda pl: {"X": pl["best"]["X"], "tGrid": pl["best"]["tGrid"]} if pl else None
        prev = self.ad_planner.get("peer")
        through = self.ad_obs_state["mode"] == "merge_reverse"
        p = self.params
        a, b, bound = float(p["ego_aggr"]), float(p["agent_aggr"]), float(p["aggr_noise"])
        sense = lambda obs, val: estimate_style(obs["history"], observe_style(val, bound, obs["rng"]), bound)
        ego_p = propose(self.rt["s"], car["s"], a, sense(observers[0], b), through, prev)
        agent_p = propose(car["s"], self.rt["s"], b, sense(observers[1], a), not through, memo.get("peer"))
        ego_first = resolve_claim(ego_p, agent_p["claim"], through, prev)
        agent_first = resolve_claim(agent_p, ego_p["claim"], not through, memo.get("peer"))
        self.ad_planner["peer"] = response_coop(self.rt["s"], car["s"], ego_p, ego_first, through, prev, announced(memo.get("lastPlan")), (self.rt["step"] - memo["lastPlanStep"]) * 0.005, p, self.rt["step"])
        memo["peer"] = response_coop(car["s"], self.rt["s"], agent_p, agent_first, not through, memo.get("peer"), announced(self.ad_planner.get("lastPlan")), (self.rt["step"] - self.ad_planner["lastPlanStep"]) * 0.005, p, self.rt["step"])
        self.pair["conflict"] = ("双方争先" if ego_p["claim"] else "双方礼让") if ego_p["claim"] == agent_p["claim"] else ""
        if self.pair["conflict"]:
            self.pair["conflicts"] += 1
        if prev and prev["first"] != ego_first:
            self.pair["flips"] += 1

    def _reset_pair(self) -> None:
        self.pair = None
        self.ad_planner["peer"] = None
        mode = self.ad_obs_state["mode"]
        if not is_pair_mode(mode) or self.current_ctrl != "multi_sat_fwd" or self.ad_obs_state["roadType"] != "straight":
            return
        p = self.params
        peer_l = 2.5 if mode in ("local_reverse", "merge_reverse", "local_solid_delay", "local_route_seq", "local_guidance_bay") else 0.0
        s_init = [float(p.get("s_0", 0.0)) + float(p.get("peer_s", 0.0)), peer_l, float(p.get("peer_v", 10.0)), 0.0, 0.0, 0.0]
        car = self._new_vehicle_rt(s_init, SIM_SEEDS["traffic"])
        memo = self._new_planner_memo(is_ego=False)
        solver = MultiSatSolver(
            get_runtime=lambda: car,
            get_road_type=lambda: self.ad_obs_state["roadType"],
            ad_road=self.ad_road,
            turn_road=self.turn_road,
            get_obs_safe_margin=lambda: self.obs_safe_margin,
            planner_params_fn=self.planner_params,
            is_ego_solver=False,
        )
        self.pair = {
            "car": car, "memo": memo, "solver": solver, "gap": float("inf"),
            "hits": 0, "hit": False, "stable": 0, "breaks": 0, "flips": 0,
            "conflicts": 0, "conflict": "", "residual": float("inf"),
            "behavior": make_behavior_flow(int(p.get("flow_seed", 7))),
            "observers": [{"history": [], "rng": make_rng((2 * int(p.get("aggr_seed", 42)) + i) & 0xFFFFFFFF)} for i in (0, 1)],
        }
        if independent_mode(mode):
            d0 = new_driver(int(p.get("aggr_seed", 42)), False)
            d1 = new_driver(int(p.get("aggr_seed", 42)) + 1, True)
            d1.update({"clock": make_rng((30331 + int(p.get("flow_seed", 7))) & 0xFFFFFFFF), "mood": make_rng((8831 + int(p.get("flow_seed", 7))) & 0xFFFFFFFF), "nextMood": 0, "offset": 0.0, "bias": 0.0})
            self.pair["drivers"] = [d0, d1]
        self._resize_obs_delay_buf(round(float(p.get("obs_delay_ms", 0)) / 5.0), car)
        self._resize_delay_buf(round(float(p.get("act_delay_ms", 0)) / 5.0), car)
        car["obs"] = observe_vehicle(s_init, p, car["rng"])
        self._prepare_pair()
        self._plan_vehicle(car, memo, solver)
        car["ctrlOut"] = solver.ctrl(car["obs"], p, 0, memo)
        car["cmdVal"] = [car["ctrlOut"]["jCmd"], car["ctrlOut"]["u"]]
        if not car["delayBuf"] and not p.get("act_tau_ms", 0):
            car["actState"] = list(car["cmdVal"])

    def _private_behavior(self, step: int) -> Optional[Dict[str, float]]:
        assert self.pair is not None
        drift = self.pair["behavior"](step, self.params)
        if not self.pair.get("drivers") or not self.params.get("think_noise", 0):
            return drift
        u = dict(drift) if drift else {"l": 0.0, "v": 0.0, "lead": 0.0, "vLead": 0.0, "gap": 0.0}
        u["v"] += max(0.0, self.pair["drivers"][1]["offset"]) * float(self.params["think_noise"])
        return u

    def _check_pair(self) -> None:
        assert self.pair is not None
        car, memo = self.pair["car"], self.pair["memo"]
        x, y = self.rt["s"], car["s"]
        ego = self.as_world(x)
        self.pair["gap"] = exact_obb_sat_gap_world(ego[0], ego[1], ego[4], state_box(y))
        g = self.pair["gap"]
        for o in prep_world_obs(self.ad_obs_state["list"], self.ad_road):
            g = min(g, exact_obb_sat_gap_world(y[0], y[1], y[4], o))
        if g < 0.0 and not self.pair["hit"]:
            self.pair["hits"] += 1
            self.ad_obs_state["collisions"] += 1
        self.pair["hit"] = g < 0.0
        self.ad_obs_state["collidingNow"] = self.ad_obs_state["collidingNow"] or self.pair["hit"]
        self.ad_obs_state["curMinDist"] = min(self.ad_obs_state["curMinDist"], max(0.0, g))

        if self.pair.get("drivers"):
            ep, qp = self.ad_planner["peer"], memo["peer"]
            self.pair["residual"] = max(ep.get("error", float("inf")), qp.get("error", float("inf")))
        elif self.ad_planner["lastPlanStep"] == self.rt["step"] - 1:
            def mismatch(best_p, inp):
                if inp["sourceStep"] < 0:
                    return float("inf")
                res = 0.0
                for i, tg in enumerate(best_p["tGrid"]):
                    if tg > 1.5:
                        break
                    u = best_p["X"][i]
                    pr = peer_at(inp, tg + 0.001 * float(self.params.get("act_delay_ms", 0)))
                    res = max(res, math.hypot(u[0] - pr["s"], u[1] - pr["l"]))
                return res
            self.pair["residual"] = max(mismatch(self.ad_planner["lastPlan"]["best"], memo["peer"]), mismatch(memo["lastPlan"]["best"], self.ad_planner["peer"]))

        ds = (ego[0] - y[0]) * (1.0 if self.ad_planner["peer"]["first"] else -1.0)
        settled = (
            self.pair["residual"] < 0.15
            and not self.ad_obs_state["collidingNow"]
            and self.ad_planner["peer"]["first"] != memo["peer"]["first"]
            and ds > SAMPLE_SPEC.length + 1.0
            and max(abs(x[1]), abs(y[1])) < 0.35
            and abs(x[2] - y[2]) < 0.45
            and min(x[2], y[2]) > 1.0
            and not self.ad_planner["lastPlan"]["best"]["env"].get("brake")
            and not memo["lastPlan"]["best"]["env"].get("brake")
        )
        if not settled and self.pair["stable"] >= 200:
            self.pair["breaks"] += 1
        self.pair["stable"] = self.pair["stable"] + 1 if settled else 0

    def _advance_dynamic_obstacles(self, s_ego: float, dt: float = 0.005) -> None:
        obs_list = self.ad_obs_state["list"]
        if not obs_list:
            return
        l_ego = float(self.rt["s"][1])
        v_ego = float(self.rt["s"][2])
        coupled_sim = get_igo_game_mode(self.params) == 1 or self.ad_obs_state["mode"] == "game_multi_cutin"
        for idx, o in enumerate(obs_list):
            dyn_mode = str(o.get("dynMode", "static"))
            v_des = float(o.get("vDes", o.get("vx", 0.0)))
            if dyn_mode == "static" and abs(v_des) <= 1e-4:
                continue
            vx = float(o.get("vx", v_des))
            s_o = float(o["s"])
            l_o = float(o["l"])
            if coupled_sim:
                true_pol = float(o.get("truePoliteness", 0.45))
                s_next, l_next, vx_next, vy, _, _ = step_coupled_follower(
                    s_o, l_o, vx, v_des,
                    float(o.get("originL", l_o)), float(o.get("targetL", l_o)),
                    dyn_mode == "cut_in", true_pol, s_ego, l_ego, v_ego, dt,
                )
                # Keep obstacle-to-obstacle safety spacing as well
                for j, o2 in enumerate(obs_list):
                    if j == idx:
                        continue
                    if abs(float(o2["l"]) - l_o) < 1.65:
                        ds = float(o2["s"]) - s_o - 0.5 * (float(o["len"]) + float(o2["len"]))
                        if 0.0 < ds < 16.0 and vx_next > float(o2.get("vx", 0.0)):
                            vx_next = max(0.0, vx_next - 4.0 * dt)
                            s_next = s_o + vx_next * dt
                o["s"], o["l"], o["vx"], o["vy"] = s_next, l_next, vx_next, vy
                o["yawDeg"] = clamp(math.degrees(math.atan2(vy, max(2.5, vx_next))), -16.0, 16.0) if abs(vy) > 1e-3 else 0.0
                continue
            # Standard open-loop dynamic motion with IDM spacing between obstacles
            a_cmd = 1.6 * (v_des - vx)
            for j, o2 in enumerate(obs_list):
                if j == idx:
                    continue
                if abs(float(o2["l"]) - l_o) < 1.65:
                    ds = float(o2["s"]) - s_o - 0.5 * (float(o["len"]) + float(o2["len"]))
                    if 0.0 < ds < 22.0:
                        dv = vx - float(o2.get("vx", 0.0))
                        s_star = 2.5 + 1.1 * vx + max(0.0, vx * dv) / 3.2
                        if ds < s_star:
                            a_cmd = min(a_cmd, -3.5 * ((s_star / max(0.8, ds)) ** 2 - 1.0))
            a_cmd = clamp(a_cmd, -5.0, 2.2)
            vx = clamp(vx + a_cmd * dt, 0.0, max(v_des, 14.0))
            o["vx"] = vx
            o["s"] = s_o + vx * dt

            # Cut-in lateral motion when Ego approaches within 38 m
            if dyn_mode == "cut_in" and (s_o - s_ego) < 38.0 and (s_o - s_ego) > -4.0:
                t_l = float(o.get("targetL", l_o))
                dl = t_l - l_o
                if abs(dl) > 0.03:
                    vy = clamp(0.85 * dl, -1.05, 1.05)
                    o["vy"] = vy
                    o["l"] = l_o + vy * dt
                    o["yawDeg"] = clamp(math.degrees(math.atan2(vy, max(2.5, vx))), -16.0, 16.0)
                else:
                    o["vy"] = 0.0
                    o["yawDeg"] = 0.0
            else:
                o["vy"] = 0.0

    def _update_obstacles_per_step(self, true_state: Sequence[float]) -> None:
        s_pos, l_pos, epsi_pos = true_state[0], true_state[1], true_state[4]
        self._advance_dynamic_obstacles(s_pos, 0.005)
        self.ad_road.ensure(self.ad_obs_state["roadType"], float(self.params.get("road_kappa", 0.0)), s_pos)
        if self.ad_obs_state["autoSpawn"] and self.ego_road() is not self.turn_road:
            max_s = max((o["s"] for o in self.ad_obs_state["list"]), default=s_pos + 10.0)
            if max_s < s_pos + 46.0:
                self.spawn_random_obstacle(max(s_pos + 40.0, max_s + 42.0 + self.ad_obs_state["rng"]() * 14.0))
        wx, wy, wyaw, _, _ = self.ego_road().frenet_to_world(s_pos, l_pos, epsi_pos)
        min_dist = float("inf")
        any_hit = False
        keep_min_s = min(s_pos, self.pair["car"]["s"][0]) if self.pair else s_pos
        new_list = []
        for obs in self.ad_obs_state["list"]:
            if obs["s"] < keep_min_s - 28.0:
                continue
            new_list.append(obs)
            wo = prep_world_obs([obs], self.ad_road)[0]
            g = exact_obb_sat_gap_world(wx, wy, wyaw, wo)
            min_dist = min(min_dist, max(0.0, g))
            if g < 0.0:
                any_hit = True
                if not obs["collided"]:
                    obs["collided"] = True
                    self.ad_obs_state["collisions"] += 1
            if not obs["passed"] and s_pos > obs["s"] + obs["len"] * 0.5 + SAMPLE_SPEC.half_len:
                obs["passed"] = True
                if not obs["collided"]:
                    self.ad_obs_state["avoided"] += 1
        self.ad_obs_state["list"] = new_list
        self.ad_obs_state["curMinDist"] = min_dist
        self.ad_obs_state["collidingNow"] = any_hit

    def _eval_ego_ctrl(self, obs_state: Sequence[float]) -> Dict[str, Any]:
        p = self.params
        rt_type = self.ad_obs_state["roadType"]
        if self.current_ctrl == "satfwd_cbf":
            self.ad_road.ensure(rt_type, float(p.get("road_kappa", 0.0)), obs_state[0])
            near_w = prep_world_obs([o for o in self.ad_obs_state["list"] if obs_state[0] - 6.0 < o["s"] < obs_state[0] + float(p.get("sight_dist", 50)) + 12.0], self.ad_road)
            emg = eval_emergency_stop_profile(obs_state, near_w, p, rt_type, self.ad_road, self.obs_safe_margin)
            out = eval_satfwd_cbf(obs_state, self.ad_obs_state["list"], p, rt_type, self.ad_road, emg["stopReserve"], self.obs_safe_margin)
            self.ad_planner["lastPlan"] = None
            self.ad_planner["lastAppliedJ"] = out["jCmd"]
            self.ad_planner["lastAppliedW"] = out["u"]
            return out
        if self.current_ctrl == "multi_sat_fwd":
            if not self.ad_planner["lastPlan"] or self.ad_planner["dirty"] or self.ad_planner["lastCtrl"] != self.current_ctrl:
                if self.ad_planner["lastCtrl"] != self.current_ctrl:
                    self.ad_multi_sat.reset()
                    self.ad_planner["moderationStats"] = create_moderation_stats(get_igo_moderation_mode(p))
                    self.ad_planner["focusStats"] = create_focus_stats(get_igo_focus_mode(p))
                    self.ad_planner["weaveStats"] = create_weave_stats(get_igo_weave_mode(p))
                    self.ad_planner["routeStats"] = create_route_stats(get_igo_route_mode(p))
                    self.ad_planner["guidanceStats"] = create_guidance_stats(get_igo_guidance_mode(p), get_igo_bay_use_mode(p))
                self._plan_vehicle(self.rt, self.ad_planner, self.ad_multi_sat)
            return self.ad_multi_sat.ctrl(obs_state, p, self.rt["step"], self.ad_planner)
        # Spatial iLQR (ilqr_satfwd / ilqr_hardclip)
        if not self.ad_planner["lastPlan"] or self.ad_planner["dirty"] or self.ad_planner["lastCtrl"] != self.current_ctrl:
            self.ad_road.ensure(rt_type, float(p.get("road_kappa", 0.0)), obs_state[0])
            self.ad_planner["lastPlan"] = solve_spatial_dual_loop(obs_state, self.ad_obs_state["list"], p, self.current_ctrl, self.ad_planner, rt_type, self.ad_road, self.obs_safe_margin)
            self.ad_planner["lastPlanStep"] = self.rt["step"]
            self.ad_planner["lastCtrl"] = self.current_ctrl
            self.ad_planner["dirty"] = False
        return eval_ilqr_ctrl(obs_state, self.ad_planner["lastPlan"], p, self.current_ctrl, self.ad_planner, rt_type)

    def _pair_sample(self) -> Optional[Dict[str, Any]]:
        if not self.pair:
            return None
        y = self.pair["car"]["s"]
        ego = self.as_world(self.rt["s"])
        ep = self.ad_planner["peer"]
        mp = self.pair["memo"]["peer"]
        lp_best = self.ad_planner["lastPlan"]["best"]
        is_local = bool(self.pair.get("drivers"))
        return {
            "x": list(y), "first": ep["first"], "flips": self.pair["flips"], "stable": self.pair["stable"],
            "flowMode": int(self.params.get("flow_mode", 0)), "scale": float(self.params.get("flow_scale", 2.0)),
            "breaks": self.pair["breaks"], "ego": ep["own"], "agent": mp["own"],
            "conflict": self.pair["conflict"], "conflicts": self.pair["conflicts"],
            "egoBelief": ep["belief"], "agentBelief": mp["belief"],
            "residual": self.pair["residual"] if math.isfinite(self.pair["residual"]) else None,
            "gap": exact_obb_sat_gap_world(ego[0], ego[1], ego[4], state_box(y)),
            "decision": (lp_best.get("channels") or {}).get("decision"),
            "local": is_local, "period": mp.get("period", 10), "move": ep.get("move", 1.0),
            "paths": project_responses(ep, lp_best, 0.001 * float(self.params.get("act_delay_ms", 0))) if is_local else None,
            "plan": None if is_local else [[pt[0], pt[1]] for idx, pt in enumerate(self.pair["memo"]["lastPlan"]["best"]["X"]) if idx % 4 == 0],
        }

    def _refresh_published_agents(self) -> List[Dict[str, Any]]:
        lp = self.ad_planner.get("lastPlan")
        lp_step = int(self.ad_planner.get("lastPlanStep", -999))
        has_dyn = any(abs(float(o.get("vx", 0.0))) > 1e-3 or str(o.get("dynMode", "static")) != "static" for o in self.ad_obs_state["list"])
        if not lp or (not self.pair and not has_dyn):
            self._published_agents = []
            return self._published_agents
        if self._pub_plan_step == lp_step and self._published_agents:
            return self._published_agents
        dt_since = max(0.0, self.rt["t"] - self._prev_published_t) if self._prev_published_agents else 0.0
        act_delay = float(self.params.get("act_delay_ms", 0.0)) * 0.001
        agents = publish_interactive_agents(
            lp["best"],
            self.pair,
            self.ad_planner.get("peer"),
            self.params,
            self.ego_road(),
            act_delay_sec=act_delay,
            prev_published=self._prev_published_agents,
            dt_since_prev=dt_since,
            obs_list=self.ad_obs_state["list"] if has_dyn else None,
        )
        self._prev_published_agents = agents
        self._prev_published_t = self.rt["t"]
        self._published_agents = agents
        self._pub_plan_step = lp_step
        return agents

    def _push_sample(self, act_real: Sequence[float]) -> None:
        lp = self.ad_planner.get("lastPlan")
        ch = (lp["best"].get("channels") if lp else None) or {}
        is_igo = self.current_ctrl == "multi_sat_fwd"
        self._rec_seq += 1
        plan_ui = self.serialize_plan_for_ui()
        agents = self._refresh_published_agents()
        term_diag = (lp["best"].get("terminalDiag") if lp else None)
        best_terms = (lp["best"].get("terms") if lp else None)
        obs_sig = tuple((o["id"], round(o["s"], 1), round(o["l"], 1), o["collided"]) for o in self.ad_obs_state["list"])
        ef_sig = (round(self.ext_force["fx"], 2), round(self.ext_force["fy"], 2)) if self.ext_force else None
        snap_sig = (self.ad_planner.get("lastPlanStep"), self.current_ctrl, obs_sig, ef_sig)
        emit_full_snap = (snap_sig != self._last_snap_sig) or (self._rec_seq == 1)

        if emit_full_snap:
            self._snap_seq += 1
            self._last_snap_sig = snap_sig
            snap_plan = None
            if plan_ui:
                snap_plan = {
                    "solveMs": plan_ui["solveMs"],
                    "sSight": plan_ui["sSight"],
                    "best": plan_ui["best"],
                    "candidates": plan_ui["candidates"][:10],
                }
            snap_term = term_diag
            if term_diag and len(term_diag.get("brakeCertTraj") or []) > 28:
                bct = term_diag["brakeCertTraj"]
                stride = max(1, len(bct) // 24)
                snap_term = {**term_diag, "brakeCertTraj": [bct[i] for i in range(0, len(bct), stride)] + [bct[-1]]}
            snapshot = build_plan_snapshot(
                frame_id=self._snap_seq,
                sim_time=self.rt["t"],
                ego_state=self.rt["s"],
                obs_list=self.ad_obs_state["list"],
                ext_force=self.ext_force,
                serialized_plan=snap_plan,
                interactive_agents=agents,
                cost_terms=best_terms,
                terminal_diag=snap_term,
            )
            snap_payload: Dict[str, Any] = {"snapshotId": self._snap_seq, "snapshot": snapshot}
        else:
            snap_payload = {"snapshotId": self._snap_seq}

        rec = {
            "seq": self._rec_seq,
            "t": self.rt["t"],
            "evaluation": ch.get("evaluation") if emit_full_snap else None,
            "evalRef": self._snap_seq,
            "moderation": snapshot_moderation_stats(self.ad_planner["moderationStats"], ch.get("moderationFrame")) if is_igo else None,
            "focus": snapshot_focus_stats(self.ad_planner["focusStats"], ch.get("focusFrame")) if is_igo else None,
            "weave": snapshot_weave_stats(self.ad_planner["weaveStats"], ch.get("weaveFrame")) if is_igo else None,
            "route": snapshot_route_stats(self.ad_planner["routeStats"], ch.get("routeFrame")) if is_igo else None,
            "guidance": snapshot_guidance_stats(self.ad_planner["guidanceStats"], ch.get("guidanceFrame")) if is_igo else None,
            **snap_payload,
            "pair": self._pair_sample(),
            "s": list(self.rt["s"]),
            "obs": list(self.rt["obs"]),
            "u": self.rt["ctrlOut"]["u"],
            "tau": self.rt["ctrlOut"]["tau"],
            "act_cmd": self.rt["cmdVal"][1],
            "act_real": act_real[1],
            "j_cmd": self.rt["cmdVal"][0],
            "j_real": act_real[0],
            "y_obs": list(self.rt["ctrlOut"]["y_obs"]),
            "satInfo": self.rt["ctrlOut"]["satInfo"],
        }
        self.sim_data.append(rec)
        min_t = self.rt["t"] - MAX_HIST_SEC
        while len(self.sim_data) > 2 and self.sim_data[0]["t"] < min_t:
            self.sim_data.pop(0)

    def _advance_vehicle(self, rt: Dict[str, Any], memo: Dict[str, Any], solver: Optional[MultiSatSolver]) -> None:
        dt = 0.005
        p = self.params
        sensor_steps = max(1, round((float(p.get("ts_ms", 0)) / 1000.0) / dt)) if float(p.get("ts_ms", 0)) > 0 else 1
        obs_delay_steps = round((float(p.get("obs_delay_ms", 0)) / 1000.0) / dt) if float(p.get("obs_delay_ms", 0)) > 0 else 0
        ctrl_steps = max(1, round((float(p.get("tc_ms", 0)) / 1000.0) / dt)) if float(p.get("tc_ms", 0)) > 0 else 1
        delay_steps = round((float(p.get("act_delay_ms", 0)) / 1000.0) / dt) if float(p.get("act_delay_ms", 0)) > 0 else 0
        tau_a = float(p.get("act_tau_ms", 0)) / 1000.0
        gain_sc = 1.0 + float(p.get("act_gain_err", 0)) / 100.0
        act_bias = float(p.get("act_bias", 0))
        rt_type = self.ad_obs_state["roadType"]

        if len(rt["obsDelayBuf"]) != obs_delay_steps:
            self._resize_obs_delay_buf(obs_delay_steps, rt)
        if len(rt["delayBuf"]) != delay_steps:
            self._resize_delay_buf(delay_steps, rt)

        delayed_s = rt["s"]
        if obs_delay_steps > 0:
            delayed_s = rt["obsDelayBuf"][rt["obsDelayPtr"]]
            rt["obsDelayBuf"][rt["obsDelayPtr"]] = list(rt["s"])
            rt["obsDelayPtr"] = (rt["obsDelayPtr"] + 1) % obs_delay_steps

        if rt["step"] % sensor_steps == 0:
            rt["obs"] = observe_vehicle(delayed_s, p, rt["rng"])

        need_plan = False
        if self.current_ctrl != "satfwd_cbf":
            if self.pair and self.pair.get("drivers"):
                need_plan = (memo["peer"]["step"] == rt["step"] and memo["lastPlanStep"] != rt["step"]) or memo["dirty"] or memo["lastCtrl"] != self.current_ctrl
            else:
                need_plan = (rt["step"] - memo["lastPlanStep"] >= 10) or memo["dirty"] or memo["lastCtrl"] != self.current_ctrl

        if need_plan:
            if self.current_ctrl == "multi_sat_fwd":
                if memo["lastCtrl"] != self.current_ctrl:
                    (solver or self.ad_multi_sat).reset()
                    if solver is None:
                        memo["moderationStats"] = create_moderation_stats(get_igo_moderation_mode(p))
                        memo["focusStats"] = create_focus_stats(get_igo_focus_mode(p))
                        memo["weaveStats"] = create_weave_stats(get_igo_weave_mode(p))
                        memo["routeStats"] = create_route_stats(get_igo_route_mode(p))
                        memo["guidanceStats"] = create_guidance_stats(get_igo_guidance_mode(p), get_igo_bay_use_mode(p))
                self._plan_vehicle(rt, memo, solver or self.ad_multi_sat)
            else:
                self.ad_road.ensure(rt_type, float(p.get("road_kappa", 0.0)), rt["obs"][0])
                memo["lastPlan"] = solve_spatial_dual_loop(rt["obs"], self.ad_obs_state["list"], p, self.current_ctrl, memo, rt_type, self.ad_road, self.obs_safe_margin)
                memo["lastPlanStep"] = rt["step"]
                memo["lastCtrl"] = self.current_ctrl
                memo["dirty"] = False

        if rt["step"] % ctrl_steps == 0:
            rt["ctrlOut"] = solver.ctrl(rt["obs"], p, rt["step"], memo, self._private_behavior(rt["step"])) if solver else self._eval_ego_ctrl(rt["obs"])
            rt["cmdVal"] = [rt["ctrlOut"]["jCmd"], rt["ctrlOut"]["u"]]

        v_delayed = rt["cmdVal"]
        if delay_steps > 0:
            v_delayed = rt["delayBuf"][rt["delayPtr"]]
            rt["delayBuf"][rt["delayPtr"]] = list(rt["cmdVal"])
            rt["delayPtr"] = (rt["delayPtr"] + 1) % delay_steps

        ext_f = None if solver else self.ext_force
        if self.current_ctrl == "multi_sat_fwd":
            act_next, mean_cmd = shaped_act_step(v_delayed, memo["lastDelayedW"], rt["actState"], tau_a, dt)
            memo["lastDelayedW"] = v_delayed[1]
            act_real = apply_act_err(mean_cmd, gain_sc, act_bias)
            if solver is None and rt["t"] >= rt["nextRecT"] - 1e-9:
                rt["nextRecT"] = rt["t"] + REC_INTERVAL
                self._push_sample(act_real)
            plant_p = memo["lastPlan"]["best"]["env"]["p"] if (solver is None and memo.get("lastPlan") and (memo["lastPlan"]["best"].get("env") or {}).get("p", {}).get("turnAt")) else p
            s_next, _ = rk4_coupled_step(rt["s"], rt["actState"], mean_cmd, 0.0, gain_sc, act_bias, ext_f, dt, plant_p, rt_type)
        else:
            act_real = apply_act_err(rt["actState"] if tau_a > 1e-6 else v_delayed, gain_sc, act_bias)
            if solver is None and rt["t"] >= rt["nextRecT"] - 1e-9:
                rt["nextRecT"] = rt["t"] + REC_INTERVAL
                self._push_sample(act_real)
            s_next, act_next = rk4_coupled_step(rt["s"], rt["actState"], v_delayed, tau_a, gain_sc, act_bias, ext_f, dt, p, rt_type)

        memo["cmdHist"].append(list(rt["cmdVal"]))
        memo["actHist"].append(list(act_real))
        if len(memo["cmdHist"]) > 96:
            memo["cmdHist"].pop(0)
            memo["actHist"].pop(0)
            memo["histBase"] += 1
        rt["s"] = s_next
        rt["actState"] = act_next
        rt["step"] += 1
        rt["t"] = rt["step"] * dt

    def step_realtime_once(self) -> None:
        if self.pair and self.ad_obs_state["mode"] == "local_reblock":
            dist = float(self.params.get("nav_s", 120.0)) - self.rt["s"][0]
            if self.ad_obs_state["demoCar"] is not None and dist <= 64.0:
                dc = self.ad_obs_state["demoCar"]
                self.ad_obs_state["list"] = [o for o in self.ad_obs_state["list"] if o["id"] != dc]
                self.ad_obs_state["demoCar"] = None
                self.ad_planner["dirty"] = True
            elif self.ad_obs_state["demoCar"] is None and dist <= 39.0:
                self.add_obstacle(float(self.params.get("nav_s", 120.0)) - 0.5, -2.7, 10.0, 4.6, 2.0, "custom")
                self.ad_obs_state["demoCar"] = -999
        if self.pair:
            if self.pair.get("drivers"):
                if self.ad_planner["dirty"] and self.rt["step"] > 0:
                    self.pair["memo"]["dirty"] = True
                self._prepare_local()
            elif self.rt["step"] - self.ad_planner["lastPlanStep"] >= 10 or self.ad_planner["dirty"]:
                self._prepare_pair()
                self.pair["memo"]["dirty"] = self.ad_planner["dirty"]
        self._advance_vehicle(self.rt, self.ad_planner, None)
        if self.pair:
            self._advance_vehicle(self.pair["car"], self.pair["memo"], self.pair["solver"])
        self._update_obstacles_per_step(self.rt["s"])
        if self.pair:
            self._check_pair()

    def step_many(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step_realtime_once()

    def reset_realtime_simulation(self, preserve_auto: bool = True) -> None:
        p = self.params
        dt = 0.005
        obs_d = round((float(p.get("obs_delay_ms", 0)) / 1000.0) / dt) if float(p.get("obs_delay_ms", 0)) > 0 else 0
        act_d = round((float(p.get("act_delay_ms", 0)) / 1000.0) / dt) if float(p.get("act_delay_ms", 0)) > 0 else 0
        tau_a = float(p.get("act_tau_ms", 0)) / 1000.0
        gain_sc = 1.0 + float(p.get("act_gain_err", 0)) / 100.0
        act_bias = float(p.get("act_bias", 0))

        self.rt = self._new_vehicle_rt(self._get_init_state(p), SIM_SEEDS["plant"])
        self.pair = None
        self.init_obstacles_for_mode(self.ad_obs_state["mode"], preserve_auto=preserve_auto)
        self._reset_pair()
        self._update_obstacles_per_step(self.rt["s"])
        self.rt["obsDelayBuf"] = [list(self.rt["s"]) for _ in range(obs_d)]
        self.rt["obs"] = observe_vehicle(self.rt["s"], p, self.rt["rng"])
        self.rt["ctrlOut"] = self._eval_ego_ctrl(self.rt["obs"])
        self.rt["cmdVal"] = [self.rt["ctrlOut"]["jCmd"], self.rt["ctrlOut"]["u"]]
        self.rt["delayBuf"] = [[0.0, 0.0] for _ in range(act_d)]
        self.rt["actState"] = [0.0, 0.0] if (act_d > 0 or tau_a > 1e-6) else list(self.rt["cmdVal"])
        self.sim_data = []
        self._rec_seq = 0
        self._pub_plan_step = -999
        self._published_agents = []
        self._prev_published_agents = []
        self._prev_published_t = 0.0
        self._cached_plan_key = None
        self._cached_plan_ui = None
        self._snap_seq = 0
        self._last_snap_sig = None
        init_real = apply_act_err([0.0, 0.0] if act_d > 0 else self.rt["actState"], gain_sc, act_bias)
        self._push_sample(init_real)

    def load_preset(self, idx: int) -> None:
        idx = int(clamp(idx, 0, len(ALL_PRESETS) - 1))
        self.current_preset_idx = idx
        preset = ALL_PRESETS[idx]
        self.current_ctrl = preset["ctrl"]
        self.params = default_params()
        self.params.update(preset["p"])
        self.ad_obs_state["mode"] = preset["obsMode"]
        self.ad_obs_state["roadType"] = preset["roadType"]
        self.ext_force = None
        self.reset_realtime_simulation(preserve_auto=False)

    def select_controller(self, ctrl_id: str) -> None:
        if ctrl_id == self.current_ctrl:
            return
        if is_pair_mode(self.ad_obs_state["mode"]) and ctrl_id != "multi_sat_fwd":
            return
        self.current_ctrl = ctrl_id
        self.ad_planner["dirty"] = True
        self.ad_planner["lastPlan"] = None

    def set_param(self, key: str, val: Any) -> bool:
        """Set a parameter; returns True if a full reset was triggered (INIT_PARAM_KEYS)."""
        if key == "eval_scale_item":
            self.params.setdefault("eval_scales", {})[val["k"]] = float(val["v"])
            return False
        self.params[key] = float(val) if isinstance(val, (int, float)) else val
        if key in INIT_PARAM_KEYS:
            self.reset_realtime_simulation(preserve_auto=True)
            return True
        if key == "road_kappa":
            self.ad_road.ensure(self.ad_obs_state["roadType"], float(self.params["road_kappa"]), self.rt["s"][0])
        self.ad_planner["dirty"] = True
        if self.pair:
            self.pair["memo"]["dirty"] = True
        return False

    def set_road_type(self, rt_type: str) -> None:
        if is_pair_mode(self.ad_obs_state["mode"]) and rt_type != "straight":
            return
        self.ad_obs_state["roadType"] = rt_type
        if rt_type == "straight":
            self.params["road_kappa"] = 0.0
        elif rt_type == "s_curve" and abs(float(self.params.get("road_kappa", 0))) < 0.005:
            self.params["road_kappa"] = 0.022
        elif rt_type == "const_curve" and abs(float(self.params.get("road_kappa", 0))) < 0.005:
            self.params["road_kappa"] = 0.018
        elif rt_type == "right_angle":
            self.params["road_kappa"] = 0.24
            self.params["k_max"] = SAMPLE_SPEC.k_vehicle
        self.ad_planner["dirty"] = True

    def kick(self) -> None:
        self.rt["s"][4] -= 0.14
        self.rt["s"][5] -= 0.025
        self.ad_planner["dirty"] = True

    def serialize_plan_for_ui(self) -> Optional[Dict[str, Any]]:
        lp = self.ad_planner.get("lastPlan")
        if not lp:
            return None
        cache_key = (id(lp), self.ad_planner.get("lastPlanStep"), self.current_ctrl)
        if self._cached_plan_key == cache_key and self._cached_plan_ui is not None:
            return self._cached_plan_ui
        best = lp["best"]

        def pack_cand(c: Dict[str, Any], is_best: bool = False) -> Dict[str, Any]:
            X = c.get("X") or []
            tg = c.get("tGrid") or []
            stride = 1 if (is_best or len(X) <= 30) else max(1, len(X) // 26)
            idxs = [i for i in range(len(X)) if i % stride == 0 or i == len(X) - 1]
            if is_best:
                pts = [
                    [
                        round(X[i][0], 3),
                        round(X[i][1], 3),
                        round(X[i][2], 2),
                        round(X[i][3], 2) if len(X[i]) > 3 else 0.0,
                        round(X[i][4], 4) if len(X[i]) > 4 else 0.0,
                        round(X[i][5], 4) if len(X[i]) > 5 else 0.0,
                    ]
                    for i in idxs
                ]
            else:
                pts = [[round(X[i][0], 3), round(X[i][1], 3), round(X[i][2], 2)] for i in idxs]
            t_out = [round(tg[i], 3) for i in idxs if i < len(tg)] if (is_best and tg) else None
            c_env = c.get("env") or {}
            c_p = c_env.get("p") or {}
            turn_at = c_p.get("turnAt")
            out_c: Dict[str, Any] = {
                "branchId": c.get("branchId", ""),
                "valid": bool(c.get("valid")),
                "rejectReason": c.get("rejectReason", ""),
                "branchScore": round(c.get("branchScore", 0.0), 2) if math.isfinite(c.get("branchScore", 0.0)) else 9999.0,
                "igoElite": bool(c.get("igoElite")),
                "igoAltMode": bool(c.get("igoAltMode")),
                "igoFade": round(c.get("igoFade", 1.0), 3),
                "gmmMode": c.get("gmmMode"),
                "env": {
                    "brake": bool(c_env.get("brake")),
                    "decel": bool(c_env.get("decel")),
                    "predictNoise": bool(c_env.get("predictNoise")),
                    "p": {"turnAt": turn_at},
                },
                "X": pts,
            }
            if is_best:
                if t_out is not None:
                    out_c["tGrid"] = t_out
                if c.get("terminalDiag") is not None:
                    out_c["terminalDiag"] = c["terminalDiag"]
                if isinstance(c.get("terms"), dict):
                    out_c["terms"] = {
                        k: round(float(v), 3)
                        for k, v in c["terms"].items()
                        if isinstance(v, (int, float)) and math.isfinite(float(v))
                    }
            return out_c

        ch = best.get("channels")
        ch_out = None
        if ch:
            ns = ch.get("noise")
            ns_out = None
            if ns:
                ns_out = {
                    "etaMu": round(ns["etaMu"], 2), "etaMuC": round(ns["etaMuC"], 2),
                    "visible": [{"id": o["id"], "s": o["s"], "l": o["l"], "len": o["len"], "wid": o["wid"], "yawDeg": o["yawDeg"]} for o in ns["visible"]],
                    "updates": [{"id": u["id"], "radius": round(u["radius"], 2), "amp": round(u["amp"], 2), "period": round(u["period"], 2), "obs": {"s": u["obs"]["s"], "l": u["obs"]["l"], "len": u["obs"]["len"], "wid": u["obs"]["wid"], "yawDeg": u["obs"]["yawDeg"]}} for u in ns["updates"]],
                }
            c4 = ch.get("C4") or {}
            ch_out = {
                "liveObs": round(ch.get("liveObs", 0.0), 3),
                "C3": round(ch.get("C3", 0.0), 2),
                "C4": {
                    "lead": round(c4.get("lead", 0.0), 1),
                    "forecast": c4.get("forecast"),
                },
                "tauLead": round(ch.get("tauLead", 0.0), 2),
                "leadMean": round(ch.get("leadMean", 0.0), 2),
                "leadCap": round(ch.get("leadCap", 0.0), 2),
                "leadTrace": [{"selected": round(t["selected"], 2)} for t in (ch.get("leadTrace") or []) if t.get("selected") is not None],
                "sat1Mul": round(ch.get("sat1Mul", 1.0), 2),
                "sat2Mul": round(ch.get("sat2Mul", 1.0), 2),
                "b3Cap": round(ch.get("b3Cap", 0.064), 3),
                "preSteerRem": round(ch.get("preSteerRem", 0.0), 2),
                "mfFrames": ch.get("mfFrames", 1),
                "nModes": ch.get("nModes", 1),
                "gmm": ch.get("gmm"),
                "noise": ns_out,
            }

        cands = (lp.get("candidates") or [])[:28]
        packed = {
            "solveMs": round(lp.get("solveMs", 0.0), 2),
            "sSight": lp.get("sSight", self.params.get("sight_dist", 50.0)),
            "best": {**pack_cand(best, True), "channels": ch_out},
            "candidates": [pack_cand(c, i == 0) for i, c in enumerate(cands)],
        }
        self._cached_plan_key = cache_key
        self._cached_plan_ui = packed
        return packed

    def get_plan_packet(self) -> Dict[str, Any]:
        """Structured joint planning output (Ego + Published Interactive Agents + Route-2 Terminal)."""
        plan_ui = self.serialize_plan_for_ui()
        agents = self._refresh_published_agents()
        lp = self.ad_planner.get("lastPlan")
        best = lp["best"] if lp else None
        term_diag = best.get("terminalDiag") if best else None
        packet = build_plan_snapshot(
            frame_id=self._rec_seq,
            sim_time=self.rt["t"],
            ego_state=self.rt["s"],
            obs_list=self.ad_obs_state["list"],
            ext_force=self.ext_force,
            serialized_plan=plan_ui,
            interactive_agents=agents,
            cost_terms=(best.get("terms") if best else None),
            terminal_diag=term_diag,
        )
        packet["ctrl"] = self.current_ctrl
        packet["presetIdx"] = self.current_preset_idx
        return self._sanitize_json(packet)

    @staticmethod
    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: WorkbenchEngine._sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [WorkbenchEngine._sanitize_json(v) for v in obj]
        return obj

    def serialize_state(self, include_meta: bool = False, since_seq: int = -1) -> Dict[str, Any]:
        """Return compact JSON-safe snapshot for the 1:1 Workbench UI."""
        st = self.ad_obs_state
        if since_seq >= 0 and self.sim_data and self.sim_data[0]["seq"] <= since_seq + 1:
            recs = [r for r in self.sim_data if r["seq"] > since_seq]
            incremental = True
        else:
            recs = self.sim_data
            incremental = False

        cbf_ref = None
        if self.current_ctrl == "satfwd_cbf":
            s_pos = self.rt["s"][0]
            s_sight = float(self.params.get("sight_dist", 50.0))
            pts = []
            ds = -10.0
            while ds <= s_sight + 1e-6:
                rq = compute_ad_avoidance_ref(s_pos + ds, self.ad_obs_state["list"], self.params, self.obs_safe_margin)
                pts.append([round(s_pos + ds, 2), round(rq[0], 3)])
                ds += 1.5
            cbf_ref = pts

        out: Dict[str, Any] = {
            "t": round(self.rt["t"], 4),
            "step": self.rt["step"],
            "ctrl": self.current_ctrl,
            "presetIdx": self.current_preset_idx,
            "params": {k: v for k, v in self.params.items() if k != "eval_scales"},
            "evalScales": self.params.get("eval_scales", {}),
            "obsState": {
                "mode": st["mode"], "roadType": st["roadType"], "autoSpawn": st["autoSpawn"],
                "avoided": st["avoided"], "collisions": st["collisions"],
                "curMinDist": round(st["curMinDist"], 3) if math.isfinite(st["curMinDist"]) else None,
                "collidingNow": st["collidingNow"],
                "safeMargin": self.obs_safe_margin,
                "list": [
                    {
                        "id": o["id"], "s": round(o["s"], 3), "l": round(o["l"], 3),
                        "yawDeg": round(o["yawDeg"], 2), "len": round(o["len"], 2),
                        "wid": round(o["wid"], 2), "kind": o["kind"], "collided": o["collided"],
                        **(
                            {
                                "vx": round(float(o.get("vx", 0.0)), 2),
                                "dynMode": str(o.get("dynMode", "static")),
                                "politeness": round(float(o.get("politeness", 0.45)), 3),
                                "intentLabel": str(o.get("intentLabel", "中性")),
                                "intentProbs": o.get("intentProbs"),
                            }
                            if (abs(float(o.get("vx", 0.0))) > 1e-3 or str(o.get("dynMode", "static")) != "static")
                            else {}
                        ),
                    }
                    for o in st["list"]
                ],
            },
            "isPair": is_pair_mode(st["mode"]),
            "plan": self.serialize_plan_for_ui(),
            "interactiveAgents": self._refresh_published_agents(),
            "cbfRefPts": cbf_ref,
            "extForce": self.ext_force,
            "incremental": incremental,
            "totalRecs": len(self.sim_data),
            "recs": recs,
        }
        if include_meta:
            out["controllers"] = CONTROLLERS
            out["paramsDef"] = PARAMS_DEF
            out["presets"] = [
                {"index": pr["index"], "name": pr["name"], "sub": pr["sub"], "ctrl": pr["ctrl"], "obsMode": pr["obsMode"], "roadType": pr["roadType"]}
                for pr in ALL_PRESETS
            ]
        return self._sanitize_json(out)
