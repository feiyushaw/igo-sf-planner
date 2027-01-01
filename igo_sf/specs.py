"""Complete 1:1 specs, 4 controllers, 67 parameters, and all 33 presets from `自动驾驶避障试验台.html`."""

from dataclasses import dataclass
import math
from typing import Any, Dict, List

from .prng import clamp

# Three-lane road geometry (m)
AD_LANE_WIDTH = 2.50
AD_ROAD_L_MIN = -3.75
AD_RIGHT_TURN_DIV_L = -1.25
AD_LANE_DIV_L = 1.25
AD_ROAD_L_MAX = 3.75
AD_CURB_RESERVE = 0.12
DEFAULT_K_MAX = 0.18
TURN_ARC = 46.0
SOLID_LENGTH = 15.0
BAY_START = 32.0
OBS_L_BOUND = 0.30
DEFAULT_OBS_SAFE_MARGIN = 0.65


@dataclass(frozen=True)
class VehicleSpec:
    length: float = 4.00
    width: float = 1.55
    wheelbase: float = 2.35
    steer_ratio: float = 16.0
    max_steer_deg: float = 720.0

    @property
    def rear_overhang(self) -> float:
        return (self.length - self.wheelbase) * 0.5  # 0.825

    @property
    def front_overhang(self) -> float:
        return self.rear_overhang

    @property
    def front_reach(self) -> float:
        return self.wheelbase + self.front_overhang  # 3.175

    @property
    def com_offset(self) -> float:
        return self.length * 0.5 - self.rear_overhang  # 1.175

    @property
    def half_len(self) -> float:
        return self.length * 0.5

    @property
    def half_wid(self) -> float:
        return self.width * 0.5

    @property
    def k_vehicle(self) -> float:
        return math.tan(math.radians(self.max_steer_deg / self.steer_ratio)) / self.wheelbase

    @property
    def min_turn_radius(self) -> float:
        return 1.0 / self.k_vehicle


SAMPLE_SPEC = VehicleSpec()
_SAMPLE_K_VEHICLE: float = SAMPLE_SPEC.k_vehicle


def curvature_limit(p: Dict[str, Any]) -> float:
    val = float(p.get("k_max", DEFAULT_K_MAX))
    if val <= 0.0:
        return 0.0
    return _SAMPLE_K_VEHICLE if val > _SAMPLE_K_VEHICLE else val


def sample_steer_wheel_deg(kap: float) -> float:
    delta_f = math.atan(SAMPLE_SPEC.wheelbase * kap)
    return clamp(
        (SAMPLE_SPEC.steer_ratio * delta_f * 180.0) / math.pi,
        -SAMPLE_SPEC.max_steer_deg,
        SAMPLE_SPEC.max_steer_deg,
    )


CONTROLLERS: List[Dict[str, str]] = [
    {"id": "multi_sat_fwd", "label": "信息几何饱和前推 (IGO-SF)", "code": "6D·IGO"},
    {"id": "ilqr_satfwd", "label": "空间域双循环iLQR + 第6章前推 (对照)", "code": "s域6D+前推"},
    {"id": "ilqr_hardclip", "label": "空间域双循环iLQR 硬截断对照", "code": "硬截断对照"},
    {"id": "satfwd_cbf", "label": "单环第6章双CBF饱和前推 (无iLQR)", "code": "反应式对照"},
]

PARAMS_DEF: List[Dict[str, Any]] = [
    # Method layer
    {"layer": "method", "key": "igo_moderation", "label": "IGO 中庸评价 V1", "code": "0原版/1只观察/2严格/3分层", "min": 0, "max": 3, "step": 1, "val": 3},
    {"layer": "method", "key": "igo_focus", "label": "IGO 动作注意力 V2", "code": "0关闭/1只观察/2启用", "min": 0, "max": 2, "step": 1, "val": 2},
    {"layer": "method", "key": "igo_weave_focus", "label": "绕障动作迭代 V3", "code": "0关闭/1只观察/2启用", "min": 0, "max": 2, "step": 1, "val": 2},
    {"layer": "method", "key": "igo_route_sequence", "label": "导航连续换道 V4", "code": "0关闭/1只观察/2启用", "min": 0, "max": 2, "step": 1, "val": 2},
    {"layer": "method", "key": "igo_guidance", "label": "道路引导分解 V5", "code": "0关闭/1只观察/2启用", "min": 0, "max": 2, "step": 1, "val": 2},
    {"layer": "method", "key": "igo_bay_use", "label": "虚线区临时占用", "code": "0禁用/1有条件允许", "min": 0, "max": 1, "step": 1, "val": 0},
    {"layer": "method", "key": "igo_terminal_mode", "label": "终端前推与代价模式", "code": "0原版/1Qf/2前推/3三层", "min": 0, "max": 3, "step": 1, "val": 0},
    {"layer": "method", "key": "igo_horizon_mode", "label": "规划时域对齐模式", "code": "0空间域/1定长时域", "min": 0, "max": 1, "step": 1, "val": 0},
    {"layer": "method", "key": "igo_gmm_mode", "label": "多模态混合高斯 GMM-IGO", "code": "0单峰/1三模态", "min": 0, "max": 1, "step": 1, "val": 0},
    {"layer": "method", "key": "igo_game_mode", "label": "多车耦合 Stackelberg 博弈", "code": "0开环/1耦合博弈", "min": 0, "max": 1, "step": 1, "val": 0},
    {"layer": "method", "key": "igo_compute_backend", "label": "批前推算力引擎", "code": "0 CPU-C / 1 Metal-GPU", "min": 0, "max": 1, "step": 1, "val": 0},
    {"layer": "method", "key": "igo_batch_samples", "label": "IGO 每轮采样总数", "code": "N 采样", "min": 18, "max": 512, "step": 2, "val": 18},
    {"layer": "method", "key": "term_plan_sec", "label": "定长主规划时长", "code": "T_plan s", "min": 2.0, "max": 6.0, "step": 0.25, "val": 3.5},
    {"layer": "method", "key": "term_tail_sec", "label": "终端标称前推时长", "code": "T_tail s", "min": 0.5, "max": 4.0, "step": 0.25, "val": 2.0},
    {"layer": "method", "key": "term_beta", "label": "终端尾段折扣率", "code": "β_tail", "min": 0.0, "max": 0.40, "step": 0.02, "val": 0.10},
    {"layer": "method", "key": "eval_gain", "label": "IGO 评价记忆强度（0 关闭）", "code": "增益", "min": 0, "max": 0.6, "step": 0.05, "val": 0.25},
    {"layer": "method", "key": "eval_time", "label": "各评价项响应时间倍率", "code": "倍", "min": 0.5, "max": 3.0, "step": 0.1, "val": 1.0},
    {"layer": "method", "key": "ego_aggr", "label": "Ego 激进指数（0 礼让 / 1 争先）", "code": "αE", "min": 0, "max": 1, "step": 0.05, "val": 0.2},
    {"layer": "plant", "key": "agent_aggr", "label": "Agent 激进指数（仿真真值）", "code": "αA", "min": 0, "max": 1, "step": 0.05, "val": 0.5},
    {"layer": "sensor", "key": "aggr_noise", "label": "双方激进指数观测噪声（±）", "code": "Δα", "min": 0, "max": 0.5, "step": 0.025, "val": 0.2},
    {"layer": "sensor", "key": "aggr_seed", "label": "激进指数噪声种子（重置）", "code": "seed", "min": 1, "max": 999, "step": 1, "val": 42},
    {"layer": "plant", "key": "think_ms", "label": "Agent 平均思考周期（±20%）", "code": "ms", "min": 125, "max": 500, "step": 25, "val": 250},
    {"layer": "plant", "key": "think_iters", "label": "Agent 每次 IGO 迭代上限", "code": "轮", "min": 1, "max": 3, "step": 1, "val": 1},
    {"layer": "plant", "key": "think_noise", "label": "Agent 随机快慢偏好强度", "code": "倍", "min": 0, "max": 1.5, "step": 0.1, "val": 1.0},
    {"layer": "plant", "key": "flow_mode", "label": "Agent 行为噪声（0 关 / 1 均匀 / 2 双峰 / 3 稀疏）", "code": "模式", "min": 0, "max": 3, "step": 1, "val": 0},
    {"layer": "plant", "key": "flow_scale", "label": "行为变化时间尺度", "code": "s", "min": 1, "max": 6, "step": 0.25, "val": 2.0},
    {"layer": "plant", "key": "flow_v", "label": "Agent 期望速度扰动", "code": "±m/s", "min": 0, "max": 1.5, "step": 0.05, "val": 0.45},
    {"layer": "plant", "key": "flow_l", "label": "Agent 横向目标扰动", "code": "±m", "min": 0, "max": 0.25, "step": 0.01, "val": 0.10},
    {"layer": "plant", "key": "flow_tau", "label": "横纵预瞄时间扰动", "code": "±s", "min": 0, "max": 0.35, "step": 0.01, "val": 0.12},
    {"layer": "plant", "key": "flow_gap", "label": "Agent 跟车时距扰动", "code": "±s", "min": 0, "max": 0.2, "step": 0.01, "val": 0.06},
    {"layer": "plant", "key": "flow_seed", "label": "行为噪声种子（重置）", "code": "seed", "min": 1, "max": 999, "step": 1, "val": 7},
    {"layer": "plant", "key": "nav_right", "label": "导航方向", "code": "0 直行 / 1 右转", "min": 0, "max": 1, "step": 1, "val": 0},
    {"layer": "plant", "key": "nav_s", "label": "第一岔口里程", "code": "m", "min": 75, "max": 350, "step": 5, "val": 180},
    {"layer": "plant", "key": "nav_gap", "label": "两岔口间距", "code": "m", "min": 100, "max": 260, "step": 10, "val": 160},
    {"layer": "plant", "key": "nav_exit", "label": "导航优先岔口", "code": "1 / 2", "min": 1, "max": 2, "step": 1, "val": 1},
    {"layer": "plant", "key": "peer_s", "label": "Agent 初始领先距离", "code": "m", "min": -10, "max": 10, "step": 0.5, "val": 0},
    {"layer": "plant", "key": "peer_v", "label": "Agent 初始速度", "code": "m/s", "min": 6, "max": 14, "step": 0.5, "val": 10},
    {"layer": "method", "key": "obs_predict", "label": "噪声预测调速（0 关 / 1 开）", "code": "IGO", "min": 0, "max": 1, "step": 1, "val": 1},
    {"layer": "method", "key": "lead_max", "label": "IGO 横向预瞄上限", "code": "τ_max s", "min": 0.35, "max": 2.40, "step": 0.05, "val": 2.40},
    {"layer": "method", "key": "sight_dist", "label": "视线规划距离", "code": "S_sight m", "min": 25, "max": 90, "step": 5, "val": 50},
    {"layer": "method", "key": "c4_sat", "label": "C4 常规前推反馈上限", "code": "b₄ m⁻¹s⁻¹", "min": 0.025, "max": 0.120, "step": 0.005, "val": 0.064},
    {"layer": "method", "key": "c5_slew", "label": "C5 曲率变化率斜率上限", "code": "G_w m⁻¹s⁻²", "min": 0.30, "max": 1.50, "step": 0.05, "val": 0.76},
    {"layer": "method", "key": "outer_iters", "label": "外层 ALM 递进轮次 (iLQR)", "code": "M_out", "min": 1, "max": 4, "step": 1, "val": 2},
    {"layer": "method", "key": "inner_iters", "label": "内层 iLQR 迭代次数", "code": "K_in", "min": 1, "max": 8, "step": 1, "val": 4},
    {"layer": "method", "key": "ay_max", "label": "C3 横向加速度包络", "code": "a_y,max m/s²", "min": 2.0, "max": 7.0, "step": 0.25, "val": 4.5},
    {"layer": "method", "key": "w_obs", "label": "外层障碍物势场权重 (iLQR)", "code": "w_obs", "min": 15, "max": 140, "step": 5, "val": 65},
    {"layer": "method", "key": "beta", "label": "嵌套饱和尺度比例 (iLQR)", "code": "β", "min": 0.20, "max": 0.49, "step": 0.01, "val": 0.45},
    {"layer": "method", "key": "lam", "label": "C4 前推收敛增益", "code": "λ₀ s⁻¹", "min": 0.60, "max": 2.20, "step": 0.05, "val": 1.65},
    {"layer": "method", "key": "cbf_gain", "label": "单环CBF急打增益", "code": "k_cbf", "min": 0.0, "max": 2.5, "step": 0.1, "val": 1.2},
    # Control & Actuator layer
    {"layer": "ctrl", "key": "eps", "label": "曲率变化率硬限幅", "code": "ε (κ̇_max)", "min": 0.05, "max": 0.30, "step": 0.01, "val": 0.18},
    {"layer": "ctrl", "key": "k_max", "label": "控制曲率上限", "code": "κ_max m⁻¹", "min": 0.0, "max": SAMPLE_SPEC.k_vehicle, "step": 0.005, "val": min(DEFAULT_K_MAX, SAMPLE_SPEC.k_vehicle)},
    {"layer": "ctrl", "key": "a_min", "label": "紧急制动最大减速度", "code": "a_min m/s²", "min": -9.5, "max": -3.5, "step": 0.5, "val": -8.5},
    {"layer": "ctrl", "key": "j_brk", "label": "急刹减速度变化率", "code": "J_brk m/s³", "min": 4.0, "max": 26.0, "step": 1.0, "val": 12.0},
    {"layer": "ctrl", "key": "j_max", "label": "正向加加速度限幅", "code": "J_plus m/s³", "min": 2.0, "max": 12.0, "step": 0.5, "val": 8.0},
    {"layer": "ctrl", "key": "tc_ms", "label": "控制指令刷新周期", "code": "Tc ms", "min": 0, "max": 100, "step": 10, "val": 0},
    {"layer": "ctrl", "key": "act_delay_ms", "label": "执行纯延时 (横纵)", "code": "τ_d ms", "min": 0, "max": 120, "step": 10, "val": 0},
    {"layer": "ctrl", "key": "act_tau_ms", "label": "执行惯性常数 (横纵)", "code": "τ_a ms", "min": 0, "max": 120, "step": 10, "val": 0},
    {"layer": "ctrl", "key": "act_gain_err", "label": "执行比例误差", "code": "δ_g %", "min": -30, "max": 30, "step": 2, "val": 0},
    {"layer": "ctrl", "key": "act_bias", "label": "转向角速零偏", "code": "b_κ̇", "min": -0.02, "max": 0.02, "step": 0.002, "val": 0.0},
    # Sensor layer
    {"layer": "sensor", "key": "obs_delay_ms", "label": "感知/定位纯延迟", "code": "τ_s ms", "min": 0, "max": 120, "step": 10, "val": 0},
    {"layer": "sensor", "key": "ts_ms", "label": "定位输出周期", "code": "Ts ms", "min": 0, "max": 100, "step": 10, "val": 0},
    {"layer": "sensor", "key": "obs_gain_err", "label": "横向感知标定误差", "code": "δ_s %", "min": -15, "max": 15, "step": 1, "val": 0},
    {"layer": "sensor", "key": "bias_psi", "label": "航向角定位零偏", "code": "b_ψ rad", "min": -0.04, "max": 0.04, "step": 0.005, "val": 0.0},
    {"layer": "sensor", "key": "obs_amp", "label": "IGO 障碍横向噪声幅值", "code": "A m", "min": 0, "max": 0.30, "step": 0.01, "val": 0},
    {"layer": "sensor", "key": "obs_period", "label": "障碍噪声周期", "code": "T s", "min": 0.20, "max": 2.0, "step": 0.05, "val": 0.60},
    {"layer": "sensor", "key": "obs_mix", "label": "随机噪声占比", "code": "0–1", "min": 0, "max": 1, "step": 0.05, "val": 0},
    {"layer": "sensor", "key": "obs_robust", "label": "逐帧抗噪（0 直通 / 1 开）", "code": "IGO", "min": 0, "max": 1, "step": 1, "val": 1},
    {"layer": "sensor", "key": "sig_l", "label": "横向定位白噪声", "code": "σ_l m", "min": 0.0, "max": 0.12, "step": 0.005, "val": 0.0},
    {"layer": "sensor", "key": "sig_psi", "label": "航向观测白噪声", "code": "σ_ψ rad", "min": 0.0, "max": 0.04, "step": 0.002, "val": 0.0},
    # Plant true physical parameters
    {"layer": "plant", "key": "v_cruise", "label": "巡航目标车速", "code": "v_ref m/s", "min": 0.0, "max": 18.0, "step": 0.5, "val": 10.0},
    {"layer": "plant", "key": "v_0", "label": "初始车速", "code": "v(0) m/s", "min": 0.0, "max": 18.0, "step": 0.5, "val": 10.0},
    {"layer": "plant", "key": "road_kappa", "label": "道路曲率幅值", "code": "κ_road m⁻¹", "min": -0.26, "max": 0.26, "step": 0.002, "val": 0.0},
    {"layer": "plant", "key": "ay_drift", "label": "路面横坡侧漂", "code": "a_drift m/s²", "min": -0.4, "max": 0.4, "step": 0.05, "val": 0.0},
    {"layer": "plant", "key": "l_0", "label": "初始横向偏移", "code": "l(0) m", "min": -2.9, "max": 2.9, "step": 0.1, "val": 0.0},
    {"layer": "plant", "key": "psi_0", "label": "初始航向偏差", "code": "e_ψ(0) deg", "min": -25, "max": 25, "step": 1, "val": 0},
    {"layer": "plant", "key": "kap_0", "label": "初始附加曲率", "code": "Δκ(0) m⁻¹", "min": -0.08, "max": 0.08, "step": 0.005, "val": 0.0},
]

FLOW_KEYS = [d["key"] for d in PARAMS_DEF if d["key"].startswith("flow_")]

INIT_PARAM_KEYS = {
    "igo_moderation", "igo_focus", "igo_weave_focus", "igo_route_sequence",
    "igo_guidance", "igo_bay_use", "igo_terminal_mode", "igo_horizon_mode", "igo_gmm_mode", "igo_game_mode", "a_0", "nav_right", "nav_s", "nav_gap",
    "nav_exit", "flow_seed", "aggr_seed", "peer_s", "peer_v",
    "l_0", "psi_0", "kap_0", "v_0",
}

STOP_SCENES: Dict[str, float] = {
    "local_stop": 12.0,
    "local_park": float("inf"),
    "local_block": 12.0,
    "local_brief": 8.0,
    "local_resume": 10.0,
    "local_detour": float("inf"),
}

_FOLLOW_SCENE_SET = {
    "local_follow", "local_nav", "local_closed", "local_second",
    "local_fork_detour", "local_reblock", "local_stagger",
    "local_solid_delay", "local_weave_360", "local_route_seq",
    "local_guidance_bay",
} | set(STOP_SCENES.keys())


def is_follow_scene(mode: str) -> bool:
    return mode in _FOLLOW_SCENE_SET


def independent_mode(mode: str) -> bool:
    return mode.startswith("local_")


def is_pair_mode(mode: str) -> bool:
    return independent_mode(mode) or mode in ("merge_pair", "merge_reverse")


def default_params() -> Dict[str, Any]:
    out = {d["key"]: d["val"] for d in PARAMS_DEF}
    out["s_0"] = 0.0
    out["a_0"] = 0.0
    out["eval_scales"] = {}
    return out


def _build_all_33_presets() -> List[Dict[str, Any]]:
    """Construct all 33 presets (indices 0..32) identically to `bypassPresets` in HTML demo."""
    base_p = {
        "sight_dist": 50, "c4_sat": 0.064, "c5_slew": 0.76, "outer_iters": 2, "inner_iters": 4,
        "ay_max": 4.5, "w_obs": 65, "beta": 0.45, "lam": 1.65, "cbf_gain": 1.2,
        "eps": 0.18, "k_max": DEFAULT_K_MAX, "a_min": -8.5, "j_brk": 12.0, "j_max": 8.0,
        "tc_ms": 0, "act_delay_ms": 0, "act_tau_ms": 0, "act_gain_err": 0, "act_bias": 0,
        "obs_delay_ms": 0, "ts_ms": 0, "obs_gain_err": 0, "bias_psi": 0, "sig_l": 0, "sig_psi": 0,
        "v_cruise": 10.0, "v_0": 10.0, "road_kappa": 0.0, "ay_drift": 0,
        "l_0": 0.0, "psi_0": 0, "kap_0": 0.0,
    }
    presets: List[Dict[str, Any]] = [
        {"name": "突现急障·饱和前推", "sub": "S=50m Δs=15.5m 减速+平滑绕行", "ctrl": "multi_sat_fwd", "obsMode": "sudden", "roadType": "straight", "p": {**base_p}},
        {"name": "近距封堵·强力AEB", "sub": "15.5m 三道封堵 → -8.5m/s² 刹停", "ctrl": "multi_sat_fwd", "obsMode": "roadblock", "roadType": "straight", "p": {**base_p}},
        {"name": "S弯多障穿行(12m/s)", "sub": "三车道连续S弯 κ=0.022 + 多道障碍穿行", "ctrl": "multi_sat_fwd", "obsMode": "slalom_s", "roadType": "s_curve", "p": {**base_p, "sight_dist": 55, "v_cruise": 12.0, "v_0": 12.0, "road_kappa": 0.022}},
        {"name": "直角弯急转+避障", "sub": "三车道90°直角弯 κ=0.24m⁻¹ 入弯降速+避障", "ctrl": "multi_sat_fwd", "obsMode": "right_angle_obs", "roadType": "right_angle", "p": {**base_p, "sight_dist": 55, "k_max": SAMPLE_SPEC.k_vehicle, "road_kappa": 0.24}},
        {"name": "双直道封堵·借右转", "sub": "左侧双直行道封堵 → 临时借右侧右转道绕行归位", "ctrl": "multi_sat_fwd", "obsMode": "dual_straight_block", "roadType": "straight", "p": {**base_p, "sight_dist": 55}},
    ]
    # #5 preview
    presets.append({
        "name": "远障·预瞄时间迭代", "sub": "50 m 中道障碍 · 调低预瞄上限可对照",
        "ctrl": "multi_sat_fwd", "obsMode": "preview", "roadType": "straight",
        "p": {**presets[0]["p"], "sight_dist": 55},
    })
    for pr in presets:
        pr["p"].update({"obs_predict": 1, "obs_amp": 0, "obs_period": 0.6, "obs_mix": 0, "obs_robust": 1})
    # #6 periodic noise
    presets.append({
        **presets[5], "name": "远障·周期噪声", "sub": "横向 ±0.20 m · 0.60 s · 感知层可调",
        "p": {**presets[5]["p"], "obs_amp": 0.20},
    })
    # #7 noise speed
    presets.append({
        **presets[6], "name": "带噪近障·提前调速", "sub": "27 m · 11 m/s · 25% 随机噪声",
        "obsMode": "noise_speed",
        "p": {**presets[6]["p"], "obs_amp": 0.24, "obs_period": 1.2, "obs_mix": 0.25, "v_0": 11, "v_cruise": 11},
    })
    for pr in presets:
        pr["p"].update({"ego_aggr": 0.2, "agent_aggr": 0.5, "aggr_noise": 0.2, "aggr_seed": 42, "peer_s": 0, "peer_v": 10})
    # #8, #9 merge_pair (yield / assertive)
    for level in (0.2, 0.8):
        presets.append({
            **presets[5],
            "name": "双车汇入 · Ego 礼让" if level < 0.5 else "双车汇入 · Ego 先行",
            "sub": "两车同速并行 · 左道 48 m 封堵 · 双 IGO",
            "obsMode": "merge_pair",
            "p": {**presets[5]["p"], "ego_aggr": level, "l_0": 2.5, "v_0": 10, "v_cruise": 10},
        })
    # #10 merge_reverse
    presets.append({
        **presets[8], "name": "双车汇入 · Agent 换道",
        "sub": "交换车道 · Ego 在中道 · Agent 绕障汇入", "obsMode": "merge_reverse",
        "p": {**presets[8]["p"], "l_0": 0},
    })
    # #11 similar aggr
    presets.append({
        **presets[8], "name": "双车汇入 · 激进程度接近",
        "sub": "Ego 0.75 · Agent 0.70 · 观测噪声 ±0.30",
        "p": {**presets[8]["p"], "ego_aggr": 0.75, "agent_aggr": 0.70, "aggr_noise": 0.30, "aggr_seed": 4},
    })
    flow_defaults = {d["key"]: d["val"] for d in PARAMS_DEF if d["key"].startswith("flow_")}
    for pr in presets:
        pr["p"].update(flow_defaults)
    # #12 behavioral noise
    presets.append({
        **presets[8], "name": "双车汇入 · Agent 低频行为噪声",
        "sub": "双峰扰动 · 2 s · 激进指数观测无噪声",
        "p": {**presets[8]["p"], "flow_mode": 2, "aggr_noise": 0},
    })
    # #13, #14, #15 local_merge, local_reverse, local_follow
    for mode, name, lane, lead in (
        ("local_merge", "非协作 · Ego 汇入", 2.5, 0),
        ("local_reverse", "非协作 · Agent 汇入", 0, 0),
        ("local_follow", "非协作 · 直行随机减速", 0, 10),
    ):
        presets.append({
            **presets[12], "name": name, "obsMode": mode,
            "sub": "不共享计划或意图 · 六种响应 · Agent 低频 IGO",
            "p": {
                **presets[12]["p"], "l_0": lane, "peer_s": lead, "aggr_noise": 0.2,
                "think_ms": 250, "think_iters": 1, "think_noise": 1, "flow_v": 0.7, "flow_tau": 0.18,
            },
        })
    # #16 local_stop
    presets.append({
        **presets[15], "name": "非协作 · 停车与再起步",
        "sub": "前车停走 · 跟停与左超 · 直行双车道",
        "obsMode": "local_stop",
        "p": {**presets[15]["p"], "flow_mode": 0, "think_noise": 0},
    })
    # #17..#20 local_park, local_block, local_brief, local_resume
    for obs_mode, name, sub in (
        ("local_park", "非协作 · 持续停车", "左道畅通 · 超过停驶前车后沿左道行驶"),
        ("local_block", "非协作 · 左道占用", "左侧有车 · 跟停后随前车起步"),
        ("local_brief", "非协作 · 短暂停车", "前车提前起步 · 重新评价换道收益"),
        ("local_resume", "非协作 · 超车中起步", "前车恢复巡航 · 两条直行道独立通行"),
    ):
        presets.append({**presets[16], "obsMode": obs_mode, "name": name, "sub": sub, "p": {**presets[16]["p"]}})

    for pr in presets[15:]:
        pr["p"].update({"nav_right": 0, "nav_s": 180})

    # #21..#27 nav & dual-fork
    for obs_mode, name, sub, nav_s in (
        ("local_nav", "导航 · 前方右转", "先直行 · 过虚线换入专用道 · 右转 90°", 120),
        ("local_detour", "导航 · 超车后右转", "前车停驶 · 左超后分两次择机向右换道", 200),
        ("local_closed", "双岔口 · 入口临停", "首个入口有车 · 直行到第二岔口右转", 120),
        ("local_second", "双岔口 · 导航选第二口", "两口都开放 · 直行通过第一口再右转", 120),
        ("local_fork_detour", "双岔口 · 改道再绕障", "首口临停 · 主路绕障 · 第二口右转", 120),
        ("local_reblock", "双岔口 · 入口清空再占用", "距首口 64 m 移除临停车 · 距首口 39 m 再加车 · 观察回中意愿", 120),
        ("local_stagger", "双岔口 · 连续错位绕障", "先从斜停车辆右侧通过 · 再向左绕过货车 · 第二口右转", 120),
    ):
        presets.append({
            **presets[16], "obsMode": obs_mode, "name": name, "sub": sub,
            "p": {**presets[16]["p"], "nav_right": 1, "nav_s": nav_s},
        })

    # #28 stagger restart
    stagger = next(pr for pr in presets if pr["obsMode"] == "local_stagger")
    presets.append({
        **stagger, "name": "连续绕障 · 斜停再起步",
        "sub": "157.1 m 跨线静止 · 航向偏左 24.7° · 回中后再左绕",
        "p": {**stagger["p"], "s_0": 157.1, "v_0": 0, "l_0": 0.81, "psi_0": 24.7, "kap_0": -0.18, "peer_s": 95},
    })
    # #29 local_solid_delay
    fork_detour = next(pr for pr in presets if pr["obsMode"] == "local_fork_detour")
    presets.append({
        **fork_detour, "name": "实线后换道",
        "sub": "109.2 m 实线内静止 · 中道受阻 · 等车尾清实线后再左换道",
        "obsMode": "local_solid_delay",
        "p": {**fork_detour["p"], "s_0": 109.2, "v_0": 0, "l_0": -0.11, "psi_0": 0, "kap_0": -0.0028, "peer_s": 36, "peer_v": 5},
    })
    # #30 local_weave_360
    follow_base = presets[15]
    presets.append({
        **follow_base, "name": "连续绕障 · 360 米压迫感",
        "sub": "347.2 m 左道减速 · 360 m 与 390 m 错位绕障 · 远处 Agent",
        "obsMode": "local_weave_360",
        "p": {
            **follow_base["p"], "s_0": 347.23, "l_0": 2.36, "v_0": 2.6, "a_0": -1.3,
            "psi_0": 0.051 * 180.0 / math.pi, "kap_0": -0.02367, "peer_s": 152.77,
            "sight_dist": 55, "think_noise": 0,
        },
    })
    # #31 local_route_seq
    nav_base = next(pr for pr in presets if pr["obsMode"] == "local_nav")
    presets.append({
        **nav_base, "name": "左道受阻 · 连续换道右转",
        "sub": "83.7 m 左道受阻 · 105 m 实线前借中道连续并入 120 m 右转",
        "obsMode": "local_route_seq",
        "p": {
            **nav_base["p"], "s_0": 83.7, "l_0": 2.49, "v_0": 0, "a_0": 0, "psi_0": 0, "kap_0": 0,
            "peer_s": 100.74 - 83.7, "peer_v": 0, "sight_dist": 55, "nav_s": 120, "nav_right": 1, "nav_exit": 1,
        },
    })
    # #32 local_guidance_bay
    presets.append({
        **fork_detour, "name": "引导分解 · 斜车与双货车",
        "sub": "134.7 m 静止 · 虚线区临时占用已启用 · 55 m 视距绕过斜车双货车后 280 m 右转",
        "obsMode": "local_guidance_bay",
        "p": {
            **fork_detour["p"], "s_0": 134.7, "l_0": 0, "v_0": 0, "a_0": 0, "psi_0": 0, "kap_0": 0,
            "peer_s": 235.9 - 134.7, "peer_v": 2.5, "sight_dist": 55, "nav_s": 120, "nav_right": 1, "nav_exit": 1,
        },
    })
    # #33 dyn_cutin (Phase 3: Multi-dynamic cut-in + cruise traffic)
    presets.append({
        "name": "多车动态切入·交互避障",
        "sub": "左道 6.5m/s 车切入中道 + 前方 8.0m/s 巡航车 · ST 时空博弈",
        "ctrl": "multi_sat_fwd", "obsMode": "dyn_cutin", "roadType": "straight",
        "p": {**base_p, "sight_dist": 58, "v_cruise": 11.0, "v_0": 11.0, "igo_terminal_mode": 2},
    })
    # #34 dyn_convoy (Phase 3: Multi-dynamic slow truck convoy weaving)
    presets.append({
        "name": "慢车队列·动态穿行",
        "sub": "中道/左道多台 4.5–5.8m/s 动态慢车交错 · 动态预测+残差闭环",
        "ctrl": "multi_sat_fwd", "obsMode": "dyn_convoy", "roadType": "straight",
        "p": {**base_p, "sight_dist": 60, "v_cruise": 12.0, "v_0": 12.0, "igo_terminal_mode": 2},
    })
    # #35 gmm_symmetric (Stage A: Symmetric obstacle homotopy-lock GMM-IGO test)
    presets.append({
        "name": "对称正撞·多模态GMM",
        "sub": "正中对称障碍群 + 横向感知微噪 · 三模态混合高斯防左右震荡",
        "ctrl": "multi_sat_fwd", "obsMode": "gmm_symmetric", "roadType": "straight",
        "p": {**base_p, "sight_dist": 55, "v_cruise": 11.0, "v_0": 11.0, "obs_amp": 0.14, "obs_period": 0.55, "igo_terminal_mode": 2, "igo_gmm_mode": 1},
    })
    # #36 game_multi_cutin (Stage B+C: Multi-agent coupled Stackelberg game + GMM synergy)
    presets.append({
        "name": "多车博弈·切入礼让协同",
        "sub": "礼让切入车 + 激进切入车 + 巡航车 · 在线贝叶斯意图推断 + GMM耦合博弈",
        "ctrl": "multi_sat_fwd", "obsMode": "game_multi_cutin", "roadType": "straight",
        "p": {**base_p, "sight_dist": 60, "v_cruise": 11.5, "v_0": 11.5, "igo_terminal_mode": 2, "igo_gmm_mode": 1, "igo_game_mode": 1},
    })

    for pr in presets:
        pr["p"].setdefault("s_0", 0)
        pr["p"].setdefault("a_0", 0)
    for pr in presets[15:33]:
        pr["p"].update({"nav_gap": 160, "nav_exit": 2 if pr["obsMode"] == "local_second" else 1})
    for idx, pr in enumerate(presets):
        pr["index"] = idx
        pr["p"].update({
            "eval_gain": 0.25, "eval_time": 1.0,
            "igo_moderation": 3, "igo_focus": 2, "igo_weave_focus": 2,
            "igo_route_sequence": 2, "igo_guidance": 2,
            "igo_bay_use": 1 if pr["obsMode"] == "local_guidance_bay" else 0,
            "lead_max": pr["p"].get("lead_max", 2.40),
        })
    return presets


ALL_PRESETS: List[Dict[str, Any]] = _build_all_33_presets()
