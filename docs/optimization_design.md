# IGO + 嵌套饱和前推自动驾驶规划系统：原理映射与双路线优化设计文档

> **项目定位**：本文档服务于 `/Users/feiyuxiao/Desktop/workspace/igo` 的 Python 复现与后续算法迭代研究，围绕原版 HTML 试验台（`自动驾驶避障试验台.html`）以及理论教材 *Constructive Nonlinear Control*（Sepulchre, Janković, Kokotović, Springer 1997），系统梳理控制/规划映射关系，并落地两条核心优化路线的工程与数学设计：
> - **路线 1**：交互式规划输出（自车 + 交互他车联合轨迹发布）与**双时间轴规划复盘诊断（Scrubber）**；
> - **路线 2**：基于有限时间前推积分与残余李雅普诺夫函数的 **三层 Terminal Rollout + Terminal Cost** 设计。

---

## 1. 系统原理映射与基线诊断

### 1.1 Demo 核心架构与 *Constructive Nonlinear Control* 的理论映射

原 Demo 并非传统的「几何路径规划 + 纯跟踪/LQR」，而是**策略空间信息几何优化（IGO-SF）**与**非线性嵌套饱和前推控制（Nested Saturation Forwarding）**的紧耦合闭环：

| Demo 模块 / 机制 | 数学实现 | 对应教材章节与核心定理 |
| :--- | :--- | :--- |
| 6D 曲率道路 Frenet 动力学 | $x = [s, l, v, a, e_\psi, \kappa]^T,\; u = [j, \dot{\kappa}]^T$，含 $(1-\kappa_r l)$ 耦合与曲率/加速度限幅 | 前馈型（Feedforward）级联积分链结构（Ch. 6 §6.1） |
| 3 层奇对称 $C^2$ 嵌套饱和前推律 | `satC2` 嵌套：$s_1 = \sigma_{b_1}(\lambda y_1),\; s_2 = \sigma_{b_2}(\lambda y_2 + s_1),\; u_{\text{fb}} = -\sigma_{b_3}(\lambda y_3 + s_2)$ | **Ch. 6 §6.2.5 Prop. 6.16**（Nested Saturation Forwarding for Chains of Integrators） |
| 级联坐标变换 $(y_1, y_2, y_3)$ | $y_1 = x_1 + 2x_2 + x_3,\; y_2 = x_2 + x_3,\; y_3 = x_3$ | **Ch. 6 §6.2.2–6.2.5** 积分链解耦坐标（确保每层饱和后剩余子系统保持严格耗散） |
| 高增益峰值抑制与斜率限幅 | 外层饱和限幅 $b_3 \le \varepsilon$、动态 $a_y = v^2\kappa$ 曲率包络与 `c5_slew` 限斜率 | **Ch. 4 §4.5** Peaking Phenomenon（高增益在非线性级联中的瞬态失稳风险） |
| 9D 控制流形 IGO 在线自整定 | $\theta = (L_k, V_k, c_{0..8})$，含 $\tau_{\text{ret}}, \tau_{\text{lead}}, \tau_{v,\text{lead}}, \alpha_\lambda, \text{sat}_{1..3}, t_{\text{pre}}, \gamma_{\text{dec}}$ | **Ch. 6 §6.2.6** 饱和设计的速度—鲁棒性固有权衡（固定保守饱和幅值过慢，IGO 按场景局部在线释放饱和上限） |
| 有限时域闭环前推积分评价 | 从当前预测状态出发，用闭环策略 $\pi_\theta$ 前推积分评价多目标代价 | **Ch. 5 §5.2–5.3 Prop. 5.19**（Cross-term 有限时间沿流积分构造 Lyapunov/Value 函数） |

### 1.2 基线 Demo 的关键工程痛点与可优化点

在完整复盘原 HTML 代码（`makeMultiSat`、`rollout`、`drawStage`）后，我们定位出以下制约研究与落地的关键痛点：

1. **历史拖动条（Scrubber）未冻结规划快照**：原 UI 拖动 `timeScrubber` 时，画布只回放了 `simData[viewIdx]` 的自车历史位姿，但候选轨迹云、最优规划轨迹与障碍物列表直接读取了全局实时变量（`adPlanner.lastPlan` / `adObsState.list`），导致无法逐帧诊断「当时 planner 看到了什么、为什么选了这条轨迹」。
2. **交互他车轨迹缺乏结构化规划输出接口**：原双车模式（`merge_pair` / `local_merge`）中，交互模型（`responseBank` / `stepResponses`）隐藏在 `clearance()` 内部仅用于计算碰撞代价值，并未作为一等规划产物（含角色判断、模态权重、冲突时间窗与条件预测轨迹）随自车轨迹一并打包发布和可视化。
3. **空间视距截断 + 时间积分导致的 Horizon 偏差**：主 rollout 以固定空间视距 $S_{\text{sight}}$ 为终止条件，却对时间 $t$ 积分多项 stage cost（`duration`, `obstacle`, `ay`, `rturn`），导致不同速度剖面对应截然不同的评估时长 $T_{\text{end}}$；在视距边界外缺乏安全延续评估。
4. **Terminal Cost 过于简陋且难以手工调参**：当前终端项仅包含 `0.58 * endClear * xEnd[1]^2` 与 `1.8 * endRtPen^2`，完全忽略了终端航向误差 $e_\psi(T)$、残余曲率 $\kappa(T)$、残余车速 $v(T)$ 与未来弯道/路缘/静态障碍物的刹车不变性（Recursive Feasibility），直接叠加手工二次型终端项又极易引发量纲失配与 IGO 分布过早坍缩。

---

## 2. 优化路线 1：交互轨迹联合输出与双时间轴复盘诊断

### 2.1 双时间轴复盘系统（Global Time $t$ × Intra-Frame Horizon $\tau$）

为了达到「在粗规划阶段就能拖动进度条逐帧审计每一拍规划与交互」的目标，设计**不可变帧快照（`PlanSnapshot`）**与**双时间轴 Scrubber**：

- **外层时间轴 $t \in [0, T_{\text{sim}}]$（仿真帧进度条）**：定位到第 $k$ 次规划触发时刻 $t_k$，完整还原该拍时刻的：
  - 自车真实状态与观测状态 $x_{\text{true}}(t_k),\; x_{\text{obs}}(t_k)$；
  - 当拍冻结的可见障碍物集合 $\mathcal{O}_k$（包含当时位置、航向、尺寸及是否由鼠标临时投放）；
  - 当拍生效的外力矢量 $F_{\text{ext}}(t_k)$；
  - IGO 采样候选云（区分 `WIN` 获胜轨迹、`ALT` 次优同伦模态、`ELITE` 精英样本、`REJECT` 不可行样本及拒因 `OBB/CURB/AY/STALL`）；
  - 获胜轨迹对应的 **Terminal Rollout 尾段**（路线 2 可视化，以不同线型区分主规划段、标称恢复尾段、紧急制动认证尾段）；
  - 交互他车轨迹束（条件响应多模态预测 + 期望轨迹 + 冲突窗口高亮）；
  - IGO 统计流形快照 $(\mu_L, \sigma_L, \mu_V, \sigma_V, \mu_c, \sigma_c)$ 与分项代价账本 `cost_terms`。
- **内层时间轴 $\tau \in [0, T_{\text{plan}} + T_{\text{tail}}]$（单帧前瞻推演滑块）**：在固定仿真时刻 $t_k$ 下拖动 $\tau$，同步沿规划曲线移动：
  - 自车规划 OBB 虚影 $B_{\text{ego}}(t_k + \tau)$；
  - 所有交互他车的条件响应 OBB 虚影 $B_{\text{agent}, j}^{(m)}(t_k + \tau)$；
  - 实时标注当前 $\tau$ 时刻的最小 OBB 间隙、路缘余量、横向加速度 $a_y(\tau)$ 及是否处于主规划段 / Terminal 尾段。

#### 统一数据结构定义（Python `dataclass` 契约）

```python
@dataclass
class AgentTrajectoryOut:
    agent_id: int
    role: str                          # "yield" | "assert" | "follow" | "independent"
    yield_prob: float                  # 自车推断的他车让行置信度 [0, 1]
    t_grid: List[float]                # 规划相对时间网格 τ
    expected_states: List[List[float]] # 期望轨迹 [s, l, v, a, epsi, kap]
    mode_weights: List[float]          # 多模态后验权重 w_m
    modal_paths: List[List[List[float]]]  # 各模态轨迹 [m][k] -> [s, l, v, epsi]
    min_obb_gap: float                 # 沿全时域与自车的最小 OBB 间隙
    conflict_window: Optional[Tuple[float, float]]  # (τ_start, τ_end) 冲突时间窗
    interaction_cost: float            # 交互干扰代价（相对他车自由流）

@dataclass
class PlanSnapshot:
    frame_id: int
    sim_time: float
    ego_state: List[float]             # [s, l, v, a, epsi, kap]
    obstacles: List[Dict]              # 当拍冻结障碍物快照
    ext_force: Optional[Tuple[float, float]]
    ego_traj: List[List[float]]        # 获胜自车轨迹 X
    ego_t_grid: List[float]
    ego_controls: List[List[float]]    # 获胜控制序列 [j, dkap]
    terminal_tail: Optional[List[List[float]]]   # 路线2: 标称恢复尾段
    brake_cert_traj: Optional[List[List[float]]] # 路线2: 刹车不变性认证尾段
    interactive_agents: List[AgentTrajectoryOut] # 路线1: 规划发布他车轨迹
    candidates: List[Dict]             # 压缩后的候选云 (X, valid, tag, score, reason)
    cost_terms: Dict[str, float]       # 分项代价明细（含 stage / terminal_rollout / terminal_res）
    manifold_summary: Dict[str, Any]   # mu_L, sig_L, mu_V, mu_c, n_modes, solve_ms
```

### 2.2 交互他车轨迹的联合规划与发布机制

将原 Demo 内部的耦合交互评估显式升级为**规划层一等输出（Planning-Published Interactive Trajectories）**：

1. **条件闭环前推（Conditional Rollout）**：
   - 在评估自车每个 IGO 候选策略 $\pi_\theta^{\text{ego}}$ 时，同步前推交互他车的多模态条件动力学模型 $\{f_{\text{agent}}^{(m)}(x_{\text{agent}}, x_{\text{ego}}(\tau))\}_{m=1}^{M_{\text{mode}}}$（包含加速抢行、巡航保持、温和让行、强力制动、轻微横向避让等典型响应模态）。
   - 同时并行前推他车在**无自车干扰下的自由流轨迹** $x_{\text{agent}}^{\text{free}}(\tau)$，以两者偏差量化「自车对交通流的礼貌度/干扰代价」：
     $$J_{\text{inter}} = \sum_{m=1}^{M_{\text{mode}}} w_m \int_0^{T} \frac{1}{1 + 0.2 \tau^2} \left( c_v (v_m^{\text{free}} - v_m)_+^2 + c_a (a_m^{\text{free}} - a_m)_+^2 + c_l (l_m - l_m^{\text{free}})^2 \right) d\tau$$
2. **结构化对外发布**：
   - 获胜自车轨迹 `ego_traj` 确定后，用精确 RK4 重新回放其对应的条件他车响应，生成完整的 `interactive_agents` 列表并随 `PlanOutput` 一起发布给下游（控制器、可视化、评估器、日志回放）。
   - 对每辆交互他车明确标注：
     - **交互角色与路权**（`yield` / `assert` / `follow`）；
     - **期望轨迹与置信带**（期望轨迹用于下游控制与 ST 图绘制，多模态分支用于风险包络展示）；
     - **预测残差闭环监测**：在下一拍 $t_{k+1}$ 比对他车实测状态 $x_{\text{agent}}^{\text{real}}(t_{k+1})$ 与上一拍发布轨迹在 $t_{k+1}$ 处的预测误差 $e_{\text{pred}}$；一旦超阈值，自动触发贝叶斯模态权重更新并强制展开 IGO 搜索方差 $\sigma$。

---

## 3. 优化路线 2：三层 Terminal Rollout + 原理驱动 Terminal Cost

### 3.1 为什么 Terminal Cost 极难手工设计？

在 IGO-SF（乃至所有有限时域非线性规划器）中，手工拼凑二次型终端代价 $\Phi(x_N) = \frac{1}{2}(x_N - x_{\text{ref}})^T Q_f (x_N - x_{\text{ref}})$ 通常会触发四重顽疾：

1. **量纲与权重失配**：运行代价 $J_{\text{stage}} = \int_0^T \ell(x, u)\,dt$ 涵盖障碍物势场、曲率限速、转向总变差（TV）、横加惩罚、车道语义等十余项非线性量；手工拍一个 $Q_f$ 权重，要么过弱（轨迹在边界处「摆烂」甩出大航向角/高车速），要么过强（主导总代价，逼迫自车为凑终端点而在中途猛打方向）。
2. **视距悬崖（Horizon-Edge Myopia）**：即使 $x_N$ 处没有碰撞，只要 $x_N$ 带着过高的车速、偏航角或曲率冲向视距外的弯道、路缘或障碍物，下一拍立刻陷入不可行（Forced AEB）。
3. **固定空间视距 vs 时间积分的隐式偏置**：原 Demo 在 $s = s_0 + S_{\text{sight}}$ 停止积分，但代价按时间 $dt$ 累积。结果是：两条同样安全的轨迹，高速轨迹因为耗时 $T$ 短，所有时间积分项天然偏小；若改为固定时间 $T_{\text{plan}}$ 而无合理终端代价，规划器又会倾向于「慢开少走距离、把难题留到 $T_{\text{plan}}$ 之后」。
4. **非线性饱和链的几何失配**：横向 3 阶积分链 $(l, e_\psi, \kappa)$ 在嵌套饱和控制下，真正决定恢复能耗和是否发生 peaking 的不是欧氏距离 $l^2 + e_\psi^2 + \kappa^2$，而是**前推解耦坐标 $(y_1, y_2, y_3)$**；用普通二次型在 $e_\psi$ 或 $l$ 较大时会导致梯度爆炸，破坏 IGO 秩权重排序。

### 3.2 理论依据：从 *Constructive Nonlinear Control* 直接导出终端价值函数

根据 Sepulchre, Janković & Kokotović (1997)：

1. **有限时间沿流积分构造价值函数（Ch. 5 §5.3 Prop. 5.19）**：
   对于渐近稳定的标称反馈律 $u = \pi_{\text{nom}}(x)$，终端最优剩余代价（Value-to-Go）$V^*(x_N)$ 的最自然、且保证单调递减上界的近似，正是**从 $x_N$ 出发沿闭环标称流 $\dot{x} = f(x, \pi_{\text{nom}}(x))$ 进行有限时间前推积分（Rollout）**：
   $$V_{\text{rollout}}(x_N) = \int_{T_{\text{plan}}}^{T_{\text{plan}} + T_{\text{tail}}} \ell\big(x^{\text{nom}}(t),\, \pi_{\text{nom}}(x^{\text{nom}}(t))\big)\,dt + V_{\text{res}}\big(x^{\text{nom}}(T_{\text{plan}} + T_{\text{tail}})\big)$$
   **核心优势**：
   - **零额外权重调参**：尾段复用与主规划段**完全同源的 stage cost $\ell(x, u)$**，自动实现「终端任何状态偏差，都按标称控制器真实修复它所需的代价与风险来定价」；
   - **天然消除时空截断偏差**：将总评估时间对齐为固定窗口（或对固定空间视距后的剩余状态统一做固定时长 $T_{\text{tail}}$ 恢复前推），避免规划器靠调节到达时间「薅代价羊毛」；
   - **自动感知视距外道路几何**：前推过程中继续读取道路曲率 $\kappa_r(s)$、路缘约束与减速包络，提前逼迫主规划段在入弯前或出障后摆正车身。

2. **前推解耦坐标下的对数—二次残余 Lyapunov 函数（Ch. 6 Prop. 6.13 & Prop. 6.16）**：
   经过 $T_{\text{tail}}$ 标称恢复后，末端仍可能存在微小残余误差（或遇到大偏移场景在 $T_{\text{tail}}$ 内尚未完全归零）。若直接在原坐标加二次项，大误差会与饱和控制的有界能力冲突。
   借鉴教材 Ch. 6 针对受限/饱和积分链的 Lyapunov 构造，在**前推解耦坐标**中定义残余项：
   $$\Delta l = l_{\text{end}} - L_{\text{nom}},\quad \Delta e_\psi = e_{\psi,\text{end}},\quad \Delta\kappa = \kappa_{\text{end}} - \frac{\kappa_r(s_{\text{end}})}{1 - \kappa_r(s_{\text{end}}) l_{\text{end}}}$$
   $$x_1 = r_{\text{nom}}^2 \Delta l,\quad x_2 = \frac{1.73}{3} r_{\text{nom}} \Delta e_\psi,\quad x_3 = \frac{1}{3} \Delta\kappa$$
   $$y_1 = x_1 + 2 x_2 + x_3,\quad y_2 = x_2 + x_3,\quad y_3 = x_3$$
   构造有界梯度增长的**残余 Lyapunov 终端函数**：
   $$V_{\text{res}}(x_{\text{end}}) = w_1 \ln(1 + \gamma_1 y_1^2) + w_2 \ln(1 + \gamma_2 y_2^2) + \frac{1}{2} w_3 y_3^2 + \frac{1}{2} w_v \left(\frac{(v_{\text{road}}(s_{\text{end}}) - v_{\text{end}})_+}{\max(3, v_{\text{road}})}\right)^2 + \frac{1}{2} w_a a_{\text{end}}^2$$
   - 小误差时：$\ln(1 + \gamma y^2) \approx \gamma y^2$，提供精准的局部二次收敛引导；
   - 大误差时：梯度 $\frac{2\gamma y}{1 + \gamma y^2}$ 有界不爆炸，与嵌套饱和控制的有界恢复能力严格匹配，彻底避免终端项绑架主规划器。

### 3.3 三层 Terminal Rollout + Terminal Cost 完整架构

我们将终端评估划分为职责正交的三层，形成完整的 **Terminal Evaluation Pipeline**：

```
主规划段 [0, T_plan] (IGO优化参数 θ)
       │
       ▼ 到达终端状态 x_N
┌──────────────────────────────────────────────────────────┐
│ Layer 1: Braking-Invariant Safety Gate (递归可行性门控)    │
│   从 x_N 触发 jerk-limited 紧急制动至 v=0                  │
│   认证: OBB > hard, Curb > hard, |a_y| ≤ a_y,max          │
│   不通过 → 硬惩罚/判无效（彻底消除视距悬崖碰撞）            │
└──────────────────────────────────────────────────────────┘
       │ 通过安全认证
       ▼
┌──────────────────────────────────────────────────────────┐
│ Layer 2: Nominal Saturation-Forwarding Rollout (π_nom)    │
│   冻结零决策变量标称策略 π_nom (L_nom=0, v_road, C_NOM)     │
│   在 [T_plan, T_plan + T_tail] (如 T_tail = 2.0~2.5 s)    │
│   积分完全同源的 stage cost ℓ(x, u)（含交互他车延续前推）   │
│   J_tail = ∫ γ_tail · ℓ(x_nom, u_nom) dt                  │
└──────────────────────────────────────────────────────────┘
       │ 到达尾段末端 x_end
       ▼
┌──────────────────────────────────────────────────────────┐
│ Layer 3: Forwarding-Coordinate Residual Lyapunov V_res    │
│   在解耦坐标 (y_1, y_2, y_3) 与纵向 (v_def, a_end) 计算    │
│   对数-二次残余项 V_res(x_end)，吸收有限时间截断误差       │
└──────────────────────────────────────────────────────────┘
       │
       ▼
总目标函数: J_total(θ) = J_stage(0 → T_plan) + J_tail(T_plan → T_plan + T_tail) + V_res(x_end) + B_brake(x_N)
```

### 3.4 各层关键工程细节与防坑规范

1. **Layer 1（刹车不变性门控）的算力控制**：
   - 在 IGO 90 条/帧的快速粗筛阶段，如果对每条样本都做完整精细制动仿真会拉高耗时。采用**两级加速**：
     1. *解析预检*：利用当前 $v_N, a_N$ 计算理论最短制动距离 $d_{\min}(v_N, a_N)$，若 $x_N$ 前方 $d_{\min} + 3\text{ m}$ 内无障碍且道路曲率平稳、侧偏角小，直接快速放行；
     2. *近距/高曲率/精英精检*：当终端距离障碍/弯道/路缘较近，或进入 Top-$K$ 精英集合及最终 RK4 认证时，执行真实闭环制动前推（`dt = 0.05 s` RK2 粗筛 / `dt = 0.015 s` RK4 认证）。
   - 同时保留「单调降级原则」：若所有候选都无法满足 Layer 1，不强行编造轨迹，直接无缝回退到 `bestStop` AEB。
2. **Layer 2（标称前推 $\pi_{\text{nom}}$）的固定性与一致性**：
   - $\pi_{\text{nom}}$ 的参数必须**完全冻结**（不随 IGO 的 `mu_c` 漂移），否则终端价值基准每帧都在变，会导致 IGO 优化目标非平稳震荡；
   - 推荐默认标称参数：`L_nom = 0.0`（中直道中心，若在右转道则自动平滑拉回直行道），`V_nom = eval_road_v(s)`，`C_NOM = [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25]`；
   - 折扣系数 $\gamma_{\text{tail}}(t) = e^{-\beta_{\text{tail}} (t - T_{\text{plan}})}$（可选 $\beta_{\text{tail}} \in [0, 0.25]$，默认 $0.10$），温和降低远端不确定性影响，同时保留清晰梯度。
   - **固定时长对齐选项**：研究消融时支持两种模式对比：
     - `spatial_plus_tail`：主段跑满 $S_{\text{sight}}$ + 标称尾段固定 $T_{\text{tail}} = 2.0\text{ s}$；
     - `fixed_time_plus_tail`：主段固定 $T_{\text{plan}} = 3.5\text{ s}$ + 标称尾段固定 $T_{\text{tail}} = 2.0\text{ s}$（完全消除空间视距与时间积分的量纲偏置）。
3. **Layer 3（残余 Lyapunov）的数值标定**：
   - 以标称巡航单秒恢复能耗为基准标定 $(w_1, w_2, w_3, w_v, w_a)$，使其在 $T_{\text{tail}} = 2.5\text{ s}$ 后仅占总代价的 $5\%\text{–}15\%$（扮演「防截断漂移锚」而非主导项）：
     - $\gamma_1 = 200,\; w_1 = 0.60$；
     - $\gamma_2 = 120,\; w_2 = 0.45$；
     - $w_3 = 18.0$（对应 $|\Delta\kappa| = 0.1\text{ m}^{-1}$ 时 $y_3 = 0.033 \Rightarrow \frac{1}{2}w_3 y_3^2 \approx 0.01$，若设 $w_3 = 45$ 则更强调出弯回正）；
     - $w_v = 1.20,\; w_a = 0.08$。

---

## 4. Python 复现与迭代实验路线图

### 4.1 阶段划分

| 阶段 | 交付内容 | 核心验证目标 |
| :--- | :--- | :--- |
| **Phase 0（当前交付）** | 忠实复现原版 Demo 的模块化 Python 引擎 + 双时间轴可交互复盘 UI（已内置帧快照结构与路线 1/2 扩展钩子） | 5 大经典预设（突现急障、三道封堵 AEB、S 弯穿行、90° 直角弯、双直道借右转）+ 交互双车汇入（`merge_pair`）零碰撞/安全刹停基线通过 |
| **Phase 1（路线 1 深化）** | 完整多模态交互他车规划发布（`AgentTrajectoryOut`）+ ST 图/冲突窗诊断 + 预测残差触发重规划 | 对比开环常速障碍假设 vs 闭环条件响应发布，量化冲突率、自车干扰代价 $J_{\text{inter}}$、汇入成功率 |
| **Phase 2（路线 2 深化）** | 开启三层 Terminal Rollout + Forwarding 残余 Lyapunov，进行 4 组严格消融实验 | 对比：(A) 原版 `xEnd[1]^2`、(B) 手工二次型 $Q_f$、(C) Layer 2+3 标称 Rollout、(D) 完整 Layer 1+2+3；量化边界刹车不变性、峰值 $|a_y|$、转向 TV、急弯/连续障通过率 |

### 4.2 量化评估指标（Benchmark KPIs）

所有消融实验统一输出下述 8 项客观指标：

1. **安全合规**：`collisions`（碰撞次数）、`min_obb_gap`（全程最小 OBB 间隙，m）、`min_curb_margin`（全程最小路缘余量，m）；
2. **递归可行性**：`terminal_brake_safe_rate`（每拍规划终端状态满足刹车不变性的比例，%）、`forced_aeb_rate`（被动触发紧急制动帧占比，%）；
3. **动力学与舒适性**：`peak_ay`（峰值横向加速度，m/s²）、`steer_tv`（曲率变化总变差 $\int |\dot{\kappa}|\,dt$）、`rms_jerk`（纵向冲击度均方根，m/s³）；
4. **效率与一致性**：`avg_speed`（平均通行速度，m/s）、`plan_consistency`（相邻帧重叠段横向轨迹 RMS 跳变，m）、`solve_ms`（单帧规划耗时，ms）。
