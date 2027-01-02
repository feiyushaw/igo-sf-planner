# IGO-SF Planner：理论映射、数学设计与系统架构文档（v0.9-beta）

> **文档定位**：本文档对应开源仓库 `igo-sf-planner`（Python 包 `igo_sf/`）当前已实现并验证的全部核心算法与工程架构，围绕 *Constructive Nonlinear Control*（Sepulchre, Janković, Kokotović, Springer 1997）的嵌套饱和前推控制理论，系统阐述以下五大核心模块：
> 1. **基线理论映射**：6D Frenet 动力学、嵌套饱和前推律与 IGO 策略流形；
> 2. **路线 1（交互发布与双轴复盘）**：不可变帧快照、`t × τ` 双轴回放、ST 时空图与他车双分支轨迹发布；
> 3. **路线 2（零魔法数三层终端评估）**：Layer-1 字典序刹停门控 + Layer-2 冻结标称前推 + Layer-3 闭式连续 Lyapunov 方程 $P(v)$；
> 4. **Stage A+（多模态分布升级）**：联合 $(l, v)$ 软 EM 三模态 GMM-IGO、坍塌排斥与无量纲相对迟滞；
> 5. **Stage B+（交互博弈升级）**：Belief-Space 风险敏感双分支耦合 Stackelberg 博弈、光滑 $C^1$ 抢隙与车队 IDM；
> 6. **三端同步加速架构**：纯 Python（零依赖）、原生 C（IEEE-754 双精度 + 12 核 GCD）、Apple Silicon Metal GPU 与实测基准。

---

## 1. 系统原理映射与基线架构

### 1.1 IGO-SF 与 *Constructive Nonlinear Control* 的理论映射

`igo_sf` 并非传统的「几何路径规划 + 独立跟踪控制」，而是**策略空间信息几何优化（IGO）**与**非线性嵌套饱和前推控制（Nested Saturation Forwarding）**的紧耦合闭环（同时内置空间域 6D 双循环 iLQR 与反应式 CBF 作为消融对比基线）：

| 系统模块 | 数学实现（代码位置） | 对应教材章节与核心思想 |
| :--- | :--- | :--- |
| 6D 曲率道路 Frenet 动力学 | $x = [s, l, v, a, e_\psi, \kappa]^T,\; u = [j, \dot{\kappa}]^T$，含 $(1-\kappa_r l)$ 耦合（`igo_sf/plant.py`） | 前馈级联积分链结构（Ch. 6 §6.1） |
| 3 层奇对称 $C^2$ 嵌套饱和律 | $s_1 = \sigma_{b_1}(\lambda y_1),\; s_2 = \sigma_{b_2}(\lambda y_2 + s_1),\; u_{\text{fb}} = -\sigma_{b_3}(\lambda y_3 + s_2)$（`igo_sf/multi_sat.py`） | **Ch. 6 §6.2.5 Prop. 6.16**（Nested Saturation Forwarding） |
| 级联前推解耦坐标 $(y_1, y_2, y_3)$ | $y_1 = x_1 + 2x_2 + x_3,\; y_2 = x_2 + x_3,\; y_3 = x_3$ | **Ch. 6 §6.2.2–6.2.5** 确保每层饱和后剩余子系统严格耗散 |
| 峰值抑制与曲率—横加包络 | 外层限幅 $b_3 \le \varepsilon$、动态 $a_y = v^2|\kappa|$ 曲率约束与 `c5_slew` 限斜率 | **Ch. 4 §4.5** Peaking Phenomenon 抑制 |
| 联合策略流形 IGO 在线优化 | $\theta = (l_{1:M}, v_{1:M}, c_{0:8})$，涵盖 $\tau_{\text{ret}}, \tau_{\text{lead}}, \tau_{v,\text{lead}}, \alpha_\lambda, \text{sat}_{1..3}, t_{\text{pre}}, \gamma_{\text{dec}}$ | **Ch. 6 §6.2.6** 速度—鲁棒性权衡的在线流形自适应 |
| 有限时域标称前推 + 闭式 Lyapunov | 冻结标称律 $\pi_{\text{nom}}$ 尾段积分 + 连续 Lyapunov 方程 $A_{\text{cl}}^T P + P A_{\text{cl}} = -Q_{\text{stage}}$ | **Ch. 5 §5.3 Prop. 5.19** & **Ch. 6** 有界梯度残余价值函数 |

---

## 2. 路线 1：交互他车轨迹发布与双时间轴（`t × τ`）复盘

核心实现：`igo_sf/interactive_pub.py`、`igo_sf/workbench.py`、`igo_sf/workbench_client.js`

### 2.1 不可变快照与双时间轴诊断
- **外层时间轴 $t$（历史帧进度条）**：每帧生成不可变 `PlanSnapshot`，冻结当前自车状态、可见障碍物集合、外力矢量、候选轨迹云（含 GMM 分量着色与拒因）、Route-2 终端尾段/刹停认证轨迹及他车发布轨迹，拖动历史条时彻底杜绝实时状态泄漏。
- **内层时间轴 $\tau \in [0, T_{\text{plan}} + T_{\text{tail}}]$（前瞻推演滑块）**：在任意冻结帧内同步推演自车（主规划段 + 终端尾段）与所有交互他车的 OBB 虚影，并与 CH3 交互式 **ST 时空图（$\Delta s$ vs $\tau$）** 实时联动。

### 2.2 规划发布数据结构（`AgentTrajectoryOut`）
规划器将交互他车作为一等输出与自车轨迹联合发布：
- **双车 Pair 模式**（合作 / 非合作 6 模态响应库）：输出期望轨迹、自由流基准轨迹、6 模态路径、冲突时间窗（OBB 间隙 $< 1.5\text{ m}$）与干扰代价 $J_{\text{inter}}$。
- **多动态车信念空间模式**：同步演化礼让分支（$p=0.85$）与激进分支（$p=0.05$），输出 `modalPaths = [yield_path, assert_path]`、`modeWeights = [wYield, wAssert]`、期望轨迹、机会约束风险最小 OBB 间隙、冲突窗与跨帧预测残差 `predResidual`。
- **闭环残差反馈**：当他车实测位置与上拍预测误差 `predResidual > 0.35 m` 时，自动重扩 IGO/GMM 搜索方差并注入冲突窗让行/抢行种子。

---

## 3. 路线 2：零魔法数三层终端评估（Terminal Rollout + Analytical Lyapunov）

核心实现：`igo_sf/terminal_eval.py`（1:1 镜像至 `igo_sf/_fast_rollout.c`、`igo_sf/_metal_rollout.m`、`scripts/build_standalone_html.py`）

为彻底消除手工二次型终端代价 $Q_f$ 的量纲失配与外罚函数魔法常数，系统采用三层正交架构（通过 `igo_terminal_mode ∈ {0, 1, 2, 3}` 与 `igo_horizon_mode ∈ {0, 1}` 灵活消融）：

### 3.1 Layer 1：纯字典序刹车不变性门控（Mode 3）
从规划终端状态 $x_N$ 执行受 jerk 限制的闭环紧急制动至 $v = 0$，认证全过程满足 `OBB > hard`、`Curb > hard`、$|a_y| \le a_{y,\max}$ 与 $|\kappa| \le \kappa_{\lim}$：
- **彻底去除外罚魔法常数**：`bBrake` 恒为 `0`，不与过程代价硬加；
- **纯字典序可行性排序**：候选轨迹严格按 `(not valid, not brakeSafe, brakeViolation, branchScore)` 比较——任意末端可安全刹停的轨迹永远优先于末端不可刹停轨迹；仅当全部候选均不可行时按物理违例度 `brakeViolation` 最小兜底。
- **两级加速**：低曲率、小航向角且前方理论制动距离 $d_{\min} + 6\text{ m}$ 无障碍时解析快放行，其余执行完整闭环制动仿真。

### 3.2 Layer 2：冻结标称饱和前推（$J_{\text{tail}}$，Mode 2/3）
- 冻结零决策变量标称参数 `NOMINAL_C = [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25]` 与纯几何分道线吸附目标车道（直行道仅由物理分道线 $l = 1.25\text{ m}$ 决定 $l_{\text{nom}} \in \{0.0, 2.5\}$，无手工前视距离阈值）。
- 从 $x_N$ 起沿标称闭环策略 $\pi_{\text{nom}}$ 前推 $T_{\text{tail}} = 2.0\text{ s}$，**1:1 复用主规划阶段的过程代价 $\ell(x, u)$**（折扣率 $\beta_{\text{tail}} = 0.10$），天然同量纲且无需单独调权。

### 3.3 Layer 3：闭式连续代数 Lyapunov 方程残余代价（$V_{\text{res}}$，Mode 2/3）
在标称饱和前推律 $\pi_{\text{nom}}$ 下，对 3D 横向误差系统 $(\Delta l, \Delta e_\psi, \Delta\kappa)$ 与 2D 纵向伺服系统 $(\Delta v, a)$ 在均衡点处精确线性化，直接以主规划过程代价的局部 Hessian 作为 $Q_{\text{stage}}(v)$：
- **横向闭环**：
  $$A_{\text{lat}}(v) = \begin{bmatrix} 0 & v & 0 \\ 0 & 0 & v \\ -a_0 & -a_1 & -a_2 \end{bmatrix},\quad Q_{\text{lat}}(v) = \operatorname{diag}\!\left(0.24,\; 0,\; 0.35\,\frac{v^4}{a_{y,\max}^2}\right)$$
  其中 $a_0 = \lambda r^2,\; a_1 = 1.73\lambda r,\; a_2 = \lambda$，解析闭式求解 $A_{\text{lat}}^T P_{\text{lat}} + P_{\text{lat}} A_{\text{lat}} = -Q_{\text{lat}}$（Routh-Hurwitz 行列式 $\Delta = a_1 a_2 - a_0 v > 0$，实测方程残差 $< 10^{-12}$）。
- **纵向闭环**：
  $$A_{\text{lon}}(v) = \begin{bmatrix} 0 & 1 \\ -4.6 g_v & -4.6 \end{bmatrix},\quad Q_{\text{lon}}(v) = \operatorname{diag}\!\left(\frac{2.4}{\max(9, v_{\text{road}}^2)},\; 0.08\right)$$
  解析闭式求解 $A_{\text{lon}}^T P_{\text{lon}} + P_{\text{lon}} A_{\text{lon}} = -Q_{\text{lon}}$。
- **单参数有界梯度包络**：为与饱和控制的有界恢复能力匹配并防止大误差梯度爆炸，套用单一物理饱和尺度 $c_{\text{sat}} = 2.0$：
  $$Q_{\text{quad}}(\tilde{x}) = \tilde{x}_{\text{lat}}^T P_{\text{lat}}(v) \tilde{x}_{\text{lat}} + \tilde{x}_{\text{lon}}^T P_{\text{lon}}(v) \tilde{x}_{\text{lon}},\qquad V_{\text{res}}(\tilde{x}) = c_{\text{sat}} \ln\!\left(1 + \frac{Q_{\text{quad}}(\tilde{x})}{c_{\text{sat}}}\right)$$
  小误差处严格满足 $\dot{V}_{\text{res}} = -\ell_{\text{quad}} + \mathcal{O}(\|\tilde{x}\|^4)$（精确无限时域二次剩余代价），大误差处梯度有界不绑架主规划。

---

## 4. Stage A+：联合 $(l, v)$ 软 EM 多模态 GMM-IGO

核心实现：`igo_sf/gmm_igo.py`（通过 `igo_gmm_mode = 1` 启用，典型场景 Preset `#35`）

单峰高斯 IGO 在对称障碍或同车道抢行/礼让双解场景下，会将双模态均值平均到不可行死区或引发帧间左右震荡。本系统实现了**无硬几何分道规则**的 $K = 3$ 持久高斯混合 IGO：

1. **分层对偶采样（Stratified Antithetic Sampling）**：按混合权重 $\pi_k$（下限 `0.20` 保持探索）在 3 个分量同时生成对偶扰动样本，合并为一个批次送入单次 12 核 C-GCD / Metal GPU 批处理调用。
2. **联合 $(l, v)$ 软 EM E-step 后验归属**：
   $$r_{ik} = \frac{\pi_k\,\mathcal{N}\!\left((l_i, v_i)\mid \mu^{(k)}, \Sigma^{(k)}\right)}{\sum_{j=1}^{K} \pi_j\,\mathcal{N}\!\left((l_i, v_i)\mid \mu^{(j)}, \Sigma^{(j)}\right)}$$
   横向与纵向坐标联合建模，既能自然分离左/右绕障同伦类，也能在**同一车道内**自然涌现「高速抢行」与「低速礼让」双峰（已由 `test_same_lane_longitudinal_bimodal_emergence` 单元测试验证）。
3. **责任度加权自然梯度 M-step**：结合软责任度 $r_{ik}$ 与 IGO 秩精英权重更新每个分量的 $(\mu_L^{(k)}, \sigma_L^{(k)}, \mu_V^{(k)}, \sigma_V^{(k)}, \mu_c^{(k)}, \sigma_c^{(k)})$，并尊重 Layer-1 字典序安全优先级。
4. **联合 $(l, v)$ 模态坍塌排斥**：当任意两分量归一化距离 $d_{ab} < 0.30$ 时，将较弱分量自动重播种到最远可行样本或正交 $(l, v)$ 先验，保证多模态多样性持续存活。
5. **无量纲相对迟滞**：当且仅当新模态超越当前锁定模态 `4%` 相对代价（`hyst_rel = 0.04`）或当前模态失去安全可行性时才切换，彻底消除帧间高频抖动。

---

## 5. Stage B+：Belief-Space 风险敏感多车耦合 Stackelberg 博弈

核心实现：`igo_sf/coupled_game.py`（1:1 镜像至 C / Metal GPU / 前端 JS，通过 `igo_game_mode = 1` 启用，典型场景 Preset `#36`）

### 5.1 消除确定性等价（CE）平均礼让度陷阱
若直接用后验期望礼让度 $\bar{p}_j \approx 0.45$ 做单分支耦合前推，在「50% 礼让 / 50% 激进」不确定状态下，平均模型会给出「半礼让」的虚假安全幻觉。本系统将其升级为 **Belief-Space 风险敏感双分支前推**：

1. **在线每车 3 意图贝叶斯跟踪（`MultiAgentIntentTracker`）**：
   每拍对每辆动态车维护 $H_0$（礼让 $p=0.85$）、$H_1$（中性 $p=0.45$）、$H_2$（激进 $p=0.05$）的后验分布，并投影为双分支信念权重：
   $$w_{Y,j} = P(\text{yield}) + 0.5\,P(\text{neutral}),\qquad w_{A,j} = P(\text{assert}) + 0.5\,P(\text{neutral}),\qquad w_{Y,j} + w_{A,j} = 1$$
2. **全 $C^1$ 光滑耦合跟随动力学 + 车队 IDM**：
   - 纵向：自由流 + 光滑横向重叠权重 $\sigma(3.2(1.85 - |l_{\text{ego}} - l_j|))$ 调制的 IDM 制动 + **他车之间车队 IDM 防追尾耦合**；
   - 横向切入/退让：用光滑 Logistic 抢隙函数 $\alpha_{\text{claim}} = \sigma_s \cdot \sigma_l \cdot \sigma_v$ 取代所有硬阈值跳变，平滑混合切入速度 $v_{y,\text{go}}$ 与礼让回原车道速度 $v_{y,\text{back}}$：
     $$v_y = (1 - \text{yield\_blend})\,v_{y,\text{go}} + \text{yield\_blend}\,v_{y,\text{back}},\quad \text{yield\_blend} = \operatorname{clip}(p \cdot \alpha_{\text{claim}}, 0, 1)$$
3. **双分支同步演化与机会约束 / CVaR 风险控制**：
   在自车 rollout 内部，每步同步更新礼让分支 $\mathcal{O}^{(Y)}$（$p=0.85$）与激进分支 $\mathcal{O}^{(A)}$（$p=0.05$）：
   - **机会约束硬安全（Chance-Constrained OBB）**：凡 posterior 权重 $\ge 0.15$ 的分支均纳入硬碰撞间隙检查 $d_{\min}$。因此 50/50 不确定时自车必须同时满足激进切入分支的碰撞安全；一旦贝叶斯观测收敛到对方礼让（$w_{A,j} < 0.15$），自车即平滑放行空隙（已由 `test_belief_space_avoids_certainty_equivalence_trap` 单元测试证明）。
   - **期望社会扰动 + CVaR 尾部风险**：转向排斥力按 $w_Y, w_A$ 加权，响应代价叠加期望社会扰动 $w_Y s_Y + w_A s_A$ 与激进分支尾部风险 $1.6\,w_A \max(0, d_{\text{hard}} + 0.45 - d_A)^2$。

---

## 6. 三端同步执行引擎与实测验证

### 6.1 三端 1:1 架构
| 后端 | 文件 | 精度与并行机制 | 实测表现 |
| :--- | :--- | :--- | :--- |
| **Pure Python** | `igo_sf/multi_sat.py` 等 | IEEE-754 fp64，零第三方依赖 | 任意平台开箱即用，作为基准真值 |
| **Native C (CPU)** | `igo_sf/_fast_rollout.c` + `fast_accel.py` | IEEE-754 fp64，RK2 粗筛 + RK4 精算 + macOS 12 核 GCD 批处理 | 与 Python 误差 `< 1e-8`，加速 `10×–20×`，常规求解 `14–20 ms` |
| **Apple Metal GPU** | `igo_sf/_metal_rollout.m` + `metal_accel.py` | Unified Memory 零拷贝，fp32 GPU 粗筛 + fp64 C/Python 精算认证 | $N \ge 256$ 大批量下较 12 核 CPU-C 再提速 `2.9×–3.7×` |
| **Browser Standalone** | `scripts/build_standalone_html.py` → `gh-pages` | 60 FPS 纯前端 JS，零服务器部署 | 完整同步闭式 Lyapunov + 软 EM GMM + 信念空间博弈 |

### 6.2 实测结果摘要
- **单元测试（48/48 全通过）**：覆盖 37 个预设、4 种控制器、C-vs-Python `< 1e-8` 一致性、Apple Silicon Metal GPU 实机精度对齐（含 `#36` 双分支信念博弈内核）、同车道纵向双峰涌现、CE 陷阱拦截与 HTTP API。
- **终端代价消融（`benchmarks/run_ablation.py`，5 预设）**：Mode 3（无魔法数闭式 Lyapunov + 字典序 Layer-1）实现 `0` 碰撞、`100.0%` 终端刹停安全率、最差路缘余量 `0.366 m`、平均车速 `9.09 m/s`（对比基线 Mode 0 `8.41 m/s`；S 弯 `#2` 达 `10.03 m/s`）。
- **四象限协同消融（`benchmarks/bench_gmm_game_ablation.py`，20 组全 `0` 碰撞）**：
  - `#35` 对称正撞：联合软 EM GMM 将均速从 `7.65 m/s` 提升至 **`9.76 m/s`**（`+27.6%`），转向总变差 `SteerTV` 降低 `24.9%`；
  - `#34` 多车切入：联合 GMM + 信念空间博弈均速达 **`10.24 m/s`**，模式切换减半（`6 → 3`）；
  - `#36` 多车博弈：联合 GMM + 信念空间博弈 `SteerTV` 较单峰降低 **`54.8%`**（`0.1397 → 0.0632`），全程 `0` 次模式抖动切换，单次求解 `18.8 ms`。

---

## 7. v1.0 演进路线图（Roadmap）

- [x] **v0.9-beta（当前版本）**：`igo_sf` 标准包 + `pyproject.toml` / `uv` 版本管理（`igo-sf` CLI + `uv.lock`）+ 37 预设 + 4 求解器 + 闭式 Lyapunov 三层终端 + 联合 $(l,v)$ 软 EM GMM + Belief-Space 双分支耦合博弈 + C/Metal 加速 + 48 项单测与 `uv` CI + GitHub Pages 60 FPS Live Demo。
- [ ] **v0.9.x**：Linux `libfast_rollout.so`（OpenMP / pthread）自动构建支持与更多多车交互评测场景。
- [ ] **v1.0**：支持外部路网/场景导入（OpenDRIVE / CommonRoad 风格）与动态车感知不确定性同信念空间博弈的联合建模。
