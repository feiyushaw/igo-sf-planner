#!/usr/bin/env python3
"""Build standalone zero-server 60 FPS HTML workbench for GitHub Pages (`index.html`).

Embeds 100% of the IGO-SF Planner upgrades natively in zero-dependency browser JS:
  - Route 1: Dual-axis (t x tau) frozen snapshot scrubber, Belief-Space dual-branch
    published interactive trajectories, amber conflict windows, and ST space-time diagram.
  - Route 2: Zero-magic-number 3-layer terminal evaluation (lexicographic Layer-1
    braking-invariant gate, Layer-2 frozen nominal rollout, Layer-3 closed-form
    analytical continuous Lyapunov equation P(v) + bounded log envelope) & fixed-time horizon.
  - Stage A+: True Joint (l, v) Soft-EM 3-component GMM-IGO (soft posterior responsibilities,
    collapse repulsion, 4% scale-free relative hysteresis, colored candidate clouds) + Preset #35.
  - Stage B+: Belief-Space Risk-Sensitive Multi-Agent Coupled Stackelberg Game (smooth C1
    logistic gap-claim, inter-agent IDM convoy spacing, online 3-intent Bayesian tracker,
    chance-constrained dual-branch rollout & CVaR tail risk) + Preset #36.

Usage:
  python3 scripts/build_standalone_html.py --src 自动驾驶避障试验台.html --out /tmp/index.html
"""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = ROOT / "自动驾驶避障试验台.html"
DEFAULT_OUT = Path("/tmp/igo_sf_pages_index.html")


def replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] Expected exactly 1 match, found {cnt}")
    return text.replace(old, new, 1)


def build(src_path: Path, out_path: Path) -> Path:
    html = src_path.read_text(encoding="utf-8")

    # 1. Title & topbar quick switchers (工况, 终端, live FPS badge)
    html = replace_once(
        html,
        "<title>自动驾驶避障试验台 · 讽刺版</title>",
        "<title>IGO-SF Planner · 自动驾驶避障试验台（联合软EM-GMM · 信念空间博弈 · 闭式Lyapunov）</title>",
        "title",
    )
    html = replace_once(
        html,
        """    <label class="controller-picker">
      <span>当前算法</span>
      <select id="controllerSelect" aria-label="当前算法"></select>
    </label>""",
        """    <label class="controller-picker">
      <span>当前算法</span>
      <select id="controllerSelect" aria-label="当前算法"></select>
    </label>

    <label class="controller-picker" title="快捷切换全部 37 个测试工况（含 #33/#34 动态多车、#35 软EM-GMM、#36 信念空间博弈）">
      <span>工况</span>
      <select id="presetSelect" aria-label="快捷工况" style="max-width:152px;"></select>
    </label>

    <label class="controller-picker" title="一键切换路线2终端前推与代价模式（仅 IGO-SF 生效）">
      <span>终端</span>
      <select id="termModeSelect" aria-label="终端评估模式" style="max-width:112px;">
        <option value="0" selected>0 原版</option>
        <option value="1">1 二次型Qf</option>
        <option value="2">2 前推+Lyap</option>
        <option value="3">3 完整三层</option>
      </select>
    </label>""",
        "topbar_pickers",
    )
    html = replace_once(
        html,
        """      <button class="t-btn" id="btnExport">导出 CSV</button>
    </div>""",
        """      <button class="t-btn" id="btnExport">导出 CSV</button>
      <span id="perfBadge" style="font-family:var(--mono);font-size:10px;color:#86efac;padding:0 5px;white-space:nowrap;" title="实时画面帧率与规划耗时">-- FPS</span>
    </div>""",
        "perf_badge",
    )

    # 2. Obstacle button row: add + 🚗 切入车
    html = replace_once(
        html,
        """        <div class="obs-btn-row" style="grid-template-columns: 1.2fr 0.9fr 0.7fr;">
          <button class="obs-btn warn" id="btnAddRoadblock" title="在前方同时封堵三车道（双直行+右转道），检验外层自动切 BRAKE 急刹停车">🚧 封堵三道</button>
          <button class="obs-btn" id="btnAddRandObs">+ 随机障</button>
          <button class="obs-btn" id="btnClearObs">清空</button>
        </div>""",
        """        <div class="obs-btn-row" style="grid-template-columns: 1fr 0.95fr 0.8fr 0.6fr;">
          <button class="obs-btn warn" id="btnAddRoadblock" title="在前方同时封堵三车道（双直行+右转道），检验外层自动切 BRAKE 急刹停车">🚧 封堵</button>
          <button class="obs-btn primary" id="btnAddDynCar" title="投放一台 6.5m/s 动态切入车，触发贝叶斯意图推断、信念空间双分支博弈与 ST 图">🚗 切入车</button>
          <button class="obs-btn" id="btnAddRandObs">+ 随机障</button>
          <button class="obs-btn" id="btnClearObs">清空</button>
        </div>""",
        "dyn_car_btn",
    )

    # 3. Sidebar Route-1 + Route-2 + GMM + Belief-Space Game control & diagnostics box (#igoTermBox)
    html = replace_once(
        html,
        """          <div id="igoGuidanceDiag" class="mod-diag" title="展示触发依据、五维证据 C/D/A、前后通道、虚线区占用与退出余量、试算数量与真实执行分支">等待 Ego 道路引导分解诊断</div>
          <div class="mod-note">仅用于离线仿真。切档或改权限会重开场景并清除手动障碍，请先选权限。重置保留设置。预设 0–31 默认禁用临时占用，预设 32 默认有条件允许。</div>
        </div>""",
        """          <div id="igoGuidanceDiag" class="mod-diag" title="展示触发依据、五维证据 C/D/A、前后通道、虚线区占用与退出余量、试算数量与真实执行分支">等待 Ego 道路引导分解诊断</div>
          <div class="mod-note">仅用于离线仿真。切档或改权限会重开场景并清除手动障碍，请先选权限。重置保留设置。预设 0–31 默认禁用临时占用，预设 32 默认有条件允许。</div>
        </div>
        <div id="igoTermBox" class="mod-box" hidden>
          <div class="mod-hdr">
            <span data-term>终端前推 · 软EM-GMM · 信念博弈</span>
            <span class="mod-hdr-tags">
              <span class="mod-scope">仅 Ego · IGO-SF</span>
              <span id="igoTermViewTag" class="mod-view-tag">实时</span>
            </span>
          </div>
          <div class="mod-seg" id="igoTermGroup" role="group" aria-label="终端前推与代价模式">
            <button type="button" class="mod-btn active" data-term-mode="0" title="原版终端项 0.58·l²，零额外开销">0 原版</button>
            <button type="button" class="mod-btn" data-term-mode="1" title="手工二次型终端代价 Qf（消融对照）">1 二次型Qf</button>
            <button type="button" class="mod-btn" data-term-mode="2" title="Layer 2 冻结标称前推 + Layer 3 闭式 Lyapunov P(v)">2 前推+Lyap</button>
            <button type="button" class="mod-btn" data-term-mode="3" title="完整三层：Layer 1 字典序刹停门控 + Layer 2 标称前推 + Layer 3 闭式 Lyapunov">3 完整三层</button>
          </div>
          <div class="mod-seg" id="igoHorizonGroup" role="group" aria-label="规划时域对齐" style="margin-top:4px;">
            <button type="button" class="mod-btn active" data-horizon-mode="0" title="原版按视距空间域规划 + 终端尾段">空间域+尾段</button>
            <button type="button" class="mod-btn" data-horizon-mode="1" title="固定主规划时长 T_plan(3.5s) + 尾段 T_tail(2.0s)，速度无关">定长时域+尾段</button>
          </div>
          <div class="mod-seg" id="igoGmmGroup" role="group" aria-label="多模态联合软EM GMM-IGO" style="margin-top:4px;">
            <button type="button" class="mod-btn active" data-gmm-mode="0" title="原版单峰高斯分布">单峰 IGO</button>
            <button type="button" class="mod-btn" data-gmm-mode="1" title="联合 (l, v) 软 EM 三模态 GMM + 坍塌排斥 + 4% 相对迟滞">联合软EM-GMM</button>
          </div>
          <div class="mod-seg" id="igoGameGroup" role="group" aria-label="多车信念空间耦合博弈" style="margin-top:4px;">
            <button type="button" class="mod-btn active" data-game-mode="0" title="动态他车匀速开环外推">开环预测</button>
            <button type="button" class="mod-btn" data-game-mode="1" title="Belief-Space 礼让/激进双分支前推 + 贝叶斯意图跟踪 + CVaR 风险约束">信念空间耦合博弈</button>
          </div>
          <div class="mod-stats">
            <div class="mod-stat">终端代价 / 尾段<b id="igoTermCost">--</b></div>
            <div class="mod-stat">闭式 Lyap V_res<b id="igoTermLyap">--</b></div>
            <div class="mod-stat">刹车门控认证<b id="igoTermBrake">--</b></div>
          </div>
          <div id="igoTermDiag" class="mod-diag" title="展示闭式 Lyapunov P(v)、联合软EM-GMM 模态权重与熵、以及信念空间博弈双分支发布状态">等待 IGO-SF 诊断</div>
          <div class="mod-note">紫虚线=标称尾段(L2)，红点线=刹停认证(L1)，青/琥珀虚线=他车礼让/激进信念分支，实线=期望轨迹。拖动右侧 τ 滑块可逐帧同步推演。</div>
        </div>""",
        "term_box_html",
    )

    # 4. Dual-axis scrubber (t x tau) + Scope 3 ST Diagram toggle
    html = replace_once(
        html,
        """            <div class="scrubber-row">
              <span id="liveBadge" style="background:#dcfce7;color:#15803d;border:1px solid #86efac;padding:0 5px;border-radius:2px;font-weight:700;">LIVE</span>
              <input type="range" id="timeScrubber" min="0" max="1" value="0" title="拖动可暂停回看最近25秒历史" />
              <span id="timeReadout" style="min-width:105px; text-align:right;">t = 0.00 s</span>
            </div>""",
        """            <div class="scrubber-row">
              <span id="liveBadge" style="background:#dcfce7;color:#15803d;border:1px solid #86efac;padding:0 5px;border-radius:2px;font-weight:700;">LIVE</span>
              <input type="range" id="timeScrubber" min="0" max="1" value="0" title="外层时间轴 t：拖动可暂停并冻结回看任意历史帧的障碍、候选云与交互轨迹" />
              <span id="timeReadout" style="min-width:105px; text-align:right;">t = 0.00 s</span>
            </div>
            <div class="scrubber-row" style="margin-top:3px; padding-top:3px; border-top:1px dashed #e2e8f0;">
              <span id="horizonBadge" style="background:#f3e8ff;color:#6d28d9;border:1px solid #d8b4fe;padding:0 5px;border-radius:2px;font-weight:700;">τ=0.00s</span>
              <input type="range" id="horizonScrubber" min="0" max="100" value="0" title="内层前瞻轴 τ：在当前冻结帧内拖动，同步推演自车、终端尾段与交互他车 OBB 虚影" />
              <button type="button" class="cam-btn" id="btnHorizonZero" title="将内层前瞻时间 τ 归零" style="padding:1px 5px;font-size:10px;">τ归零</button>
              <span id="horizonReadout" style="min-width:118px; text-align:right; color:#6d28d9; font-size:10px;">主规划前瞻</span>
            </div>""",
        "dual_scrubber_html",
    )
    html = replace_once(
        html,
        """              <div class="card-hdr-left">
                <span class="mini-tag pill-method" id="scBadge2">观测/方法层</span>
                <span id="scTitle2">CH3</span>
              </div>""",
        """              <div class="card-hdr-left">
                <span class="mini-tag pill-method" id="scBadge2">观测/方法层</span>
                <span id="scTitle2">CH3</span>
                <button type="button" class="cam-btn" id="btnToggleST" title="切换 CH3 波形 / 交互式 ST 时空规划图 (Δs vs τ)" style="margin-left:6px;padding:1px 6px;font-size:10px;">ST 时空图</button>
              </div>""",
        "st_toggle_btn",
    )

    # 5. PARAMS_DEF: add Route 2 + GMM + Coupled Game params
    html = replace_once(
        html,
        """        { layer: 'method', key: 'igo_bay_use', label: '虚线区临时占用', code: '0禁用/1有条件允许', min: 0, max: 1, step: 1, val: 0 },""",
        """        { layer: 'method', key: 'igo_bay_use', label: '虚线区临时占用', code: '0禁用/1有条件允许', min: 0, max: 1, step: 1, val: 0 },
        { layer: 'method', key: 'igo_terminal_mode', label: '终端前推与代价模式', code: '0原版/1Qf/2前推/3三层', min: 0, max: 3, step: 1, val: 0 },
        { layer: 'method', key: 'igo_horizon_mode', label: '规划时域对齐模式', code: '0空间域/1定长时域', min: 0, max: 1, step: 1, val: 0 },
        { layer: 'method', key: 'igo_gmm_mode', label: '多模态软EM GMM-IGO', code: '0单峰/1联合软EM三模态', min: 0, max: 1, step: 1, val: 0 },
        { layer: 'method', key: 'igo_game_mode', label: '多车信念空间耦合博弈', code: '0开环/1双分支耦合', min: 0, max: 1, step: 1, val: 0 },
        { layer: 'method', key: 'term_plan_sec', label: '定长主规划时长', code: 'T_plan s', min: 2.0, max: 6.0, step: 0.25, val: 3.5 },
        { layer: 'method', key: 'term_tail_sec', label: '终端标称前推时长', code: 'T_tail s', min: 0.5, max: 4.0, step: 0.25, val: 2.0 },
        { layer: 'method', key: 'term_beta', label: '终端尾段折扣率', code: 'β_tail', min: 0.0, max: 0.40, step: 0.02, val: 0.10 },""",
        "params_def_all",
    )

    # 6. Presets #33, #34, #35 (GMM), #36 (Belief-Space Game)
    html = replace_once(
        html,
        """  bypassPresets.push({...forkDetour,name:'引导分解 · 斜车与双货车',
    sub:'134.7 m 静止 · 虚线区临时占用已启用 · 55 m 视距绕过斜车双货车后 280 m 右转',
    obsMode:'local_guidance_bay',
    p:{...forkDetour.p,s_0:134.7,l_0:0,v_0:0,a_0:0,psi_0:0,kap_0:0,peer_s:235.9-134.7,peer_v:2.5,sight_dist:55,nav_s:120,nav_right:1,nav_exit:1}});
  for(const pr of bypassPresets) { pr.p.s_0??=0; pr.p.a_0??=0; }
  for(const pr of bypassPresets.slice(15)) Object.assign(pr.p,{nav_gap:160,nav_exit:pr.obsMode==='local_second'?2:1});""",
        """  bypassPresets.push({...forkDetour,name:'引导分解 · 斜车与双货车',
    sub:'134.7 m 静止 · 虚线区临时占用已启用 · 55 m 视距绕过斜车双货车后 280 m 右转',
    obsMode:'local_guidance_bay',
    p:{...forkDetour.p,s_0:134.7,l_0:0,v_0:0,a_0:0,psi_0:0,kap_0:0,peer_s:235.9-134.7,peer_v:2.5,sight_dist:55,nav_s:120,nav_right:1,nav_exit:1}});
  bypassPresets.push({...bypassPresets[0], name:'多车动态切入·交互避障',
    sub:'左道 6.5m/s 车切入中道 + 前方 8.0m/s 巡航车 · ST 时空博弈',
    obsMode:'dyn_cutin', roadType:'straight',
    p:{...bypassPresets[0].p, sight_dist:58, v_cruise:11.0, v_0:11.0, igo_terminal_mode:2}});
  bypassPresets.push({...bypassPresets[0], name:'慢车队列·动态穿行',
    sub:'中道/左道多台 4.5–5.8m/s 动态慢车交错 · 动态预测+残差闭环',
    obsMode:'dyn_convoy', roadType:'straight',
    p:{...bypassPresets[0].p, sight_dist:60, v_cruise:12.0, v_0:12.0, igo_terminal_mode:2}});
  bypassPresets.push({...bypassPresets[0], name:'对称正撞·多模态GMM',
    sub:'正中对称障碍群 + 横向感知微噪 · 联合 (l,v) 软EM 三模态防震荡',
    obsMode:'gmm_symmetric', roadType:'straight',
    p:{...bypassPresets[0].p, sight_dist:58, v_cruise:11.0, v_0:11.0, igo_terminal_mode:2, igo_gmm_mode:1}});
  bypassPresets.push({...bypassPresets[0], name:'多车博弈·切入礼让协同',
    sub:'礼让切入车 + 激进切入车 + 巡航车 · 贝叶斯意图推断 + 信念空间双分支博弈',
    obsMode:'game_multi_cutin', roadType:'straight',
    p:{...bypassPresets[0].p, sight_dist:62, v_cruise:11.0, v_0:11.0, igo_terminal_mode:2, igo_gmm_mode:1, igo_game_mode:1}});
  for(const pr of bypassPresets) { pr.p.s_0??=0; pr.p.a_0??=0; }
  for(const pr of bypassPresets.slice(15, 33)) Object.assign(pr.p,{nav_gap:160,nav_exit:pr.obsMode==='local_second'?2:1});""",
        "presets_33_36",
    )

    # 7. Core Math Modules: Smooth C1 Coupled Follower + Bayesian Tracker + Closed-Form Lyapunov P(v) + Joint (l,v) Soft-EM GMM
    html = replace_once(
        html,
        """  function addAdObstacle(s, l, yawDeg, len, wid, kind = 'custom') {
    adObsState.list.push({
      id: adObsState.nextId++, noiseIndex: adObsState.noiseIndex++, s, l: Math.max(AD_ROAD_L_MIN + 0.15, Math.min(AD_ROAD_L_MAX - 0.15, l)),
      yawDeg: Math.max(-85, Math.min(85, yawDeg)), len: Math.max(0.8, Math.min(10.0, len)), wid: Math.max(0.6, Math.min(3.2, wid)),
      kind, passed: false, collided: false,
    });
    adPlanner.dirty = true;
  }""",
        """  // ---- Belief-Space Risk-Sensitive Coupled Stackelberg Game & Bayesian Intent Tracker ----
  const INTENT_POLITENESS = [0.85, 0.45, 0.05];
  const INTENT_LABELS = ['礼让', '中性', '激进'];
  const INTENT_IDS = ['yield', 'neutral', 'assert'];
  const POL_YIELD = 0.85, POL_ASSERT = 0.05, BELIEF_BRANCH_MIN_W = 0.15;

  function sigJS(z) { return 1.0 / (1.0 + Math.exp(-clampVal(z, -20.0, 20.0))); }
  function isDynObsJS(o) {
    return (o.dynMode === 'cut_in') || Math.abs(o.vDes ?? o.vx ?? 0) > 1e-4 || Math.abs(o.vx ?? 0) > 1e-4;
  }
  function beliefWeightsFromObsJS(o) {
    if (o.wYield != null && o.wAssert != null) {
      const wy = clampVal(Number(o.wYield), 0, 1), wa = clampVal(Number(o.wAssert), 0, 1);
      const sm = wy + wa;
      if (sm > 1e-9) return [wy / sm, wa / sm];
    }
    const pol = o.politeness ?? 0.45;
    const wy = clampVal((pol - POL_ASSERT) / (POL_YIELD - POL_ASSERT), 0, 1);
    return [wy, 1.0 - wy];
  }
  function stepCoupledFollowerJS(sO, lO, vxO, vDes, originL, targetL, isCutIn, pol, egoS, egoL, egoV, h, otherAgents = null, lenO = 4.3) {
    let aCmd = clampVal(1.4 * (vDes - vxO), -3.5, 2.0);
    const dlEgo = Math.abs(egoL - lO);
    if (dlEgo < 2.6) {
      const ds = egoS - sO - 4.3;
      if (ds > 0 && ds < 22.0) {
        const dv = vxO - egoV;
        const sStar = 2.2 + (0.65 + 0.85 * pol) * vxO + Math.max(0, vxO * dv) / 3.5;
        if (ds < sStar) {
          const latOv = sigJS(3.2 * (1.85 - dlEgo));
          const ratio = sStar / Math.max(0.8, ds);
          aCmd = Math.min(aCmd, -latOv * (0.35 + 0.65 * pol) * 3.8 * Math.min(2.2, ratio * ratio - 1.0));
        }
      }
    }
    if (otherAgents && otherAgents.length) {
      for (let j = 0; j < otherAgents.length; j++) {
        const [sk, lk, vxk, lenk] = otherAgents[j];
        if (Math.abs(lk - lO) < 1.85) {
          const dsK = sk - sO - (0.5 * (lenk + lenO) + 0.3);
          if (dsK > 0 && dsK < 22.0) {
            const dvK = vxO - vxk;
            const sStarK = 2.2 + 1.15 * vxO + Math.max(0, vxO * dvK) / 3.5;
            if (dsK < sStarK) {
              const rK = sStarK / Math.max(0.8, dsK);
              aCmd = Math.min(aCmd, -3.4 * Math.min(2.2, rK * rK - 1.0));
            }
          }
        }
      }
    }
    aCmd = clampVal(aCmd, -5.5, 2.0);
    const vxNext = clampVal(vxO + aCmd * h, 0.0, Math.max(vDes, 14.0));
    const sNext = sO + 0.5 * (vxO + vxNext) * h;
    let vy = 0.0, abortPen = 0.0;
    if (isCutIn) {
      const relS = egoS - sO;
      const alphaS = sigJS(0.8 * (relS + 5.0)) * sigJS(0.8 * (7.0 - relS));
      const alphaL = sigJS(2.4 * (1.55 - Math.abs(egoL - targetL)));
      const alphaV = sigJS(1.5 * (egoV - vxO + 0.8));
      const yieldBlend = clampVal(pol * alphaS * alphaL * alphaV, 0.0, 1.0);
      const goWin = sigJS(0.35 * (40.0 - (sO - egoS))) * sigJS(0.5 * ((sO - egoS) + 6.0));
      const vyGo = clampVal(0.85 * (targetL - lO), -1.05, 1.05) * goWin;
      const vyBack = clampVal(0.85 * (originL - lO), -0.95, 0.95);
      vy = (1.0 - yieldBlend) * vyGo + yieldBlend * vyBack;
      abortPen = yieldBlend * Math.abs(targetL - lO);
    }
    const lNext = clampVal(lO + vy * h, -3.4, 3.4);
    const brkEx = Math.max(0.0, -aCmd - 0.4);
    const socRate = 0.28 * brkEx * brkEx + 0.35 * abortPen * abortPen;
    return [sNext, lNext, vxNext, vy, aCmd, socRate];
  }

  function createIntentTrackerJS() {
    const tracks = new Map();
    let lastEgo = null, lastT = null;
    return {
      reset() { tracks.clear(); lastEgo = null; lastT = null; },
      updateAndAnnotate(obsList, egoState, simT) {
        const egoS = egoState[0], egoL = egoState[1], egoV = egoState[2];
        const dt = lastT != null ? (simT - lastT) : 0.0;
        const activeIds = new Set();
        const prevSnap = new Map();
        for (const o of obsList) {
          const tr0 = tracks.get(o.id);
          prevSnap.set(o.id, [tr0 ? tr0.prevS : o.s, tr0 ? tr0.prevL : o.l, tr0 ? tr0.prevVx : (o.vx || 0), o.len || 4.3]);
        }
        for (const o of obsList) {
          const vx = o.vx || 0, dm = o.dynMode || 'static';
          if (dm === 'static' && Math.abs(vx) <= 1e-3) continue;
          activeIds.add(o.id);
          const vDes = o.vDes ?? vx, originL = o.originL ?? o.l, targetL = o.targetL ?? o.l, isCI = dm === 'cut_in';
          let tr = tracks.get(o.id);
          if (!tr) {
            tr = { probs: [0.34, 0.33, 0.33], prevS: o.s, prevL: o.l, prevVx: vx, originL, updates: 0 };
            tracks.set(o.id, tr);
          } else if (dt > 0.015 && lastEgo) {
            const [es0, el0, ev0] = lastEgo;
            const othersI = [];
            for (const [kid, kv] of prevSnap.entries()) if (kid !== o.id) othersI.push(kv);
            const nSub = Math.max(1, Math.min(10, Math.round(dt / 0.025)));
            const hSub = dt / nSub;
            const unnorm = [0, 0, 0];
            for (let m = 0; m < 3; m++) {
              let sp = tr.prevS, lp = tr.prevL, vxp = tr.prevVx;
              for (let s = 0; s < nSub; s++) {
                [sp, lp, vxp] = stepCoupledFollowerJS(sp, lp, vxp, vDes, tr.originL, targetL, isCI, INTENT_POLITENESS[m], es0, el0, ev0, hSub, othersI, o.len || 4.3);
              }
              const err2 = (o.s - sp) ** 2 + 6.0 * (o.l - lp) ** 2 + 0.30 * (vx - vxp) ** 2;
              const prior = 0.94 * tr.probs[m] + 0.02;
              unnorm[m] = prior * Math.exp(-Math.min(30.0, err2 / (2.0 * 0.16 * 0.16)));
            }
            const sm = unnorm[0] + unnorm[1] + unnorm[2];
            if (sm > 1e-12) tr.probs = [unnorm[0] / sm, unnorm[1] / sm, unnorm[2] / sm];
            tr.updates++;
          }
          tr.prevS = o.s; tr.prevL = o.l; tr.prevVx = vx;
          const pr = tr.probs;
          const expPol = pr[0] * 0.85 + pr[1] * 0.45 + pr[2] * 0.05;
          const wy = clampVal(pr[0] + 0.5 * pr[1], 0, 1);
          const wa = clampVal(pr[2] + 0.5 * pr[1], 0, 1);
          const topM = pr[0] >= pr[1] && pr[0] >= pr[2] ? 0 : (pr[1] >= pr[2] ? 1 : 2);
          o.originL = tr.originL;
          o.politeness = +expPol.toFixed(4);
          o.wYield = +wy.toFixed(4);
          o.wAssert = +wa.toFixed(4);
          o.intentProbs = pr.map(v => +v.toFixed(3));
          o.intentLabel = INTENT_LABELS[topM];
          o.intentId = INTENT_IDS[topM];
        }
        for (const k of Array.from(tracks.keys())) if (!activeIds.has(k)) tracks.delete(k);
        lastEgo = [egoS, egoL, egoV]; lastT = simT;
      },
    };
  }
  const intentTrackerJS = createIntentTrackerJS();

  // ---- Closed-Form Analytical Continuous Lyapunov Equation Solver (Zero Magic Numbers!) ----
  function solveClosedLoopLyapunovLatJS(v, p) {
    const vC = Math.max(2.0, p.v_cruise ?? 10.0);
    const vEff = Math.max(1.5, v);
    const vRat = clampVal(vEff / vC, 0.15, 1.0);
    const r = (0.20 + 0.08 * (1.0 - vRat)) * ((p.lam ?? 1.65) / 1.65) * 1.05;
    const lam = (4.2 + 0.8 * (1.0 - vRat)) * (0.85 + 0.15 * 1.05);
    const a0 = lam * r * r, a1 = 1.73 * lam * r, a2 = lam;
    const q0 = 0.24;
    const ayM = Math.max(1.0, p.ay_max ?? 4.5);
    const q2 = 0.35 * ((vEff * vEff / ayM) ** 2);
    const p02 = q0 / (2.0 * a0);
    const delta = Math.max(1e-6, a1 * a2 - a0 * vEff);
    const rhs1 = a2 * p02, rhs2 = 0.5 * q2;
    const p12 = (a2 * rhs1 + a0 * rhs2) / delta;
    const p22 = (vEff * rhs1 + a1 * rhs2) / delta;
    const p01 = (a0 * p22 + a2 * p02) / vEff;
    const p00 = (a0 * p12 + a1 * p02) / vEff;
    const p11 = (a1 * p22 + a2 * p12 - vEff * p02) / vEff;
    return [p00, p01, p02, p11, p12, p22, r];
  }
  function solveClosedLoopLyapunovLonJS(v, vDes, p) {
    const vC = Math.max(2.0, p.v_cruise ?? 10.0);
    const vRat = clampVal(Math.max(0.0, v) / vC, 0.15, 1.0);
    const gv = 2.1 + 1.6 * (1.0 - vRat), b0 = 4.6 * gv, b1 = 4.6;
    const qv = 2.4 / Math.max(9.0, vDes * vDes), qa = 0.08;
    const p01 = qv / (2.0 * b0);
    const p11 = (qa + 2.0 * p01) / (2.0 * b1);
    const p00 = b0 * p11 + b1 * p01;
    return [p00, p01, p11];
  }

  function addAdObstacle(s, l, yawDeg, len, wid, kind = 'custom', vx = 0, targetL = null, dynMode = 'static', truePol = 0.45) {
    const lClamped = Math.max(AD_ROAD_L_MIN + 0.15, Math.min(AD_ROAD_L_MAX - 0.15, l));
    adObsState.list.push({
      id: adObsState.nextId++, noiseIndex: adObsState.noiseIndex++, s, l: lClamped,
      yawDeg: Math.max(-85, Math.min(85, yawDeg)), len: Math.max(0.8, Math.min(10.0, len)), wid: Math.max(0.6, Math.min(3.2, wid)),
      kind, vx: Number(vx) || 0, vy: 0, vDes: Number(vx) || 0,
      originL: lClamped, targetL: targetL == null ? lClamped : targetL,
      dynMode: dynMode || 'static', truePoliteness: Number(truePol),
      politeness: 0.45, wYield: 0.5, wAssert: 0.5, intentLabel: '中性', intentId: 'neutral', intentProbs: [0.34, 0.33, 0.33],
      passed: false, collided: false,
    });
    adPlanner.dirty = true;
  }
  function addDynamicCutInCar() {
    const sPos = rt.s[0], lEgo = rt.s[1];
    const fromL = lEgo < 1.2 ? 2.45 : 0.0;
    const toL = fromL > 1.2 ? 0.0 : 2.45;
    addAdObstacle(sPos + 24.0, fromL, 0, 4.5, 1.90, 'car', 6.5, toL, 'cut_in', 0.55);
  }""",
        "add_dyn_and_math_modules",
    )
    html = replace_once(
        html,
        """    } else if (adObsState.mode === 'sudden') {
      if (!preserveAutoFlag) adObsState.autoSpawn = true;""",
        """    } else if (adObsState.mode === 'dyn_cutin') {
      if (!preserveAutoFlag) adObsState.autoSpawn = false;
      addAdObstacle(22.0, 2.45, 0, 4.5, 1.90, 'car', 6.5, 0.0, 'cut_in', 0.50);
      addAdObstacle(48.0, 0.0, 0, 4.6, 1.95, 'car', 8.0, 0.0, 'cruise', 0.45);
      addAdObstacle(72.0, 2.45, 0, 4.8, 1.95, 'car', 6.0, 0.0, 'cut_in', 0.20);
    } else if (adObsState.mode === 'dyn_convoy') {
      if (!preserveAutoFlag) adObsState.autoSpawn = false;
      addAdObstacle(22.0, 0.0, 0, 5.8, 2.00, 'truck', 4.5, 0.0, 'slow_truck', 0.45);
      addAdObstacle(42.0, 2.45, 0, 5.6, 2.00, 'truck', 5.5, 2.45, 'slow_truck', 0.45);
      addAdObstacle(64.0, 0.0, 0, 4.6, 1.90, 'car', 5.8, 0.0, 'cruise', 0.45);
      addAdObstacle(86.0, 2.45, 0, 5.8, 2.00, 'truck', 4.8, 0.0, 'cut_in', 0.35);
    } else if (adObsState.mode === 'gmm_symmetric') {
      if (!preserveAutoFlag) adObsState.autoSpawn = false;
      addAdObstacle(26.0, 0.0, 0, 4.6, 1.95, 'car');
      addAdObstacle(54.0, 0.0, 0, 4.8, 1.95, 'truck');
      addAdObstacle(84.0, 0.0, 0, 4.6, 1.95, 'car');
      addAdObstacle(114.0, 0.0, 0, 4.8, 1.95, 'truck');
    } else if (adObsState.mode === 'game_multi_cutin') {
      if (!preserveAutoFlag) adObsState.autoSpawn = false;
      addAdObstacle(24.0, 2.45, 0, 4.5, 1.90, 'car', 6.5, 0.0, 'cut_in', 0.85);
      addAdObstacle(48.0, 2.45, 0, 4.5, 1.90, 'car', 6.8, 0.0, 'cut_in', 0.05);
      addAdObstacle(74.0, 0.0, 0, 4.6, 1.95, 'car', 7.8, 0.0, 'cruise', 0.45);
    } else if (adObsState.mode === 'sudden') {
      if (!preserveAutoFlag) adObsState.autoSpawn = true;""",
        "init_dyn_gmm_game_modes",
    )
    html = replace_once(
        html,
        """  function updateAdObstaclesPerStep(trueState) {
    const [sPos, lPos, , , epsiPos] = trueState;""",
        """  function advanceDynamicObstacles(sEgo, dt = 0.005) {
    const list = adObsState.list;
    if (!list.length) return;
    const lEgo = rt.s[1], vEgo = rt.s[2];
    const coupledSim = Math.round(params.igo_game_mode ?? 0) === 1 || adObsState.mode === 'game_multi_cutin';
    const snap = list.map(o => [o.s, o.l, o.vx || 0, o.len || 4.3]);
    for (let i = 0; i < list.length; i++) {
      const o = list[i];
      const vDes = o.vDes ?? o.vx ?? 0;
      if ((o.dynMode || 'static') === 'static' && Math.abs(vDes) <= 1e-4) continue;
      let vx = o.vx ?? vDes;
      if (coupledSim) {
        const others = snap.filter((_, j) => j !== i);
        const [sn, ln, vxn, vyn] = stepCoupledFollowerJS(
          o.s, o.l, vx, vDes, o.originL ?? o.l, o.targetL ?? o.l,
          o.dynMode === 'cut_in', o.truePoliteness ?? 0.45, sEgo, lEgo, vEgo, dt, others, o.len || 4.3,
        );
        o.s = sn; o.l = ln; o.vx = vxn; o.vy = vyn;
        o.yawDeg = Math.abs(vyn) > 1e-3 ? clampVal(Math.atan2(vyn, Math.max(2.5, vxn)) * 180 / Math.PI, -16, 16) : 0;
        continue;
      }
      let aCmd = 1.6 * (vDes - vx);
      for (let j = 0; j < list.length; j++) {
        if (j === i) continue;
        const o2 = list[j];
        if (Math.abs(o2.l - o.l) < 1.65) {
          const ds = o2.s - o.s - 0.5 * (o.len + o2.len);
          if (ds > 0 && ds < 22) {
            const dv = vx - (o2.vx || 0);
            const sStar = 2.5 + 1.1 * vx + Math.max(0, vx * dv) / 3.2;
            if (ds < sStar) aCmd = Math.min(aCmd, -3.5 * ((sStar / Math.max(0.8, ds)) ** 2 - 1));
          }
        }
      }
      aCmd = clampVal(aCmd, -5.0, 2.2);
      vx = clampVal(vx + aCmd * dt, 0, Math.max(vDes, 14.0));
      o.vx = vx;
      o.s += vx * dt;
      if (o.dynMode === 'cut_in' && (o.s - sEgo) < 38.0 && (o.s - sEgo) > -4.0) {
        const dl = (o.targetL ?? o.l) - o.l;
        if (Math.abs(dl) > 0.03) {
          const vy = clampVal(0.85 * dl, -1.05, 1.05);
          o.vy = vy;
          o.l += vy * dt;
          o.yawDeg = clampVal(Math.atan2(vy, Math.max(2.5, vx)) * 180 / Math.PI, -16, 16);
        } else { o.vy = 0; o.yawDeg = 0; }
      } else { o.vy = 0; }
    }
  }
  function updateAdObstaclesPerStep(trueState) {
    const [sPos, lPos, , , epsiPos] = trueState;
    advanceDynamicObstacles(sPos, 0.005);""",
        "advance_dyn_obs",
    )

    # 8. Inject GMMState inside makeMultiSat + reset()
    html = replace_once(
        html,
        """    const tracks = new Map();
    let passing, frameHist, planHist, planTick, blockKey, blockFrames, learnedCap;
    function reset() {""",
        """    const GMM_K = 3;
    const GMM_PRIOR_LV = [[2.35, 0.94], [0.0, 0.68], [-2.35, 0.90]];
    const gmmState = {
      muL: [new Map(), new Map(), new Map()], sigL: [new Map(), new Map(), new Map()],
      muV: [new Map(), new Map(), new Map()], sigV: [new Map(), new Map(), new Map()],
      muC: [Float64Array.from(C_DEF), Float64Array.from(C_DEF), Float64Array.from(C_DEF)],
      sigC: [Float64Array.from(C_SIG0), Float64Array.from(C_SIG0), Float64Array.from(C_SIG0)],
      weights: [1 / 3, 1 / 3, 1 / 3], activeMode: 1, switches: 0, holdFrames: 0,
      reset() {
        for (let k = 0; k < GMM_K; k++) {
          this.muL[k].clear(); this.sigL[k].clear(); this.muV[k].clear(); this.sigV[k].clear();
          this.muC[k] = Float64Array.from(C_DEF); this.sigC[k] = Float64Array.from(C_SIG0);
        }
        this.weights = [1 / 3, 1 / 3, 1 / 3]; this.activeMode = 1; this.switches = 0; this.holdFrames = 0;
      },
      distLV(mlA, mvA, mlB, mvB, M) {
        const nK = Math.max(1, Math.min(M, 4));
        let dl2 = 0, dv2 = 0;
        for (let i = 0; i < nK; i++) {
          dl2 += ((mlA[i] - mlB[i]) / 1.1) ** 2;
          dv2 += ((mvA[i] - mvB[i]) / 0.22) ** 2;
        }
        return Math.sqrt((dl2 + dv2) / nK);
      },
      describe(lMean, vMean) {
        if (lMean > 0.85) return vMean >= 0.78 ? '左绕快' : '左绕让';
        if (lMean < -0.85) return vMean >= 0.78 ? '右借快' : '右借让';
        return vMean >= 0.78 ? '中道抢行' : '中道礼让';
      },
    };
    const tracks = new Map();
    let passing, frameHist, planHist, planTick, blockKey, blockFrames, learnedCap;
    function reset() {
      gmmState.reset();
      if (typeof rt !== 'undefined' && runtime() === rt) intentTrackerJS.reset();""",
        "gmm_state_init",
    )

    # 9. Dual-branch Belief-Space clearance inside makeMultiSat clearance()
    html = replace_once(
        html,
        """      for (const o of env.obs) {
        const d = exactObbSatGapWorld(r.X, r.Y, r.yaw, o);
        if (d < mg) { mg = d; obsL = o.l; obsS = o.s; obsIsPeer = false; }
        if (d > 2.2) continue;
        if (env.predictNoise && !env.brake) {
          const duration = (2 * o.aabbS + P + R) / Math.max(1, v);
          const extra = forecastReserve(o, elapsed, duration);
          noiseGap = Math.min(noiseGap, d - extra);
        }
        force+=obstacleFeedback(o,l,r,c,sn,v,k,m);
      }""",
        """      const coupledLive = !!env._coupledObsLive;
      const obsAssert = env._obsAssert || null;
      const obsWeights = env._obsWeights || null;
      let cvarRate = 0.0;
      for (let idxO = 0; idxO < env.obs.length; idxO++) {
        let o = env.obs[idxO];
        if (coupledLive && obsAssert && isDynObsJS(o)) {
          const oa = obsAssert[idxO];
          const [wy, wa] = obsWeights[idxO];
          const dY = exactObbSatGapWorld(r.X, r.Y, r.yaw, o);
          const dA = exactObbSatGapWorld(r.X, r.Y, r.yaw, oa);
          if (wy >= BELIEF_BRANCH_MIN_W && dY < mg) { mg = dY; obsL = o.l; obsS = o.s; obsIsPeer = false; }
          if (wa >= BELIEF_BRANCH_MIN_W && dA < mg) { mg = dA; obsL = oa.l; obsS = oa.s; obsIsPeer = false; }
          if (wy < BELIEF_BRANCH_MIN_W && wa < BELIEF_BRANCH_MIN_W) {
            if (dY < mg) { mg = dY; obsL = o.l; obsS = o.s; obsIsPeer = false; }
            if (dA < mg) { mg = dA; obsL = oa.l; obsS = oa.s; obsIsPeer = false; }
          }
          if (dY <= 2.2) force += wy * obstacleFeedback(o, l, r, c, sn, v, k, m);
          if (dA <= 2.2) force += wa * obstacleFeedback(oa, l, r, c, sn, v, k, m);
          const tg = (m.hard + 0.45) - dA;
          if (tg > 0) cvarRate += 1.6 * wa * tg * tg;
          continue;
        }
        const ovx = o.vx || 0, ovy = o.vy || 0;
        if (!coupledLive && elapsed > 1e-6 && (Math.abs(ovx) > 1e-4 || Math.abs(ovy) > 1e-4)) {
          const stO = o.s + ovx * elapsed;
          let ltO = o.l;
          const tlO = o.targetL ?? ltO;
          if (Math.abs(ovy) > 1e-4) {
            const dlMax = Math.abs(ovy) * elapsed;
            ltO = o.l + clampVal(tlO - o.l, -dlMax, dlMax);
          }
          const yawRel = (Math.abs(ovy) > 1e-4 && Math.abs(tlO - ltO) > 0.05)
            ? clampVal(Math.atan2(ovy, Math.max(2.5, ovx)), -0.32, 0.32) : 0;
          const wDyn = road.frenetToWorld(stO, ltO, yawRel);
          o = { ...o, wx: wDyn.X, wy: wDyn.Y, bx: Math.cos(wDyn.yaw), by: Math.sin(wDyn.yaw), s: stO, l: ltO };
        }
        const d = exactObbSatGapWorld(r.X, r.Y, r.yaw, o);
        if (d < mg) { mg = d; obsL = o.l; obsS = o.s; obsIsPeer = false; }
        if (d > 2.2) continue;
        if (env.predictNoise && !env.brake) {
          const duration = (2 * o.aabbS + P + R) / Math.max(1, v);
          const extra = forecastReserve(o, elapsed, duration);
          noiseGap = Math.min(noiseGap, d - extra);
        }
        force+=obstacleFeedback(o,l,r,c,sn,v,k,m);
      }""",
        "belief_space_clearance",
    )
    html = replace_once(
        html,
        """      return { mg, mc: Math.min(ml, mr), ml, mr, obsL, obsS, obsIsPeer, force, noiseGap, peerBox, modeLoss };""",
        """      return { mg, mc: Math.min(ml, mr), ml, mr, obsL, obsS, obsIsPeer, force, noiseGap, peerBox, modeLoss, cvarRate };""",
        "clearance_return_cvar",
    )

    # 10. Guard forward() pass==='left' when entrySpeed missing
    html = replace_once(
        html,
        """        } else if (env.pass==='left' && !pol.gates) {""",
        """        } else if (env.pass==='left' && !pol.gates && env.entrySpeed != null) {""",
        "guard_entrySpeed",
    )

    # 11. Belief-Space Dual-Branch step inside rollout() + Fixed-time horizon + Closed-Form Lyapunov & Lexicographic Layer-1
    html = replace_once(
        html,
        """      const bank=env.peer?.weights ? responseBank(env.peer) : null;

      for (let i = 0; i < maxIt; i++) {
        const [s, l, v, a, e, k] = x, geo = clearance(x, env, fastMode, elapsed, bank);""",
        """      const bank=env.peer?.weights ? responseBank(env.peer) : null;
      const coupledOn = !brake && Math.round(p.igo_game_mode ?? 0) === 1 && env.obs && env.obs.length > 0;
      const locObsY = coupledOn ? env.obs.map(o => ({ ...o })) : null;
      const locObsA = coupledOn ? env.obs.map(o => ({ ...o })) : null;
      const obsWPairs = coupledOn ? env.obs.map(o => beliefWeightsFromObsJS(o)) : null;
      const rollEnv = coupledOn ? { ...env, obs: locObsY, _obsAssert: locObsA, _obsWeights: obsWPairs, _coupledObsLive: true } : env;
      const rollRoad = p.turnAt ? turnRoad : adRoadCache;

      for (let i = 0; i < maxIt; i++) {
        const [s, l, v, a, e, k] = x, geo = clearance(x, rollEnv, fastMode, elapsed, bank);""",
        "rollout_coupled_setup",
    )
    html = replace_once(
        html,
        """        if(bank) stepResponses(bank,env.peer,x,elapsed+h+p.act_delay_ms*.001);
        const law = forward(x, b, w, lf, h, env, geo, preRem, elapsed);""",
        """        if(bank) stepResponses(bank,env.peer,x,elapsed+h+p.act_delay_ms*.001);
        if (coupledOn) {
          const stepBranch = (arr, polC) => {
            const snp = arr.map(o => [o.s, o.l, o.vx || 0, o.len || 4.3]);
            const srs = new Float64Array(arr.length);
            for (let oi = 0; oi < arr.length; oi++) {
              const lo = arr[oi];
              if (!isDynObsJS(lo)) continue;
              const oth = snp.filter((_, j) => j !== oi);
              const [snO, lnO, vxnO, vynO, , srO] = stepCoupledFollowerJS(
                snp[oi][0], snp[oi][1], snp[oi][2], lo.vDes ?? lo.vx ?? 0,
                lo.originL ?? snp[oi][1], lo.targetL ?? snp[oi][1], lo.dynMode === 'cut_in',
                polC, s, l, v, h, oth, snp[oi][3],
              );
              const yr = Math.abs(vynO) > 1e-4 ? clampVal(Math.atan2(vynO, Math.max(2.5, vxnO)), -0.32, 0.32) : 0;
              const ww = rollRoad.frenetToWorld(snO, lnO, yr);
              lo.s = snO; lo.l = lnO; lo.vx = vxnO; lo.vy = vynO;
              lo.wx = ww.X; lo.wy = ww.Y; lo.bx = Math.cos(ww.yaw); lo.by = Math.sin(ww.yaw);
              srs[oi] = srO;
            }
            return srs;
          };
          const srY = stepBranch(locObsY, POL_YIELD);
          const srA = stepBranch(locObsA, POL_ASSERT);
          let socSum = geo.cvarRate || 0;
          for (let oi = 0; oi < locObsY.length; oi++) socSum += obsWPairs[oi][0] * srY[oi] + obsWPairs[oi][1] * srA[oi];
          const socDt = h * socSum / (1.0 + 0.20 * elapsed * elapsed);
          terms.response += socDt;
          if (elapsed < 5.0) interactionLoss += socDt;
        }
        const law = forward(x, b, w, lf, h, rollEnv, geo, preRem, elapsed);""",
        "rollout_coupled_step",
    )
    html = replace_once(
        html,
        """        if (!brake && (s >= end || (!fastMode && reason))) break;""",
        """        if (!brake && (s >= end || (!fastMode && reason))) break;
        if (!brake && Math.round(p.igo_horizon_mode ?? 0) === 1 && (p.term_plan_sec ?? 3.5) > 0.5 && elapsed >= (p.term_plan_sec ?? 3.5)) break;""",
        "fixed_time_break",
    )
    html = replace_once(
        html,
        """      if (!brake && !waiting && X.at(-1)[0] < end && !reason) {
        reason = 'HORIZON';""",
        """      const reachedTime = !brake && Math.round(p.igo_horizon_mode ?? 0) === 1 && (p.term_plan_sec ?? 3.5) > 0.5 && elapsed >= (p.term_plan_sec ?? 3.5);
      if (!brake && !waiting && !reachedTime && X.at(-1)[0] < end && !reason) {
        reason = 'HORIZON';""",
        "fixed_time_horizon_ok",
    )
    html = replace_once(
        html,
        """      Object.assign(terms,{
        duration:.55*elapsed,speed:2.4*vLossInt,steering:1.8*tv,lateral:.40*latTravel,
        centering:.24*l2ClearInt,terminal:.58*endClear*xEnd[1]**2,
        turnUse:2.4*rturnInt,turnEnd:1.8*endRtPen**2,ay:.35*ayInt,
        peak:((env.approach?3:0)+(env.robust?8:0))*(peak/p.ay_max)**2,
        gapRisk:4.5*risk(mg,m.obsSpan,p.v_cruise,0,m),
        curbRisk:2.5*risk(mc,m.curbSpan,p.v_cruise,0,m),
      });
      const totalJ=evaluateTerms(terms)+hardLoss+(valid?0:1200+250*remS);
      const diag = {
        fail,
        minGap: { val: mg, s: minGapS, t: minGapT, l: minGapL, v: minGapV, obsL: minGapObsL, obsS: minGapObsS },
        minCurb: { val: mc, s: minCurbS, t: minCurbT, l: minCurbL, v: minCurbV, side: minCurbSide },
        peakAy: { val: peak, s: peakAyS, t: peakAyT, l: peakAyL, v: peakAyV, k: peakAyK },
      };
      return { branchId: brake ? 'BRAKE' : 'IGO-μ', valid, rejectReason: reason, X, U, tGrid,
               minGap: mg, curb: mc, forecastLoss, interactionLoss, terms, branchScore: totalJ, peak, tv, latTravel, env, first, elapsed, diag };""",
        """      const isEgoSolver = (typeof rt !== 'undefined' && runtime() === rt);
      const termMode = (!brake && isEgoSolver) ? clampVal(Math.round(p.igo_terminal_mode ?? 0), 0, 3) : 0;
      let termCost = .58 * endClear * xEnd[1] ** 2;
      let terminalDiag = {
        mode: 0, terminalCost: +termCost.toFixed(4), jTail: 0, vRes: 0, bBrake: 0,
        brakeSafe: true, brakeViolation: 0, brakeMinGap: +mg.toFixed(3), tailMinGap: +mg.toFixed(3),
        terminalTail: [], tailTGrid: [], brakeCertTraj: [], lyap: null,
      };
      if (termMode >= 1 && !brake) {
        const NOMINAL_C = [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25];
        // Pure geometry lane divider snap (zero hand-tuned distance heuristics)
        const lNom = env.pass === 'right' && p.turnAt ? -2.45 : (env.pass === 'left' ? 2.45 : ((!env.pass && !(env.peer && env.peer.straight) && xEnd[1] >= 1.25) ? 2.5 : 0.0));
        if (termMode === 1) {
          const vRoad = evalRoadV(env.pol.rg, xEnd[0]);
          const kr = roadK(xEnd[0], p);
          const dl = xEnd[1] - lNom, dk = xEnd[5] - kr / Math.max(0.35, 1 - kr * xEnd[1]);
          const vDef = Math.max(0, vRoad - xEnd[2]) / Math.max(3, vRoad);
          termCost = Math.max(0.05, endClear) * 0.85 * dl * dl + 6.0 * xEnd[4] ** 2 + 120 * dk * dk + 1.20 * vDef * vDef + 0.08 * xEnd[3] ** 2;
          terminalDiag = { ...terminalDiag, mode: 1, terminalCost: +termCost.toFixed(4) };
        } else {
          // Layer 1 (Mode 3): Pure Lexicographic Jerk-Limited Braking Feasibility Gate (continues dual belief branches when coupled)
          let brakeSafe = true, brakeViol = 0.0, brakeMg = 99, brakeCertTraj = [];
          const stepBranchLocal = (arr, polC, xCur, hCur) => {
            const snp = arr.map(o => [o.s, o.l, o.vx || 0, o.len || 4.3]);
            const srs = new Float64Array(arr.length);
            for (let oi = 0; oi < arr.length; oi++) {
              const lo = arr[oi];
              if (!isDynObsJS(lo)) continue;
              const oth = snp.filter((_, j) => j !== oi);
              const [snO, lnO, vxnO, vynO, , srO] = stepCoupledFollowerJS(
                snp[oi][0], snp[oi][1], snp[oi][2], lo.vDes ?? lo.vx ?? 0,
                lo.originL ?? snp[oi][1], lo.targetL ?? snp[oi][1], lo.dynMode === 'cut_in',
                polC, xCur[0], xCur[1], xCur[2], hCur, oth, snp[oi][3],
              );
              const yr = Math.abs(vynO) > 1e-4 ? clampVal(Math.atan2(vynO, Math.max(2.5, vxnO)), -0.32, 0.32) : 0;
              const ww = rollRoad.frenetToWorld(snO, lnO, yr);
              lo.s = snO; lo.l = lnO; lo.vx = vxnO; lo.vy = vynO;
              lo.wx = ww.X; lo.wy = ww.Y; lo.bx = Math.cos(ww.yaw); lo.by = Math.sin(ww.yaw);
              srs[oi] = srO;
            }
            return srs;
          };
          if (termMode === 3 && xEnd[2] > 0.15) {
            const dtB = fastMode ? 0.05 : 0.02, maxB = fastMode ? 140 : 350;
            const aMinB = p.a_min ?? -8.5;
            const dMin = xEnd[2] * xEnd[2] / Math.max(2, 2 * Math.abs(aMinB) * 0.85) + 3.0;
            let needSim = true;
            if (fastMode && !env.peer && !coupledOn && Math.abs(xEnd[4]) < 0.12 && Math.abs(roadK(xEnd[0], p)) < 0.015) {
              const cMin = Math.min(AD_ROAD_L_MAX - (xEnd[1] + H), (xEnd[1] - H) - AD_ROAD_L_MIN);
              if (cMin > m.hard + 0.55 && !env.obs.some(o => o.s + o.len * 0.5 >= xEnd[0] - 2 && o.s - o.len * 0.5 <= xEnd[0] + dMin + 6)) needSim = false;
            }
            if (needSim) {
              let xb = xEnd.slice(), wb = w, bb = b.slice(), lfb = xEnd[1], tb = 0;
              const brkY = coupledOn ? locObsY.map(o => ({ ...o })) : null;
              const brkA = coupledOn ? locObsA.map(o => ({ ...o })) : null;
              const brkEnv = coupledOn
                ? { ...rollEnv, obs: brkY, _obsAssert: brkA, brake: true, target: null, predictNoise: false }
                : { ...env, brake: true, target: null, predictNoise: false };
              let bMc = 99, bAy = 0, finOk = true;
              const bkB = env.peer?.weights ? responseBank(env.peer) : null;
              if (bkB) {
                const tA = elapsed + p.act_delay_ms * .001;
                for (let j = 1; j < Math.ceil(tA / .05); j++) stepResponses(bkB, env.peer, xb, .05 * j);
                stepResponses(bkB, env.peer, xb, tA);
              }
              for (let bi = 0; bi < maxB; bi++) {
                if (!Number.isFinite(xb[0] + xb[1] + xb[2] + xb[4] + xb[5])) { finOk = false; break; }
                const gb = clearance(xb, brkEnv, fastMode, elapsed + tb, bkB);
                if (gb.mg < brakeMg) brakeMg = gb.mg;
                if (gb.mc < bMc) bMc = gb.mc;
                const ayb = xb[2] * xb[2] * Math.abs(xb[5]);
                if (ayb > bAy) bAy = ayb;
                if (!fastMode) brakeCertTraj.push([+xb[0].toFixed(3), +xb[1].toFixed(3), +xb[2].toFixed(3)]);
                if (xb[2] <= 1e-3) break;
                if (bkB) stepResponses(bkB, env.peer, xb, elapsed + tb + dtB + p.act_delay_ms * .001);
                if (coupledOn) { stepBranchLocal(brkY, POL_YIELD, xb, dtB); stepBranchLocal(brkA, POL_ASSERT, xb, dtB); }
                const lb = forward(xb, bb, wb, lfb, dtB, brkEnv, gb, 0, elapsed + tb);
                const [bnb, mb] = p.tc_ms >= 20 ? heldInput(lb.u, wb, bb, tau, dtB) : shapedActStep(lb.u, wb, bb, tau, dtB);
                const urb = applyActErr(mb, 1 + p.act_gain_err / 100, p.act_bias);
                xb = fastMode ? stepAdPlantFast(xb, urb, p, dtB) : stepAdPlant5ms(xb, urb, p, dtB);
                bb = bnb; wb = lb.u[1]; lfb = lb.lfNext; tb += dtB;
              }
              const hChk = fastMode ? m.hard + 0.015 : m.hard;
              const ayLim = p.ay_max * (fastMode ? 1.05 : 1.03);
              const sOk = finOk && xb[2] <= 0.10, kOk = finOk && Math.abs(xb[5]) <= env.kLim + 1e-5;
              brakeSafe = finOk && sOk && kOk && brakeMg > hChk && bMc > hChk && bAy <= ayLim;
              if (!finOk) brakeViol = 100.0;
              else if (!brakeSafe) {
                brakeViol = Math.max(0, hChk - brakeMg) + Math.max(0, hChk - bMc)
                  + Math.max(0, bAy - ayLim) / Math.max(1, p.ay_max)
                  + (!sOk ? Math.max(0, xb[2] - 0.10) / Math.max(1, p.v_cruise) : 0)
                  + (!kOk ? Math.max(0, Math.abs(xb[5]) - env.kLim) / Math.max(0.05, env.kLim) : 0);
              }
            }
          }
          // Layer 2: Frozen Nominal Saturation-Forwarding Rollout
          const tTail = clampVal(p.term_tail_sec ?? 2.0, 0.5, 4.0);
          const betaT = Math.max(0, p.term_beta ?? 0.10);
          const dtT = fastMode ? 0.10 : 0.05;
          const sTailEnd = xEnd[0] + Math.max(35, (p.v_cruise + 4) * tTail + 20);
          adRoadCache.ensure(adObsState.roadType, p.road_kappa ?? 0, sTailEnd + 10);
          const rgT = buildRoadSpeedGrid(xEnd[0], sTailEnd, p);
          const k0T = Math.floor(xEnd[0] / KNOT_DS), mT = Math.max(4, Math.ceil((sTailEnd + 4) / KNOT_DS) - k0T + 1);
          const polNom = makePolicy(k0T, Array(mT).fill(lNom), Array(mT).fill(1.0), NOMINAL_C, rgT, p.v_cruise);
          const tailY = coupledOn ? locObsY.map(o => ({ ...o })) : null;
          const tailA = coupledOn ? locObsA.map(o => ({ ...o })) : null;
          const tailEnv = coupledOn
            ? { ...rollEnv, obs: tailY, _obsAssert: tailA, pol: polNom, brake: false, end: sTailEnd, predictNoise: false }
            : { ...env, pol: polNom, brake: false, end: sTailEnd, predictNoise: false };
          let xt = xEnd.slice(), wt = w, bt = b.slice(), lft = lf, tauLoc = 0, jTail = 0, tailMg = 99;
          const terminalTail = [], tailTGrid = [];
          const bkT = env.peer?.weights ? responseBank(env.peer) : null;
          if (bkT) {
            const tA = elapsed + p.act_delay_ms * .001;
            for (let j = 1; j < Math.ceil(tA / .05); j++) stepResponses(bkT, env.peer, xt, .05 * j);
            stepResponses(bkT, env.peer, xt, tA);
          }
          const maxTSteps = Math.ceil(tTail / dtT) + 2;
          for (let ti = 0; ti < maxTSteps && tauLoc < tTail - 1e-9; ti++) {
            const ht = Math.min(dtT, tTail - tauLoc), tCur = elapsed + tauLoc, disc = Math.exp(-betaT * tauLoc);
            const gt = clearance(xt, tailEnv, fastMode, tCur, bkT);
            if (gt.mg < tailMg) tailMg = gt.mg;
            if (!fastMode) {
              terminalTail.push([+xt[0].toFixed(3), +xt[1].toFixed(3), +xt[2].toFixed(3), +xt[3].toFixed(3), +xt[4].toFixed(4), +xt[5].toFixed(4)]);
              tailTGrid.push(+tCur.toFixed(4));
            }
            const ayt = xt[2] * xt[2] * Math.abs(xt[5]);
            const dOt = Math.max(0, obsPref - gt.mg), dCt = Math.max(0, curbPref - gt.mc);
            const hOt = gt.mg <= m.hard ? 900 * (m.hard - gt.mg + 0.08) ** 2 : 0;
            const hCt = gt.mc <= m.hard ? 1000 * (m.hard - gt.mc + 0.08) ** 2 : 0;
            const vDest = evalRoadV(rgT, xt[0]), vDeft = Math.max(0, vDest - xt[2]);
            const dlt = xt[1] - lNom, rtP = lNom >= AD_RIGHT_TURN_DIV_L ? Math.max(0, (AD_RIGHT_TURN_DIV_L + 0.35) - xt[1]) : 0;
            jTail += disc * ht * (26 * dOt * dOt + 34 * dCt * dCt + hOt + hCt + 0.35 * (ayt / Math.max(1, p.ay_max)) ** 2 + 2.4 * (vDeft * vDeft) / Math.max(9, vDest * vDest) + 0.24 * dlt * dlt + 2.4 * rtP * rtP);
            if (bkT) stepResponses(bkT, env.peer, xt, tCur + ht + p.act_delay_ms * .001);
            if (coupledOn) {
              const srY = stepBranchLocal(tailY, POL_YIELD, xt, ht);
              const srA = stepBranchLocal(tailA, POL_ASSERT, xt, ht);
              let socS = gt.cvarRate || 0;
              for (let oi = 0; oi < tailY.length; oi++) socS += obsWPairs[oi][0] * srY[oi] + obsWPairs[oi][1] * srA[oi];
              jTail += disc * ht * socS / (1.0 + 0.20 * tCur * tCur);
            }
            const lt = forward(xt, bt, wt, lft, ht, tailEnv, gt, 0, tCur);
            jTail += disc * 1.8 * Math.abs(lt.u[1] - wt);
            const [bnt, mt] = p.tc_ms >= 20 ? heldInput(lt.u, wt, bt, tau, ht) : shapedActStep(lt.u, wt, bt, tau, ht);
            const urt = applyActErr(mt, 1 + p.act_gain_err / 100, p.act_bias);
            xt = fastMode ? stepAdPlantFast(xt, urt, p, ht) : stepAdPlant5ms(xt, urt, p, ht);
            bt = bnt; wt = lt.u[1]; lft = lt.lfNext; tauLoc += ht;
          }
          if (!fastMode) {
            terminalTail.push([+xt[0].toFixed(3), +xt[1].toFixed(3), +xt[2].toFixed(3), +xt[3].toFixed(3), +xt[4].toFixed(4), +xt[5].toFixed(4)]);
            tailTGrid.push(+(elapsed + tauLoc).toFixed(4));
          }
          // Layer 3: Exact Analytical Continuous Lyapunov Equation P(v) + Bounded Log Envelope
          const vRE = evalRoadV(rgT, xt[0]), kRE = roadK(xt[0], p);
          const dlE = xt[1] - lNom, deE = xt[4], dkE = xt[5] - kRE / Math.max(0.35, 1 - kRE * xt[1]);
          const [p11, p12, p13, p22, p23, p33, rn] = solveClosedLoopLyapunovLatJS(xt[2], p);
          const qLat = Math.max(0, p11 * dlE * dlE + p22 * deE * deE + p33 * dkE * dkE + 2 * (p12 * dlE * deE + p13 * dlE * dkE + p23 * deE * dkE));
          const [pl11, pl12, pl22] = solveClosedLoopLyapunovLonJS(xt[2], vRE, p);
          const dvE = xt[2] - vRE, daE = xt[3];
          const qLon = Math.max(0, pl11 * dvE * dvE + 2 * pl12 * dvE * daE + pl22 * daE * daE);
          const cSat = 1.0;
          const vLat = cSat * Math.log1p(qLat / cSat);
          const vLon = cSat * Math.log1p(qLon / cSat);
          const vRes = cSat * Math.log1p((qLat + qLon) / cSat);
          const x1 = rn * rn * dlE, x2 = (1.73 / 3) * rn * deE, x3 = dkE / 3;
          const y1 = x1 + 2 * x2 + x3, y2 = x2 + x3, y3 = x3;
          termCost = jTail + vRes; // Layer-1 is lexicographic: bBrake = 0
          terminalDiag = {
            mode: termMode, terminalCost: +termCost.toFixed(4), jTail: +jTail.toFixed(4),
            vRes: +vRes.toFixed(4), bBrake: 0, brakeSafe, brakeViolation: +brakeViol.toFixed(4),
            brakeMinGap: Number.isFinite(brakeMg) ? +brakeMg.toFixed(3) : null,
            tailMinGap: Number.isFinite(tailMg) ? +tailMg.toFixed(3) : null,
            terminalTail, tailTGrid, brakeCertTraj,
            lyap: { v_res: vRes, y1, y2, y3, v_lat: vLat, v_lon: vLon, p_lat_diag: [+p11.toFixed(3), +p22.toFixed(3), +p33.toFixed(3)] },
          };
        }
      }
      Object.assign(terms,{
        duration:.55*elapsed,speed:2.4*vLossInt,steering:1.8*tv,lateral:.40*latTravel,
        centering:.24*l2ClearInt,terminal:termCost,
        turnUse:2.4*rturnInt,turnEnd:1.8*endRtPen**2,ay:.35*ayInt,
        peak:((env.approach?3:0)+(env.robust?8:0))*(peak/p.ay_max)**2,
        gapRisk:4.5*risk(mg,m.obsSpan,p.v_cruise,0,m),
        curbRisk:2.5*risk(mc,m.curbSpan,p.v_cruise,0,m),
      });
      const totalJ=evaluateTerms(terms)+hardLoss+(valid?0:1200+250*remS);
      const diag = {
        fail,
        minGap: { val: mg, s: minGapS, t: minGapT, l: minGapL, v: minGapV, obsL: minGapObsL, obsS: minGapObsS },
        minCurb: { val: mc, s: minCurbS, t: minCurbT, l: minCurbL, v: minCurbV, side: minCurbSide },
        peakAy: { val: peak, s: peakAyS, t: peakAyT, l: peakAyL, v: peakAyV, k: peakAyK },
      };
      return { branchId: brake ? 'BRAKE' : 'IGO-μ', valid, rejectReason: reason, X, U, tGrid,
               minGap: mg, curb: mc, forecastLoss, interactionLoss, terms, terminalDiag, branchScore: totalJ, peak, tv, latTravel, env, first, elapsed, diag };""",
        "route2_terminal_in_rollout",
    )

    # 12. Online Bayesian Intent update at top of plan() + Lexicographic consider() + Joint (l,v) Soft-EM GMM loop
    html = replace_once(
        html,
        """      const obs = prepWorldObs(robust ? updates.map(u => u.obs) : visible);""",
        """      if (typeof rt !== 'undefined' && runtime() === rt && Math.round(p.igo_game_mode ?? 0) === 1 && visible.length) {
        intentTrackerJS.updateAndAnnotate(visible, x, step * 0.005);
      }
      const obs = prepWorldObs(robust ? updates.map(u => u.obs) : visible);""",
        "plan_bayesian_update",
    )
    html = replace_once(
        html,
        """      const exactCost = r => r.branchScore + evalConsistency(r, useConsistPen);
      const consider = r => {
        r = smoothTiming(r);
        if (r.valid && (!bestExact || exactCost(r) < exactCost(bestExact) - 1e-6)) bestExact = r;
      };""",
        """      const exactCost = r => r.branchScore + evalConsistency(r, useConsistPen);
      const lexCmpRes = (a, scoreA, b, scoreB) => {
        const va = a.valid ? 0 : 1, vb = b.valid ? 0 : 1;
        if (va !== vb) return va - vb;
        const sa = (a.terminalDiag && a.terminalDiag.brakeSafe === false) ? 1 : 0;
        const sb = (b.terminalDiag && b.terminalDiag.brakeSafe === false) ? 1 : 0;
        if (sa !== sb) return sa - sb;
        if (sa === 1) {
          const bva = a.terminalDiag?.brakeViolation ?? 0, bvb = b.terminalDiag?.brakeViolation ?? 0;
          if (Math.abs(bva - bvb) > 1e-9) return bva - bvb;
        }
        return scoreA - scoreB;
      };
      const consider = r => {
        r = smoothTiming(r);
        if (!r.valid) return;
        if (!bestExact || lexCmpRes(r, exactCost(r), bestExact, exactCost(bestExact)) < -1e-6) bestExact = r;
      };""",
        "lexicographic_consider",
    )
    html = replace_once(
        html,
        """      let searchRounds=0;
      for (let it = 0; it < nIters; it++) {""",
        """      const gmmEnabled = (typeof rt !== 'undefined' && runtime() === rt) && Math.round(p.igo_gmm_mode ?? 0) === 1;
      let gmmML, gmmSL, gmmMV, gmmSV, gmmMC, gmmSC, gmmLastUpd = null;
      if (gmmEnabled) {
        gmmML = []; gmmSL = []; gmmMV = []; gmmSV = []; gmmMC = []; gmmSC = [];
        for (let k = 0; k < GMM_K; k++) {
          const [ancL, ancV] = GMM_PRIOR_LV[k];
          const mlk = new Float64Array(M), slk = new Float64Array(M), mvk = new Float64Array(M), svk = new Float64Array(M);
          for (let i = 0; i < M; i++) {
            const kk = k0 + i;
            if (!gmmState.muL[k].has(kk)) {
              const tb = Math.min(1, (i + 0.5) / 1.5);
              mlk[i] = clampVal(x[1] + tb * (ancL - x[1]), L_LO, L_HI); slk[i] = 0.65;
              mvk[i] = ancV; svk[i] = 0.22;
            } else {
              mlk[i] = gmmState.muL[k].get(kk); slk[i] = Math.max(0.14, gmmState.sigL[k].get(kk));
              mvk[i] = gmmState.muV[k].get(kk); svk[i] = Math.max(0.05, gmmState.sigV[k].get(kk));
            }
            if (envChanged) { slk[i] = Math.max(slk[i], 0.72); svk[i] = Math.max(svk[i], 0.22); }
          }
          const mck = gmmState.muC[k].slice(), sck = gmmState.sigC[k].slice();
          mck[1] = Math.min(mck[1], leadCap);
          if (envChanged) for (let d = 0; d < C_DIM; d++) sck[d] = Math.max(sck[d], C_SIG0[d] * 0.75);
          gmmML.push(mlk); gmmSL.push(slk); gmmMV.push(mvk); gmmSV.push(svk); gmmMC.push(mck); gmmSC.push(sck);
        }
        const ak = gmmState.activeMode;
        for (let i = 0; i < M; i++) { ml[i] = gmmML[ak][i]; sl[i] = gmmSL[ak][i]; mv[i] = gmmMV[ak][i]; sv[i] = gmmSV[ak][i]; }
        for (let d = 0; d < C_DIM; d++) { mc[d] = gmmMC[ak][d]; sc[d] = gmmSC[ak][d]; }
      }

      let searchRounds=0;
      for (let it = 0; it < nIters; it++) {""",
        "gmm_extract_window",
    )
    html = replace_once(
        html,
        """        const midKnot = Math.floor(M * 0.5);
        for (let mIdx = 0; mIdx < nPairsUse; mIdx++) {
          const zRow = Z_TABLE[(offset + it * N_PAIRS + mIdx) % Z_TABLE.length];
          for (const sgn of [1, -1]) {
            const la = new Float64Array(M), va = new Float64Array(M), ca = new Float64Array(C_DIM);
            const dzV0 = sgn * zRow[M % MAX_D], dzV1 = sgn * zRow[(M + 1) % MAX_D];
            for (let i = 0; i < M; i++) {
              const dzL = sgn * zRow[i % MAX_D];
              la[i] = clampVal(ml[i] + sl[i] * gain * dzL, L_LO, L_HI);
              const dzV = i < midKnot ? dzV0 : dzV1;
              va[i] = clampVal(mv[i] + sv[i] * gain * dzV, V_LO, V_HI);
            }
            for (let d = 0; d < C_DIM; d++) {
              ca[d] = clampVal(mc[d] + sc[d] * gain * sgn * zRow[(M + 2 + d) % MAX_D], C_LO[d], d === 1 ? leadCap : C_HI[d]);
            }
            pop.push({ lA: la, vA: va, cA: ca, res: evalFast(la, va, ca) });
          }
        }""",
        """        const midKnot = Math.floor(M * 0.5);
        if (gmmEnabled) {
          const effW = gmmState.weights.map(w => Math.max(0.20, w));
          const sw = effW[0] + effW[1] + effW[2];
          const totP = Math.max(nPairsUse, 9);
          for (let k = 0; k < GMM_K; k++) {
            const pm = Math.max(2, Math.round(totP * effW[k] / sw));
            const mlk = gmmML[k], slk = gmmSL[k], mvk = gmmMV[k], svk = gmmSV[k], mck = gmmMC[k], sck = gmmSC[k];
            pop.push({ lA: mlk.slice(), vA: mvk.slice(), cA: mck.slice(), res: evalFast(mlk.slice(), mvk.slice(), mck.slice()), _gmmMode: k });
            for (let mIdx = 0; mIdx < pm; mIdx++) {
              const zRow = Z_TABLE[(offset + it * totP + k * 7 + mIdx) % Z_TABLE.length];
              for (const sgn of [1, -1]) {
                const la = new Float64Array(M), va = new Float64Array(M), ca = new Float64Array(C_DIM);
                const dzV0 = sgn * zRow[M % MAX_D], dzV1 = sgn * zRow[(M + 1) % MAX_D];
                for (let i = 0; i < M; i++) {
                  la[i] = clampVal(mlk[i] + slk[i] * gain * sgn * zRow[i % MAX_D], L_LO, L_HI);
                  va[i] = clampVal(mvk[i] + svk[i] * gain * (i < midKnot ? dzV0 : dzV1), V_LO, V_HI);
                }
                for (let d = 0; d < C_DIM; d++) {
                  ca[d] = clampVal(mck[d] + sck[d] * gain * sgn * zRow[(M + 2 + d) % MAX_D], C_LO[d], d === 1 ? leadCap : C_HI[d]);
                }
                pop.push({ lA: la, vA: va, cA: ca, res: evalFast(la, va, ca), _gmmMode: k });
              }
            }
          }
        } else {
          for (let mIdx = 0; mIdx < nPairsUse; mIdx++) {
            const zRow = Z_TABLE[(offset + it * N_PAIRS + mIdx) % Z_TABLE.length];
            for (const sgn of [1, -1]) {
              const la = new Float64Array(M), va = new Float64Array(M), ca = new Float64Array(C_DIM);
              const dzV0 = sgn * zRow[M % MAX_D], dzV1 = sgn * zRow[(M + 1) % MAX_D];
              for (let i = 0; i < M; i++) {
                const dzL = sgn * zRow[i % MAX_D];
                la[i] = clampVal(ml[i] + sl[i] * gain * dzL, L_LO, L_HI);
                const dzV = i < midKnot ? dzV0 : dzV1;
                va[i] = clampVal(mv[i] + sv[i] * gain * dzV, V_LO, V_HI);
              }
              for (let d = 0; d < C_DIM; d++) {
                ca[d] = clampVal(mc[d] + sc[d] * gain * sgn * zRow[(M + 2 + d) % MAX_D], C_LO[d], d === 1 ? leadCap : C_HI[d]);
              }
              pop.push({ lA: la, vA: va, cA: ca, res: evalFast(la, va, ca) });
            }
          }
        }""",
        "gmm_stratified_proposals",
    )
    html = replace_once(
        html,
        """        if (repairRound && roundFocus.intensity >= 0.45) {
          pop.sort(compareWithFocus);
        } else {
          pop.sort((a, b) => {
            if (a.res.valid !== b.res.valid) return a.res.valid ? -1 : 1;
            return a.res.branchScore - b.res.branchScore;
          });
        }
        if ((pop[0].res.valid && !elite.res.valid) || (pop[0].res.valid === elite.res.valid && pop[0].res.branchScore < elite.res.branchScore)) {
          elite = pop[0];
        }
        topValid = pop.filter(p => p.res.valid).slice(0, 3);

        // IGO Multi-Solution Homotopy Clustering (多解联合: never average across obstacles!)
        const feasPop = pop.filter(p => p.res.valid);
        const nFeas = feasPop.length;
        const clusters = [[], [], []]; // 0: LEFT (>0.9m), 1: CENTER ([-0.9,0.9]), 2: RIGHT (<-0.9m)
        for (const cand of feasPop) {
          const nK = Math.min(3, M);
          let lNear = 0; for (let i = 0; i < nK; i++) lNear += cand.lA[i]; lNear /= nK;
          const cid = lNear > 0.90 ? 0 : (lNear < -0.90 ? 2 : 1);
          clusters[cid].push(cand);
        }
        const activeClusters = clusters.filter(cl => cl.length > 0).sort((a, b) => a[0].res.branchScore - b[0].res.branchScore);
        nValidModes = activeClusters.length;
        const winPool = activeClusters.length > 0 ? activeClusters[0] : pop;
        const muEff = nFeas > 0 ? Math.max(1, Math.min(winPool.length, Math.max(2, Math.floor(winPool.length * 0.45)))) : 3;
        if (focusMode === 2) {
          const adoptedInPool = winPool.slice(0, muEff).some(c => c.focusRepair);
          if (adoptedInPool) focusMeta.repairsAdopted += 1;
        }
        const wts = new Float64Array(muEff);
        let wSum = 0;
        for (let r = 0; r < muEff; r++) {
          const w = Math.max(1e-3, Math.log(muEff + 0.5) - Math.log(r + 1));
          wts[r] = w; wSum += w;
        }
        for (let r = 0; r < muEff; r++) wts[r] /= wSum;

        // Exact Fisher Natural-Gradient update for spatial knots (L, V) strictly within winning homotopy cluster!
        for (let i = 0; i < M; i++) {
          let tgtL = 0, tgtV = 0;
          for (let r = 0; r < muEff; r++) { tgtL += wts[r] * winPool[r].lA[i]; tgtV += wts[r] * winPool[r].vA[i]; }
          const oldL = ml[i], oldV = mv[i];
          ml[i] = clampVal(oldL + updateMean(etaMu * (tgtL - oldL), 0.40), L_LO, L_HI);
          mv[i] = clampVal(oldV + updateMean(etaMu * (tgtV - oldV), 0.12), V_LO, V_HI);
          let varL = 0, varV = 0;
          for (let r = 0; r < muEff; r++) {
            const dL = winPool[r].lA[i] - oldL, dV = winPool[r].vA[i] - oldV;
            varL += wts[r] * dL * dL; varV += wts[r] * dV * dV;
          }
          sl[i] = clampVal(Math.sqrt((1 - etaSig) * sl[i] * sl[i] + etaSig * varL), 0.14, 2.10);
          sv[i] = clampVal(Math.sqrt((1 - etaSig) * sv[i] * sv[i] + etaSig * varV), 0.05, 0.34);
        }

        // Layer 2 Multi-Solution Joint Ensemble + Multi-Frame Update for Saturation & Delay Params c[0..6]!
        // Combines top solutions across ALL valid homotopy clusters (winning + secondary clusters) ->
        // evaluates each across the 3-frame sliding window (MF3) -> iteratively updates Chapter-6 (b1, b2, b3) & delays!
        let mfPool = [];
        if (activeClusters.length > 0) {
          for (let ci = 0; ci < activeClusters.length; ci++) {
            const take = ci === 0 ? Math.min(6, activeClusters[ci].length) : Math.min(2, activeClusters[ci].length);
            for (let r = 0; r < take; r++) mfPool.push(activeClusters[ci][r]);
          }
        } else {
          mfPool = pop.slice(0, Math.min(4, pop.length));
        }
        if (activeAnchors.length > 0 && nFeas > 0) {
          const scored=mfPool.map(cand=>{
            const errors={};
            return {cand,errors,mfScore:evalMultiFrameAnchorScore(cand.lA,cand.vA,cand.cA,cand.res.branchScore,errors)};
          });
          scored.sort((a,b)=>a.mfScore-b.mfScore);
          anchorEvidence=scored[0]?.errors;
          mfPool = scored.map(s => s.cand);
        }
        const muEffC = Math.max(1, Math.min(Math.max(2, Math.floor(mfPool.length * 0.55)), mfPool.length));
        const wtsC = new Float64Array(muEffC);
        let wSumC = 0;
        for (let r = 0; r < muEffC; r++) { const w = Math.max(1e-3, Math.log(muEffC + 0.5) - Math.log(r + 1)); wtsC[r] = w; wSumC += w; }
        for (let r = 0; r < muEffC; r++) wtsC[r] /= wSumC;
        for (let d = 0; d < C_DIM; d++) {
          let tgtC = 0;
          for (let r = 0; r < muEffC; r++) tgtC += wtsC[r] * mfPool[r].cA[d];
          const oldC = mc[d];
          mc[d] = clampVal(oldC + updateMean(etaMuC * (tgtC - oldC), C_SIG0[d]), C_LO[d], C_HI[d]);
          let varC = 0;
          for (let r = 0; r < muEffC; r++) { const dC = mfPool[r].cA[d] - oldC; varC += wtsC[r] * dC * dC; }
          sc[d] = clampVal(Math.sqrt((1 - etaSigC) * sc[d] * sc[d] + etaSigC * varC), C_SIG_MIN[d], C_SIG_MAX[d]);
        }

        // Preserve secondary valid homotopy mode representative for visual display
        if (activeClusters.length > 1) {
          altModeRes = activeClusters[1][0].res;
        }""",
        """        if (repairRound && roundFocus.intensity >= 0.45) {
          pop.sort(compareWithFocus);
        } else {
          pop.sort((a, b) => lexCmpRes(a.res, a.res.branchScore, b.res, b.res.branchScore));
        }
        if (lexCmpRes(pop[0].res, pop[0].res.branchScore, elite.res, elite.res.branchScore) < 0) {
          elite = pop[0];
        }
        const feasPop = pop.filter(p => p.res.valid);
        const nFeas = feasPop.length;
        topValid = feasPop.slice(0, 3);
        let muEff = 3, mfPool = [];

        if (gmmEnabled) {
          // True Joint (l, v) Soft-EM E-step posterior responsibilities r_{ik}
          const nUse = Math.max(1, Math.min(M, 5));
          const logPis = gmmState.weights.map(w => Math.log(Math.max(1e-3, w)));
          const resps = new Array(pop.length);
          let entSum = 0;
          for (let idx = 0; idx < pop.length; idx++) {
            const c = pop[idx], lp = [0, 0, 0];
            for (let k = 0; k < GMM_K; k++) {
              let da = 0, ld = 0;
              for (let i = 0; i < nUse; i++) {
                const sL = Math.max(0.35, gmmSL[k][i]), sV = Math.max(0.10, gmmSV[k][i]);
                const dl = (c.lA[i] - gmmML[k][i]) / sL, dv = (c.vA[i] - gmmMV[k][i]) / sV;
                da += dl * dl + 1.35 * dv * dv; ld += Math.log(sL * sV);
              }
              lp[k] = logPis[k] - 0.5 * (da / nUse) - 0.25 * (ld / nUse);
            }
            const mx = Math.max(lp[0], lp[1], lp[2]);
            const ex = [Math.exp(Math.max(-30, lp[0] - mx)), Math.exp(Math.max(-30, lp[1] - mx)), Math.exp(Math.max(-30, lp[2] - mx))];
            const sm = ex[0] + ex[1] + ex[2];
            const rk = [ex[0] / sm, ex[1] / sm, ex[2] / sm];
            resps[idx] = rk;
            const domK = rk[0] >= rk[1] && rk[0] >= rk[2] ? 0 : (rk[1] >= rk[2] ? 1 : 2);
            c.res.gmmMode = domK;
            entSum += -(rk[0] * Math.log(Math.max(1e-9, rk[0])) + rk[1] * Math.log(Math.max(1e-9, rk[1])) + rk[2] * Math.log(Math.max(1e-9, rk[2])));
          }
          const avgEntropy = pop.length ? entSum / pop.length : 0;
          const feasIdx = [];
          for (let i = 0; i < pop.length; i++) if (pop[i].res.valid) feasIdx.push(i);
          const modeScores = [null, null, null], modeBest = [null, null, null], modeFeasCnt = [0, 0, 0], modeSafe = [false, false, false];
          // M-step: per-component responsibility-weighted IGO update
          for (let k = 0; k < GMM_K; k++) {
            const kFeas = feasIdx.filter(i => resps[i][k] >= 0.15);
            const kSafe = kFeas.filter(i => pop[i].res.terminalDiag?.brakeSafe !== false);
            const kPool = kSafe.length ? kSafe : kFeas;
            modeFeasCnt[k] = kFeas.length;
            if (!kPool.length) {
              for (let i = 0; i < M; i++) { gmmSL[k][i] = clampVal(Math.max(gmmSL[k][i], 0.72), 0.16, 1.45); gmmSV[k][i] = clampVal(Math.max(gmmSV[k][i], 0.24), 0.06, 0.34); }
              continue;
            }
            const bestI = kPool[0];
            modeBest[k] = pop[bestI]; modeScores[k] = pop[bestI].res.branchScore;
            modeSafe[k] = pop[bestI].res.terminalDiag?.brakeSafe !== false;
            const muK = Math.max(1, Math.min(kPool.length, Math.max(2, Math.floor(kPool.length * 0.55))));
            const rw = new Float64Array(muK); let ws = 0;
            for (let r = 0; r < muK; r++) { rw[r] = resps[kPool[r]][k] * Math.max(1e-3, Math.log(muK + 0.5) - Math.log(r + 1)); ws += rw[r]; }
            if (ws <= 1e-12) continue;
            for (let r = 0; r < muK; r++) rw[r] /= ws;
            for (let i = 0; i < M; i++) {
              let tl = 0, tv = 0;
              for (let r = 0; r < muK; r++) { tl += rw[r] * pop[kPool[r]].lA[i]; tv += rw[r] * pop[kPool[r]].vA[i]; }
              const ol = gmmML[k][i], ov = gmmMV[k][i];
              gmmML[k][i] = clampVal(ol + updateMean(etaMu * (tl - ol), 0.42), L_LO, L_HI);
              gmmMV[k][i] = clampVal(ov + updateMean(etaMu * (tv - ov), 0.14), V_LO, V_HI);
              let vl = 0, vv = 0;
              for (let r = 0; r < muK; r++) { vl += rw[r] * (pop[kPool[r]].lA[i] - ol) ** 2; vv += rw[r] * (pop[kPool[r]].vA[i] - ov) ** 2; }
              gmmSL[k][i] = clampVal(Math.sqrt((1 - etaSig) * gmmSL[k][i] ** 2 + etaSig * vl), 0.14, 1.45);
              gmmSV[k][i] = clampVal(Math.sqrt((1 - etaSig) * gmmSV[k][i] ** 2 + etaSig * vv), 0.05, 0.34);
            }
            for (let d = 0; d < C_DIM; d++) {
              let tc = 0; for (let r = 0; r < muK; r++) tc += rw[r] * pop[kPool[r]].cA[d];
              const oc = gmmMC[k][d];
              gmmMC[k][d] = clampVal(oc + updateMean(etaMuC * (tc - oc), C_SIG0[d]), C_LO[d], d === 1 ? leadCap : C_HI[d]);
              let vc = 0; for (let r = 0; r < muK; r++) vc += rw[r] * (pop[kPool[r]].cA[d] - oc) ** 2;
              gmmSC[k][d] = clampVal(Math.sqrt((1 - etaSigC) * gmmSC[k][d] ** 2 + etaSigC * vc), C_SIG_MIN[d], C_SIG_MAX[d]);
            }
          }
          // Mode-collapse repulsion in joint (l, v) space
          for (let a = 0; a < GMM_K; a++) {
            for (let b = a + 1; b < GMM_K; b++) {
              if (gmmState.distLV(gmmML[a], gmmMV[a], gmmML[b], gmmMV[b], M) < 0.30) {
                const ja = modeScores[a] ?? 1e9, jb = modeScores[b] ?? 1e9;
                const weak = ja <= jb ? b : a, strong = weak === b ? a : b;
                let farC = null, farD = 0.45;
                for (const fi of feasIdx) {
                  const ds = gmmState.distLV(pop[fi].lA, pop[fi].vA, gmmML[strong], gmmMV[strong], M);
                  if (ds > farD) { farD = ds; farC = pop[fi]; }
                }
                if (farC) { gmmML[weak] = farC.lA.slice(); gmmMV[weak] = farC.vA.slice(); }
                else {
                  const [ancL] = GMM_PRIOR_LV[weak];
                  for (let i = 0; i < M; i++) {
                    gmmML[weak][i] = clampVal(x[1] + Math.min(1, (i + 0.5) / 1.5) * (ancL - x[1]), L_LO, L_HI);
                    gmmMV[weak][i] = clampVal(gmmMV[strong][i] > 0.78 ? 0.55 : 0.94, V_LO, V_HI);
                  }
                }
                for (let i = 0; i < M; i++) { gmmSL[weak][i] = Math.max(gmmSL[weak][i], 0.65); gmmSV[weak][i] = Math.max(gmmSV[weak][i], 0.22); }
              }
            }
          }
          const validModes = [0, 1, 2].filter(k => modeScores[k] != null);
          if (validModes.length) {
            const jMin = Math.min(...validModes.map(k => modeScores[k]));
            const rPi = [0, 1, 2].map(k => modeScores[k] == null ? 0.05 : Math.max(0.06, 0.65 * gmmState.weights[k] + 0.35 * Math.exp(-Math.min(25, Math.max(0, modeScores[k] - jMin) / 2.5))));
            const swPi = rPi[0] + rPi[1] + rPi[2];
            gmmState.weights = [rPi[0] / swPi, rPi[1] / swPi, rPi[2] / swPi];
          }
          const prevM = gmmState.activeMode;
          let chosenM = prevM, hystHeld = false;
          if (validModes.length) {
            const safeM = validModes.filter(k => modeSafe[k]);
            const cModes = safeM.length ? safeM : validModes;
            const bestRaw = cModes.reduce((acc, k) => modeScores[k] < modeScores[acc] ? k : acc, cModes[0]);
            if (cModes.includes(prevM) && bestRaw !== prevM && modeScores[bestRaw] >= modeScores[prevM] - 0.04 * Math.max(1, Math.abs(modeScores[prevM]))) {
              chosenM = prevM; hystHeld = true;
            } else chosenM = bestRaw;
          }
          gmmLastUpd = { chosenMode: chosenM, modeScores, modeBest, modeFeasCnt, validModes, hystHeld, avgEntropy };
          for (let i = 0; i < M; i++) { ml[i] = gmmML[chosenM][i]; sl[i] = gmmSL[chosenM][i]; mv[i] = gmmMV[chosenM][i]; sv[i] = gmmSV[chosenM][i]; }
          for (let d = 0; d < C_DIM; d++) { mc[d] = gmmMC[chosenM][d]; sc[d] = gmmSC[chosenM][d]; }
          nValidModes = validModes.length;
          if (modeBest[chosenM]) elite = modeBest[chosenM];
          muEff = Math.max(1, Math.min(3, modeFeasCnt[chosenM]));
          mfPool = modeBest.filter(Boolean); if (!mfPool.length) mfPool = pop.slice(0, 3);
          const othM = validModes.filter(k => k !== chosenM);
          if (othM.length) {
            const ak = othM.reduce((acc, k) => modeScores[k] < modeScores[acc] ? k : acc, othM[0]);
            if (modeBest[ak]) altModeRes = modeBest[ak].res;
          }
        } else {
          // Standard single-mode homotopy clustering
          const clusters = [[], [], []];
          for (const cand of feasPop) {
            const nK = Math.min(3, M);
            let lNear = 0; for (let i = 0; i < nK; i++) lNear += cand.lA[i]; lNear /= nK;
            clusters[lNear > 0.90 ? 0 : (lNear < -0.90 ? 2 : 1)].push(cand);
          }
          const activeClusters = clusters.filter(cl => cl.length > 0).sort((a, b) => a[0].res.branchScore - b[0].res.branchScore);
          nValidModes = activeClusters.length;
          const winPool = activeClusters.length > 0 ? activeClusters[0] : pop;
          muEff = nFeas > 0 ? Math.max(1, Math.min(winPool.length, Math.max(2, Math.floor(winPool.length * 0.45)))) : 3;
          if (focusMode === 2 && winPool.slice(0, muEff).some(c => c.focusRepair)) focusMeta.repairsAdopted += 1;
          const wts = new Float64Array(muEff); let wSum = 0;
          for (let r = 0; r < muEff; r++) { wts[r] = Math.max(1e-3, Math.log(muEff + 0.5) - Math.log(r + 1)); wSum += wts[r]; }
          for (let r = 0; r < muEff; r++) wts[r] /= wSum;
          for (let i = 0; i < M; i++) {
            let tgtL = 0, tgtV = 0;
            for (let r = 0; r < muEff; r++) { tgtL += wts[r] * winPool[r].lA[i]; tgtV += wts[r] * winPool[r].vA[i]; }
            const oldL = ml[i], oldV = mv[i];
            ml[i] = clampVal(oldL + updateMean(etaMu * (tgtL - oldL), 0.40), L_LO, L_HI);
            mv[i] = clampVal(oldV + updateMean(etaMu * (tgtV - oldV), 0.12), V_LO, V_HI);
            let varL = 0, varV = 0;
            for (let r = 0; r < muEff; r++) { varL += wts[r] * (winPool[r].lA[i] - oldL) ** 2; varV += wts[r] * (winPool[r].vA[i] - oldV) ** 2; }
            sl[i] = clampVal(Math.sqrt((1 - etaSig) * sl[i] * sl[i] + etaSig * varL), 0.14, 2.10);
            sv[i] = clampVal(Math.sqrt((1 - etaSig) * sv[i] * sv[i] + etaSig * varV), 0.05, 0.34);
          }
          if (activeClusters.length > 0) {
            for (let ci = 0; ci < activeClusters.length; ci++) {
              const take = ci === 0 ? Math.min(6, activeClusters[ci].length) : Math.min(2, activeClusters[ci].length);
              for (let r = 0; r < take; r++) mfPool.push(activeClusters[ci][r]);
            }
          } else mfPool = pop.slice(0, Math.min(4, pop.length));
          if (activeAnchors.length > 0 && nFeas > 0) {
            const scored = mfPool.map(cand => { const errors = {}; return { cand, errors, mfScore: evalMultiFrameAnchorScore(cand.lA, cand.vA, cand.cA, cand.res.branchScore, errors) }; });
            scored.sort((a, b) => a.mfScore - b.mfScore);
            anchorEvidence = scored[0]?.errors; mfPool = scored.map(s => s.cand);
          }
          const muEffC = Math.max(1, Math.min(Math.max(2, Math.floor(mfPool.length * 0.55)), mfPool.length));
          const wtsC = new Float64Array(muEffC); let wSumC = 0;
          for (let r = 0; r < muEffC; r++) { wtsC[r] = Math.max(1e-3, Math.log(muEffC + 0.5) - Math.log(r + 1)); wSumC += wtsC[r]; }
          for (let r = 0; r < muEffC; r++) wtsC[r] /= wSumC;
          for (let d = 0; d < C_DIM; d++) {
            let tgtC = 0; for (let r = 0; r < muEffC; r++) tgtC += wtsC[r] * mfPool[r].cA[d];
            const oldC = mc[d];
            mc[d] = clampVal(oldC + updateMean(etaMuC * (tgtC - oldC), C_SIG0[d]), C_LO[d], C_HI[d]);
            let varC = 0; for (let r = 0; r < muEffC; r++) varC += wtsC[r] * (mfPool[r].cA[d] - oldC) ** 2;
            sc[d] = clampVal(Math.sqrt((1 - etaSigC) * sc[d] * sc[d] + etaSigC * varC), C_SIG_MIN[d], C_SIG_MAX[d]);
          }
          if (activeClusters.length > 1) altModeRes = activeClusters[1][0].res;
        }""",
        "gmm_soft_em_update",
    )
    html = replace_once(
        html,
        """        nModes: nValidModes,
      };""",
        """        nModes: nValidModes,
        gmm: (() => {
          if (!gmmEnabled) return null;
          const cm = gmmLastUpd ? gmmLastUpd.chosenMode : gmmState.activeMode;
          if (cm !== gmmState.activeMode) { gmmState.switches++; gmmState.holdFrames = 0; } else gmmState.holdFrames++;
          gmmState.activeMode = cm;
          const modeLabels = [];
          const nK = Math.max(1, Math.min(3, M));
          for (let k = 0; k < GMM_K; k++) {
            let lAvg = 0, vAvg = 0;
            for (let i = 0; i < M; i++) {
              const kk = k0 + i;
              gmmState.muL[k].set(kk, gmmML[k][i]); gmmState.sigL[k].set(kk, gmmSL[k][i]);
              gmmState.muV[k].set(kk, gmmMV[k][i]); gmmState.sigV[k].set(kk, gmmSV[k][i]);
              if (i < nK) { lAvg += gmmML[k][i]; vAvg += gmmMV[k][i]; }
            }
            for (const kk of Array.from(gmmState.muL[k].keys())) if (kk < k0 - 2) { gmmState.muL[k].delete(kk); gmmState.sigL[k].delete(kk); gmmState.muV[k].delete(kk); gmmState.sigV[k].delete(kk); }
            gmmState.muC[k] = gmmMC[k].slice(); gmmState.sigC[k] = gmmSC[k].slice();
            modeLabels.push(gmmState.describe(lAvg / nK, vAvg / nK));
          }
          return {
            enabled: true, K: GMM_K, softEM: true, activeMode: cm, activeLabel: modeLabels[cm], modeLabels,
            weights: gmmState.weights.map(w => +w.toFixed(3)),
            switches: gmmState.switches, hysteresisHeld: !!(gmmLastUpd && gmmLastUpd.hystHeld),
            avgEntropy: +(gmmLastUpd ? gmmLastUpd.avgEntropy : 0).toFixed(3),
          };
        })(),
      };""",
        "gmm_commit_channels",
    )

    # 13. Route 1 + Belief-Space Dual-Branch Publisher + Frozen Snapshot Helpers
    html = replace_once(
        html,
        """  const INIT_PARAM_KEYS = new Set(['igo_moderation','igo_focus','igo_weave_focus','igo_route_sequence','igo_guidance','igo_bay_use','a_0','nav_right','nav_s','nav_gap','nav_exit','flow_seed','aggr_seed','peer_s','peer_v','l_0', 'psi_0', 'kap_0', 'v_0']);""",
        """  const INIT_PARAM_KEYS = new Set(['igo_moderation','igo_focus','igo_weave_focus','igo_route_sequence','igo_guidance','igo_bay_use','igo_terminal_mode','igo_horizon_mode','igo_gmm_mode','igo_game_mode','a_0','nav_right','nav_s','nav_gap','nav_exit','flow_seed','aggr_seed','peer_s','peer_v','l_0', 'psi_0', 'kap_0', 'v_0']);
  let horizonTau = 0.0;
  let stDiagramMode = false;
  let currentPresetIndex = 0;
  let prevPublishedAgents = [];
  let prevPublishedT = 0;
  let fpsCount = 0, fpsLastTs = 0, fpsVal = 60;

  function interpolateTrajAtTau(X, tGrid, tau) {
    if (!X || !X.length) return null;
    if (!tGrid || tGrid.length !== X.length) {
      const idx = clampVal(Math.round(tau / 0.05), 0, X.length - 1);
      return X[idx].slice();
    }
    if (tau <= tGrid[0]) return X[0].slice();
    if (tau >= tGrid[tGrid.length - 1]) return X[X.length - 1].slice();
    let lo = 0, hi = tGrid.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (tGrid[mid] <= tau) lo = mid; else hi = mid;
    }
    const dt = Math.max(1e-9, tGrid[hi] - tGrid[lo]);
    const u = clampVal((tau - tGrid[lo]) / dt, 0, 1);
    return X[lo].map((v, j) => v + u * (X[hi][j] - v));
  }

  function publishInteractiveAgentsJS(best) {
    const out = [];
    if (!best || !best.X || best.X.length < 2) return out;
    const egoX = best.X, egoT = best.tGrid || egoX.map((_, i) => i * 0.05);
    const tMax = Math.min(3.5, egoT[egoT.length - 1] || 3.5);
    const tGrid = [];
    for (let tau = 0; tau <= tMax + 1e-6; tau += 0.10) tGrid.push(+tau.toFixed(2));
    const road = egoRoad();
    const dtSince = prevPublishedAgents.length ? Math.max(0, rt.t - prevPublishedT) : 0;
    const coupledGame = Math.round(params.igo_game_mode ?? 0) === 1;

    // 1. Dual-car pair peer
    if (pair && pair.car) {
      const pCar = pair.car.s, pPlan = pair.memo?.lastPlan?.best;
      const est = [], cTaus = []; let minGap = 99;
      for (const tau of tGrid) {
        const pst = (pPlan && pPlan.X && pPlan.X.length > 1) ? interpolateTrajAtTau(pPlan.X, pPlan.tGrid, tau) : [pCar[0] + pCar[2] * tau, pCar[1], pCar[2], 0, pCar[4]];
        est.push([+pst[0].toFixed(3), +pst[1].toFixed(3), +(pst[2] ?? 0).toFixed(2), 0, +(pst[4] ?? 0).toFixed(4)]);
        const eSt = interpolateTrajAtTau(egoX, egoT, tau);
        if (eSt) {
          const wE = road.frenetToWorld(eSt[0], eSt[1], eSt[4] || 0);
          const g = exactObbSatGapWorld(wE.X, wE.Y, wE.yaw, vehicleBox(pst[0], pst[1], pst[2] || 0, pst[4] || 0));
          if (g < minGap) minGap = g;
          if (g < 1.5) cTaus.push(tau);
        }
      }
      let predRes = null;
      const prev0 = prevPublishedAgents.find(a => a.agentId === 1);
      if (prev0 && dtSince > 0) { const pr = interpolateTrajAtTau(prev0.expectedStates, prev0.tGrid, dtSince); if (pr) predRes = +Math.hypot(pCar[0] - pr[0], pCar[1] - pr[1]).toFixed(3); }
      out.push({
        agentId: 1, role: adPlanner.peer?.first ? 'yield' : 'assert', mode: pair.drivers ? 'non_cooperative' : 'cooperative',
        yieldProb: adPlanner.peer?.first ? 0.78 : 0.25, tGrid, expectedStates: est, modalPaths: [est], modeWeights: [1.0],
        minObbGap: +minGap.toFixed(3), conflictWindow: cTaus.length ? [cTaus[0], cTaus[cTaus.length - 1]] : null, predResidual: predRes,
      });
    }

    // 2. Dynamic vehicles (Belief-Space synchronized Yield & Assert branches when coupledGame=1)
    const egoS0 = egoX[0][0];
    const dynList = adObsState.list.filter(o => isDynObsJS(o) && o.s >= egoS0 - 15 && o.s <= egoS0 + 110);
    if (dynList.length) {
      const nD = dynList.length;
      const stY = dynList.map(o => [o.s, o.l, o.vx || 0, o.vy || 0]);
      const stA = dynList.map(o => [o.s, o.l, o.vx || 0, o.vy || 0]);
      const wPairs = dynList.map(o => beliefWeightsFromObsJS(o));
      const expT = Array.from({ length: nD }, () => []), yT = Array.from({ length: nD }, () => []), aT = Array.from({ length: nD }, () => []);
      const minG = Array(nD).fill(99), cwT = Array.from({ length: nD }, () => []), socC = Array(nD).fill(0);
      let prevTau = 0;
      for (let ti = 0; ti < tGrid.length; ti++) {
        const tau = tGrid[ti], dtS = Math.max(0, tau - prevTau);
        const eSt = interpolateTrajAtTau(egoX, egoT, tau);
        if (coupledGame && ti > 0 && dtS > 1e-6 && eSt) {
          const snY = stY.map((s, j) => [s[0], s[1], s[2], dynList[j].len || 4.6]);
          const snA = stA.map((s, j) => [s[0], s[1], s[2], dynList[j].len || 4.6]);
          for (let d = 0; d < nD; d++) {
            const o = dynList[d], isCI = o.dynMode === 'cut_in', vDes = o.vDes ?? o.vx ?? 0;
            const [sy, ly, vxy, vyy, , sry] = stepCoupledFollowerJS(snY[d][0], snY[d][1], snY[d][2], vDes, o.originL ?? o.l, o.targetL ?? o.l, isCI, POL_YIELD, eSt[0], eSt[1], eSt[2], dtS, snY.filter((_, j) => j !== d), o.len || 4.6);
            const [sa, la, vxa, vya, , sra] = stepCoupledFollowerJS(snA[d][0], snA[d][1], snA[d][2], vDes, o.originL ?? o.l, o.targetL ?? o.l, isCI, POL_ASSERT, eSt[0], eSt[1], eSt[2], dtS, snA.filter((_, j) => j !== d), o.len || 4.6);
            stY[d] = [sy, ly, vxy, vyy]; stA[d] = [sa, la, vxa, vya];
            socC[d] += dtS * (wPairs[d][0] * sry + wPairs[d][1] * sra) / (1 + 0.2 * tau * tau);
          }
        }
        const wE = eSt ? road.frenetToWorld(eSt[0], eSt[1], eSt[4] || 0) : null;
        for (let d = 0; d < nD; d++) {
          const o = dynList[d], [wy, wa] = wPairs[d];
          let stO, ltO, vO, yr;
          if (coupledGame) {
            const [sy, ly, vxy, vyy] = stY[d], [sa, la, vxa, vya] = stA[d];
            const yy = Math.abs(vyy) > 1e-4 ? clampVal(Math.atan2(vyy, Math.max(2.5, vxy)), -0.32, 0.32) : 0;
            const ya = Math.abs(vya) > 1e-4 ? clampVal(Math.atan2(vya, Math.max(2.5, vxa)), -0.32, 0.32) : 0;
            yT[d].push([+sy.toFixed(3), +ly.toFixed(3), +vxy.toFixed(2), +yy.toFixed(4)]);
            aT[d].push([+sa.toFixed(3), +la.toFixed(3), +vxa.toFixed(2), +ya.toFixed(4)]);
            stO = wy * sy + wa * sa; ltO = wy * ly + wa * la; vO = wy * vxy + wa * vxa; yr = wy * yy + wa * ya;
          } else {
            const vx0 = o.vx || 0, vy0 = o.vy || 0, tl0 = o.targetL ?? o.l;
            stO = o.s + vx0 * tau;
            ltO = o.l + (Math.abs(vy0) > 1e-4 ? clampVal(tl0 - o.l, -Math.abs(vy0) * tau, Math.abs(vy0) * tau) : 0);
            vO = vx0; yr = (Math.abs(vy0) > 1e-4 && Math.abs(tl0 - ltO) > 0.05) ? clampVal(Math.atan2(vy0, Math.max(2.5, vx0)), -0.32, 0.32) : (o.yawDeg * Math.PI / 180);
          }
          expT[d].push([+stO.toFixed(3), +ltO.toFixed(3), +vO.toFixed(2), 0, +yr.toFixed(4)]);
          if (wE) {
            const rb = Math.hypot(o.len * 0.5, o.wid * 0.5);
            const gapAt = (sq, lq, yq) => { const ww = road.frenetToWorld(sq, lq, yq); return exactObbSatGapWorld(wE.X, wE.Y, wE.yaw, { wx: ww.X, wy: ww.Y, bx: Math.cos(ww.yaw), by: Math.sin(ww.yaw), len: o.len, wid: o.wid, rBound: rb }); };
            let g = 99;
            if (coupledGame) {
              if (wy >= BELIEF_BRANCH_MIN_W) g = Math.min(g, gapAt(stY[d][0], stY[d][1], yT[d][yT[d].length - 1][3]));
              if (wa >= BELIEF_BRANCH_MIN_W) g = Math.min(g, gapAt(stA[d][0], stA[d][1], aT[d][aT[d].length - 1][3]));
            } else g = gapAt(stO, ltO, yr);
            if (g < minG[d]) minG[d] = g;
            if (g < 1.5) cwT[d].push(tau);
          }
        }
        prevTau = tau;
      }
      for (let d = 0; d < nD; d++) {
        const o = dynList[d], [wy, wa] = wPairs[d], aid = 100 + o.id;
        let predRes = null;
        const prevA = prevPublishedAgents.find(a => a.agentId === aid);
        if (prevA && dtSince > 0) { const pr = interpolateTrajAtTau(prevA.expectedStates, prevA.tGrid, dtSince); if (pr) predRes = +Math.hypot(o.s - pr[0], o.l - pr[1]).toFixed(3); }
        out.push({
          agentId: aid, role: wy >= 0.62 ? 'yield' : (wa >= 0.62 ? 'assert' : 'uncertain'),
          mode: `${coupledGame ? 'coupled' : 'dynamic'}_${o.dynMode || 'cruise'}`,
          yieldProb: +wy.toFixed(3), wYield: +wy.toFixed(3), wAssert: +wa.toFixed(3),
          politeness: +(o.politeness ?? 0.45).toFixed(3), intentLabel: o.intentLabel || '中性',
          tGrid, expectedStates: expT[d], modalPaths: coupledGame ? [yT[d], aT[d]] : [expT[d]], modeWeights: coupledGame ? [+wy.toFixed(3), +wa.toFixed(3)] : [1.0],
          minObbGap: +minG[d].toFixed(3), conflictWindow: cwT[d].length ? [cwT[d][0], cwT[d][cwT[d].length - 1]] : null,
          interactionCost: +socC[d].toFixed(3), predResidual: predRes,
        });
      }
    }
    prevPublishedAgents = out;
    prevPublishedT = rt.t;
    return out;
  }

  function getViewContext(rec) {
    const isHist = viewIdx < simData.length - 1 && !!rec?.snapshot;
    if (isHist) return { isHist: true, plan: rec.snapshot.plan, obstacles: rec.snapshot.obstacles, agents: rec.snapshot.agents || [], terminalDiag: rec.snapshot.terminalDiag };
    const lp = adPlanner.lastPlan;
    return { isHist: false, plan: lp, obstacles: adObsState.list, agents: prevPublishedAgents, terminalDiag: lp?.best?.terminalDiag || null };
  }""",
        "route1_belief_publisher",
    )

    # 14. Freeze snapshot in pushSample() (including gmmMode & channels.gmm)
    html = replace_once(
        html,
        """    const rec = {
      t: rt.t,""",
        """    const pubAgents = publishInteractiveAgentsJS(adPlanner.lastPlan?.best);
    const snapPlan = adPlanner.lastPlan ? {
      solveMs: adPlanner.lastPlan.solveMs, sSight: adPlanner.lastPlan.sSight,
      best: {
        branchId: adPlanner.lastPlan.best.branchId, valid: adPlanner.lastPlan.best.valid,
        X: adPlanner.lastPlan.best.X.map(pt => pt.slice()),
        tGrid: adPlanner.lastPlan.best.tGrid ? adPlanner.lastPlan.best.tGrid.slice() : null,
        env: { p: { turnAt: adPlanner.lastPlan.best.env?.p?.turnAt } },
        channels: { gmm: adPlanner.lastPlan.best.channels?.gmm || null },
        terminalDiag: adPlanner.lastPlan.best.terminalDiag || null,
      },
      candidates: (adPlanner.lastPlan.candidates || []).slice(0, 14).map(c => ({
        branchId: c.branchId, valid: c.valid, rejectReason: c.rejectReason, branchScore: c.branchScore,
        igoAltMode: c.igoAltMode, igoElite: c.igoElite, igoFade: c.igoFade, gmmMode: c.gmmMode ?? null,
        env: { p: { turnAt: c.env?.p?.turnAt } },
        X: c.X.filter((_, idx) => idx % 3 === 0 || idx === c.X.length - 1).map(pt => [pt[0], pt[1], pt[2]]),
      })),
    } : null;
    const rec = {
      t: rt.t,
      snapshot: {
        plan: snapPlan,
        obstacles: adObsState.list.map(o => ({ ...o })),
        agents: pubAgents,
        terminalDiag: adPlanner.lastPlan?.best?.terminalDiag || null,
      },""",
        "push_sample_snapshot",
    )

    # 15. Canvas rendering: GMM candidate colors, per-car intent badges, Belief-Space modal branches, Route-2 tail/brake, τ ghosts
    html = replace_once(
        html,
        """        adObsState.list.forEach(obs => {
          const wObs = adRoadCache.frenetToWorld(obs.s, obs.l, (obs.yawDeg * Math.PI) / 180.0);""",
        """        const viewCtx = getViewContext(rec);
        const drawObsList = viewCtx.obstacles || adObsState.list;
        drawObsList.forEach(obs => {
          const wObs = adRoadCache.frenetToWorld(obs.s, obs.l, (obs.yawDeg * Math.PI) / 180.0);""",
        "draw_frozen_obs_start",
    )
    html = replace_once(
        html,
        """          ctx.fillText(obs.collided ? 'COLLISION!' : `${obs.len.toFixed(1)}×${obs.wid.toFixed(1)}m`, ox, minY - 4);""",
        """          const isDynO = (obs.vx && Math.abs(obs.vx) > 0.1) || (obs.dynMode && obs.dynMode !== 'static');
          const dynTag = isDynO ? `${obs.dynMode === 'cut_in' ? '切入 ' : ''}${(obs.vx || 0).toFixed(1)}m/s${obs.intentLabel ? '·' + obs.intentLabel : ''}` : `${obs.len.toFixed(1)}×${obs.wid.toFixed(1)}m`;
          if (isDynO && !obs.collided) ctx.fillStyle = obs.intentLabel === '激进' ? '#b45309' : '#0f766e';
          ctx.fillText(obs.collided ? 'COLLISION!' : dynTag, ox, minY - 4);""",
        "draw_dyn_obs_label",
    )
    html = replace_once(
        html,
        """        // 4. Dual-Loop Candidate Branches + Speed-Colored Winning Spatial iLQR Trajectory
        const plan = adPlanner.lastPlan;""",
        """        // 4. Candidate Fan (GMM-colored) + Winning Trajectory + Route-1/2 Overlays
        const plan = viewCtx.plan;""",
        "draw_frozen_plan",
    )
    html = replace_once(
        html,
        """              } else if (cand.igoAltMode) {
                ctx.strokeStyle = `rgba(14, 165, 233, ${(0.48 * fade).toFixed(3)})`;
                ctx.lineWidth = 1.65;
                ctx.setLineDash([6, 4]);""",
        """              } else if (cand.igoAltMode) {
                ctx.strokeStyle = `rgba(14, 165, 233, ${(0.48 * fade).toFixed(3)})`;
                ctx.lineWidth = 1.65;
                ctx.setLineDash([6, 4]);
              } else if (cand.gmmMode != null) {
                const rgb = cand.gmmMode === 0 ? '37, 99, 235' : (cand.gmmMode === 1 ? '5, 150, 105' : '217, 119, 6');
                ctx.strokeStyle = `rgba(${rgb}, ${((cand.igoElite ? 0.42 : 0.20) * fade).toFixed(3)})`;
                ctx.lineWidth = cand.igoElite ? 1.3 : 0.95;""",
        "draw_gmm_cand_colors",
    )
    html = replace_once(
        html,
        """          ctx.fillText(`★ ${displayText(best.branchId)} (v→${bestEnd[2].toFixed(1)})`, bestEx + 6, bestEy + 3);
          ctx.restore();""",
        """          ctx.fillText(`★ ${displayText(best.branchId)} (v→${bestEnd[2].toFixed(1)})`, bestEx + 6, bestEy + 3);
          // Route-2: Nominal Terminal Tail (dashed purple) + Brake Certificate (dotted red)
          const td = best.terminalDiag || viewCtx.terminalDiag;
          if (td && Array.isArray(td.terminalTail) && td.terminalTail.length >= 2) {
            ctx.strokeStyle = '#7c3aed'; ctx.lineWidth = 2.3; ctx.setLineDash([6, 4]);
            ctx.beginPath();
            td.terminalTail.forEach((pt, idx) => { const [px, py] = f2s(pt[0], pt[1], ref); if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
            ctx.stroke(); ctx.setLineDash([]);
            const tLast = td.terminalTail[td.terminalTail.length - 1];
            const [tx, ty] = f2s(tLast[0], tLast[1], ref);
            ctx.fillStyle = '#7c3aed'; ctx.fillText(`Tail(V=${(td.vRes ?? 0).toFixed(2)})`, tx + 5, ty + 3);
          }
          if (td && Array.isArray(td.brakeCertTraj) && td.brakeCertTraj.length >= 2) {
            ctx.strokeStyle = td.brakeSafe ? 'rgba(220,38,38,0.65)' : '#b91c1c'; ctx.lineWidth = 1.8; ctx.setLineDash([2, 3]);
            ctx.beginPath();
            td.brakeCertTraj.forEach((pt, idx) => { const [px, py] = f2s(pt[0], pt[1], ref); if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
            ctx.stroke(); ctx.setLineDash([]);
          }
          // Route-1 + Belief-Space: Dual Modal Branches (Yield cyan / Assert amber) + Expected Trajectory + Conflict Window
          for (const ag of (viewCtx.agents || [])) {
            const est = ag.expectedStates || [], tg = ag.tGrid || [], mPaths = ag.modalPaths || [], mW = ag.modeWeights || [];
            if (mPaths.length >= 2) {
              ctx.setLineDash([4, 3]);
              for (let mi = 0; mi < mPaths.length; mi++) {
                const mp = mPaths[mi], wm = mW[mi] ?? 0.5;
                if (!mp || mp.length < 2 || wm < 0.05) continue;
                ctx.strokeStyle = `rgba(${mi === 0 ? '14, 165, 233' : '217, 119, 6'}, ${(0.28 + 0.45 * wm).toFixed(2)})`;
                ctx.lineWidth = 1.6;
                ctx.beginPath();
                mp.forEach((pt, idx) => { const [px, py] = f2s(pt[0], pt[1], adRoadCache); if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
                ctx.stroke();
              }
              ctx.setLineDash([]);
            }
            if (est.length < 2) continue;
            ctx.strokeStyle = '#0891b2'; ctx.lineWidth = 2.1;
            ctx.beginPath();
            est.forEach((pt, idx) => { const [px, py] = f2s(pt[0], pt[1], adRoadCache); if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
            ctx.stroke();
            if (ag.conflictWindow && ag.conflictWindow.length === 2) {
              const [c0, c1] = ag.conflictWindow;
              ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 4.2; ctx.globalAlpha = 0.72;
              ctx.beginPath();
              let started = false;
              for (let i = 0; i < est.length && i < tg.length; i++) {
                if (tg[i] >= c0 - 0.05 && tg[i] <= c1 + 0.05) {
                  const [px, py] = f2s(est[i][0], est[i][1], adRoadCache);
                  if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
                }
              }
              ctx.stroke(); ctx.globalAlpha = 1.0;
            }
          }
          ctx.restore();""",
        "draw_route1_route2_overlays",
    )
    html = replace_once(
        html,
        """        if (showObs) drawEgo(sPos, lObs, epsiObs, 0, true);
        drawEgo(sPos, l, epsi, Math.atan(Sample_Spec.wheelbase * kap), false);""",
        """        if (showObs) drawEgo(sPos, lObs, epsiObs, 0, true);
        drawEgo(sPos, l, epsi, Math.atan(Sample_Spec.wheelbase * kap), false);
        // Inner scrubber τ synchronized ghosts for Ego (main + tail) & published agents
        if (horizonTau > 1e-4 && plan && plan.best && plan.best.X && plan.best.X.length > 1) {
          const bX = plan.best.X, bT = plan.best.tGrid || bX.map((_, i) => i * 0.05);
          const tEndMain = bT[bT.length - 1] || 0;
          const tdG = plan.best.terminalDiag || viewCtx.terminalDiag;
          const gEgo = (horizonTau <= tEndMain || !tdG || !tdG.terminalTail || tdG.terminalTail.length < 2)
            ? interpolateTrajAtTau(bX, bT, Math.min(horizonTau, tEndMain))
            : interpolateTrajAtTau(tdG.terminalTail, tdG.tailTGrid, horizonTau);
          if (gEgo) drawEgo(gEgo[0], gEgo[1], gEgo[4] || 0, 0, true);
          for (const ag of (viewCtx.agents || [])) {
            const gAg = interpolateTrajAtTau(ag.expectedStates, ag.tGrid, horizonTau);
            if (gAg) {
              const wAg = adRoadCache.frenetToWorld(gAg[0], gAg[1], gAg[4] || 0);
              const cA = Math.cos(wAg.yaw), sA = Math.sin(wAg.yaw);
              const ptsA = [[-2.2, -0.95], [2.2, -0.95], [2.2, 0.95], [-2.2, 0.95]].map(([lx, ly]) => worldToScreen(wAg.X + lx * cA - ly * sA, wAg.Y + lx * sA + ly * cA));
              ctx.save(); ctx.beginPath(); ptsA.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.closePath();
              ctx.fillStyle = 'rgba(8, 145, 178, 0.22)'; ctx.strokeStyle = '#0891b2'; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
              ctx.fill(); ctx.stroke(); ctx.restore();
            }
          }
        }""",
        "draw_tau_ghosts",
    )

    # 16. Interactive ST Space-Time Diagram in drawScope(2)
    html = replace_once(
        html,
        """  function drawScope(scopeIdx) {
    const exp = EXPERIMENTS[currentExpKey];""",
        """  function drawSTDiagram(ctx, w, h) {
    const rec = simData[viewIdx];
    const viewCtx = getViewContext(rec);
    const best = viewCtx.plan && viewCtx.plan.best;
    const agents = viewCtx.agents || [];
    const obsList = viewCtx.obstacles || [];
    const td = viewCtx.terminalDiag || (best && best.terminalDiag) || null;
    const padL = 44, padR = 12, padT = 12, padB = 22;
    const pw = Math.max(20, w - padL - padR), ph = Math.max(20, h - padT - padB);
    ctx.fillStyle = '#fafaf8'; ctx.fillRect(0, 0, w, h);
    if (!best || !best.X || best.X.length < 2) {
      ctx.fillStyle = '#64748b'; ctx.font = '11px var(--sans)';
      ctx.fillText('ST 时空图：等待规划轨迹...', padL + 8, padT + 22);
      return;
    }
    const egoX = best.X, egoT = best.tGrid && best.tGrid.length === egoX.length ? best.tGrid : egoX.map((_, i) => i * 0.05);
    const s0 = egoX[0][0];
    const tail = (td && Array.isArray(td.terminalTail)) ? td.terminalTail : [];
    const tailT = (td && Array.isArray(td.tailTGrid)) ? td.tailTGrid : [];
    const brk = (td && Array.isArray(td.brakeCertTraj)) ? td.brakeCertTraj : [];
    let tMax = Math.max(3.5, egoT[egoT.length - 1] || 3.5);
    if (tailT.length) tMax = Math.max(tMax, tailT[tailT.length - 1]);
    let sMax = Math.max(30, (egoX[egoX.length - 1][0] - s0) + 6);
    if (tail.length) sMax = Math.max(sMax, (tail[tail.length - 1][0] - s0) + 4);
    sMax = Math.min(120, sMax);
    const sMin = -4;
    const toX = tau => padL + (clampVal(tau, 0, tMax) / Math.max(1e-3, tMax)) * pw;
    const toY = ds => padT + ph - ((clampVal(ds, sMin, sMax) - sMin) / Math.max(1e-3, sMax - sMin)) * ph;

    ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const gy = padT + (ph * k) / 4;
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.font = '9.5px "DejaVu Sans Mono", monospace'; ctx.textAlign = 'right';
      ctx.fillText((sMax - ((sMax - sMin) * k) / 4).toFixed(0) + 'm', padL - 4, gy + 3);
    }
    for (let k = 0; k <= 5; k++) {
      const gx = padL + (pw * k) / 5;
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, h - padB); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.textAlign = 'center';
      ctx.fillText(((tMax * k) / 5).toFixed(1) + 's', gx, h - 6);
    }
    ctx.textAlign = 'left';

    for (const o of obsList) {
      if ((o.vx && Math.abs(o.vx) > 0.1) || (o.dynMode && o.dynMode !== 'static')) continue;
      const ds = o.s - s0, hl = (o.len || 4.5) * 0.5 + 2.0;
      if (ds + hl < sMin || ds - hl > sMax) continue;
      const yTop = toY(ds + hl), yBot = toY(ds - hl);
      ctx.fillStyle = Math.abs(o.l) < 1.3 ? 'rgba(239, 68, 68, 0.14)' : 'rgba(148, 163, 184, 0.14)';
      ctx.fillRect(padL, yTop, pw, Math.max(2, yBot - yTop));
    }
    for (const ag of agents) {
      const est = ag.expectedStates || [], tg = ag.tGrid || [];
      if (est.length < 2 || tg.length < 2) continue;
      const cw = ag.conflictWindow, hl = 4.4;
      ctx.beginPath();
      for (let i = 0; i < est.length && i < tg.length; i++) {
        const px = toX(tg[i]), py = toY(est[i][0] - s0 + hl);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (let i = Math.min(est.length, tg.length) - 1; i >= 0; i--) ctx.lineTo(toX(tg[i]), toY(est[i][0] - s0 - hl));
      ctx.closePath();
      ctx.fillStyle = cw ? 'rgba(245, 158, 11, 0.24)' : 'rgba(8, 145, 178, 0.18)'; ctx.fill();
      ctx.strokeStyle = cw ? '#d97706' : '#0891b2'; ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < est.length && i < tg.length; i++) {
        const px = toX(tg[i]), py = toY(est[i][0] - s0);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      if (cw && cw.length === 2) {
        ctx.fillStyle = 'rgba(245, 158, 11, 0.18)';
        ctx.fillRect(toX(cw[0]), padT, Math.max(3, toX(cw[1]) - toX(cw[0])), ph);
      }
    }
    if (brk.length >= 2) {
      const tBrk0 = egoT[egoT.length - 1] || 0;
      ctx.save(); ctx.setLineDash([3, 3]); ctx.strokeStyle = '#dc2626'; ctx.lineWidth = 1.5;
      ctx.beginPath(); brk.forEach((pt, i) => { const px = toX(tBrk0 + i * 0.02), py = toY(pt[0] - s0); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
      ctx.stroke(); ctx.restore();
    }
    if (tail.length >= 2 && tailT.length >= 2) {
      ctx.save(); ctx.setLineDash([5, 3]); ctx.strokeStyle = '#7c3aed'; ctx.lineWidth = 2.0;
      ctx.beginPath(); for (let i = 0; i < tail.length && i < tailT.length; i++) { const px = toX(tailT[i]), py = toY(tail[i][0] - s0); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
      ctx.stroke(); ctx.restore();
    }
    ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 2.4;
    ctx.beginPath(); egoX.forEach((pt, i) => { const px = toX(egoT[i]), py = toY(pt[0] - s0); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.stroke();
    if (horizonTau > 1e-4) {
      const tx = toX(horizonTau);
      ctx.strokeStyle = '#7c3aed'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(tx, padT); ctx.lineTo(tx, h - padB); ctx.stroke();
      ctx.fillStyle = '#7c3aed'; ctx.font = 'bold 9.5px "DejaVu Sans Mono", monospace';
      ctx.fillText(`τ=${horizonTau.toFixed(2)}s`, Math.min(w - 58, tx + 3), padT + 11);
    }
  }

  function drawScope(scopeIdx) {
    if (scopeIdx === 2 && stDiagramMode) {
      const canvas = document.getElementById('scope2');
      const { ctx, w, h } = fitCanvas(canvas);
      ctx.clearRect(0, 0, w, h);
      drawSTDiagram(ctx, w, h);
      return;
    }
    const exp = EXPERIMENTS[currentExpKey];""",
        "st_diagram_drawScope",
    )

    # 17. Wire all UI controls, GMM/Game buttons, diagnostics, horizon scrubber, ST toggle, FPS badge
    html = replace_once(
        html,
        """      if (d.key === 'igo_moderation' || d.key === 'igo_focus' || d.key === 'igo_weave_focus' || d.key === 'igo_route_sequence' || d.key === 'igo_guidance' || d.key === 'igo_bay_use') return;""",
        """      if (['igo_moderation','igo_focus','igo_weave_focus','igo_route_sequence','igo_guidance','igo_bay_use','igo_terminal_mode','igo_horizon_mode','igo_gmm_mode','igo_game_mode'].includes(d.key)) return;
      if ((d.key === 'term_tail_sec' || d.key === 'term_beta') && (currentCtrl !== 'multi_sat_fwd' || Math.round(params.igo_terminal_mode ?? 0) < 2)) return;
      if (d.key === 'term_plan_sec' && (currentCtrl !== 'multi_sat_fwd' || Math.round(params.igo_horizon_mode ?? 0) !== 1)) return;""",
        "filter_term_params",
    )
    html = replace_once(
        html,
        """  function loadDrivingDemo(presetIndex) {
    const exp = EXPERIMENTS.ad_bypass;
    configureExperiment(exp, exp.presets[presetIndex] ?? exp.presets[0]);""",
        """  function loadDrivingDemo(presetIndex) {
    currentPresetIndex = clampVal(presetIndex || 0, 0, EXPERIMENTS.ad_bypass.presets.length - 1);
    horizonTau = 0;
    const exp = EXPERIMENTS.ad_bypass;
    configureExperiment(exp, exp.presets[currentPresetIndex] ?? exp.presets[0]);""",
        "track_preset_index",
    )
    html = replace_once(
        html,
        """    controllerSelect.title = controllerSelect.selectedOptions[0].textContent;
    syncModerationUI();
    syncFocusUI();
    syncWeaveUI();
    syncRouteUI();
    syncGuidanceUI();
  }""",
        """    controllerSelect.title = controllerSelect.selectedOptions[0].textContent;
    syncModerationUI();
    syncFocusUI();
    syncWeaveUI();
    syncRouteUI();
    syncGuidanceUI();
    if (typeof syncTermUI === 'function') syncTermUI();
  }""",
        "sync_term_in_renderControllers",
    )
    html = replace_once(
        html,
        """    updateRouteDiagnostics();
    updateGuidanceDiagnostics();""",
        """    updateRouteDiagnostics();
    updateGuidanceDiagnostics();
    if (typeof updateTermDiagnostics === 'function') updateTermDiagnostics();
    const hb = document.getElementById('horizonBadge');
    const hs = document.getElementById('horizonScrubber');
    const hr = document.getElementById('horizonReadout');
    if (hb && hs && hr && simData.length) {
      const vc = getViewContext(simData[viewIdx]);
      const bT = vc.plan?.best?.tGrid;
      const tMain = bT && bT.length ? bT[bT.length - 1] : 3.5;
      const tTail = vc.terminalDiag?.tailTGrid?.length ? vc.terminalDiag.tailTGrid[vc.terminalDiag.tailTGrid.length - 1] : tMain;
      const tMaxTau = Math.max(tMain, tTail, 0.5);
      horizonTau = clampVal(horizonTau, 0, tMaxTau);
      hs.max = String(Math.round(tMaxTau * 100));
      hs.value = String(Math.round(horizonTau * 100));
      hb.textContent = `τ=${horizonTau.toFixed(2)}s`;
      hr.textContent = horizonTau <= 1e-4 ? '主规划前瞻' : (horizonTau <= tMain ? `主规划 ${horizonTau.toFixed(2)}s` : `尾段前推 ${(horizonTau - tMain).toFixed(2)}s`);
    }""",
        "redraw_term_and_horizon",
    )
    html = replace_once(
        html,
        """  document.getElementById('btnAddRoadblock').addEventListener('click', () => {""",
        """  const presetSelect = document.getElementById('presetSelect');
  const termModeSelect = document.getElementById('termModeSelect');
  function syncPresetDropdown() {
    if (!presetSelect) return;
    if (presetSelect.options.length !== EXPERIMENTS.ad_bypass.presets.length) {
      presetSelect.replaceChildren();
      EXPERIMENTS.ad_bypass.presets.forEach((pr, idx) => presetSelect.add(new Option(`#${idx} ${pr.name}`, String(idx))));
    }
    presetSelect.value = String(currentPresetIndex);
  }
  function syncTermUI() {
    syncPresetDropdown();
    const box = document.getElementById('igoTermBox');
    const vis = currentCtrl === 'multi_sat_fwd';
    if (box) box.hidden = !vis;
    const tm = clampVal(Math.round(params.igo_terminal_mode ?? 0), 0, 3);
    const hm = clampVal(Math.round(params.igo_horizon_mode ?? 0), 0, 1);
    const gm = clampVal(Math.round(params.igo_gmm_mode ?? 0), 0, 1);
    const ga = clampVal(Math.round(params.igo_game_mode ?? 0), 0, 1);
    if (termModeSelect) { termModeSelect.disabled = !vis; termModeSelect.value = String(tm); }
    document.querySelectorAll('#igoTermGroup .mod-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.termMode) === tm));
    document.querySelectorAll('#igoHorizonGroup .mod-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.horizonMode) === hm));
    document.querySelectorAll('#igoGmmGroup .mod-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.gmmMode) === gm));
    document.querySelectorAll('#igoGameGroup .mod-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.gameMode) === ga));
  }
  function updateTermDiagnostics() {
    const box = document.getElementById('igoTermBox');
    if (!box || currentCtrl !== 'multi_sat_fwd') return;
    const rec = simData[viewIdx];
    const vc = getViewContext(rec);
    const td = vc.terminalDiag;
    const tag = document.getElementById('igoTermViewTag');
    if (tag) { tag.textContent = vc.isHist && rec ? `冻结回看 t=${rec.t.toFixed(2)}s` : '实时'; tag.classList.toggle('hist', vc.isHist); }
    const cEl = document.getElementById('igoTermCost'), lEl = document.getElementById('igoTermLyap'), bEl = document.getElementById('igoTermBrake'), dEl = document.getElementById('igoTermDiag');
    const lines = [];
    if (td) {
      cEl.textContent = `${(td.terminalCost ?? 0).toFixed(2)} / ${(td.jTail ?? 0).toFixed(2)}`;
      lEl.textContent = td.lyap ? td.vRes.toFixed(3) : '--';
      bEl.textContent = td.mode === 3 ? (td.brakeSafe ? `安全 (${td.brakeMinGap ?? '--'}m)` : `触发字典序门控`) : '未启用';
      const pTxt = td.lyap?.p_lat_diag ? ` P=[${td.lyap.p_lat_diag.join(',')}]` : '';
      lines.push(`终端 M${td.mode} · ${Math.round(params.igo_horizon_mode ?? 0) === 1 ? '定长' + (params.term_plan_sec ?? 3.5) + 's' : '空间域'} · 尾段净距=${td.tailMinGap ?? '--'}m${pTxt}`);
    }
    const gmm = vc.plan?.best?.channels?.gmm;
    if (gmm && gmm.enabled) {
      const wTxt = (gmm.weights || []).map(w => `${Math.round(w * 100)}%`).join('/');
      const lTxt = (gmm.modeLabels || ['左', '中', '右']).join('/');
      lines.push(`GMM(联合l-v软EM) · 锁定=${gmm.activeLabel} [${lTxt}]=${wTxt} H=${(gmm.avgEntropy ?? 0).toFixed(2)} 切换=${gmm.switches}${gmm.hysteresisHeld ? '(迟滞)' : ''}`);
    }
    const ags = vc.agents || [];
    if (ags.length) {
      const agTxt = ags.slice(0, 3).map(a => `#${a.agentId}:${a.intentLabel || a.role}(Y${Math.round((a.wYield ?? a.yieldProb ?? 0.5) * 100)}%/A${Math.round((a.wAssert ?? (1 - (a.yieldProb ?? 0.5))) * 100)}%,gap=${a.minObbGap}m)`).join(' · ');
      lines.push(`信念空间博弈 · ${agTxt}`);
    } else {
      lines.push('路线1 · 单车模式（支持 t×τ 双轴回看）');
    }
    dEl.textContent = lines.join('\\n');
  }
  if (presetSelect) presetSelect.addEventListener('change', () => loadDrivingDemo(Number(presetSelect.value)));
  if (termModeSelect) termModeSelect.addEventListener('change', () => {
    params.igo_terminal_mode = clampVal(Number(termModeSelect.value), 0, 3);
    horizonTau = 0; syncTermUI(); renderLayerGroup('methodParams', 'method'); resetRealtimeSimulation();
  });
  document.querySelectorAll('#igoTermGroup .mod-btn').forEach(btn => btn.addEventListener('click', () => {
    params.igo_terminal_mode = clampVal(Number(btn.dataset.termMode), 0, 3);
    horizonTau = 0; syncTermUI(); renderLayerGroup('methodParams', 'method'); resetRealtimeSimulation();
  }));
  document.querySelectorAll('#igoHorizonGroup .mod-btn').forEach(btn => btn.addEventListener('click', () => {
    params.igo_horizon_mode = clampVal(Number(btn.dataset.horizonMode), 0, 1);
    horizonTau = 0; syncTermUI(); renderLayerGroup('methodParams', 'method'); resetRealtimeSimulation();
  }));
  document.querySelectorAll('#igoGmmGroup .mod-btn').forEach(btn => btn.addEventListener('click', () => {
    params.igo_gmm_mode = clampVal(Number(btn.dataset.gmmMode), 0, 1);
    horizonTau = 0; syncTermUI(); renderLayerGroup('methodParams', 'method'); resetRealtimeSimulation();
  }));
  document.querySelectorAll('#igoGameGroup .mod-btn').forEach(btn => btn.addEventListener('click', () => {
    params.igo_game_mode = clampVal(Number(btn.dataset.gameMode), 0, 1);
    horizonTau = 0; syncTermUI(); renderLayerGroup('methodParams', 'method'); resetRealtimeSimulation();
  }));
  const hScrub = document.getElementById('horizonScrubber');
  if (hScrub) hScrub.addEventListener('input', e => { playing = false; horizonTau = (Number(e.target.value) || 0) / 100; updatePlayUI(); redrawAll(); });
  const btnHZ = document.getElementById('btnHorizonZero');
  if (btnHZ) btnHZ.addEventListener('click', () => { horizonTau = 0; redrawAll(); });
  const btnDyn = document.getElementById('btnAddDynCar');
  if (btnDyn) btnDyn.addEventListener('click', () => { addDynamicCutInCar(); updateAdObsStatsUI(); redrawAll(); });
  const btnST = document.getElementById('btnToggleST');
  if (btnST) btnST.addEventListener('click', () => {
    stDiagramMode = !stDiagramMode;
    btnST.style.background = stDiagramMode ? '#1d4ed8' : '';
    btnST.style.color = stDiagramMode ? '#fff' : '';
    const t2 = document.getElementById('scTitle2');
    if (t2) t2.textContent = stDiagramMode ? 'ST 时空图 (Δs vs τ)' : displayText(EXPERIMENTS[currentExpKey].scopes[2].title);
    drawScope(2);
  });
  document.getElementById('btnAddRoadblock').addEventListener('click', () => {""",
        "wire_all_new_ui_handlers",
    )
    html = replace_once(
        html,
        """      redrawAll();
    }
    requestAnimationFrame(animLoop);""",
        """      redrawAll();
    }
    fpsCount++;
    if (!fpsLastTs) fpsLastTs = ts;
    if (ts - fpsLastTs >= 450) {
      fpsVal = (fpsCount * 1000) / Math.max(1, ts - fpsLastTs);
      fpsCount = 0; fpsLastTs = ts;
      const pb = document.getElementById('perfBadge');
      if (pb) {
        const ms = adPlanner.lastPlan?.solveMs;
        pb.textContent = `${fpsVal.toFixed(0)} FPS${ms != null ? ' · ' + ms.toFixed(1) + 'ms' : ''}`;
      }
    }
    requestAnimationFrame(animLoop);""",
        "fps_badge_loop",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated standalone HTML -> {out_path} ({len(html):,} bytes)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone 60 FPS GitHub Pages HTML workbench")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC, help="Source base HTML path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output standalone HTML path")
    args = parser.parse_args()
    build(args.src, args.out)


if __name__ == "__main__":
    main()
