#!/usr/bin/env python3
"""Build standalone single-file `自动驾驶避障试验台_优化版.html` from the original HTML demo.

Embeds all Route 1 (dual-axis t x tau scrubber, published interactive trajectories,
conflict windows, ST space-time diagram), Route 2 (4-mode terminal rollout, adaptive
nominal lane, two-tier braking gate, forwarding-coordinate residual Lyapunov, fixed-time
horizon), and Phase 3 (multi-dynamic vehicles, cut-in/convoy presets #33/#34, residual
closed-loop feedback) natively in zero-dependency browser JS at 60 FPS.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC_HTML = ROOT / "自动驾驶避障试验台.html"
OUT_HTML = ROOT / "自动驾驶避障试验台_优化版.html"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] Expected exactly 1 match, found {cnt}")
    return text.replace(old, new, 1)


def build() -> None:
    html = SRC_HTML.read_text(encoding="utf-8")

    # 1. Title & topbar quick switchers (工况, 终端, live FPS badge)
    html = replace_once(
        html,
        "<title>自动驾驶避障试验台 · 讽刺版</title>",
        "<title>自动驾驶避障试验台 · 优化版（路线1交互发布+ST图 · 路线2三层终端前推）</title>",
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

    <label class="controller-picker" title="快捷切换全部 35 个测试工况（含 #33/#34 动态多车场景）">
      <span>工况</span>
      <select id="presetSelect" aria-label="快捷工况" style="max-width:146px;"></select>
    </label>

    <label class="controller-picker" title="一键切换路线2终端前推与代价模式（仅 IGO-SF 生效）">
      <span>终端</span>
      <select id="termModeSelect" aria-label="终端评估模式" style="max-width:110px;">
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
          <button class="obs-btn primary" id="btnAddDynCar" title="投放一台 6.5m/s 动态切入车，触发动态预测、交互发布与 ST 时空图">🚗 切入车</button>
          <button class="obs-btn" id="btnAddRandObs">+ 随机障</button>
          <button class="obs-btn" id="btnClearObs">清空</button>
        </div>""",
        "dyn_car_btn",
    )

    # 3. Sidebar Route-1 + Route-2 control & diagnostics box (#igoTermBox)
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
            <span data-term>终端前推与交互发布（路线1+2）</span>
            <span class="mod-hdr-tags">
              <span class="mod-scope">仅 Ego · IGO-SF</span>
              <span id="igoTermViewTag" class="mod-view-tag">实时</span>
            </span>
          </div>
          <div class="mod-seg" id="igoTermGroup" role="group" aria-label="终端前推与代价模式">
            <button type="button" class="mod-btn active" data-term-mode="0" title="原版终端项 0.58·l²，零额外开销">0 原版</button>
            <button type="button" class="mod-btn" data-term-mode="1" title="手工二次型终端代价 Qf（消融对照）">1 二次型Qf</button>
            <button type="button" class="mod-btn" data-term-mode="2" title="Layer 2 自适应冻结标称前推 + Layer 3 前推坐标残余 Lyapunov">2 前推+Lyap</button>
            <button type="button" class="mod-btn" data-term-mode="3" title="完整三层：Layer 1 双层刹车不变性门控 + Layer 2 标称前推 + Layer 3 残余 Lyapunov">3 完整三层</button>
          </div>
          <div class="mod-seg" id="igoHorizonGroup" role="group" aria-label="规划时域对齐" style="margin-top:4px;">
            <button type="button" class="mod-btn active" data-horizon-mode="0" title="原版按视距空间域规划 + 终端尾段">空间域+尾段</button>
            <button type="button" class="mod-btn" data-horizon-mode="1" title="固定主规划时长 T_plan(3.5s) + 尾段 T_tail(2.0s)，速度无关">定长时域+尾段</button>
          </div>
          <div class="mod-stats">
            <div class="mod-stat">终端代价 / 尾段<b id="igoTermCost">--</b></div>
            <div class="mod-stat">残余 Lyap V_res<b id="igoTermLyap">--</b></div>
            <div class="mod-stat">刹车不变性认证<b id="igoTermBrake">--</b></div>
          </div>
          <div id="igoTermDiag" class="mod-diag" title="展示路线2终端前推/Lyapunov分项与路线1交互他车发布状态（角色、最小OBB间隙、冲突时间窗、预测残差）">等待 IGO-SF 终端与交互轨迹发布诊断</div>
          <div class="mod-note">紫虚线=标称前推尾段(Layer 2)，红点线=刹车不变性认证(Layer 1)，青实线/琥珀高亮=发布他车轨迹与冲突窗(路线1)。拖动右侧 τ 滑块可逐帧同步推演。</div>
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

    # 5. PARAMS_DEF: add Route 2 terminal & horizon params
    html = replace_once(
        html,
        """        { layer: 'method', key: 'igo_bay_use', label: '虚线区临时占用', code: '0禁用/1有条件允许', min: 0, max: 1, step: 1, val: 0 },""",
        """        { layer: 'method', key: 'igo_bay_use', label: '虚线区临时占用', code: '0禁用/1有条件允许', min: 0, max: 1, step: 1, val: 0 },
        { layer: 'method', key: 'igo_terminal_mode', label: '终端前推与代价模式', code: '0原版/1Qf/2前推/3三层', min: 0, max: 3, step: 1, val: 0 },
        { layer: 'method', key: 'igo_horizon_mode', label: '规划时域对齐模式', code: '0空间域/1定长时域', min: 0, max: 1, step: 1, val: 0 },
        { layer: 'method', key: 'term_plan_sec', label: '定长主规划时长', code: 'T_plan s', min: 2.0, max: 6.0, step: 0.25, val: 3.5 },
        { layer: 'method', key: 'term_tail_sec', label: '终端标称前推时长', code: 'T_tail s', min: 0.5, max: 4.0, step: 0.25, val: 2.0 },
        { layer: 'method', key: 'term_beta', label: '终端尾段折扣率', code: 'β_tail', min: 0.0, max: 0.40, step: 0.02, val: 0.10 },""",
        "params_def_term",
    )

    # 6. Presets #33 & #34 (multi-dynamic cut-in & slow convoy)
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
  for(const pr of bypassPresets) { pr.p.s_0??=0; pr.p.a_0??=0; }
  for(const pr of bypassPresets.slice(15, 33)) Object.assign(pr.p,{nav_gap:160,nav_exit:pr.obsMode==='local_second'?2:1});""",
        "presets_33_34",
    )

    # 7. Dynamic obstacles support in addAdObstacle, initAdObstaclesForMode, updateAdObstaclesPerStep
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
        """  function addAdObstacle(s, l, yawDeg, len, wid, kind = 'custom', vx = 0, targetL = null, dynMode = 'static') {
    const lClamped = Math.max(AD_ROAD_L_MIN + 0.15, Math.min(AD_ROAD_L_MAX - 0.15, l));
    adObsState.list.push({
      id: adObsState.nextId++, noiseIndex: adObsState.noiseIndex++, s, l: lClamped,
      yawDeg: Math.max(-85, Math.min(85, yawDeg)), len: Math.max(0.8, Math.min(10.0, len)), wid: Math.max(0.6, Math.min(3.2, wid)),
      kind, vx: Number(vx) || 0, vy: 0, vDes: Number(vx) || 0,
      targetL: targetL == null ? lClamped : targetL, dynMode: dynMode || 'static',
      passed: false, collided: false,
    });
    adPlanner.dirty = true;
  }
  function addDynamicCutInCar() {
    const sPos = rt.s[0], lEgo = rt.s[1];
    const fromL = lEgo < 1.2 ? 2.45 : 0.0;
    const toL = fromL > 1.2 ? 0.0 : 2.45;
    addAdObstacle(sPos + 24.0, fromL, 0, 4.5, 1.90, 'car', 6.5, toL, 'cut_in');
  }""",
        "add_dyn_obs",
    )
    html = replace_once(
        html,
        """    } else if (adObsState.mode === 'sudden') {
      if (!preserveAutoFlag) adObsState.autoSpawn = true;""",
        """    } else if (adObsState.mode === 'dyn_cutin') {
      if (!preserveAutoFlag) adObsState.autoSpawn = false;
      addAdObstacle(22.0, 2.45, 0, 4.5, 1.90, 'car', 6.5, 0.0, 'cut_in');
      addAdObstacle(48.0, 0.0, 0, 4.6, 1.95, 'car', 8.0, 0.0, 'cruise');
      addAdObstacle(72.0, 2.45, 0, 4.8, 1.95, 'car', 6.0, 0.0, 'cut_in');
    } else if (adObsState.mode === 'dyn_convoy') {
      if (!preserveAutoFlag) adObsState.autoSpawn = false;
      addAdObstacle(22.0, 0.0, 0, 5.8, 2.00, 'truck', 4.5, 0.0, 'slow_truck');
      addAdObstacle(42.0, 2.45, 0, 5.6, 2.00, 'truck', 5.5, 2.45, 'slow_truck');
      addAdObstacle(64.0, 0.0, 0, 4.6, 1.90, 'car', 5.8, 0.0, 'cruise');
      addAdObstacle(86.0, 2.45, 0, 5.8, 2.00, 'truck', 4.8, 0.0, 'cut_in');
    } else if (adObsState.mode === 'sudden') {
      if (!preserveAutoFlag) adObsState.autoSpawn = true;""",
        "init_dyn_modes",
    )
    html = replace_once(
        html,
        """  function updateAdObstaclesPerStep(trueState) {
    const [sPos, lPos, , , epsiPos] = trueState;""",
        """  function advanceDynamicObstacles(sEgo, dt = 0.005) {
    const list = adObsState.list;
    for (let i = 0; i < list.length; i++) {
      const o = list[i];
      const vDes = o.vDes ?? o.vx ?? 0;
      if ((o.dynMode || 'static') === 'static' && Math.abs(vDes) <= 1e-4) continue;
      let vx = o.vx ?? vDes;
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

    # 8. Moving-obstacle time-indexed propagation inside makeMultiSat clearance()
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
        """      for (let o of env.obs) {
        const ovx = o.vx || 0, ovy = o.vy || 0;
        if (elapsed > 1e-6 && (Math.abs(ovx) > 1e-4 || Math.abs(ovy) > 1e-4)) {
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
        "moving_obs_clearance",
    )

    # 9. Guard forward() pass==='left' when entrySpeed missing (same fix as Python golden suite!)
    html = replace_once(
        html,
        """        } else if (env.pass==='left' && !pol.gates) {""",
        """        } else if (env.pass==='left' && !pol.gates && env.entrySpeed != null) {""",
        "guard_entrySpeed",
    )

    # 10. Fixed-time horizon + Route-2 3-layer terminal evaluation inside makeMultiSat rollout()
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
        brakeSafe: true, brakeMinGap: +mg.toFixed(3), tailMinGap: +mg.toFixed(3),
        terminalTail: [], tailTGrid: [], brakeCertTraj: [], lyap: null,
      };
      if (termMode >= 1 && !brake) {
        const NOMINAL_C = [0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25];
        let lNom = env.pass === 'right' && p.turnAt ? -2.45 : (env.pass === 'left' ? 2.45 : 0.0);
        if (!env.pass && !(env.peer && env.peer.straight) && xEnd[1] > 1.25) {
          let lBlk = false, cBlk = false;
          for (const o of env.obs) {
            if (o.s >= xEnd[0] - 2 && o.s <= xEnd[0] + 22 && o.l > 1.15) lBlk = true;
            if (o.s >= xEnd[0] - 2 && o.s <= xEnd[0] + 26 && Math.abs(o.l) < 1.35) cBlk = true;
          }
          if (!lBlk && (cBlk || xEnd[1] > 1.85)) lNom = 2.45;
        }
        if (termMode === 1) {
          const vRoad = evalRoadV(env.pol.rg, xEnd[0]);
          const kr = roadK(xEnd[0], p);
          const dl = xEnd[1] - lNom, dk = xEnd[5] - kr / Math.max(0.35, 1 - kr * xEnd[1]);
          const vDef = Math.max(0, vRoad - xEnd[2]) / Math.max(3, vRoad);
          termCost = Math.max(0.05, endClear) * 0.85 * dl * dl + 6.0 * xEnd[4] ** 2 + 120 * dk * dk + 1.20 * vDef * vDef + 0.08 * xEnd[3] ** 2;
          terminalDiag = { ...terminalDiag, mode: 1, terminalCost: +termCost.toFixed(4) };
        } else {
          // Layer 1 (Mode 3): Two-Tier Braking-Invariant Gate
          let bBrake = 0, brakeSafe = true, brakeMg = 99, brakeCertTraj = [];
          if (termMode === 3 && xEnd[2] > 0.15) {
            const dtB = fastMode ? 0.05 : 0.02;
            const maxB = fastMode ? 140 : 350;
            const aMinB = p.a_min ?? -8.5, jBrkB = Math.max(1, p.j_brk ?? 12);
            const dMin = xEnd[2] * xEnd[2] / Math.max(2, 2 * Math.abs(aMinB) * 0.85) + 3.0;
            let needSim = true;
            if (fastMode && !env.peer && Math.abs(xEnd[4]) < 0.08 && Math.abs(roadK(xEnd[0], p)) < 0.008) {
              const cMin = Math.min(AD_ROAD_L_MAX - (xEnd[1] + H), (xEnd[1] - H) - AD_ROAD_L_MIN);
              if (cMin > m.hard + 0.45 && !env.obs.some(o => o.s + o.len * 0.5 >= xEnd[0] - 2 && o.s - o.len * 0.5 <= xEnd[0] + dMin + 5)) needSim = false;
            }
            if (needSim) {
              let xb = xEnd.slice(), wb = w, bb = b.slice(), lfb = xEnd[1], tb = 0;
              const brkEnv = { ...env, brake: true, target: null, predictNoise: false };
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
                const lb = forward(xb, bb, wb, lfb, dtB, brkEnv, gb, 0, elapsed + tb);
                const [bnb, mb] = p.tc_ms >= 20 ? heldInput(lb.u, wb, bb, tau, dtB) : shapedActStep(lb.u, wb, bb, tau, dtB);
                const urb = applyActErr(mb, 1 + p.act_gain_err / 100, p.act_bias);
                xb = fastMode ? stepAdPlantFast(xb, urb, p, dtB) : stepAdPlant5ms(xb, urb, p, dtB);
                bb = bnb; wb = lb.u[1]; lfb = lb.lfNext; tb += dtB;
              }
              const hChk = fastMode ? m.hard + 0.015 : m.hard;
              const ayS = p.ay_max * (fastMode ? 1.02 : 1.005), ayH = p.ay_max * 1.08;
              const sOk = finOk && xb[2] <= 0.10, kOk = finOk && Math.abs(xb[5]) <= env.kLim + 1e-5;
              brakeSafe = finOk && sOk && kOk && brakeMg > hChk && bMc > hChk && bAy <= ayH;
              if (!finOk) bBrake = 5000;
              else if (brakeSafe) {
                const gs = Math.max(0, hChk + 0.20 - brakeMg), cs = Math.max(0, hChk + 0.16 - bMc), as = Math.max(0, bAy - ayS);
                bBrake = 18 * gs * gs + 20 * cs * cs + 6 * as * as;
              } else {
                const gv = Math.max(0, hChk - brakeMg), cv = Math.max(0, hChk - bMc), av = Math.max(0, bAy - ayH), vv = !sOk ? Math.max(0, xb[2] - 0.10) : 0;
                bBrake = 450 + (gv > 0 ? 1800 * (gv + 0.08) ** 2 : 0) + (cv > 0 ? 1800 * (cv + 0.08) ** 2 : 0) + 120 * av * av + 80 * vv * vv;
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
          const tailEnv = { ...env, pol: polNom, brake: false, end: sTailEnd, predictNoise: false };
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
          // Layer 3: Forwarding-Coordinate Log-Quadratic Residual Lyapunov
          const vRE = evalRoadV(rgT, xt[0]), kRE = roadK(xt[0], p);
          const dlE = xt[1] - lNom, dkE = xt[5] - kRE / Math.max(0.35, 1 - kRE * xt[1]);
          const rn = 0.85, x1 = rn * rn * dlE, x2 = (1.73 / 3) * rn * xt[4], x3 = dkE / 3;
          const y1 = x1 + 2 * x2 + x3, y2 = x2 + x3, y3 = x3;
          const vLat = 0.60 * Math.log1p(200 * y1 * y1) + 0.45 * Math.log1p(120 * y2 * y2) + 22.5 * y3 * y3;
          const vdE = Math.max(0, vRE - xt[2]) / Math.max(3, vRE);
          const vLon = 0.60 * vdE * vdE + 0.04 * xt[3] * xt[3];
          const vRes = vLat + vLon;
          termCost = jTail + vRes + bBrake;
          terminalDiag = {
            mode: termMode, terminalCost: +termCost.toFixed(4), jTail: +jTail.toFixed(4),
            vRes: +vRes.toFixed(4), bBrake: +bBrake.toFixed(4), brakeSafe,
            brakeMinGap: Number.isFinite(brakeMg) ? +brakeMg.toFixed(3) : null,
            tailMinGap: Number.isFinite(tailMg) ? +tailMg.toFixed(3) : null,
            terminalTail, tailTGrid, brakeCertTraj,
            lyap: { v_res: vRes, y1, y2, y3, v_lat: vLat, v_lon: vLon },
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

    # 11. Route 1: Published interactive agents + frozen PlanSnapshot per sample + dual scrubber + ST diagram
    html = replace_once(
        html,
        """  const INIT_PARAM_KEYS = new Set(['igo_moderation','igo_focus','igo_weave_focus','igo_route_sequence','igo_guidance','igo_bay_use','a_0','nav_right','nav_s','nav_gap','nav_exit','flow_seed','aggr_seed','peer_s','peer_v','l_0', 'psi_0', 'kap_0', 'v_0']);""",
        """  const INIT_PARAM_KEYS = new Set(['igo_moderation','igo_focus','igo_weave_focus','igo_route_sequence','igo_guidance','igo_bay_use','igo_terminal_mode','igo_horizon_mode','a_0','nav_right','nav_s','nav_gap','nav_exit','flow_seed','aggr_seed','peer_s','peer_v','l_0', 'psi_0', 'kap_0', 'v_0']);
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
    const tMax = Math.min(6.0, egoT[egoT.length - 1] || 3.5);
    const tGrid = [];
    for (let tau = 0; tau <= tMax + 1e-6; tau += 0.10) tGrid.push(+tau.toFixed(2));
    const road = egoRoad();
    const dtSince = prevPublishedAgents.length ? Math.max(0, rt.t - prevPublishedT) : 0;

    // 1. Dual-car pair peer
    if (pair && pair.car) {
      const pCar = pair.car.s;
      const pPlan = pair.memo?.lastPlan?.best;
      const est = [];
      let minGap = 99;
      const cTaus = [];
      for (const tau of tGrid) {
        let pst;
        if (pPlan && pPlan.X && pPlan.X.length > 1) {
          pst = interpolateTrajAtTau(pPlan.X, pPlan.tGrid, tau);
        } else {
          pst = [pCar[0] + pCar[2] * tau, pCar[1], pCar[2], 0, pCar[4]];
        }
        est.push([+pst[0].toFixed(3), +pst[1].toFixed(3), +(pst[2] ?? 0).toFixed(2), 0, +(pst[4] ?? 0).toFixed(4)]);
        const eSt = interpolateTrajAtTau(egoX, egoT, tau);
        if (eSt) {
          const wE = road.frenetToWorld(eSt[0], eSt[1], eSt[4] || 0);
          const g = exactObbSatGapWorld(wE.X, wE.Y, wE.yaw, vehicleBox(pst[0], pst[1], pst[2] || 0, pst[4] || 0));
          if (g < minGap) minGap = g;
          if (g < 1.2) cTaus.push(tau);
        }
      }
      let predRes = null;
      const prev0 = prevPublishedAgents.find(a => a.agentId === 1);
      if (prev0 && dtSince > 0) {
        const pr = interpolateTrajAtTau(prev0.expectedStates, prev0.tGrid, dtSince);
        if (pr) predRes = +Math.hypot(pCar[0] - pr[0], pCar[1] - pr[1]).toFixed(3);
      }
      out.push({
        agentId: 1, role: adPlanner.peer?.first ? 'yield' : 'assert', mode: pair.drivers ? 'non_cooperative' : 'cooperative',
        yieldProb: adPlanner.peer?.first ? 0.78 : 0.25, tGrid, expectedStates: est,
        minObbGap: +minGap.toFixed(3), conflictWindow: cTaus.length ? [cTaus[0], cTaus[cTaus.length - 1]] : null,
        predResidual: predRes,
      });
    }

    // 2. Dynamic moving obstacle vehicles
    const egoS0 = egoX[0][0];
    for (const o of adObsState.list) {
      const vx = o.vx || 0, vy = o.vy || 0, dm = o.dynMode || 'static';
      if (Math.abs(vx) <= 1e-3 && Math.abs(vy) <= 1e-3 && dm === 'static') continue;
      if (o.s < egoS0 - 15 || o.s > egoS0 + 110) continue;
      const aid = 100 + o.id;
      const est = [];
      let minGap = 99;
      const cTaus = [];
      for (const tau of tGrid) {
        const stO = o.s + vx * tau;
        let ltO = o.l;
        const tlO = o.targetL ?? ltO;
        if (Math.abs(vy) > 1e-4) ltO = o.l + clampVal(tlO - o.l, -Math.abs(vy) * tau, Math.abs(vy) * tau);
        const yawRel = (Math.abs(vy) > 1e-4 && Math.abs(tlO - ltO) > 0.05) ? clampVal(Math.atan2(vy, Math.max(2.5, vx)), -0.32, 0.32) : (o.yawDeg * Math.PI / 180);
        est.push([+stO.toFixed(3), +ltO.toFixed(3), +vx.toFixed(2), 0, +yawRel.toFixed(4)]);
        const eSt = interpolateTrajAtTau(egoX, egoT, tau);
        if (eSt) {
          const wE = road.frenetToWorld(eSt[0], eSt[1], eSt[4] || 0);
          const wO = road.frenetToWorld(stO, ltO, yawRel);
          const g = exactObbSatGapWorld(wE.X, wE.Y, wE.yaw, { wx: wO.X, wy: wO.Y, bx: Math.cos(wO.yaw), by: Math.sin(wO.yaw), len: o.len, wid: o.wid, rBound: Math.hypot(o.len * 0.5, o.wid * 0.5) });
          if (g < minGap) minGap = g;
          if (g < 1.2) cTaus.push(tau);
        }
      }
      let predRes = null;
      const prevA = prevPublishedAgents.find(a => a.agentId === aid);
      if (prevA && dtSince > 0) {
        const pr = interpolateTrajAtTau(prevA.expectedStates, prevA.tGrid, dtSince);
        if (pr) predRes = +Math.hypot(o.s - pr[0], o.l - pr[1]).toFixed(3);
      }
      out.push({
        agentId: aid, role: dm === 'cut_in' ? 'assert' : 'yield', mode: `dynamic_${dm}`,
        yieldProb: dm === 'cut_in' ? 0.15 : 0.70, tGrid, expectedStates: est,
        minObbGap: +minGap.toFixed(3), conflictWindow: cTaus.length ? [cTaus[0], cTaus[cTaus.length - 1]] : null,
        predResidual: predRes,
      });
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
        "route1_helpers",
    )

    # 12. Freeze snapshot in pushSample()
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
        terminalDiag: adPlanner.lastPlan.best.terminalDiag || null,
      },
      candidates: (adPlanner.lastPlan.candidates || []).slice(0, 12).map(c => ({
        branchId: c.branchId, valid: c.valid, rejectReason: c.rejectReason, branchScore: c.branchScore,
        igoAltMode: c.igoAltMode, igoElite: c.igoElite, igoFade: c.igoFade,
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

    # 13. Use frozen viewCtx in drawStage + draw Route-2 terminalTail & brakeCertTraj + Route-1 interactiveAgents + synced τ ghosts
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
        """          const dynTag = (obs.vx && Math.abs(obs.vx) > 0.1) ? `${obs.dynMode === 'cut_in' ? '切入 ' : ''}${obs.vx.toFixed(1)}m/s` : `${obs.len.toFixed(1)}×${obs.wid.toFixed(1)}m`;
          ctx.fillText(obs.collided ? 'COLLISION!' : dynTag, ox, minY - 4);""",
        "draw_dyn_obs_label",
    )
    html = replace_once(
        html,
        """        // 4. Dual-Loop Candidate Branches + Speed-Colored Winning Spatial iLQR Trajectory
        const plan = adPlanner.lastPlan;""",
        """        // 4. Dual-Loop Candidate Branches + Speed-Colored Winning Trajectory + Route-1/2 Overlays
        const plan = viewCtx.plan;""",
        "draw_frozen_plan",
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
          // Route-1: Published interactive agent trajectories + amber conflict windows
          for (const ag of (viewCtx.agents || [])) {
            const est = ag.expectedStates || [], tg = ag.tGrid || [];
            if (est.length < 2) continue;
            ctx.strokeStyle = '#0891b2'; ctx.lineWidth = 2.0; ctx.setLineDash([]);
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
          let gEgo = null;
          if (horizonTau <= tEndMain || !tdG || !tdG.terminalTail || tdG.terminalTail.length < 2) {
            gEgo = interpolateTrajAtTau(bX, bT, Math.min(horizonTau, tEndMain));
          } else {
            gEgo = interpolateTrajAtTau(tdG.terminalTail, tdG.tailTGrid, horizonTau);
          }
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

    # 14. Interactive ST Space-Time Diagram in drawScope(2)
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

    # 15. Wire sidebar param filters, topbar dropdowns, term box UI, horizon scrubber, ST toggle, dyn car button, FPS counter
    html = replace_once(
        html,
        """      if (d.key === 'igo_moderation' || d.key === 'igo_focus' || d.key === 'igo_weave_focus' || d.key === 'igo_route_sequence' || d.key === 'igo_guidance' || d.key === 'igo_bay_use') return;""",
        """      if (['igo_moderation','igo_focus','igo_weave_focus','igo_route_sequence','igo_guidance','igo_bay_use','igo_terminal_mode','igo_horizon_mode'].includes(d.key)) return;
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
      hr.textContent = horizonTau <= 1e-4 ? '主规划前瞻' : (horizonTau <= tMain ? `主规划 ${(horizonTau).toFixed(2)}s` : `尾段前推 ${(horizonTau - tMain).toFixed(2)}s`);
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
    if (termModeSelect) { termModeSelect.disabled = !vis; termModeSelect.value = String(tm); }
    document.querySelectorAll('#igoTermGroup .mod-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.termMode) === tm));
    document.querySelectorAll('#igoHorizonGroup .mod-btn').forEach(b => b.classList.toggle('active', Number(b.dataset.horizonMode) === hm));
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
    if (td) {
      cEl.textContent = `${(td.terminalCost ?? 0).toFixed(2)} / ${(td.jTail ?? 0).toFixed(2)}`;
      lEl.textContent = td.lyap ? td.vRes.toFixed(3) : '--';
      bEl.textContent = td.mode === 3 ? (td.brakeSafe ? `安全 (${td.brakeMinGap ?? '--'}m)` : `触发门控!`) : '未启用';
      const ags = vc.agents || [];
      const agTxt = ags.length ? ags.map(a => `ID${a.agentId}(${a.mode},gap=${a.minObbGap}m${a.conflictWindow ? `,冲突[${a.conflictWindow[0]}..${a.conflictWindow[1]}s]` : ''})`).join(' · ') : '无交互/动态他车';
      dEl.textContent = `模式 M${td.mode} · 时域=${Math.round(params.igo_horizon_mode ?? 0) === 1 ? '定长' + (params.term_plan_sec ?? 3.5) + 's' : '空间域'} · 尾段净距=${td.tailMinGap ?? '--'}m\n路线1发布: ${agTxt}`;
    }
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

    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated standalone HTML -> {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    build()
