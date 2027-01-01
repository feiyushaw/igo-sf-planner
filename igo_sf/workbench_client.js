(() => {
  'use strict';

  // =========================================================================
  // 1:1 Workbench View & Interaction Client (100% backed by Python WorkbenchEngine)
  // =========================================================================
  const Sample_Spec = Object.freeze({
    len: 4.0, wid: 1.55, wheelbase: 2.55, frontOverhang: 0.625, rearOverhang: 0.825,
    maxSteerDeg: 470, steerRatio: 15.0,
    get frontReach() { return this.wheelbase + this.frontOverhang; },
    get comOffset() { return this.len * 0.5 - this.rearOverhang; },
    get kVehicle() { return Math.tan((this.maxSteerDeg / this.steerRatio) * Math.PI / 180) / this.wheelbase; },
    get minTurnRadius() { return 1.0 / this.kVehicle; },
  });

  const AD_ROAD_L_MIN = -3.75;
  const AD_ROAD_L_MAX = 3.75;
  const AD_LANE_DIV_L = 1.25;
  const AD_RIGHT_TURN_DIV_L = -1.25;
  const TURN_ARC = 46;
  const SOLID_LENGTH = 15;
  const BAY_START = 32;
  const SCOPE_WIN_SEC = 10.0;
  const MAX_HIST_SEC = 26.0;
  const DEFAULT_K_MAX = 0.08;

  const FOLLOW_SCENES = new Set([
    'local_follow', 'local_stop', 'local_park', 'local_block', 'local_brief', 'local_resume',
    'local_nav', 'local_detour', 'local_closed', 'local_second', 'local_fork_detour',
    'local_reblock', 'local_stagger', 'local_solid_delay', 'local_weave_360',
    'local_route_seq', 'local_guidance_bay',
  ]);
  const INDEPENDENT_SCENES = new Set(['local_merge', 'local_reverse', ...FOLLOW_SCENES]);
  const PAIR_SCENES = new Set(['merge_pair', 'merge_reverse', ...INDEPENDENT_SCENES]);

  const clampVal = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const fmt = (v, d = 2) => (Number.isFinite(v) ? (v >= 0 ? '+' : '') + v.toFixed(d) : '--');
  const curvatureLimit = (p) => Math.min(Sample_Spec.kVehicle, Math.max(0, Number(p?.k_max ?? DEFAULT_K_MAX)));

  // ---- Lightweight client-side RoadRefCache (used solely for smooth canvas projection) ----
  function evalRoadKappa(s, roadType, kAmp) {
    if (roadType === 'nav_turn') {
      const u = (s - kAmp) / TURN_ARC;
      return (u <= 0 || u >= 1) ? 0 : (-Math.PI / TURN_ARC) * Math.sin(Math.PI * u) ** 2;
    }
    if (roadType === 'const_curve') return kAmp;
    if (roadType === 's_curve') return kAmp * Math.sin((2 * Math.PI * s) / 110.0);
    if (roadType === 'right_angle') {
      const kAbs = Math.abs(kAmp || 0);
      if (kAbs < 1e-4) return 0.0;
      const sgn = kAmp >= 0 ? 1.0 : -1.0;
      const sig = Math.min(20.0, Math.sqrt(Math.PI) / (2.0 * Math.max(0.04, kAbs)));
      const period = Math.max(82.0, 5.5 * sig + 28.0);
      const s0c = 38.0;
      const nBase = Math.floor((s - s0c) / period);
      let sum = 0;
      for (let dn = -1; dn <= 2; dn++) {
        const idx = nBase + dn;
        if (idx < 0) continue;
        const d = (s - (s0c + period * idx)) / sig;
        const alt = (idx & 1) ? -1.0 : 1.0;
        sum += alt * Math.exp(-d * d);
      }
      return sgn * kAbs * sum;
    }
    return 0.0;
  }

  class RoadRefCache {
    constructor() { this.key = ''; this.ds = 0.15; this.sMin = -40; this.sMax = 400; this.pts = []; }
    ensure(roadType, kAmp, sCenter) {
      const key = `${roadType}:${(kAmp || 0).toFixed(5)}`;
      if (this.key !== key || sCenter > this.sMax - 120) {
        this.key = key; this.sMin = -40; this.sMax = Math.max(400, Math.ceil(sCenter + 260));
        const n = Math.ceil((this.sMax - this.sMin) / this.ds) + 1;
        this.pts = new Array(n);
        const z = Math.round((0 - this.sMin) / this.ds);
        this.pts[z] = { s: 0, X: 0, Y: 0, th: 0, k: evalRoadKappa(0, roadType, kAmp) };
        for (let i = z + 1; i < n; i++) {
          const prev = this.pts[i - 1], ds = this.ds;
          const k0 = prev.k, kM = evalRoadKappa(prev.s + 0.5 * ds, roadType, kAmp), k1 = evalRoadKappa(prev.s + ds, roadType, kAmp);
          const thM = prev.th + 0.25 * ds * (k0 + kM), thN = prev.th + (ds / 6) * (k0 + 4 * kM + k1);
          this.pts[i] = { s: prev.s + ds, X: prev.X + (ds / 6) * (Math.cos(prev.th) + 4 * Math.cos(thM) + Math.cos(thN)), Y: prev.Y + (ds / 6) * (Math.sin(prev.th) + 4 * Math.sin(thM) + Math.sin(thN)), th: thN, k: k1 };
        }
        for (let i = z - 1; i >= 0; i--) {
          const nxt = this.pts[i + 1], ds = this.ds;
          const k0 = nxt.k, kM = evalRoadKappa(nxt.s - 0.5 * ds, roadType, kAmp), k1 = evalRoadKappa(nxt.s - ds, roadType, kAmp);
          const thM = nxt.th - 0.25 * ds * (k0 + kM), thN = nxt.th - (ds / 6) * (k0 + 4 * kM + k1);
          this.pts[i] = { s: nxt.s - ds, X: nxt.X - (ds / 6) * (Math.cos(nxt.th) + 4 * Math.cos(thM) + Math.cos(thN)), Y: nxt.Y - (ds / 6) * (Math.sin(nxt.th) + 4 * Math.sin(thM) + Math.sin(thN)), th: thN, k: k1 };
        }
        this.sMin = this.pts[0].s;
        this.sMax = this.pts[this.pts.length - 1].s;
      }
    }
    sample(s) {
      const f = (s - this.sMin) / this.ds;
      const i0 = clampVal(Math.floor(f), 0, this.pts.length - 2);
      const a = clampVal(f - i0, 0, 1);
      const p0 = this.pts[i0], p1 = this.pts[i0 + 1], th = p0.th + a * (p1.th - p0.th);
      const Tx = Math.cos(th), Ty = Math.sin(th);
      return { s, X: p0.X + a * (p1.X - p0.X), Y: p0.Y + a * (p1.Y - p0.Y), th, Tx, Ty, Nx: -Ty, Ny: Tx, k: p0.k + a * (p1.k - p0.k) };
    }
    frenetToWorld(s, l, e = 0) {
      const r = this.sample(s);
      return { X: r.X + l * r.Nx, Y: r.Y + l * r.Ny, yaw: r.th + e, k: r.k, thRef: r.th };
    }
    worldToFrenet(wx, wy, sHint) {
      const sStart = Math.max(this.sMin, sHint - 35), sEnd = Math.min(this.sMax, sHint + 95);
      let bestS = sHint, bestD2 = Infinity;
      for (let st = sStart; st <= sEnd; st += 0.5) {
        const r = this.sample(st), d2 = (wx - r.X) * (wx - r.X) + (wy - r.Y) * (wy - r.Y);
        if (d2 < bestD2) { bestD2 = d2; bestS = st; }
      }
      const r = this.sample(bestS), dx = wx - r.X, dy = wy - r.Y;
      return { s: bestS, l: -dx * Math.sin(r.th) + dy * Math.cos(r.th) };
    }
  }

  const adRoadCache = new RoadRefCache();
  const turnRoad = new RoadRefCache();
  const forkRoads = [new RoadRefCache(), new RoadRefCache()];

  // ---- V1-V5 Chinese Diagnostic Labels ----
  const IGO_MOD_WHY_ZH = {
    within: '允许带内', yield: '分层让步(进度换交互)', first: '首可行建锚',
    invalid: '精算均值不可行', gap: '障碍余量', edge: '路缘余量',
    ay: '横向加速度', progress: '通行进度', peer: '交互损失',
  };
  const IGO_MOD_ACTION_ZH = {
    full: '全步通过', holdL: '保持L(横向)重算', holdV: '保持V(速度)重算',
    holdC: '保持C(控制)重算', half: '1/2步缩减', quarter: '1/4步缩减', revert: '回滚均值与标准差',
  };
  const IGO_FOCUS_ISSUE_ZH = {
    none: '无显著焦点', obs: '障碍碰撞/近碰', curb: '路缘越界/近缘',
    ay: '横向过载/曲率', rule: '实线/车道规则', stall: '停滞/视距不足',
  };
  const IGO_WEAVE_STOP_ZH = {
    not_weave: '未触发连续绕障', off: '已关闭', observe_only: '仅观察诊断',
    within_band: '满足目标区间', budget_exhausted: '试探预算用尽',
    no_gain: '无继续增益/已收敛', no_feasible: '无可行改善·保留原解', deferred: '静止等待·延后复试',
  };
  const IGO_ROUTE_TRIGGER_ZH = {
    off: '已关闭', no_nav: '非导航右转', not_left_or_mid: '已在目标直行/右转流程',
    gate_far: '岔口尚远', gate_not_visible: '视距未覆盖实线', solid_closed: '实线窗口已过',
    already_reachable: '原动作安全可达目标', no_single_step: '无可行单步方案',
    tight_after_middle: '回中对正后余量不足', tight_in_left: '左道直行临近实线',
    continue_transition: '延续两步右转过渡', deferred: '静止等待·延后复试',
  };
  const IGO_ROUTE_STOP_ZH = {
    not_needed: '无需扩展', off: '已关闭', observe_only: '仅观察未试算',
    good_margin: '满足余量提前停搜', feasible: '候选已遍历·有可行方案',
    budget_exhausted: '试算预算用尽', no_feasible: '无可行两步方案',
    withdrawn: '窗口受阻·合法退出', settled: '已完全进入右转道', deferred: '静止等待·延后复试',
  };
  const IGO_GUIDANCE_STATUS_ZH = {
    clear: '直行可通', straight_offcenter: '车道中心受阻·直行余隙可通',
    exit_not_visible: '出口尚不可见', bay_corridor_visible: '直行阻断·虚线通道可见', blocked: '明确阻断',
  };
  const IGO_GUIDANCE_TRIGGER_ZH = {
    off: '已关闭', clear_straight: '直行通道正常', already_solved: '原仲裁已得可行解',
    offcenter_straight: '直行偏心通道求解', bay_disabled: '虚线区临时占用禁用',
    bay_not_zone: '非授权双岔口虚线区', bay_entry_blocked: '虚线通道被阻或无法安全退出',
    exit_not_visible: '出口尚不可见·验证前移等待', bay_bypass: '直行失效·虚线区短时占用求解',
    bay_continue: '延续虚线占用并复核退出', advance_wait: '无可退出通路·认证安全等待点',
    deferred: '静止等待·延后复试',
  };
  const IGO_GUIDANCE_STOP_ZH = {
    not_needed: '无需扩展', off: '已关闭', observe_only: '只观察未扩展',
    warm_band: '复验缓存入带停搜', in_band: '入可接受带停搜', feasible: '已得可行解',
    budget_exhausted: '达 12 次精算上限', no_feasible: '无认证解·保持制动',
    handover: '车尾清出·交回原仲裁', withdrawn: '新障触发·退出虚线区', deferred: '静止延后复试',
  };

  // ---- Application State (Mirror of Python WorkbenchEngine) ----
  let controllers = [];
  let paramsDef = [];
  let presets = [];
  let currentPresetIdx = 0;
  let currentCtrl = 'multi_sat_fwd';
  let params = {};
  let evalScales = {};
  let snapshotCache = new Map();
  let evalCache = new Map();
  let adObsState = {
    mode: 'sudden', roadType: 'straight', autoSpawn: true,
    avoided: 0, collisions: 0, curMinDist: Infinity, collidingNow: false,
    safeMargin: 0.65, list: [], lastProj: null,
  };
  let adPlanner = { lastPlan: null };
  let cbfRefPts = null;
  let simData = [];
  let lastSeq = -1;
  let viewIdx = 0;
  let horizonTau = 0.0;
  let hoverIdx = null;
  let playing = true;
  let showObs = true;
  let speedMul = 1.0;
  let stepInFlight = false;
  let requestEpoch = 0;
  let lastPumpTs = 0;
  let simAccumSec = 0;
  let fpsFrameTimes = [];

  function resolveSnapshot(rec) {
    if (!rec) return null;
    if (rec.snapshot) return rec.snapshot;
    if (rec.snapshotId != null) return snapshotCache.get(rec.snapshotId) || null;
    return null;
  }
  function resolveEval(rec) {
    if (!rec) return null;
    if (rec.evaluation) return rec.evaluation;
    if (rec.evalRef != null) return evalCache.get(rec.evalRef) || null;
    return null;
  }

  function interpTrajAtTau(X, tGrid, tau) {
    if (!X || !X.length || !tGrid || !tGrid.length) return null;
    const n = Math.min(X.length, tGrid.length);
    if (n === 1 || tau <= tGrid[0]) return X[0].slice();
    if (tau >= tGrid[n - 1]) return X[n - 1].slice();
    let lo = 0, hi = n - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (tGrid[mid] <= tau) lo = mid; else hi = mid;
    }
    const dt = tGrid[hi] - tGrid[lo];
    const u = dt > 1e-9 ? clampVal((tau - tGrid[lo]) / dt, 0, 1) : 0;
    const a = X[lo], b = X[hi];
    return a.map((v, j) => v + u * ((b[j] ?? v) - v));
  }

  function getViewContext(rec) {
    const isHist = viewIdx < simData.length - 1;
    const snap = resolveSnapshot(rec);
    if (isHist && snap) {
      const best = snap.egoTraj?.length ? {
        branchId: snap.manifoldSummary?.branchId || 'IGO-μ',
        valid: snap.manifoldSummary?.valid ?? true,
        rejectReason: snap.manifoldSummary?.rejectReason || '',
        branchScore: snap.manifoldSummary?.branchScore ?? 0,
        X: snap.egoTraj,
        tGrid: snap.egoTGrid || [],
        env: snap.candidates?.[0]?.env || { brake: false, decel: false, predictNoise: false, p: {} },
        channels: adPlanner.lastPlan?.best?.channels || null,
        terminalDiag: snap.terminalDiag || null,
        terms: snap.costTerms || {},
      } : null;
      return {
        isHist: true,
        obstacles: snap.obstacles || adObsState.list,
        plan: best ? { solveMs: snap.manifoldSummary?.solveMs ?? 0, sSight: snap.manifoldSummary?.sSight ?? 50, best, candidates: snap.candidates || [best] } : null,
        interactiveAgents: snap.interactiveAgents || [],
        terminalDiag: snap.terminalDiag || null,
        costTerms: snap.costTerms || {},
      };
    }
    return {
      isHist: false,
      obstacles: snap?.obstacles || adObsState.list,
      plan: adPlanner.lastPlan,
      interactiveAgents: snap?.interactiveAgents || [],
      terminalDiag: snap?.terminalDiag || adPlanner.lastPlan?.best?.terminalDiag || null,
      costTerms: snap?.costTerms || adPlanner.lastPlan?.best?.terms || {},
    };
  }

  function getHorizonBounds(ctxView) {
    const best = ctxView?.plan?.best;
    const mainT = best?.tGrid?.length ? best.tGrid[best.tGrid.length - 1] : 0;
    const td = ctxView?.terminalDiag;
    const tailT = td?.tailTGrid?.length ? td.tailTGrid[td.tailTGrid.length - 1] : mainT;
    const agentT = ctxView?.interactiveAgents?.[0]?.tGrid?.length ? ctxView.interactiveAgents[0].tGrid[ctxView.interactiveAgents[0].tGrid.length - 1] : 0;
    const maxTau = Math.max(mainT, tailT, agentT, 0);
    return { mainT, maxTau };
  }

  const isFollowScene = () => FOLLOW_SCENES.has(adObsState.mode);
  const independentMode = () => INDEPENDENT_SCENES.has(adObsState.mode);
  const isPairMode = () => PAIR_SCENES.has(adObsState.mode);
  const hasPair = () => Boolean(simData[viewIdx]?.pair) || isPairMode();

  const forkMap = (p) => [Number(p.nav_s ?? 180), Number(p.nav_s ?? 180) + Number(p.nav_gap ?? 160)];
  function egoRoad(sPos) {
    const turnAt = adPlanner.lastPlan?.best?.env?.p?.turnAt;
    if (turnAt) {
      turnRoad.ensure('nav_turn', turnAt, sPos ?? 0);
      return turnRoad;
    }
    return adRoadCache;
  }

  // ---- Terminology Switch (讽刺版 / 原名版) ----
  let packaged = true;
  const wording = (plain, ai) => (packaged ? ai : plain);
  const plainFlows = {
    multi_sat_fwd: 'IGO-SF (Python 后端) · 信息几何分布优化 → 候选精算审核 → 第6章嵌套饱和前推',
    ilqr_satfwd: '空间域双循环 iLQR (Python 后端) · 热启动 → 迭代优化 → 嵌套饱和前推',
    ilqr_hardclip: '空间域双循环 iLQR (Python 后端) · 热启动 → 迭代优化 → Riccati 反馈与硬截断',
    satfwd_cbf: '单环饱和前推 (Python 后端) · 双 CBF 避障与路缘约束 → 转向与紧急制动',
  };
  const controllerUI = {
    multi_sat_fwd: {
      label: '在线RL + 大模型自适应', code: '生成式决策',
      flow: '在线RL (Python 后端) · 生成式决策模型 → 世界模型安全审核 → 上下文学习 → 大模型自适应',
    },
    ilqr_satfwd: {
      label: '调参侠算法 + 大模型自适应', code: '双循环',
      flow: '调参侠算法 (Python 后端) · 上下文学习 → Test-Time Scaling → 大模型自适应',
    },
    ilqr_hardclip: {
      label: '调参侠算法 + 硬截断', code: '双循环',
      flow: '调参侠算法 (Python 后端) · 上下文学习 → Test-Time Scaling → 硬截断',
    },
    satfwd_cbf: {
      label: '大模型自适应 + 双 CBF', code: '单环',
      flow: '大模型自适应 (Python 后端) · 双 CBF → 世界模型安全审核 → AI 安全对齐',
    },
  };
  const displayTerms = {
    '① PLANT 真实物理递推': '① WORLD 世界模型',
    '② SENSOR 采样·感知延迟·噪声·零偏·比例误差': '② PERCEPTION 多模态感知',
    '③ METHOD 前推变换与饱和结构': '③ POLICY 端到端决策',
    '④ CTRL/ACT 控制周期·延时·惯性·执行误差': '④ ACTION 具身智能执行',
    '快捷测试工况': '能力涌现测试集',
    '任意道路曲率与障碍场景': '世界模型 · 道路与障碍',
    '③ 方法层参数（属于前推方法）': '③ 端到端决策与控制',
    '方法层饱和通道实时状态': '策略输出 · 通道限幅',
    '自动驾驶连续绕障规划': '自动驾驶 · 端到端避障',
    '6D SATURATION FORWARDING · AEB · sample': '6D · AI 安全对齐 · sample',
    '近距封堵·强力AEB': '近距封堵·AI 安全对齐',
    '远障·预瞄时间迭代': '远障·推理时扩展',
    '双车场景需要两套 IGO-SF': '双车场景需要两套在线RL',
    '额外前推': '额外推理',
    '进入更新的轮数': '在线学习轮数',
    '逐项评价 · 最近 6 秒': '奖励模型 · 最近 6 秒',
    '外层 ALM 递进轮次 (iLQR)': '调参侠算法 · 外层推理轮数',
    '内层 iLQR 迭代次数': '调参侠算法 · 推理时扩展',
    '外层障碍物势场权重 (iLQR)': '人类偏好对齐 RLHF · 障碍',
    'Agent 每次 IGO 迭代上限': 'Agent 在线RL 推理轮数上限',
    '行为噪声种子（重置）': '多模型集成验证 · 行为种子',
    '激进指数噪声种子（重置）': '多模型集成验证 · 激进指数种子',
    '紧急制动最大减速度': 'AI 安全对齐 · 最大减速度',
    '急刹减速度变化率': 'AI 安全对齐 · 减速度变化率',
    '纵向/AEB': '纵向/安全对齐',
    '急刹 j_cmd': '安全对齐 j_cmd',
    'AEB急刹 j': '安全对齐 j',
    'C6 纵向/AEB': 'C6 安全对齐',
    '当前障碍净距': '世界模型 · 障碍净距',
    '评价注意力': '奖励模型注意力',
    '动态权重': '动态注意力',
    '静态权重': '静态注意力',
    '入口占用权重': '入口占用注意力',
    '车道交互代价': '交互偏好对齐',
    '换道代价': '换道偏好对齐',
    'IGO 评价记忆强度（0 关闭）': '在线RL 上下文记忆（0 关闭）',
    '在前方同时封堵三车道（双直行+右转道），检验外层自动切 BRAKE 急刹停车': '同时封堵三车道，测试 AI 安全对齐能否及时刹停',
    '在车头前方 16m 突发近距障碍，检验横纵双循环急避': '在前方约 16 m 突然投放障碍，测试端到端避障',
    'σ₂(前推层)': 'σ₂(自适应层)',
    'PLANT': 'WORLD',
    'SENSOR 虚影': '感知虚影',
    'PLANT TRUTH': 'WORLD',
    'SENSOR': 'PERCEPTION',
    'METHOD': 'POLICY',
    'CTRL / ACT': 'ACTION',
    '① 模拟真实参数（物理递推）': '① 世界模型 · 车辆与环境',
    '② 观测/感知层参数（延迟与测量误差）': '② 多模态感知 · 延迟与误差',
    '④ 控制周期与执行器非理想参数': '④ 具身智能 · 执行器参数',
    '在物理曲线上叠加显示传感器观测值 (Sensor)': '在世界模型曲线上叠加感知结果',
    '突现急障·饱和前推': '突现急障·在线RL',
    'C4 常规前推反馈上限': 'C4 自适应反馈上限',
    'C4 前推收敛增益': 'C4 自适应收敛增益',
    '嵌套饱和尺度比例 (iLQR)': '自适应尺度比 (调参侠算法)',
    'IGO 饱和 b₃': '在线RL 限幅 b₃',
    'C4 嵌套前推': 'C4 大模型自适应',
    'IGO-μ': '在线RL-μ',
  };
  const termParts = {
    'IGO-SF': '在线RL', 'IGO': '在线RL', 'iLQR': '调参侠算法',
    'AEB': 'AI 安全对齐', 'BRAKE': '安全对齐',
    '中庸评价': '偏好对齐', '中庸检查': '对齐检查',
    '动作注意力': '动作自注意力', '动作焦点': '动作归因',
    '绕障动作迭代': '绕障多步推理', '局部动作迭代': '局部多步推理',
    '导航连续换道': '换道思维链', '道路引导分解': '混合专家 MoE',
    '前推': '推理',
  };
  const termPattern = new RegExp(Object.keys(termParts).join('|'), 'g');
  function displayText(text) {
    if (!text) return '';
    if (!packaged) return text;
    return displayTerms[text] ?? text.replace(termPattern, (key) => termParts[key]);
  }
  function bindTerm(element, original) {
    element.dataset.term = original;
    element.textContent = displayText(original);
  }
  const captionAttributes = [];
  for (const attr of ['title', 'aria-label']) {
    for (const el of document.querySelectorAll('[' + attr + ']')) {
      const raw = el.getAttribute(attr);
      if (displayText(raw) !== raw) captionAttributes.push({ el, attr, raw });
    }
  }
  const packagingButton = document.getElementById('btnPackaging');
  function syncTerminology() {
    const edition = document.getElementById('edition');
    document.body.classList.toggle('plain-terms', !packaged);
    edition.textContent = wording('原名版', '讽刺版');
    edition.title = wording('显示原始算法名称和技术术语。', '显示讽刺性的 AI 包装用语，算法与仿真结果不变。');
    document.title = '自动驾驶避障试验台 (Python) · ' + edition.textContent;
    document.getElementById('packagingAction').textContent = wording('一键AI化', '一键去包装');
    packagingButton.title = wording('换成 AI 包装用语，仅改变显示名称', '恢复原始技术术语，保持当前仿真');
    for (const el of document.querySelectorAll('[data-term]')) {
      const raw = el.dataset.term || el.textContent;
      if (!el.dataset.term) el.dataset.term = raw;
      const label = displayText(raw);
      if (el.textContent !== label) el.textContent = label;
    }
    for (const { el, attr, raw } of captionAttributes) el.setAttribute(attr, displayText(raw));
    document.getElementById('stageTitle').textContent = displayText('自动驾驶连续绕障规划');
    document.getElementById('stageSubtitle').textContent = displayText('6D SATURATION FORWARDING · AEB · sample · Python');
    document.getElementById('plantNote').textContent = wording(
      '6D 道路 Frenet 真实物理递推（Python RK4 后端），含任意弯道曲率、单边接触停车与急刹限幅。',
      'sample 六维世界模型（Python 后端）。生成式决策模型提出候选轨迹，大模型自适应生成控制指令。世界模型逐一审核车身净距、路缘与横向加速度，遇到封堵时启动 AI 安全对齐。'
    );
  }
  packagingButton.addEventListener('click', () => {
    packaged = !packaged;
    syncTerminology();
    renderControllers();
    renderScopeHeaders();
    redrawAll();
  });

  // ---- Scopes & Metrics Definitions (1:1 match) ----
  const SCOPES = [
    {
      badge: '横向规划', badgeClass: 'pill-plant', title: 'CH1 · 横向 l vs l*(s)',
      series: [
        { name: 'l真值', color: '#1e3a5f', get: (r) => r.s[1] },
        { name: 'l*规划', color: '#7c3aed', dash: [5, 3], get: (r) => r.y_obs[0] || 0 },
        { name: 'Agent l', color: '#0891b2', peer: true, get: (r) => r.pair?.x?.[1] ?? 0 },
        { name: 'l̃观测', color: '#d97706', isObs: true, get: (r) => r.obs[1] },
      ],
      refLines: [{ val: 0.0, color: '#0f766e' }],
    },
    {
      badge: '纵向/AEB', badgeClass: 'pill-plant', title: 'CH2 · 车速 v & 加速度 a',
      series: [
        { name: 'v(m/s)', color: '#1d4ed8', get: (r) => r.s[2] },
        { name: 'Agent v', color: '#0891b2', peer: true, get: (r) => r.pair?.x?.[2] ?? 0 },
        { name: 'v*规划', color: '#7c3aed', dash: [5, 3], get: (r) => r.y_obs[1] || 0 },
        { name: 'a(m/s²)', color: '#0f766e', dash: [4, 2], get: (r) => r.s[3] },
      ],
      refLines: [{ val: 0.0, color: '#94a3b8' }, { val: -8.5, color: '#dc2626' }],
    },
    {
      badge: '横纵耦合', badgeClass: 'pill-method', title: 'CH3 · 航向 e_ψ° & a_y=v²κ',
      series: [
        { name: 'e_ψ°', color: '#1e3a5f', get: (r) => (r.s[4] * 180) / Math.PI },
        { name: 'a_y', color: '#c2410c', get: (r) => r.s[2] * r.s[2] * r.s[5] },
      ],
      refLines: [{ val: 4.5, color: '#dc2626' }, { val: -4.5, color: '#dc2626' }],
    },
    {
      badge: '双通道执行', badgeClass: 'pill-ctrl', title: 'CH4 · κ̇ & 纵向 j/10',
      series: [
        { name: 'κ̇_real', color: '#b91c1c', get: (r) => r.act_real },
        { name: 'κ̇_cmd', color: '#475569', dash: [4, 3], get: (r) => r.act_cmd },
        { name: 'j/10', color: '#0284c7', dash: [3, 2], get: (r) => (r.j_real || 0) * 0.1 },
      ],
    },
  ];

  // ---- Camera & External Force Arrow ----
  const stageCam = { zoom: 1.0, panX: 0.0, panY: 0.0, panning: false, startX: 0, startY: 0, basePanX: 0, basePanY: 0, movedPx: 0 };
  function updateCamReadout() {
    const el = document.getElementById('camZoomReadout');
    if (el) el.textContent = `${Math.round(stageCam.zoom * 100)}%`;
  }
  function resetStageCam() { stageCam.zoom = 1.0; stageCam.panX = 0.0; stageCam.panY = 0.0; updateCamReadout(); }

  function makeAdCameraProj(W, H, sPos, ref = adRoadCache) {
    const egoScreenX = W * 0.20 + stageCam.panX;
    const roadMidY = H * 0.52 + stageCam.panY;
    const basePx = Math.max(12.5, Math.min(W / 62.0, H / 14.2));
    const pxPerM = basePx * stageCam.zoom;
    const refCam = ref.sample(sPos);
    const thCam = refCam.th, cC = Math.cos(thCam), sC = Math.sin(thCam);
    const worldToScreen = (wx, wy) => {
      const dx = wx - refCam.X, dy = wy - refCam.Y;
      return [egoScreenX + (dx * cC + dy * sC) * pxPerM, roadMidY - (-dx * sC + dy * cC) * pxPerM];
    };
    const screenToWorld = (sx, sy) => {
      const rx = (sx - egoScreenX) / pxPerM, ry = (roadMidY - sy) / pxPerM;
      return [refCam.X + rx * cC - ry * sC, refCam.Y + rx * sC + ry * cC];
    };
    return { sPos, egoScreenX, roadMidY, pxPerM, thCam, worldToScreen, screenToWorld, W, H };
  }

  const extCfg = { minF: 0.5, maxF: 6.0, defF: 2.5, defAng: Math.PI / 2, unit: 'kN' };
  const extArrow = {
    mag: extCfg.defF, angle: extCfg.defAng,
    active: false, activeDur: 0.0, pulseLeft: 0.0,
    dragMode: null, hoverPart: null, lastGeom: null,
  };
  function initExtArrow() {
    extArrow.mag = extCfg.defF;
    extArrow.angle = extCfg.defAng;
    extArrow.active = false;
    extArrow.activeDur = 0;
    extArrow.pulseLeft = 0;
    extArrow.dragMode = null;
  }
  function getActiveExtForce() {
    if (!extArrow.active && extArrow.pulseLeft <= 0) return null;
    const fx = extArrow.mag * Math.cos(extArrow.angle);
    const fy = -extArrow.mag * Math.sin(extArrow.angle);
    return { fx, fy, mag: extArrow.mag, angle: extArrow.angle };
  }
  function getExtAnchor(W, H, rec) {
    const [sRear, lRear, , , epsi] = rec.s;
    adRoadCache.ensure(adObsState.roadType, params.road_kappa ?? 0, sRear);
    const ref = egoRoad(sRear);
    const proj = makeAdCameraProj(W, H, sRear, ref);
    const wEgo = ref.frenetToWorld(sRear, lRear, epsi);
    const [ax, ay] = proj.worldToScreen(
      wEgo.X + Sample_Spec.comOffset * Math.cos(wEgo.yaw),
      wEgo.Y + Sample_Spec.comOffset * Math.sin(wEgo.yaw)
    );
    return { x: ax, y: ay };
  }

  // ---- Steering Wheel Gauge ----
  function sampleSteerWheelDeg(kap) {
    const deltaF = Math.atan(Sample_Spec.wheelbase * kap);
    return clampVal((Sample_Spec.steerRatio * deltaF * 180.0) / Math.PI, -Sample_Spec.maxSteerDeg, Sample_Spec.maxSteerDeg);
  }
  function steerColorFromAbsDeg(absDeg) {
    const stops = [
      [0, 15, 118, 110], [65, 217, 119, 6], [155, 234, 88, 12], [270, 220, 38, 38],
    ];
    if (absDeg <= stops[0][0]) return `rgb(${stops[0][1]},${stops[0][2]},${stops[0][3]})`;
    for (let i = 0; i < stops.length - 1; i++) {
      const [d0, r0, g0, b0] = stops[i], [d1, r1, g1, b1] = stops[i + 1];
      if (absDeg <= d1) {
        const t = (absDeg - d0) / (d1 - d0);
        return `rgb(${Math.round(r0 + t * (r1 - r0))},${Math.round(g0 + t * (g1 - g0))},${Math.round(b0 + t * (b1 - b0))})`;
      }
    }
    const last = stops[stops.length - 1];
    return `rgb(${last[1]},${last[2]},${last[3]})`;
  }
  function drawSampleSteeringWheelGauge(ctx, W, H, kap) {
    const swDeg = sampleSteerWheelDeg(kap);
    const absDeg = Math.abs(swDeg);
    const col = steerColorFromAbsDeg(absDeg);
    const rotRad = (-swDeg * Math.PI) / 180.0;
    const cardX = 10, cardY = H - 116, cardW = 110, cardH = 92;
    const centerX = cardX + 36, centerY = cardY + 42, R = 25;
    ctx.save();
    ctx.fillStyle = 'rgba(255, 255, 255, 0.90)';
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(cardX, cardY, cardW, cardH, 6);
    else ctx.rect(cardX, cardY, cardW, cardH);
    ctx.fill(); ctx.stroke();

    ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(centerX, centerY - R - 5); ctx.lineTo(centerX, centerY - R - 1); ctx.stroke();

    ctx.fillStyle = absDeg > 160 ? 'rgba(220,38,38,0.08)' : (absDeg > 65 ? 'rgba(217,119,6,0.08)' : 'rgba(15,118,110,0.06)');
    ctx.beginPath(); ctx.arc(centerX, centerY, R, 0, Math.PI * 2); ctx.fill();

    ctx.strokeStyle = col; ctx.lineWidth = 3.2;
    ctx.beginPath(); ctx.arc(centerX, centerY, R, 0, Math.PI * 2); ctx.stroke();

    const tipX = centerX + Math.sin(rotRad) * (R - 2);
    const tipY = centerY - Math.cos(rotRad) * (R - 2);
    ctx.strokeStyle = col; ctx.lineWidth = 2.8; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(centerX, centerY); ctx.lineTo(tipX, tipY); ctx.stroke();

    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(centerX, centerY, 3.2, 0, Math.PI * 2); ctx.fill();

    ctx.textAlign = 'left';
    ctx.fillStyle = '#475569'; ctx.font = 'bold 9px "Noto Sans CJK SC", sans-serif';
    ctx.fillText('方向盘', cardX + 68, cardY + 25);

    ctx.fillStyle = col; ctx.font = 'bold 12px "DejaVu Sans Mono", monospace';
    const dirTxt = absDeg < 0.5 ? '' : (swDeg > 0 ? 'L' : 'R');
    ctx.fillText(`${swDeg >= 0 ? '+' : ''}${Math.round(swDeg)}°`, cardX + 66, cardY + 44);
    ctx.font = '9px "DejaVu Sans Mono", monospace';
    ctx.fillText(dirTxt ? `(${dirTxt})` : '(0°)', cardX + 68, cardY + 57);

    ctx.fillStyle = '#64748b'; ctx.font = '8.5px "DejaVu Sans Mono", monospace';
    ctx.fillText('sample', cardX + 8, cardY + 83);
    ctx.restore();
  }

  // ---- Interactive Force Arrow Renderer ----
  function drawInteractiveForceArrow(ctx, W, H, rec) {
    const anchor = getExtAnchor(W, H, rec);
    const ax = anchor.x, ay = anchor.y;
    const minPx = 36, maxPx = 116;
    const frac = Math.max(0, Math.min(1, (extArrow.mag - extCfg.minF) / Math.max(1e-6, extCfg.maxF - extCfg.minF)));
    const lenPx = minPx + frac * (maxPx - minPx);
    const hx = ax + lenPx * Math.cos(extArrow.angle);
    const hy = ay + lenPx * Math.sin(extArrow.angle);
    extArrow.lastGeom = { ax, ay, hx, hy, lenPx };

    const isApplying = extArrow.active || extArrow.pulseLeft > 0;
    const mainColor = isApplying ? '#dc2626' : (extArrow.hoverPart ? '#b45309' : '#64748b');

    ctx.save();
    if (isApplying) {
      ctx.strokeStyle = 'rgba(220, 38, 38, 0.35)'; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.arc(ax, ay, 13, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.strokeStyle = mainColor; ctx.lineWidth = isApplying ? 1.8 : 1.3;
    ctx.beginPath(); ctx.arc(ax, ay, 7.5, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = mainColor;
    ctx.beginPath(); ctx.arc(ax, ay, 2.5, 0, Math.PI * 2); ctx.fill();

    const headLen = 13;
    const shaftEndX = ax + Math.max(10, lenPx - headLen) * Math.cos(extArrow.angle);
    const shaftEndY = ay + Math.max(10, lenPx - headLen) * Math.sin(extArrow.angle);

    ctx.strokeStyle = mainColor; ctx.lineWidth = isApplying ? 4.4 : 2.2; ctx.lineCap = 'round';
    if (!isApplying) ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(shaftEndX, shaftEndY); ctx.stroke();
    ctx.setLineDash([]);

    const ang = extArrow.angle;
    ctx.fillStyle = mainColor;
    ctx.beginPath();
    ctx.moveTo(hx, hy);
    ctx.lineTo(hx - headLen * Math.cos(ang - 0.42), hy - headLen * Math.sin(ang - 0.42));
    ctx.lineTo(hx - headLen * Math.cos(ang + 0.42), hy - headLen * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();

    const handleR = (extArrow.hoverPart === 'handle' || extArrow.dragMode === 'handle') ? 8.5 : 6.5;
    ctx.fillStyle = isApplying ? '#fee2e2' : '#ffffff';
    ctx.strokeStyle = mainColor; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(hx, hy, handleR, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = mainColor;
    ctx.beginPath(); ctx.arc(hx, hy, 2.2, 0, Math.PI * 2); ctx.fill();

    const physDeg = Math.round((-extArrow.angle * 180) / Math.PI);
    const labelText = isApplying
      ? `[施力中] F=${extArrow.mag.toFixed(2)}${extCfg.unit} ∠${physDeg}° Δt=${extArrow.activeDur.toFixed(2)}s`
      : `[待命 0${extCfg.unit}] 设定=${extArrow.mag.toFixed(2)}${extCfg.unit} ∠${physDeg}°`;
    ctx.font = 'bold 10px "DejaVu Sans Mono", "Noto Sans CJK SC", monospace';
    const tw = ctx.measureText(labelText).width;
    let lx = hx + (Math.cos(ang) >= 0 ? 10 : -tw - 14);
    let ly = hy + (Math.sin(ang) >= 0 ? 14 : -10);
    lx = Math.max(8, Math.min(W - tw - 12, lx));
    ly = Math.max(66, Math.min(H - 26, ly));
    ctx.fillStyle = isApplying ? '#fef2f2' : 'rgba(248, 250, 252, 0.92)';
    ctx.strokeStyle = isApplying ? '#dc2626' : '#94a3b8';
    ctx.lineWidth = 1;
    ctx.fillRect(lx - 4, ly - 11, tw + 8, 15);
    ctx.strokeRect(lx - 4, ly - 11, tw + 8, 15);
    ctx.fillStyle = isApplying ? '#991b1b' : '#475569';
    ctx.fillText(labelText, lx, ly);

    ctx.font = '10px "Noto Sans CJK SC", sans-serif';
    ctx.fillStyle = isApplying ? '#b91c1c' : '#64748b';
    ctx.fillText('滚轮缩放 · 拖拽平移 · 左键单击放障 · 右键删除 · 拖动圆环调整侧风 · 按住 Space 施力', 10, H - 8, W - 20);
    ctx.restore();
  }

  // ---- 2D Stage Renderer (1:1 Port of drawStage) ----
  function drawStage(ctx, W, H, rec, p, trail) {
    ctx.clearRect(0, 0, W, H);
    const [sPos, l, v, a, epsi, kap] = rec.s;
    const [, lObs, , , epsiObs] = rec.obs;
    const roadType = adObsState.roadType;
    const roadKappa = p.road_kappa ?? 0;
    const sSight = clampVal(p.sight_dist ?? 50, 25, 90);
    adRoadCache.ensure(roadType, roadKappa, sPos);

    const nav = !!(p.nav_s && rec.pair?.decision);
    const exits = nav ? forkMap(p) : [];
    if (nav) exits.forEach((at, i) => forkRoads[i].ensure('nav_turn', at, sPos));
    const onExit = nav && rec.pair.decision.phase === 'right';
    const branch = rec.pair?.decision?.exit === 2 ? 1 : 0;
    const ref = onExit ? forkRoads[branch] : adRoadCache;
    const proj = makeAdCameraProj(W, H, sPos, ref);
    const { worldToScreen, pxPerM, thCam } = proj;
    const f2s = (sW, lW, road = adRoadCache) => {
      const wp = road.frenetToWorld(sW, lW, 0);
      return worldToScreen(wp.X, wp.Y);
    };
    adObsState.lastProj = proj;

    ctx.fillStyle = '#f6f5f0';
    ctx.fillRect(0, 0, W, H);

    const sSpanBack = Math.max(22, 28 / Math.max(0.4, stageCam.zoom));
    const sSpanFwd = Math.max(sSight + 18, 72 / Math.max(0.4, stageCam.zoom));
    const sDrawMin = sPos - sSpanBack, sDrawMax = sPos + sSpanFwd;
    const dsStep = roadType === 'right_angle' ? 0.35 : 1.2;

    ctx.fillStyle = '#ecebe6';
    ctx.beginPath();
    let first = true;
    for (let st = sDrawMin; st <= sDrawMax; st += dsStep) {
      const [sx, sy] = f2s(st, AD_ROAD_L_MAX);
      if (first) { ctx.moveTo(sx, sy); first = false; } else ctx.lineTo(sx, sy);
    }
    for (let st = sDrawMax; st >= sDrawMin; st -= dsStep) {
      const [sx, sy] = f2s(st, nav ? AD_RIGHT_TURN_DIV_L : AD_ROAD_L_MIN);
      ctx.lineTo(sx, sy);
    }
    ctx.closePath(); ctx.fill();

    const split = nav ? exits[branch] : sDrawMax;
    const dRoad = nav ? 0.35 : dsStep;
    const inBay = (st) => !nav || st < exits[0] || (st > exits[0] + BAY_START && st < exits[1]);
    function stripe(lLine, color, width, dash, from = sDrawMin, to = sDrawMax, path = f2s) {
      from = Math.max(from, sDrawMin); to = Math.min(to, sDrawMax);
      if (from >= to) return;
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(...path(from, lLine));
      for (let st = from + dRoad; st < to; st += dRoad) ctx.lineTo(...path(st, lLine));
      ctx.lineTo(...path(to, lLine)); ctx.stroke(); ctx.restore();
    }
    stripe(AD_ROAD_L_MAX, '#334155', 2.2, []);
    if (nav) {
      let from = sDrawMin;
      for (let i = 0; i < exits.length; i++) {
        const at = exits[i], gate = at - SOLID_LENGTH;
        const begin = i === 0 ? sDrawMin : exits[0] + BAY_START;
        const edge = (st, lane) => f2s(st, lane, forkRoads[i]);
        const low = Math.max(begin, sDrawMin), high = sDrawMax;
        const selected = rec.pair.decision.target === at;
        if (low < high) {
          ctx.beginPath();
          ctx.moveTo(...edge(low, AD_RIGHT_TURN_DIV_L));
          for (let st = low; st < high; st += dRoad) ctx.lineTo(...edge(st, AD_RIGHT_TURN_DIV_L));
          for (let st = high; st >= low; st -= dRoad) ctx.lineTo(...edge(st, AD_ROAD_L_MIN));
          ctx.closePath(); ctx.fillStyle = selected ? '#dcefe9' : '#eee5d5'; ctx.fill();
        }
        stripe(AD_ROAD_L_MIN, '#334155', 2.2, [], begin, high, edge);
        stripe(AD_LANE_DIV_L, '#64748b', 1.35, [14, 12], from, gate);
        stripe(AD_LANE_DIV_L, '#64748b', 1.6, [], gate, at);
        stripe(AD_RIGHT_TURN_DIV_L, '#b45309', 1.55, [14, 12], begin, gate);
        stripe(AD_RIGHT_TURN_DIV_L, '#b45309', 1.8, [], gate, high, edge);
        stripe(AD_RIGHT_TURN_DIV_L, '#334155', 1.8, [], at, i ? high : at + BAY_START);
        stripe(-2.5, selected ? '#0f766e' : '#b45309', 1.6, [6, 5], at - 5, at + TURN_ARC, edge);
        ctx.save(); ctx.font = 'bold 11px sans-serif'; ctx.fillStyle = selected ? '#0f766e' : '#92400e';
        ctx.fillText('实线起点', ...f2s(gate, 4.15));
        ctx.fillText((i + 1) + ' 号岔口 ↱ ' + (selected ? '导航右转' : '支路'), ...edge(at, -4.7));
        ctx.restore();
        from = at;
      }
      stripe(AD_LANE_DIV_L, '#64748b', 1.35, [14, 12], from);
    } else {
      stripe(AD_ROAD_L_MIN, '#334155', 2.2, []);
      stripe(AD_LANE_DIV_L, '#64748b', 1.35, [14, 12]);
      stripe(AD_RIGHT_TURN_DIV_L, '#b45309', 1.55, []);
    }
    stripe(0, '#0f766e', 1.25, [8, 5, 2, 5]);

    // Ground lane arrows every 24m
    const sArrMin = Math.floor(sDrawMin / 24) * 24, sArrMax = Math.ceil(sDrawMax / 24) * 24;
    for (let st = sArrMin; st <= sArrMax; st += 24) {
      const rf = adRoadCache.sample(st);
      if (Math.abs(rf.k) > 0.08) continue;
      const drawPt = (lBase, dsL, dlL) => worldToScreen(
        rf.X + lBase * rf.Nx + dsL * rf.Tx + dlL * rf.Nx,
        rf.Y + lBase * rf.Ny + dsL * rf.Ty + dlL * rf.Ny
      );
      ctx.save();
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.36)';
      ctx.fillStyle = 'rgba(100, 116, 139, 0.36)';
      ctx.lineWidth = Math.max(1.4, 0.14 * pxPerM);
      ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      for (const lC of [2.50, 0.0]) {
        const [p0x, p0y] = drawPt(lC, -1.7, 0);
        if (p0x < -40 || p0x > W + 40 || p0y < -40 || p0y > H + 40) continue;
        const [p1x, p1y] = drawPt(lC, 1.3, 0);
        const [tipX, tipY] = drawPt(lC, 1.85, 0);
        const [wLx, wLy] = drawPt(lC, 0.95, 0.42);
        const [wRx, wRy] = drawPt(lC, 0.95, -0.42);
        ctx.beginPath(); ctx.moveTo(p0x, p0y); ctx.lineTo(p1x, p1y); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(tipX, tipY); ctx.lineTo(wLx, wLy); ctx.lineTo(wRx, wRy); ctx.closePath(); ctx.fill();
      }
      ctx.strokeStyle = 'rgba(180, 83, 9, 0.46)';
      ctx.fillStyle = 'rgba(180, 83, 9, 0.46)';
      const [r0x, r0y] = drawPt(-2.50, -1.5, 0.25);
      if (inBay(st) && r0x >= -40 && r0x <= W + 40 && r0y >= -40 && r0y <= H + 40) {
        const [r1x, r1y] = drawPt(-2.50, 0.45, 0.25);
        const [r2x, r2y] = drawPt(-2.50, 0.45, -0.45);
        const [rtX, rtY] = drawPt(-2.50, 0.45, -0.95);
        const [raX, raY] = drawPt(-2.50, 0.85, -0.25);
        const [rbX, rbY] = drawPt(-2.50, 0.05, -0.25);
        ctx.beginPath(); ctx.moveTo(r0x, r0y); ctx.lineTo(r1x, r1y); ctx.lineTo(r2x, r2y); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(rtX, rtY); ctx.lineTo(raX, raY); ctx.lineTo(rbX, rbY); ctx.closePath(); ctx.fill();
      }
      ctx.restore();
    }

    // Lane labels
    {
      ctx.save();
      ctx.font = 'bold 9px "DejaVu Sans Mono", sans-serif';
      ctx.textAlign = 'center';
      for (const [lC, txt, col] of [[2.50, '直行①', 'rgba(71,85,105,0.68)'], [0.0, '直行②', 'rgba(15,118,110,0.72)'], [-2.50, '右转道', 'rgba(180,83,9,0.78)']]) {
        if (lC < 0 && !inBay(sPos - 4.8)) continue;
        const [tx, ty] = f2s(sPos - 4.8, lC);
        if (tx > 10 && tx < W - 10 && ty > 54 && ty < H - 10) {
          ctx.fillStyle = col;
          ctx.fillText(txt, tx, ty + 3);
        }
      }
      ctx.restore();
    }

    // 10m station ticks + Sight-distance line
    const sTickMin = Math.floor(sDrawMin / 10) * 10, sTickMax = Math.ceil(sDrawMax / 10) * 10;
    ctx.font = '9px "DejaVu Sans Mono", monospace';
    ctx.fillStyle = '#64748b'; ctx.textAlign = 'center';
    for (let st = sTickMin; st <= sTickMax; st += 10) {
      const onBranch = onExit && st > split;
      const [x1, y1] = f2s(st, onBranch ? AD_RIGHT_TURN_DIV_L : AD_ROAD_L_MAX, ref);
      const [x2, y2] = f2s(st, !onExit && !inBay(st) ? AD_RIGHT_TURN_DIV_L : AD_ROAD_L_MIN, ref);
      if ((x1 < -30 && x2 < -30) || (x1 > W + 30 && x2 > W + 30)) continue;
      ctx.strokeStyle = 'rgba(148,163,184,0.34)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      const [lx, ly] = f2s(st, (onBranch ? AD_RIGHT_TURN_DIV_L : AD_ROAD_L_MAX) + 0.65, ref);
      ctx.fillText(`${st}m`, lx, ly);
    }
    {
      const [sx1, sy1] = f2s(sPos + sSight, (onExit && sPos + sSight > split ? AD_RIGHT_TURN_DIV_L : AD_ROAD_L_MAX) + 0.3, ref);
      const [sx2, sy2] = f2s(sPos + sSight, AD_ROAD_L_MIN - 0.3, ref);
      if (sx1 > 0 && sx1 < W) {
        ctx.save();
        ctx.strokeStyle = 'rgba(124, 58, 237, 0.55)'; ctx.lineWidth = 1.4; ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(sx1, sy1); ctx.lineTo(sx2, sy2); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#7c3aed'; ctx.font = 'bold 8.5px "DejaVu Sans Mono", monospace';
        ctx.fillText(`S_sight=${sSight}m`, sx1, sy1 - 4);
        ctx.restore();
      }
    }
    ctx.textAlign = 'left';

    // 2. Rotated World-Frame OBB Obstacles (uses frozen snapshot when inspecting history!)
    const viewCtx = getViewContext(rec);
    const obsListRender = viewCtx.obstacles || adObsState.list;
    const margin = adObsState.safeMargin ?? 0.65;
    obsListRender.forEach((obs) => {
      const wObs = adRoadCache.frenetToWorld(obs.s, obs.l, (obs.yawDeg * Math.PI) / 180.0);
      const [ox, oy] = worldToScreen(wObs.X, wObs.Y);
      if (ox < -120 || ox > W + 120 || oy < -120 || oy > H + 120) return;
      const drawObb = (halfL, halfW, pose = wObs) => {
        const c = Math.cos(pose.yaw), sn = Math.sin(pose.yaw);
        const pts = [[-halfL, -halfW], [halfL, -halfW], [halfL, halfW], [-halfL, halfW]]
          .map(([lx, ly]) => worldToScreen(pose.X + lx * c - ly * sn, pose.Y + lx * sn + ly * c));
        ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.closePath(); return pts;
      };
      if (currentCtrl === 'multi_sat_fwd') {
        const vRatio = Math.min(1, (v * v) / (100 + v * v) * 2.0);
        const delaySec = ((p.obs_delay_ms || 0) + (p.act_delay_ms || 0) + (p.act_tau_ms || 0) + 0.5 * (p.tc_ms || 0)) * 0.001;
        const hardFloor = 0.065 + 0.2 * delaySec;
        const haloLat = hardFloor + Math.max(0, margin - hardFloor) * vRatio;
        const haloLon = hardFloor + Math.max(0, 0.65 - hardFloor) * vRatio;
        if (haloLat > 0.08 || obs.collided) {
          drawObb(obs.len * 0.5 + haloLon, obs.wid * 0.5 + haloLat);
          const liveRho = adPlanner.lastPlan?.best?.channels?.liveObs || 0;
          ctx.fillStyle = obs.collided
            ? 'rgba(220, 38, 38, 0.24)'
            : `rgba(217, 119, 6, ${(0.04 + 0.07 * Math.max(vRatio * 0.6, liveRho)).toFixed(3)})`;
          ctx.fill();
        }
      } else {
        drawObb(obs.len * 0.5 + 0.65, obs.wid * 0.5 + margin);
        ctx.fillStyle = obs.collided ? 'rgba(220, 38, 38, 0.24)' : 'rgba(217, 119, 6, 0.09)'; ctx.fill();
        ctx.strokeStyle = obs.collided ? 'rgba(185, 28, 28, 0.7)' : 'rgba(217, 119, 6, 0.45)';
        ctx.lineWidth = 1.0; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
      }

      const pts = drawObb(obs.len * 0.5, obs.wid * 0.5);
      ctx.fillStyle = obs.collided ? '#fca5a5' : (obs.kind === 'custom' ? '#fde68a' : (obs.kind === 'truck' ? '#cbd5e1' : '#e2e8f0'));
      ctx.strokeStyle = obs.collided ? '#b91c1c' : (obs.kind === 'custom' ? '#b45309' : '#334155');
      ctx.lineWidth = obs.collided ? 2.2 : 1.5; ctx.fill(); ctx.stroke();

      const ns = currentCtrl === 'multi_sat_fwd' && adPlanner.lastPlan?.best?.channels?.noise;
      if (showObs && ns) {
        const outline = (o, color, dash) => {
          if (!o) return;
          ctx.save();
          drawObb(o.len / 2, o.wid / 2, adRoadCache.frenetToWorld(o.s, o.l, o.yawDeg * Math.PI / 180));
          ctx.strokeStyle = color; ctx.lineWidth = 1.8; ctx.setLineDash(dash); ctx.stroke(); ctx.restore();
        };
        outline(ns.visible.find((o) => o.id === obs.id), '#db2777', [4, 3]);
        outline(ns.updates.find((u) => u.id === obs.id)?.obs, '#0891b2', [8, 3]);
      }
      const c = Math.cos(wObs.yaw), sn = Math.sin(wObs.yaw);
      const [hx, hy] = worldToScreen(wObs.X + obs.len * 0.42 * c, wObs.Y + obs.len * 0.42 * sn);
      ctx.strokeStyle = obs.collided ? '#991b1b' : '#475569'; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(hx, hy); ctx.stroke();

      const minY = Math.min(pts[0][1], pts[1][1], pts[2][1], pts[3][1]);
      ctx.font = '8.5px "DejaVu Sans Mono", monospace';
      const isDynO = (obs.vx && Math.abs(obs.vx) > 0.1) || (obs.dynMode && obs.dynMode !== 'static');
      const dynTag = isDynO
        ? `${obs.dynMode === 'cut_in' ? '切入 ' : ''}${(obs.vx || 0).toFixed(1)}m/s${obs.intentLabel ? ' · ' + obs.intentLabel : ''}`
        : `${obs.len.toFixed(1)}×${obs.wid.toFixed(1)}m`;
      ctx.fillStyle = obs.collided ? '#b91c1c' : (isDynO ? (obs.intentLabel === '激进' ? '#b45309' : '#0f766e') : '#334155');
      ctx.textAlign = 'center';
      ctx.fillText(obs.collided ? 'COLLISION!' : dynTag, ox, minY - 4);
      ctx.textAlign = 'left';
    });

    // 3. Historical Trail
    if (trail.length > 1) {
      ctx.strokeStyle = 'rgba(30, 58, 95, 0.52)'; ctx.lineWidth = 2.0;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < trail.length; i++) {
        const [tx, ty] = f2s(trail[i].s[0], trail[i].s[1], ref);
        if (tx < -60) continue;
        if (!started) { ctx.moveTo(tx, ty); started = true; } else ctx.lineTo(tx, ty);
      }
      ctx.stroke();
    }

    // 4. Candidate Fan + Speed-Colored Winning Trajectory (or CBF Ref) + Route-2 Tail & Brake Cert
    const plan = viewCtx.plan;
    const termDiag = viewCtx.terminalDiag || plan?.best?.terminalDiag || null;
    if (plan && plan.candidates && plan.best?.X?.length) {
      const best = plan.best;
      const bestRef = best.env?.p?.turnAt ? (turnRoad.ensure('nav_turn', best.env.p.turnAt, sPos), turnRoad) : ref;
      const bestEnd = best.X[best.X.length - 1];
      const [bestEx, bestEy] = f2s(bestEnd[0], bestEnd[1], bestRef);

      for (let bi = plan.candidates.length - 1; bi >= 1; bi--) {
        const cand = plan.candidates[bi];
        if (!cand.X || !cand.X.length) continue;
        ctx.save();
        const isBlocked = !cand.valid;
        const isIgoFan = currentCtrl === 'multi_sat_fwd';
        if (isIgoFan) {
          const fade = cand.igoFade ?? 1.0;
          if (isBlocked) {
            ctx.strokeStyle = `rgba(220, 38, 38, ${(0.11 * fade).toFixed(3)})`;
            ctx.lineWidth = 0.85;
          } else if (cand.gmmMode != null) {
            const gmmRgb = cand.gmmMode === 0 ? '37, 99, 235' : (cand.gmmMode === 1 ? '5, 150, 105' : '217, 119, 6');
            const alpha = cand.igoElite ? 0.36 * fade : 0.17 * fade;
            ctx.strokeStyle = `rgba(${gmmRgb}, ${alpha.toFixed(3)})`;
            ctx.lineWidth = cand.igoElite ? 1.35 : 0.95;
            if (cand.igoAltMode) ctx.setLineDash([5, 3]);
          } else if (cand.igoAltMode) {
            ctx.strokeStyle = `rgba(14, 165, 233, ${(0.48 * fade).toFixed(3)})`;
            ctx.lineWidth = 1.65;
            ctx.setLineDash([6, 4]);
          } else if (cand.igoElite) {
            ctx.strokeStyle = `rgba(124, 58, 237, ${(0.28 * fade).toFixed(3)})`;
            ctx.lineWidth = 1.15;
            ctx.setLineDash([4, 3]);
          } else {
            ctx.strokeStyle = `rgba(99, 102, 241, ${(0.15 * fade).toFixed(3)})`;
            ctx.lineWidth = 0.95;
          }
        } else {
          ctx.strokeStyle = isBlocked ? 'rgba(185, 28, 28, 0.30)' : (cand.branchId === 'BRAKE' ? 'rgba(180, 83, 9, 0.45)' : 'rgba(100, 116, 139, 0.45)');
          ctx.lineWidth = 1.35; ctx.setLineDash([4, 4]);
        }
        const candTurn = cand.env?.p?.turnAt;
        if (candTurn) turnRoad.ensure('nav_turn', candTurn, sPos);
        const candRoad = candTurn ? turnRoad : adRoadCache;
        ctx.beginPath();
        for (let i = 0; i < cand.X.length; i++) {
          const [px, py] = f2s(cand.X[i][0], cand.X[i][1], candRoad);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke(); ctx.setLineDash([]);
        if (cand.branchId !== 'BRAKE' && (!isIgoFan || (best.branchId === 'BRAKE' && bi === 1))) {
          const lpPt = cand.X[cand.X.length - 1], [ex, ey] = f2s(lpPt[0], lpPt[1], candRoad);
          const tooClose = Math.hypot(ex - bestEx, ey - bestEy) < 44;
          const yOff = tooClose ? (bi % 2 === 1 ? 14 : -13) : 3;
          ctx.font = '8.5px "DejaVu Sans Mono", monospace';
          ctx.fillStyle = isBlocked ? '#b91c1c' : '#64748b';
          const cTxt = isBlocked ? `${displayText(cand.branchId)}:${cand.rejectReason || 'INVALID'}` : `${displayText(cand.branchId)}:${cand.branchScore.toFixed(1)}`;
          ctx.fillText(cTxt, ex + 5, ey + yOff);
        }
        ctx.restore();
      }

      const vRefMax = Math.max(4.0, p.v_cruise ?? 10.0);
      ctx.save(); ctx.lineWidth = 3.4; ctx.lineCap = 'round';
      for (let i = 0; i < best.X.length - 1; i++) {
        const [x1, y1] = f2s(best.X[i][0], best.X[i][1], bestRef);
        const [x2, y2] = f2s(best.X[i + 1][0], best.X[i + 1][1], bestRef);
        const vr = clampVal(best.X[i][2] / vRefMax, 0, 1);
        ctx.strokeStyle = vr > 0.78 ? '#0f766e' : (vr > 0.42 ? '#d97706' : '#dc2626');
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }
      ctx.fillStyle = best.branchId === 'BRAKE' ? '#dc2626' : '#0f766e';
      ctx.beginPath(); ctx.arc(bestEx, bestEy, 4.0, 0, Math.PI * 2); ctx.fill();
      ctx.font = 'bold 9.5px "DejaVu Sans Mono", monospace';
      ctx.fillText(`★ ${displayText(best.branchId)} (v→${bestEnd[2].toFixed(1)})`, bestEx + 6, bestEy + 3);
      ctx.restore();

      // Route-2 Layer 2: Nominal Saturation-Forwarding Terminal Tail (purple dash-dot)
      if (termDiag?.terminalTail?.length > 1) {
        const tail = termDiag.terminalTail;
        ctx.save();
        ctx.strokeStyle = '#7c3aed';
        ctx.lineWidth = 2.4;
        ctx.setLineDash([7, 3, 2, 3]);
        ctx.beginPath();
        for (let i = 0; i < tail.length; i++) {
          const [tx, ty] = f2s(tail[i][0], tail[i][1], bestRef);
          if (i === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        const tEnd = tail[tail.length - 1];
        const [tex, tey] = f2s(tEnd[0], tEnd[1], bestRef);
        ctx.fillStyle = '#7c3aed';
        ctx.beginPath(); ctx.arc(tex, tey, 3.2, 0, Math.PI * 2); ctx.fill();
        ctx.font = 'bold 8.5px "DejaVu Sans Mono", monospace';
        ctx.fillText(`Tail (V_res=${(termDiag.vRes ?? 0).toFixed(2)})`, tex + 5, tey + 3);
        ctx.restore();
      }

      // Route-2 Layer 1: Braking-Invariant Safety Gate Trajectory (crimson dotted)
      if (termDiag?.brakeCertTraj?.length > 1) {
        const bct = termDiag.brakeCertTraj;
        ctx.save();
        ctx.strokeStyle = termDiag.brakeSafe === false ? '#dc2626' : 'rgba(220, 38, 38, 0.58)';
        ctx.lineWidth = termDiag.brakeSafe === false ? 2.4 : 1.5;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        for (let i = 0; i < bct.length; i++) {
          const [bx, by] = f2s(bct[i][0], bct[i][1], bestRef);
          if (i === 0) ctx.moveTo(bx, by); else ctx.lineTo(bx, by);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.restore();
      }
    } else if (currentCtrl === 'satfwd_cbf' && cbfRefPts && cbfRefPts.length > 1) {
      ctx.strokeStyle = 'rgba(124, 58, 237, 0.72)'; ctx.lineWidth = 2.1; ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i < cbfRefPts.length; i++) {
        const [rx, ry] = f2s(cbfRefPts[i][0], cbfRefPts[i][1]);
        if (i === 0) ctx.moveTo(rx, ry); else ctx.lineTo(rx, ry);
      }
      ctx.stroke(); ctx.setLineDash([]);
    }

    // 5. Ego, Ghost & Agent Vehicles
    const drawEgo = (sR, lR, epsiR, steerRad, isGhost, agent = false) => {
      const aCar = agent ? rec.pair.x[3] : rec.s[3];
      const wEgo = (agent ? adRoadCache : ref).frenetToWorld(sR, lR, epsiR);
      const xBack = -Sample_Spec.rearOverhang, xFront = Sample_Spec.frontReach, halfW = Sample_Spec.wid * 0.5;
      const c = Math.cos(wEgo.yaw), sn = Math.sin(wEgo.yaw);
      const pt = (lx, ly) => worldToScreen(wEgo.X + lx * c - ly * sn, wEgo.Y + lx * sn + ly * c);
      const corners = [pt(xBack, -halfW), pt(xFront, -halfW), pt(xFront, halfW), pt(xBack, halfW)];

      ctx.save();
      if (isGhost) {
        ctx.beginPath(); ctx.moveTo(corners[0][0], corners[0][1]);
        for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
        ctx.closePath();
        ctx.strokeStyle = '#d97706'; ctx.lineWidth = 1.4; ctx.setLineDash([4, 3]);
        ctx.fillStyle = 'rgba(217, 119, 6, 0.14)'; ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
        ctx.restore(); return;
      }

      const screenYaw = -(wEgo.yaw - thCam);
      const wheelWidth = 0.21, halfTrack = halfW - wheelWidth / 2;
      const drawWheel = (wx, wy, angOff) => {
        const [centerX, centerY] = pt(wx, wy);
        ctx.save(); ctx.translate(centerX, centerY); ctx.rotate(screenYaw - angOff);
        const wl = 0.58 * pxPerM, ww = wheelWidth * pxPerM;
        ctx.fillStyle = '#1e293b'; ctx.fillRect(-wl / 2, -ww / 2, wl, ww);
        ctx.restore();
      };

      const hit = adObsState.collidingNow;
      ctx.beginPath(); ctx.moveTo(corners[0][0], corners[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
      ctx.closePath();
      ctx.fillStyle = hit ? '#fecaca' : agent ? '#99f6e4' : '#ffffff';
      ctx.strokeStyle = hit ? '#b91c1c' : '#1e3a5f';
      ctx.lineWidth = 2.0; ctx.fill();
      ctx.save(); ctx.clip();
      for (const y of [-halfTrack, halfTrack]) {
        drawWheel(0, y, 0);
        drawWheel(Sample_Spec.wheelbase, y, steerRad);
      }
      ctx.restore(); ctx.stroke();

      if (aCar < -0.7) {
        const b1 = pt(xBack, -halfW * 0.72), b2 = pt(xBack, halfW * 0.72);
        ctx.fillStyle = aCar < -4.5 ? '#ef4444' : '#dc2626';
        const br = aCar < -4.5 ? 5.2 : 3.8;
        ctx.beginPath(); ctx.arc(b1[0], b1[1], br, 0, Math.PI * 2); ctx.fill();
        ctx.beginPath(); ctx.arc(b2[0], b2[1], br, 0, Math.PI * 2); ctx.fill();
      }

      const w1 = pt(1.55, -halfW * 0.78), w2 = pt(2.45, -halfW * 0.78), w3 = pt(2.45, halfW * 0.78), w4 = pt(1.55, halfW * 0.78);
      ctx.fillStyle = '#334155';
      ctx.beginPath(); ctx.moveTo(w1[0], w1[1]); ctx.lineTo(w2[0], w2[1]); ctx.lineTo(w3[0], w3[1]); ctx.lineTo(w4[0], w4[1]); ctx.closePath(); ctx.fill();

      const raPt = pt(0, 0), nosePt = pt(xFront + 0.9, 0);
      ctx.strokeStyle = hit ? '#b91c1c' : '#0f766e'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(raPt[0], raPt[1]); ctx.lineTo(nosePt[0], nosePt[1]); ctx.stroke();

      ctx.fillStyle = '#0f766e';
      ctx.beginPath(); ctx.arc(raPt[0], raPt[1], 3.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.3; ctx.stroke();
      ctx.restore();
    };

    if (rec.pair) {
      const y = rec.pair.x;
      ctx.save();
      ctx.strokeStyle = '#0d9488'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
      if (rec.pair.paths) { ctx.globalAlpha = 0.53; ctx.lineWidth = 1.4; }
      const pList = rec.pair.paths || (rec.pair.plan ? [rec.pair.plan] : []);
      for (const path of pList) {
        if (!path || !path.length) continue;
        ctx.beginPath();
        path.forEach(([ps, pl], i) => (i ? ctx.lineTo(...f2s(ps, pl)) : ctx.moveTo(...f2s(ps, pl))));
        ctx.stroke();
        if (rec.pair.paths) {
          const end = f2s(...path[path.length - 1]);
          ctx.beginPath(); ctx.arc(end[0], end[1], 3, 0, 2 * Math.PI); ctx.stroke();
        }
      }
      ctx.restore();
      drawEgo(y[0], y[1], y[4], Math.atan(Sample_Spec.wheelbase * y[5]), false, true);
      ctx.save(); ctx.fillStyle = '#115e59'; ctx.textAlign = 'center'; ctx.font = 'bold 11px sans-serif';
      const [px, py] = f2s(y[0] + 1.2, y[1]);
      ctx.fillText('Agent', px, py + pxPerM * 1.0 + 9); ctx.restore();
    }

    // Route-1 + Belief-Space: Published Interactive Agent Modal Branches & Expected Trajectory
    if (viewCtx.interactiveAgents && viewCtx.interactiveAgents.length) {
      for (const ag of viewCtx.interactiveAgents) {
        const expPts = ag.expectedStates || [];
        const tg = ag.tGrid || [];
        const mPaths = ag.modalPaths || [];
        const mWeights = ag.modeWeights || [];
        if (mPaths.length >= 2) {
          ctx.save();
          ctx.setLineDash([4, 3]);
          for (let mi = 0; mi < mPaths.length; mi++) {
            const mp = mPaths[mi];
            if (!mp || mp.length < 2) continue;
            const wm = mWeights[mi] ?? 0.5;
            if (wm < 0.05) continue;
            const colRgb = mi === 0 ? '14, 165, 233' : '217, 119, 6';
            ctx.strokeStyle = `rgba(${colRgb}, ${(0.28 + 0.45 * wm).toFixed(2)})`;
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            for (let i = 0; i < mp.length; i++) {
              const [ax, ay] = f2s(mp[i][0], mp[i][1]);
              if (i === 0) ctx.moveTo(ax, ay); else ctx.lineTo(ax, ay);
            }
            ctx.stroke();
          }
          ctx.restore();
        }
        if (expPts.length > 1) {
          ctx.save();
          ctx.strokeStyle = '#0891b2';
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          for (let i = 0; i < expPts.length; i++) {
            const [ax, ay] = f2s(expPts[i][0], expPts[i][1]);
            if (i === 0) ctx.moveTo(ax, ay); else ctx.lineTo(ax, ay);
          }
          ctx.stroke();
          // Highlight conflict window in bright amber
          if (Array.isArray(ag.conflictWindow) && ag.conflictWindow.length === 2 && tg.length === expPts.length) {
            const [cw0, cw1] = ag.conflictWindow;
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 4.2;
            ctx.beginPath();
            let startedCw = false;
            for (let i = 0; i < expPts.length; i++) {
              if (tg[i] >= cw0 - 1e-6 && tg[i] <= cw1 + 1e-6) {
                const [ax, ay] = f2s(expPts[i][0], expPts[i][1]);
                if (!startedCw) { ctx.moveTo(ax, ay); startedCw = true; } else ctx.lineTo(ax, ay);
              }
            }
            if (startedCw) ctx.stroke();
          }
          const lastP = expPts[expPts.length - 1];
          const [lx, ly] = f2s(lastP[0], lastP[1]);
          ctx.fillStyle = '#0e7490';
          ctx.font = 'bold 8.5px "DejaVu Sans Mono", monospace';
          ctx.fillText(`Pub:${ag.role} P_y=${Math.round((ag.yieldProb ?? 0) * 100)}%`, lx + 4, ly - 4);
          ctx.restore();
        }
      }
    }

    if (showObs) drawEgo(sPos, lObs, epsiObs, 0, true);
    drawEgo(sPos, l, epsi, Math.atan(Sample_Spec.wheelbase * kap), false);

    // Route-1 + Route-2 Inner Horizon Scrubber (τ > 0): Lookahead OBB Ghosts for Ego & Published Agents
    if (horizonTau > 1e-4 && plan?.best?.X?.length) {
      const best = plan.best;
      const bestRef = best.env?.p?.turnAt ? (turnRoad.ensure('nav_turn', best.env.p.turnAt, sPos), turnRoad) : ref;
      const mainT = best.tGrid?.length ? best.tGrid[best.tGrid.length - 1] : 0;
      let egoLook = null;
      let inTail = false;
      if (horizonTau <= mainT + 1e-6 || !termDiag?.terminalTail?.length) {
        egoLook = interpTrajAtTau(best.X, best.tGrid || [], horizonTau);
      } else {
        egoLook = interpTrajAtTau(termDiag.terminalTail, termDiag.tailTGrid || [], horizonTau);
        inTail = true;
      }
      const drawLookaheadObb = (sL, lL, eL, roadObj, strokeCol, fillCol, tagTxt) => {
        const wPose = roadObj.frenetToWorld(sL, lL, eL);
        const xBack = -Sample_Spec.rearOverhang, xFront = Sample_Spec.frontReach, halfW = Sample_Spec.wid * 0.5;
        const c = Math.cos(wPose.yaw), sn = Math.sin(wPose.yaw);
        const pt = (lx, ly) => worldToScreen(wPose.X + lx * c - ly * sn, wPose.Y + lx * sn + ly * c);
        const corners = [pt(xBack, -halfW), pt(xFront, -halfW), pt(xFront, halfW), pt(xBack, halfW)];
        ctx.save();
        ctx.beginPath(); ctx.moveTo(corners[0][0], corners[0][1]);
        for (let i = 1; i < 4; i++) ctx.lineTo(corners[i][0], corners[i][1]);
        ctx.closePath();
        ctx.fillStyle = fillCol; ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 2.0; ctx.setLineDash([5, 3]);
        ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
        if (tagTxt) {
          const [cx, cy] = pt(Sample_Spec.comOffset, 0);
          ctx.fillStyle = strokeCol;
          ctx.font = 'bold 9px "DejaVu Sans Mono", monospace';
          ctx.textAlign = 'center';
          ctx.fillText(tagTxt, cx, cy - pxPerM * 1.15 - 4);
        }
        ctx.restore();
        return pt(Sample_Spec.comOffset, 0);
      };

      let egoGhostCenter = null;
      if (egoLook) {
        const eYaw = egoLook.length > 4 ? egoLook[4] : 0;
        egoGhostCenter = drawLookaheadObb(
          egoLook[0], egoLook[1], eYaw, bestRef,
          inTail ? '#7c3aed' : '#0f766e',
          inTail ? 'rgba(124, 58, 237, 0.22)' : 'rgba(15, 118, 110, 0.22)',
          `Ego(τ=${horizonTau.toFixed(2)}s${inTail ? '·Tail' : ''})`
        );
      }

      if (viewCtx.interactiveAgents?.length) {
        for (const ag of viewCtx.interactiveAgents) {
          const agSt = interpTrajAtTau(ag.expectedStates || [], ag.tGrid || [], horizonTau);
          if (agSt) {
            const agCenter = drawLookaheadObb(
              agSt[0], agSt[1], agSt[4] || 0, adRoadCache,
              '#0891b2', 'rgba(8, 145, 178, 0.22)',
              `Agent(τ=${horizonTau.toFixed(2)}s)`
            );
            if (egoGhostCenter && agCenter && egoLook) {
              const dCen = Math.hypot(egoLook[0] - agSt[0], egoLook[1] - agSt[1]);
              ctx.save();
              ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.4; ctx.setLineDash([3, 3]);
              ctx.beginPath(); ctx.moveTo(egoGhostCenter[0], egoGhostCenter[1]); ctx.lineTo(agCenter[0], agCenter[1]); ctx.stroke();
              ctx.setLineDash([]);
              ctx.fillStyle = '#b45309'; ctx.font = 'bold 9px "DejaVu Sans Mono", monospace';
              ctx.fillText(`Δ=${dCen.toFixed(1)}m`, 0.5 * (egoGhostCenter[0] + agCenter[0]) + 4, 0.5 * (egoGhostCenter[1] + agCenter[1]) - 3);
              ctx.restore();
            }
          }
          // Faint modal ghosts at τ
          for (let m = 0; m < (ag.modalPaths || []).length; m++) {
            const mp = interpTrajAtTau(ag.modalPaths[m], ag.tGrid || [], horizonTau);
            if (mp) {
              drawLookaheadObb(mp[0], mp[1], mp[3] || 0, adRoadCache, 'rgba(13, 148, 136, 0.35)', 'rgba(13, 148, 136, 0.05)', '');
            }
          }
        }
      }
    }

    // 6. Steering Gauge
    drawSampleSteeringWheelGauge(ctx, W, H, kap);

    // 7. Multi-Line HUD
    ctx.font = '10.5px "DejaVu Sans Mono", monospace';
    const hit = adObsState.collidingNow;
    const dTxt = Number.isFinite(adObsState.curMinDist) ? `${adObsState.curMinDist.toFixed(2)}m` : '--';
    const krNow = ref.sample(sPos).k;
    const ayNow = v * v * kap;
    const brTag = plan ? `[${displayText(plan.best.branchId)}]` : '[CBF-1L]';
    const brkFlag = (currentCtrl === 'multi_sat_fwd' ? plan?.best?.env?.brake && !plan.best.env.decel && v > 0 : a < -3.5)
      ? ` [⚡${displayText('AEB')} a=${a.toFixed(1)}]`
      : (a < -0.8 ? ` [制动 a=${a.toFixed(1)}]` : '');
    ctx.fillStyle = hit ? '#b91c1c' : (plan && plan.best.branchId === 'BRAKE' ? '#c2410c' : '#1e3a5f');
    ctx.fillText(`${displayText('PLANT')}  s=${sPos.toFixed(1)}m l=${fmt(l, 2)}m v=${v.toFixed(1)}m/s a=${a >= 0 ? '+' : ''}${a.toFixed(1)} e_ψ=${(epsi * 180 / Math.PI).toFixed(1)}° κ_r=${krNow.toFixed(3)} d_min=${dTxt}${hit ? ' [!!COLLISION!!]' : brkFlag}`, 10, 18, W - 20);

    ctx.fillStyle = '#7c3aed';
    if (plan && currentCtrl === 'multi_sat_fwd' && plan.best.channels) {
      const ch = plan.best.channels;
      if (rec.pair) {
        const d = rec.pair;
        const estimate = (b) => b.mean.toFixed(2) + ' ±' + b.radius.toFixed(2);
        ctx.save(); ctx.fillStyle = '#0f766e';
        ctx.fillText(`${d.local ? '非协作 · 6 种预测 · Agent 周期 ' + 5 * d.period + ' ms' : displayText('双 IGO')} · ${d.first ? 'Ego' : 'Agent'} 先行 · Agent ${d.x[2].toFixed(1)} m/s · 车间净距 ${d.gap.toFixed(2)} m · ${d.local ? '预测偏差' : '计划偏差'} ${Number.isFinite(d.residual) ? d.residual.toFixed(2) + ' m' : '待更新'} · 换序 ${d.flips} 次 · ${onExit && sPos >= split ? '已分流' : d.stable >= 200 ? '稳定跟驰' : '交互中'}`, 10, ch.noise ? 94 : 64, W - 20);
        ctx.fillStyle = '#1d4ed8';
        ctx.fillText(`激进指数 · Ego ${d.ego.toFixed(2)}  估 Agent ${estimate(d.egoBelief)}    |    Agent ${d.agent.toFixed(2)}  估 Ego ${estimate(d.agentBelief)}    · ${d.conflict || '顺序一致'} · 累计分歧 ${d.conflicts} 帧`, 10, ch.noise ? 109 : 79, W - 20);
        if (d.local) {
          ctx.fillStyle = '#0f766e';
          const yHud = ch.noise ? 124 : 94;
          const navLabel = !p.nav_right ? '导航直行' : d.decision?.target
            ? (d.decision.reroute ? d.decision.reroute + ' · 改走 ' : '') + d.decision.exit + ' 号岔口右转 ' + Math.max(0, d.decision.target - sPos).toFixed(0) + ' m'
            : '无可达岔口 · 继续直行';
          const trend = (tv) => (tv > 0.025 ? '↑' : tv < -0.025 ? '↓' : '');
          const attention = d.decision?.loads
            ? displayText('入口占用权重') + ' ' + d.decision.loads.map((lv, i) => Math.round(100 * lv) + '%' + trend(d.decision.trends[i])).join(' / ') +
              ' · 回中意愿 ' + Math.round(100 * d.decision.merge) + '% · '
            : '';
          ctx.fillText('Agent ' + displayText('动态权重') + ' ' + d.move.toFixed(3) + '   ' + displayText('静态权重') + ' ' + (1 - d.move).toFixed(3) + '   ·   ' + (d.decision ? attention + navLabel + ' · ' + d.decision.reason : '车身占用始终保留'), 10, yHud, W - 20);
        }
        if (d.flowMode) {
          ctx.fillStyle = '#92400e';
          ctx.fillText(`Agent 行为扰动 · ${['关', '均匀', '双峰', '稀疏'][d.flowMode]} · ${d.scale.toFixed(2)} s · 连续稳定 ${(d.stable * 0.005).toFixed(2)} s · 中断 ${d.breaks} 次`, 10, (ch.noise ? 124 : 94) + (d.local ? 15 : 0), W - 20);
        }
        ctx.restore();
      }
      if (ch.noise) {
        const ns = ch.noise;
        const u = ns.updates.filter((uu) => uu.obs.s >= sPos).sort((aa, bb) => aa.obs.s - bb.obs.s)[0] ?? ns.updates[0];
        const text = u ? `青框 包络 ±${u.radius.toFixed(2)}m   估计 A=${u.amp.toFixed(2)}m T=${u.period ? u.period.toFixed(2) + 's' : '待辨识'}   ηL=${ns.etaMu.toFixed(2)} ηC=${ns.etaMuC.toFixed(2)}` : '直通对照';
        ctx.save(); ctx.fillStyle = '#075985';
        ctx.fillText('粉框 观测   ' + text, 10, 64, W - 20);
        const f = ch.C4?.forecast;
        if (plan.best.env?.predictNoise && !plan.best.env?.brake) {
          const line = f ? `预计到达 ${f.eta.toFixed(2)}s · 避让需 ${f.required.toFixed(2)}s · 预测裕量 ${f.reserve.toFixed(2)}m · 建议上限 ${f.vCap.toFixed(1)}m/s`
            : '预测调速 · 当前无需额外限速';
          ctx.fillText(line, 10, 79, W - 20);
        }
        ctx.restore();
      }
      const resolvedEval = resolveEval(rec);
      if (resolvedEval) {
        const z = resolvedEval, att = z.attention;
        const pct = (...keys) => Math.round(100 * Math.max(...keys.map((k) => att[k] ?? 0))) + '%';
        const line = (ch.noise ? 94 : 64) + (rec.pair ? 30 + (rec.pair.local ? 15 : 0) + (rec.pair.flowMode ? 15 : 0) : 0);
        ctx.save(); ctx.fillStyle = '#475569';
        ctx.fillText(z.gain ? displayText('评价注意力') + ' · 障碍 ' + pct('obstacle', 'gapRisk') + '   路缘 ' + pct('edge', 'curbRisk') +
          '   交互 ' + pct('response', 'lanePeer', 'order') + '   速度损失 ' + pct('speed') + '   舒适 ' + pct('ay', 'acceleration', 'steering') +
          '   导航 ' + pct('route') + '   一致性 ' + pct('pathChange', 'steerChange', 'previewChange') : '评价记忆关闭', 10, line, W - 20);
        ctx.restore();
      }
      const mfTag = `MF${ch.mfFrames ?? 1}`;
      const jTag = (ch.nModes ?? 1) > 1 ? `·${ch.nModes}解联合` : '';
      const b3Eff = ch.b3Cap ?? (p.c4_sat ?? 0.064);
      const satTxt = `b1/2/3=${(ch.sat1Mul ?? 1).toFixed(2)}/${(ch.sat2Mul ?? 1).toFixed(2)}/${b3Eff.toFixed(3)}`;
      const rounds = (ch.leadTrace ?? []).map((t) => t.selected).filter(Number.isFinite);
      const times = rounds.length > 1 ? rounds.map((t) => t.toFixed(2)).join('→') : (ch.tauLead ?? 0).toFixed(2);
      const preview = plan.best.env?.brake ? '' : `预瞄 ${times}s / ${(ch.C4?.lead ?? 0).toFixed(1)}m  μ=${(ch.leadMean ?? 0).toFixed(2)}s 上限=${(ch.leadCap ?? 0).toFixed(2)}s`;
      const tag = plan.best.env?.brake ? (v < 0.01 ? '[HOLD]' : plan.best.env.decel ? '[减速重评]' : displayText('[AEB]')) : ((ch.preSteerRem ?? 0) > 0.02 ? `[原地打轮 ${ch.preSteerRem.toFixed(1)}s]` : `[${displayText('IGO')}·${mfTag}${jTag}]`);
      ctx.fillText(`${tag} ${preview}  ${satTxt} | 限速=${(ch.C3 ?? 0).toFixed(1)}m/s | ${(plan.solveMs ?? 0).toFixed(2)}ms`, 10, 33, W - 20);
    } else if (plan) {
      const bNames = plan.candidates.map((c) => displayText(c.branchId)).join('/');
      ctx.fillText(`${displayText('iLQR')}  s∈[${sPos.toFixed(0)},${(sPos + sSight).toFixed(0)}m] 子问题=${plan.candidates.length}(${bNames}) 胜出=${brTag} | 外×内=${p.outer_iters}×${p.inner_iters} | 耗时=${(plan.solveMs ?? 0).toFixed(2)}ms`, 10, 33, W - 20);
    } else {
      ctx.fillText(`${wording('SINGLE 单环第6章双CBF饱和前推', '大模型自适应 + 双 CBF')} | 障碍=${adObsState.list.length} 已避=${adObsState.avoided} 撞=${adObsState.collisions}`, 10, 33, W - 20);
    }

    ctx.fillStyle = '#b91c1c';
    ctx.fillText(`${wording('INNER', '执行')}  κ̇=${fmt(rec.act_cmd, 3)}→${fmt(rec.act_real, 3)} | j=${fmt(rec.j_cmd || 0, 1)}→${fmt(rec.j_real || 0, 1)} m/s³ | a_y=${ayNow.toFixed(2)}/${(p.ay_max ?? 4.5).toFixed(1)} | 方向盘=${sampleSteerWheelDeg(kap) >= 0 ? '+' : ''}${Math.round(sampleSteerWheelDeg(kap))}°`, 10, 48, W - 20);
  }

  // ---- Oscilloscope Renderer ----
  function fitCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }
  function getScopeWindow() {
    if (!simData.length) return { tStart: 0, tEnd: SCOPE_WIN_SEC, winData: [] };
    const tLatest = simData[simData.length - 1].t;
    const tEnd = Math.max(SCOPE_WIN_SEC, tLatest);
    const tStart = Math.max(0, tEnd - SCOPE_WIN_SEC);
    const winData = simData.filter((r) => r.t >= tStart - 1e-6);
    return { tStart, tEnd, winData };
  }
  let stDiagramMode = false;

  function drawSTDiagram(ctx, w, h) {
    const rec = simData[viewIdx];
    const viewCtx = getViewContext(rec);
    const plan = viewCtx.plan;
    const best = plan && plan.best;
    const agents = viewCtx.agents || [];
    const obsList = viewCtx.obstacles || [];
    const td = viewCtx.terminalDiag || null;

    const padL = 44, padR = 12, padT = 12, padB = 22;
    const pw = Math.max(20, w - padL - padR), ph = Math.max(20, h - padT - padB);
    ctx.fillStyle = '#fafaf8';
    ctx.fillRect(0, 0, w, h);

    if (!best || !best.X || best.X.length < 2) {
      ctx.fillStyle = '#64748b'; ctx.font = '11px var(--sans)';
      ctx.fillText('ST 时空图：等待规划轨迹...', padL + 8, padT + 22);
      return;
    }

    const egoX = best.X;
    const egoT = best.tGrid && best.tGrid.length === egoX.length
      ? best.tGrid
      : egoX.map((_, i) => i * 0.05);
    const s0 = egoX[0][0];
    const tail = (td && Array.isArray(td.terminalTail)) ? td.terminalTail : [];
    const tailT = (td && Array.isArray(td.tailTGrid)) ? td.tailTGrid : [];
    const brk = (td && Array.isArray(td.brakeCertTraj)) ? td.brakeCertTraj : [];

    let tMax = Math.max(3.5, egoT[egoT.length - 1] || 3.5);
    if (tailT.length) tMax = Math.max(tMax, tailT[tailT.length - 1]);
    let sMax = Math.max(30.0, (egoX[egoX.length - 1][0] - s0) + 6.0);
    if (tail.length) sMax = Math.max(sMax, (tail[tail.length - 1][0] - s0) + 4.0);
    sMax = Math.min(120.0, sMax);
    const sMin = -4.0;

    const toX = (tau) => padL + (clampVal(tau, 0, tMax) / Math.max(1e-3, tMax)) * pw;
    const toY = (ds) => padT + ph - ((clampVal(ds, sMin, sMax) - sMin) / Math.max(1e-3, sMax - sMin)) * ph;

    // Grid & axes
    ctx.strokeStyle = '#e5e7eb'; ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const gy = padT + (ph * k) / 4;
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
      const gv = sMax - ((sMax - sMin) * k) / 4;
      ctx.fillStyle = '#64748b'; ctx.font = '9.5px "DejaVu Sans Mono", monospace'; ctx.textAlign = 'right';
      ctx.fillText(gv.toFixed(0) + 'm', padL - 4, gy + 3);
    }
    for (let k = 0; k <= 5; k++) {
      const gx = padL + (pw * k) / 5;
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, h - padB); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.textAlign = 'center';
      ctx.fillText(((tMax * k) / 5).toFixed(1) + 's', gx, h - 6);
    }
    ctx.textAlign = 'left';

    // Static obstacles horizontal occupancy bands (within +/-1.8m of ego s=0 lane)
    for (const o of obsList) {
      if ((o.vx && Math.abs(o.vx) > 0.1) || (o.dynMode && o.dynMode !== 'static')) continue;
      const ds = o.s - s0;
      const hl = (o.len || 4.5) * 0.5 + 2.0;
      if (ds + hl < sMin || ds - hl > sMax) continue;
      const yTop = toY(ds + hl), yBot = toY(ds - hl);
      ctx.fillStyle = Math.abs(o.l) < 1.3 ? 'rgba(239, 68, 68, 0.14)' : 'rgba(148, 163, 184, 0.14)';
      ctx.fillRect(padL, yTop, pw, Math.max(2, yBot - yTop));
    }

    // Dynamic / interactive agent space-time occupancy polygons
    for (const ag of agents) {
      const est = ag.expectedStates || [];
      const tg = ag.tGrid || [];
      if (est.length < 2 || tg.length < 2) continue;
      const cw = ag.conflictWindow;
      const hl = 2.4 + 2.0;
      ctx.beginPath();
      for (let i = 0; i < est.length && i < tg.length; i++) {
        const px = toX(tg[i]), py = toY(est[i][0] - s0 + hl);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (let i = Math.min(est.length, tg.length) - 1; i >= 0; i--) {
        ctx.lineTo(toX(tg[i]), toY(est[i][0] - s0 - hl));
      }
      ctx.closePath();
      ctx.fillStyle = cw ? 'rgba(245, 158, 11, 0.24)' : 'rgba(8, 145, 178, 0.18)';
      ctx.fill();
      ctx.strokeStyle = cw ? '#d97706' : '#0891b2';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < est.length && i < tg.length; i++) {
        const px = toX(tg[i]), py = toY(est[i][0] - s0);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Highlight conflict window vertical band
      if (cw && cw.length === 2) {
        const cx0 = toX(cw[0]), cx1 = toX(cw[1]);
        ctx.fillStyle = 'rgba(245, 158, 11, 0.18)';
        ctx.fillRect(cx0, padT, Math.max(3, cx1 - cx0), ph);
      }
    }

    // Route-2 brake certificate trajectory (dotted red)
    if (brk.length >= 2) {
      const tBrk0 = egoT[egoT.length - 1] || 0;
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = '#dc2626'; ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let i = 0; i < brk.length; i++) {
        const px = toX(tBrk0 + i * 0.02), py = toY(brk[i][0] - s0);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Route-2 nominal terminal tail (dashed purple)
    if (tail.length >= 2 && tailT.length >= 2) {
      ctx.save();
      ctx.setLineDash([5, 3]);
      ctx.strokeStyle = '#7c3aed'; ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i < tail.length && i < tailT.length; i++) {
        const px = toX(tailT[i]), py = toY(tail[i][0] - s0);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Ego planned S-T curve (bold blue)
    ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i < egoX.length; i++) {
      const px = toX(egoT[i]), py = toY(egoX[i][0] - s0);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Synced inner scrubber τ cursor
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
    const sc = SCOPES[scopeIdx];
    const canvas = document.getElementById(`scope${scopeIdx}`);
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    if (!simData.length) return;

    const padL = 46, padR = 10, padT = 8, padB = 20;
    const pw = w - padL - padR, ph = h - padT - padB;
    const { tStart, tEnd, winData } = getScopeWindow();
    const tSpan = Math.max(1e-3, tEnd - tStart);

    const activeSeries = sc.series.filter((sr) => (!sr.peer || hasPair()) && (!sr.isObs || showObs));
    let yMin = Infinity, yMax = -Infinity;
    for (let i = 0; i < winData.length; i++) {
      for (const sr of activeSeries) {
        const v = sr.get(winData[i]);
        if (Number.isFinite(v)) {
          if (v < yMin) yMin = v;
          if (v > yMax) yMax = v;
        }
      }
    }
    if (!Number.isFinite(yMin)) { yMin = -1; yMax = 1; }
    yMin = Math.max(yMin, -50000); yMax = Math.min(yMax, 50000);
    if (Math.abs(yMax - yMin) < 0.05) { const mid = 0.5 * (yMin + yMax); yMin = mid - 0.5; yMax = mid + 0.5; }
    const padY = (yMax - yMin) * 0.12;
    yMin -= padY; yMax += padY;

    const toX = (t) => padL + ((t - tStart) / tSpan) * pw;
    const toY = (v) => padT + ph - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * ph;

    ctx.strokeStyle = '#ecebe6'; ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const gy = padT + (ph * k) / 4;
      ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padR, gy); ctx.stroke();
      const gv = yMax - ((yMax - yMin) * k) / 4;
      ctx.fillStyle = '#64748b'; ctx.font = '9.5px "DejaVu Sans Mono", monospace'; ctx.textAlign = 'right';
      ctx.fillText(Math.abs(gv) >= 1000 ? gv.toFixed(0) : gv.toFixed(2), padL - 4, gy + 3);
    }
    for (let k = 0; k <= 4; k++) {
      const gx = padL + (pw * k) / 4;
      ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, h - padB); ctx.stroke();
      ctx.fillStyle = '#64748b'; ctx.textAlign = 'center';
      ctx.fillText((tStart + (tSpan * k) / 4).toFixed(1) + 's', gx, h - 6);
    }
    ctx.textAlign = 'left';

    if (yMin < 0 && yMax > 0) {
      const zy = toY(0);
      ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, zy); ctx.lineTo(w - padR, zy); ctx.stroke();
    }
    if (sc.refLines) {
      sc.refLines.forEach((rl) => {
        if (rl.val >= yMin && rl.val <= yMax) {
          const ry = toY(rl.val);
          ctx.strokeStyle = rl.color; ctx.setLineDash([3, 3]); ctx.lineWidth = 0.85;
          ctx.beginPath(); ctx.moveTo(padL, ry); ctx.lineTo(w - padR, ry); ctx.stroke();
          ctx.setLineDash([]);
        }
      });
    }
    ctx.strokeStyle = '#cbd5e1'; ctx.strokeRect(padL, padT, pw, ph);

    const ordered = [...activeSeries].sort((a, b) => (b.isObs ? 1 : 0) - (a.isObs ? 1 : 0));
    for (const sr of ordered) {
      ctx.save();
      ctx.strokeStyle = sr.color;
      if (sr.dash) ctx.setLineDash(sr.dash);
      ctx.globalAlpha = sr.isObs ? 0.68 : 1.0;
      ctx.lineWidth = sr.isObs ? 1.1 : 1.65;
      ctx.beginPath();
      winData.forEach((r, idx) => {
        const px = toX(r.t), py = toY(sr.get(r));
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      if (winData.length && !sr.isObs) {
        const last = winData[winData.length - 1];
        ctx.fillStyle = sr.color;
        ctx.beginPath(); ctx.arc(toX(last.t), toY(sr.get(last)), 2.6, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }

    const viewRec = simData[viewIdx];
    if (viewRec && viewRec.t >= tStart && viewRec.t <= tEnd) {
      const centerX = toX(viewRec.t);
      ctx.strokeStyle = '#1b1e23'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(centerX, padT); ctx.lineTo(centerX, h - padB); ctx.stroke();
    }

    if (hoverIdx !== null && simData[hoverIdx]) {
      const hr = simData[hoverIdx];
      if (hr.t >= tStart && hr.t <= tEnd) {
        const hx = toX(hr.t);
        ctx.strokeStyle = '#1d4ed8'; ctx.setLineDash([2, 2]); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, h - padB); ctx.stroke();
        ctx.setLineDash([]);
        for (const sr of activeSeries) {
          ctx.fillStyle = sr.color;
          ctx.beginPath(); ctx.arc(hx, toY(sr.get(hr)), 2.8, 0, Math.PI * 2); ctx.fill();
        }
      }
    }
  }

  // ---- Telemetry, SatMonitor, EvalBox, V1-V5 Diagnostics ----
  function updateMonitorPanels() {
    if (!simData.length) return;
    const rec = simData[viewIdx];
    document.getElementById('timeReadout').textContent = `t = ${rec.t.toFixed(2)} s`;
    const scrubber = document.getElementById('timeScrubber');
    scrubber.max = Math.max(0, simData.length - 1);
    scrubber.value = viewIdx;

    // Update inner horizon scrubber (τ) bounds & readout
    const viewCtx = getViewContext(rec);
    const { mainT, maxTau } = getHorizonBounds(viewCtx);
    const hScrub = document.getElementById('horizonScrubber');
    const hBadge = document.getElementById('horizonBadge');
    const hRead = document.getElementById('horizonReadout');
    if (hScrub) {
      const stepsMax = Math.max(1, Math.round(maxTau * 20));
      hScrub.max = stepsMax;
      if (horizonTau > maxTau) horizonTau = maxTau;
      hScrub.value = Math.round(horizonTau * 20);
      hBadge.textContent = `τ=${horizonTau.toFixed(2)}s`;
      if (horizonTau <= 1e-4) {
        hRead.textContent = `前瞻上限 ${maxTau.toFixed(1)}s`;
      } else {
        const inTail = horizonTau > mainT + 1e-6 && Boolean(viewCtx.terminalDiag?.terminalTail?.length);
        const ag0 = viewCtx.interactiveAgents?.[0];
        const inCw = ag0?.conflictWindow && horizonTau >= ag0.conflictWindow[0] && horizonTau <= ag0.conflictWindow[1];
        hRead.textContent = `${inTail ? '终端尾段' : '主规划段'}${inCw ? ' · ⚠冲突窗' : ''}`;
      }
    }

    const ay = rec.s[2] * rec.s[2] * rec.s[5];
    const swDeg = sampleSteerWheelDeg(rec.s[5]);
    const hit = adObsState.collidingNow;
    const dStr = Number.isFinite(adObsState.curMinDist) ? `${adObsState.curMinDist.toFixed(2)}m` : '--';
    const br = adPlanner.lastPlan ? adPlanner.lastPlan.best.branchId : 'CBF';
    const metrics = [
      { lbl: `速度 v / 分支[${displayText(br)}]`, val: `${rec.s[2].toFixed(1)}m/s (${rec.s[3] >= 0 ? '+' : ''}${rec.s[3].toFixed(1)})`, danger: rec.s[3] < -5.0 },
      { lbl: displayText('当前障碍净距'), val: hit ? 'COLLISION!' : dStr, danger: hit || (Number.isFinite(adObsState.curMinDist) && adObsState.curMinDist < 0.35) },
      { lbl: '横加 a_y / 方向盘', val: `${fmt(ay, 2)} / ${swDeg >= 0 ? '+' : ''}${Math.round(swDeg)}°`, danger: Math.abs(ay) > (params.ay_max ?? 4.5) + 0.5 },
      { lbl: '双通道 κ̇ / j', val: `${fmt(rec.act_real, 3)} / ${fmt(rec.j_real || 0, 1)}`, danger: Math.abs(rec.act_real - rec.act_cmd) > 0.04 },
    ];
    document.getElementById('metricsGrid').innerHTML = metrics.map((it) => `
      <div class="metric-cell">
        <div class="metric-lbl" title="${it.lbl}">${it.lbl}</div>
        <div class="metric-val ${it.danger ? 'danger' : ''}">${it.val}</div>
      </div>
    `).join('');

    document.getElementById('satMonitor').innerHTML = (rec.satInfo || []).map((si) => {
      const ratio = si.lim > 1e-9 ? Math.abs(si.arg) / si.lim : 1;
      const pct = Math.min(100, ratio * 100);
      const isSat = ratio >= 0.995;
      return `
        <div class="sat-row">
          <span>${displayText(si.name)}</span>
          <div class="sat-bar-wrap"><div class="sat-bar-fill ${isSat ? 'saturated' : ''}" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="sat-badge ${isSat ? 'saturated' : ''}">${isSat ? 'SAT' : 'LIN'}</span>
          <span style="text-align:right; color:#64748b;">${Math.min(999, Math.round(ratio * 100))}%</span>
        </div>
      `;
    }).join('');
  }

  const evaluationNames = {
    gapRisk: '最小障碍间距风险', obstacle: '障碍间距损失', edge: '路缘间距损失', curbRisk: '最小路缘距离风险',
    response: '对手响应', order: '通行顺序', followDrop: '跟车限速反转',
    uncertainty: '预测余量不足', pressure: '噪声调速压力', noiseAccel: '扰动下的加速度', noiseJerk: '扰动下的加加速度',
    duration: '行驶时间', speed: '速度损失', acceleration: '纵向加速度', steering: '转向指令变化',
    lateral: '横向移动', centering: '回中偏差', deviation: '交互横向偏移', terminal: '终点偏差',
    turnUse: '右转道占用', turnEnd: '终点右转道占用', ay: '横向加速度', peak: '横向加速度峰值',
    pathChange: '跨帧轨迹偏差', steerChange: '首步转向偏差', previewChange: '预瞄时间变化',
    anchorL: '历史横向误差', anchorYaw: '历史航向误差', anchorV: '历史速度误差',
    progress: '车道进度收益', laneAccel: '车道纵向舒适性', laneAy: '车道横向舒适性', lanePeer: '车道交互代价',
    laneGap: '车道障碍间距', laneEdge: '车道路缘间距', route: '导航收益', switchCost: '换道代价', commitment: '延续换道收益',
  };
  const evalSelect = document.getElementById('evalSelect');
  evalSelect.innerHTML = Object.entries(evaluationNames).map(([k, name]) => `<option data-term value="${k}">${name}</option>`).join('');
  function drawEvaluationHistory() {
    const box = document.getElementById('evalBox'), rec = simData[viewIdx];
    const z = resolveEval(rec);
    box.hidden = !z || currentCtrl !== 'multi_sat_fwd';
    if (box.hidden || !box.open) return;
    const k = evalSelect.value || 'gapRisk', r = z.rates[k];
    const scale = document.getElementById('evalScale');
    scale.value = evalScales?.[k] ?? 1;
    document.getElementById('evalMultiplier').textContent = (+scale.value).toFixed(1) + ' 倍';
    const v = (n) => (Number.isFinite(n) ? n.toFixed(2) : '--');
    const pct = (n) => Math.round((n || 0) * 100) + '%';
    document.getElementById('evalReadout').textContent =
      `建立 ${v(r?.up)} s · 衰减 ${v(r?.down)} s · 周期 ${r?.cycle ? v(r.cycle) + ' s' : '未确认'}\n原值 ${v(z.raw?.[k])} · 平滑值 ${v(z.filtered?.[k])} · 注意力 ${pct(z.attention?.[k])}`;
    const cv = document.getElementById('evalChart'), g = cv.getContext('2d');
    g.clearRect(0, 0, 540, 144);
    g.strokeStyle = '#cbd5e1'; g.lineWidth = 1; g.beginPath();
    for (const y of [8, 72, 136]) { g.moveTo(0, y); g.lineTo(540, y); }
    g.stroke();
    for (const [field, color] of [['normalized', '#94a3b8'], ['attention', '#0f766e']]) {
      g.strokeStyle = color; g.lineWidth = 3; g.beginPath();
      let first = true;
      for (let i = viewIdx; i >= 0 && rec.t - simData[i].t <= 6; i--) {
        const q = resolveEval(simData[i]);
        if (!q) break;
        const x = 540 - 90 * (rec.t - simData[i].t), y = 136 - 128 * (q[field]?.[k] ?? 0);
        if (first) g.moveTo(x, y); else g.lineTo(x, y);
        first = false;
      }
      g.stroke();
    }
  }
  evalSelect.addEventListener('change', drawEvaluationHistory);
  document.getElementById('evalBox').addEventListener('toggle', drawEvaluationHistory);
  document.getElementById('evalScale').addEventListener('input', (e) => {
    const k = evalSelect.value;
    const val = clampVal(+e.target.value, 0.5, 3);
    evalScales[k] = val;
    document.getElementById('evalMultiplier').textContent = val.toFixed(1) + ' 倍';
    postApi('/api/param', { key: 'eval_scale_item', val: { k, v: val } });
  });

  // V1-V5 UI sync & diagnostics
  const getModeNum = (key, defVal, maxVal) => clampVal(Math.round(Number(params[key] ?? defVal)), 0, maxVal);
  function syncModerationUI() {
    const box = document.getElementById('igoModBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const mode = getModeNum('igo_moderation', 3, 3);
    document.querySelectorAll('#igoModGroup .mod-btn').forEach((btn) => {
      const selected = Number(btn.dataset.mode) === mode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
  }
  function formatModerationEntry(e) {
    const why = IGO_MOD_WHY_ZH[e.why] || e.why;
    const dTxt = e.worst != null ? ` 最大退化比=${e.worst.toFixed(2)}` : '';
    const act = !e.hasAnchor && !e.ok ? '继续寻找可行解'
      : e.mode === 1 && !e.ok ? '只观察，未干预' : (IGO_MOD_ACTION_ZH[e.action] || e.action);
    const ext = e.extra > 0 ? ` (+${e.extra}次前推)` : '';
    return `t=${e.t.toFixed(2)}s 第${e.it + 1}轮 · ${why}${dTxt} → ${act}${ext}`;
  }
  function updateModerationDiagnostics() {
    const box = document.getElementById('igoModBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const rec = simData[viewIdx], m = rec?.moderation;
    const isHist = viewIdx < simData.length - 1;
    const viewTag = document.getElementById('igoModViewTag');
    viewTag.textContent = isHist && rec ? `回看 t=${rec.t.toFixed(2)}s` : '实时';
    viewTag.classList.toggle('hist', isHist);
    const cEl = document.getElementById('igoModChecks');
    const iEl = document.getElementById('igoModInterv');
    const eEl = document.getElementById('igoModExtra');
    const diagEl = document.getElementById('igoModDiag');
    if (!m) {
      cEl.textContent = '--'; iEl.textContent = '--'; eEl.textContent = '--';
      diagEl.textContent = displayText('当前视图帧无 IGO-SF 普通均值记录'); return;
    }
    cEl.textContent = String(m.checks);
    iEl.textContent = `${m.triggers} / ${m.interventions}`;
    eEl.textContent = String(m.extraRollouts);
    if (m.mode === 0) { diagEl.textContent = displayText('原版 · 中庸检查已关闭'); return; }
    if (!m.lastCheck) { diagEl.textContent = displayText(`${m.label} · 尚无 Ego 普通 IGO 均值检查`); return; }
    const lines = [];
    const hasCurFrame = !!m.frameCheck && Math.abs(rec.t - m.frameCheck.t) < 0.055;
    const cur = hasCurFrame ? m.frameCheck : m.lastCheck;
    lines.push(`${hasCurFrame ? '本次检查' : '最近检查'} · ${formatModerationEntry(cur)}`);
    if (m.lastTriggered && (m.lastTriggered.step !== cur.step || m.lastTriggered.it !== cur.it)) {
      lines.push(`最近超限 · ${formatModerationEntry(m.lastTriggered)}`);
    }
    const parts = [];
    if (m.yields > 0) parts.push(`让步 ${m.yields}`);
    for (const [k, lbl] of [['holdL', '固定横向'], ['holdV', '固定速度节点'], ['holdC', '固定控制参数'], ['half', '1/2步'], ['quarter', '1/4步'], ['revert', '回滚']]) {
      if (m.actionCounts?.[k] > 0) parts.push(`${lbl} ${m.actionCounts[k]}`);
    }
    if (parts.length > 0) lines.push(`累计处理 · ${parts.join(' · ')}`);
    else if (m.mode === 1 && m.triggers > 0) lines.push(`只观察 · 累计超限 ${m.triggers} 次（未干预分布）`);
    diagEl.textContent = displayText(lines.join('\n'));
  }

  function syncFocusUI() {
    const box = document.getElementById('igoFocusBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const mode = getModeNum('igo_focus', 2, 2);
    document.querySelectorAll('#igoFocusGroup .focus-btn').forEach((btn) => {
      const selected = Number(btn.dataset.focus) === mode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
  }
  function formatFocusNodes(nodes, prefix) {
    if (!nodes || !nodes.length) return `${prefix}: 无`;
    const idxs = nodes.map((n) => n.idx).join(',');
    const sLo = Math.min(...nodes.map((n) => n.s)), sHi = Math.max(...nodes.map((n) => n.s));
    const sTxt = Math.abs(sHi - sLo) < 0.5 ? `s=${sLo.toFixed(0)}m` : `s=${sLo.toFixed(0)}~${sHi.toFixed(0)}m`;
    return `${prefix}[${idxs}] ${sTxt}`;
  }
  function updateFocusDiagnostics() {
    const box = document.getElementById('igoFocusBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const rec = simData[viewIdx], f = rec?.focus;
    const isHist = viewIdx < simData.length - 1;
    const viewTag = document.getElementById('igoFocusViewTag');
    viewTag.textContent = isHist && rec ? `回看 t=${rec.t.toFixed(2)}s` : '实时';
    viewTag.classList.toggle('hist', isHist);
    const rEl = document.getElementById('igoFocusRepairs');
    const aEl = document.getElementById('igoFocusAdopted');
    const dEl = document.getElementById('igoFocusDelay');
    const diagEl = document.getElementById('igoFocusDiag');
    if (!f) {
      rEl.textContent = '--'; aEl.textContent = '--'; dEl.textContent = '--';
      diagEl.textContent = displayText('当前视图帧无 IGO-SF 动作焦点记录'); return;
    }
    rEl.textContent = `${f.repairGenerated} / ${f.repairImproved}`;
    aEl.textContent = String(f.repairAdopted);
    dEl.textContent = `${f.delayEvaluated} / ${f.delayAdopted}`;
    if (f.mode === 0) { diagEl.textContent = displayText('关闭 · 不做局部修复和延后换道'); return; }
    const cur = (f.frame && Math.abs(rec.t - f.frame.t) < 0.055) ? f.frame : (f.lastFrame || f.lastActive);
    if (!cur) { diagEl.textContent = displayText(`${f.label} · 等待 Ego 规划帧诊断`); return; }
    const lines = [];
    const issueLbl = IGO_FOCUS_ISSUE_ZH[cur.issue] || cur.issue;
    const reasonTag = cur.reason ? `/${cur.reason}` : '';
    const sTag = cur.focusS != null ? ` · 焦点 s=${cur.focusS.toFixed(1)}m(Δ${cur.deltaS >= 0 ? '+' : ''}${(cur.deltaS ?? 0).toFixed(1)}m)` : '';
    lines.push(`主问题 · ${issueLbl}${reasonTag} 强度=${(cur.intensity ?? 0).toFixed(2)}${sTag}`);
    if ((cur.lNodes && cur.lNodes.length) || (cur.vNodes && cur.vNodes.length)) {
      lines.push(`上游节点 · ${formatFocusNodes(cur.lNodes, 'L')} | ${formatFocusNodes(cur.vNodes, 'V')}`);
    }
    lines.push(f.mode === 1
      ? `只观察 · 触发条件 ${f.repairTriggers} 次（未生成子样本）`
      : `修复 · 快算可行 ${f.repairFeasible} 条 · 精算择优 ${f.repairExactAdopted} 帧`);
    if (cur.delaySpec) {
      const ds = cur.delaySpec;
      const st = cur.delayAdopted ? '已采纳' : (cur.delayFeasible > 0 ? '可行备选' : '未通过');
      lines.push(`延后换道 · ${st} · 起点 s=${ds.transFrom.toFixed(1)}m 过渡长度 ${ds.transWidth.toFixed(1)}m v=${ds.entrySpeed.toFixed(1)}m/s (累计 ${f.delayAdopted}/${f.delayTriggers})`);
    } else if (f.delayTriggers > 0 || f.delayAdopted > 0) {
      lines.push(`延后换道 · 累计触发 ${f.delayTriggers} · 评估 ${f.delayEvaluated} · 可行 ${f.delayFeasible} · 采纳 ${f.delayAdopted}`);
    } else {
      lines.push('延后换道 · 未触发');
    }
    diagEl.textContent = displayText(lines.join('\n'));
  }

  function syncWeaveUI() {
    const box = document.getElementById('igoWeaveBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const mode = getModeNum('igo_weave_focus', 2, 2);
    document.querySelectorAll('#igoWeaveGroup .weave-btn').forEach((btn) => {
      const selected = Number(btn.dataset.weave) === mode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
  }
  function formatWeaveActionShort(a) {
    if (!a) return '';
    if (a.kind === 'reverify') return `复验${a.accepted ? '✓' : '×'}`;
    if (a.note === 'SPEED_RECOVER') return `恢复至 ${a.value.toFixed(1)} m/s✓`;
    const tag = a.kind === 'from' ? `起点[${a.segIdx}]` : a.kind === 'lat' ? `横移[${a.segIdx}]` : a.kind === 'width' ? `长度[${a.segIdx}]` : '速度';
    const dTxt = `${a.delta >= 0 ? '+' : ''}${a.delta.toFixed(2)}`;
    const gTxt = a.note === 'RECOVERED' ? '恢复可行' : a.valid ? `G=${a.gain >= 0 ? '+' : ''}${a.gain.toFixed(2)}` : a.rejectReason;
    return `${tag}${dTxt} ${a.kind === 'speed' ? 'm/s' : 'm'}(${gTxt}${a.accepted ? '✓' : '×'})`;
  }
  function updateWeaveDiagnostics() {
    const box = document.getElementById('igoWeaveBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const rec = simData[viewIdx], w = rec?.weave;
    const isHist = viewIdx < simData.length - 1;
    const viewTag = document.getElementById('igoWeaveViewTag');
    viewTag.textContent = isHist && rec ? `回看 t=${rec.t.toFixed(2)}s` : '实时';
    viewTag.classList.toggle('hist', isHist);
    const tEl = document.getElementById('igoWeaveTries');
    const eEl = document.getElementById('igoWeaveExecuted');
    const gEl = document.getElementById('igoWeaveTriggers');
    const diagEl = document.getElementById('igoWeaveDiag');
    if (!w) {
      tEl.textContent = '--'; eEl.textContent = '--'; gEl.textContent = '--';
      diagEl.textContent = displayText('当前视图帧无 WEAVE 动作迭代记录'); return;
    }
    tEl.textContent = `${w.extraRollouts} / ${w.improvedFrames}`;
    eEl.textContent = String(w.executedFrames);
    gEl.textContent = `${w.triggeredFrames} / ${w.revertedFrames}`;
    if (w.mode === 0) { diagEl.textContent = displayText('关闭 · 仅保留原 WEAVE 候选'); return; }
    const hasCurFrame = !!w.frame && w.frame.weaveActive && Math.abs(rec.t - w.frame.t) < 0.055;
    const cur = hasCurFrame ? w.frame : (w.lastActive || w.lastFrame);
    if (!cur || !cur.weaveActive) { diagEl.textContent = displayText(`${w.label} · 尚无连续绕障 (WEAVE) 规划帧`); return; }
    const lines = [];
    if (!hasCurFrame) lines.push(`上次连续绕障 · t=${cur.t.toFixed(2)} s`);
    const po = cur.primaryObs;
    if (po) {
      const phZh = po.phase === 'depart' ? '驶离侧' : '接近侧';
      lines.push(`首要障碍 #${po.id} (s=${po.s.toFixed(1)}m, l=${po.l.toFixed(2)}m · 段${po.segIdx}·${phZh})`);
      const nxTxt = cur.nextObs ? ` | 邻障 ${cur.nextObs.baseGap.toFixed(2)}→${cur.nextObs.finalGap.toFixed(2)}m` : '';
      const cbTxt = cur.finalMetrics ? ` | 边界 ${cur.finalMetrics.curb.toFixed(2)}m` : '';
      lines.push(`预计净距 ${po.baseGap.toFixed(2)}m → ${po.finalGap.toFixed(2)}m${nxTxt}${cbTxt}`);
    } else {
      lines.push('首要障碍 · 无受压障碍');
    }
    if (cur.actions && cur.actions.length) {
      lines.push(`试探 ${cur.rollouts}/${cur.budget} · ${cur.actions.map(formatWeaveActionShort).join(' → ')}`);
    } else {
      lines.push(`试探(${cur.rollouts}/${cur.budget}) · ${w.mode === 1 ? '只观察未前推' : '无需新增试探'}`);
    }
    const stopZh = IGO_WEAVE_STOP_ZH[cur.stopReason] || cur.stopReason;
    const impZh = cur.improved ? '有改善' : (cur.reverted ? '无效回退' : '保持原解');
    const execZh = cur.finalChosen ? `已执行改善方案(${cur.chosenBranch})` : `最终选用 ${cur.chosenBranch || '--'}`;
    const protZh = cur.arbitrationProtected ? ' · 保护同障余量' : '';
    lines.push(`停止 · ${stopZh} · ${impZh} · ${execZh}${protZh}`);
    diagEl.textContent = displayText(lines.join('\n'));
  }

  function syncRouteUI() {
    const box = document.getElementById('igoRouteBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const mode = getModeNum('igo_route_sequence', 2, 2);
    document.querySelectorAll('#igoRouteGroup .route-btn').forEach((btn) => {
      const selected = Number(btn.dataset.route) === mode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
  }
  function updateRouteDiagnostics() {
    const box = document.getElementById('igoRouteBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const rec = simData[viewIdx], r = rec?.route;
    const isHist = viewIdx < simData.length - 1;
    const viewTag = document.getElementById('igoRouteViewTag');
    viewTag.textContent = isHist && rec ? `回看 t=${rec.t.toFixed(2)}s` : '实时';
    viewTag.classList.toggle('hist', isHist);
    const tEl = document.getElementById('igoRouteTries');
    const aEl = document.getElementById('igoRouteAdopted');
    const cEl = document.getElementById('igoRouteCont');
    const diagEl = document.getElementById('igoRouteDiag');
    if (!r) {
      tEl.textContent = '--'; aEl.textContent = '--'; cEl.textContent = '--';
      diagEl.textContent = displayText('当前视图帧无导航连续换道记录'); return;
    }
    tEl.textContent = `${r.extraRollouts} / ${r.triggeredFrames}`;
    aEl.textContent = `${r.feasibleFrames} / ${r.adoptedFrames}`;
    cEl.textContent = `${r.continueFrames} / ${r.withdrawnFrames}`;
    if (r.mode === 0) { diagEl.textContent = displayText('关闭 · 保持 V3 导航仲裁'); return; }
    const cur = r.frame && Math.abs(rec.t - r.frame.t) < 0.055 ? r.frame : null;
    if (!cur) {
      const last = r.lastFrame;
      if (!last) { diagEl.textContent = displayText(`${r.label} · 等待导航规划帧`); return; }
      const trigZh = IGO_ROUTE_TRIGGER_ZH[last.triggerReason] || last.triggerReason;
      diagEl.textContent = displayText(`${r.label} · 最近规划 t=${last.t.toFixed(2)}s · ${trigZh} · 实际执行 ${last.chosenBranch || '--'}`);
      return;
    }
    const trigZh = IGO_ROUTE_TRIGGER_ZH[cur.triggerReason] || cur.triggerReason;
    const stopZh = IGO_ROUTE_STOP_ZH[cur.stopReason] || cur.stopReason;
    const lines = [];
    if (!cur.triggered) {
      const remTxt = cur.remToSolid != null ? ` · 距实线 ${cur.remToSolid.toFixed(1)}m` : '';
      const alignTxt = cur.alignEstimate && cur.alignEstimate.remAfterAlign != null
        ? ` (回中后余 ${cur.alignEstimate.remAfterAlign.toFixed(1)}m)` : '';
      lines.push(`本帧未触发 · ${trigZh}${remTxt}${alignTxt}`);
      lines.push(`实际执行 ${cur.chosenBranch || '--'}${cur.decisionReason ? ' · ' + cur.decisionReason : ''}`);
      const la = r.lastActive;
      if (la && cur.t - la.t > 0.05) {
        const laTrig = IGO_ROUTE_TRIGGER_ZH[la.triggerReason] || la.triggerReason;
        const laMgn = la.crossings && la.crossings.solidMargin != null ? ` · 实线余量 ${la.crossings.solidMargin.toFixed(2)}m` : '';
        lines.push(`历史最近扩展 t=${la.t.toFixed(2)}s (${laTrig}${laMgn} · 当帧选用 ${la.chosenBranch || '--'})`);
      }
      diagEl.textContent = displayText(lines.join('\n')); return;
    }
    const tgtTxt = cur.target != null ? `岔口#${cur.exit}(${cur.target}m) 实线前 ${cur.remToSolid.toFixed(1)}m` : '';
    const alignTxt = cur.alignEstimate && cur.alignEstimate.remAfterAlign != null
      ? ` · 回中后余 ${cur.alignEstimate.remAfterAlign.toFixed(1)}m < 需 ${cur.alignEstimate.needSecondLc.toFixed(1)}m` : '';
    lines.push(`触发 · ${trigZh} · ${tgtTxt}${alignTxt}`);
    if (r.mode === 1) {
      lines.push(`只观察(0/8) · 未新增试算 · 实际执行 ${cur.chosenBranch || '--'}`);
    } else {
      const selTxt = cur.adopted ? `已选用 ${cur.chosenBranch}` : (cur.withdrawn ? `已撤回 → ${cur.chosenBranch}` : `未选用 · 实际执行 ${cur.chosenBranch || '--'}`);
      lines.push(`尝试 ${cur.tried} (新增精算 ${cur.rollouts}/${cur.budget}) · 可行 ${cur.feasible} · ${stopZh} · ${selTxt}`);
    }
    const cr = cur.crossings;
    if (cr) {
      const d1 = cr.div1ClearS != null ? `+1.25 清出 ${cr.div1ClearS.toFixed(1)}m(${cr.div1ClearT.toFixed(2)}s)` : '+1.25 未清出';
      const d2 = cr.div2ClearS != null ? `-1.25 清出 ${cr.div2ClearS.toFixed(1)}m(${cr.div2ClearT.toFixed(2)}s)` : '-1.25 未清出';
      const sm = cr.solidMargin != null ? `实线余量 ${cr.solidMargin.toFixed(2)}m` : '实线余量 --';
      lines.push(`跨线 · ${d1} → ${d2} · ${sm} · 净距 ${cr.minGap.toFixed(2)}m`);
    } else if (cur.trials && cur.trials.length) {
      const firstFail = cur.trials.find((tr) => !tr.valid);
      if (firstFail) lines.push(`跨线 · 无可行两步轨迹 (首拒 ${firstFail.rejectReason || 'INVALID'})`);
    }
    diagEl.textContent = displayText(lines.join('\n'));
  }

  function syncGuidanceUI() {
    const box = document.getElementById('igoGuidanceBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const mode = getModeNum('igo_guidance', 2, 2);
    const bayUse = getModeNum('igo_bay_use', 0, 1);
    document.querySelectorAll('#igoGuidanceGroup .guidance-btn').forEach((btn) => {
      const selected = Number(btn.dataset.guidance) === mode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
    document.querySelectorAll('#igoBayUseGroup .bay-btn').forEach((btn) => {
      const selected = Number(btn.dataset.bay) === bayUse;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
  }
  function fmtChannelsShort(arr) {
    if (!arr || !arr.length) return '无';
    return arr.map((iv) => `[${iv[0].toFixed(1)},${iv[1].toFixed(1)}]`).join(' ');
  }
  function updateGuidanceDiagnostics() {
    const box = document.getElementById('igoGuidanceBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const rec = simData[viewIdx], g = rec?.guidance;
    const isHist = viewIdx < simData.length - 1;
    const viewTag = document.getElementById('igoGuidanceViewTag');
    viewTag.textContent = isHist && rec ? `回看 t=${rec.t.toFixed(2)}s` : '实时';
    viewTag.classList.toggle('hist', isHist);
    const tEl = document.getElementById('igoGuidanceTries');
    const aEl = document.getElementById('igoGuidanceAdopted');
    const cEl = document.getElementById('igoGuidanceChannel');
    const diagEl = document.getElementById('igoGuidanceDiag');
    const grid = document.getElementById('igoGuidanceSignals');
    grid.hidden = true;
    if (!g) {
      tEl.textContent = '--'; aEl.textContent = '--'; cEl.textContent = '--';
      diagEl.textContent = displayText('当前视图帧无道路引导分解记录'); return;
    }
    tEl.textContent = `${g.extraRollouts} / ${g.triggeredFrames}`;
    aEl.textContent = `${g.bayAdoptedFrames} / ${g.waitAdoptedFrames}`;
    const cur = g.frame && Math.abs(rec.t - g.frame.t) < 0.055 ? g.frame : (g.lastFrame || null);
    cEl.textContent = g.mode === 0 ? '关闭'
      : (cur ? `${(cur.laneGuidance ?? 1).toFixed(2)} · ${IGO_GUIDANCE_STATUS_ZH[cur.corridorStatus] || cur.corridorStatus}` : '--');
    if (g.mode === 0) { diagEl.textContent = displayText(`关闭 · 保持 V4 原规划与边界 · 虚线区权限=${g.bayLabel}`); return; }
    if (!cur) { diagEl.textContent = displayText(`${g.label} · 虚线区=${g.bayLabel} · 等待规划帧`); return; }
    const trigZh = IGO_GUIDANCE_TRIGGER_ZH[cur.triggerReason] || cur.triggerReason;
    const stopZh = IGO_GUIDANCE_STOP_ZH[cur.stopReason] || cur.stopReason;
    const statusZh = IGO_GUIDANCE_STATUS_ZH[cur.corridorStatus] || cur.corridorStatus;
    const lines = [];
    lines.push(`${cur.triggered ? '触发' : '未触发'} · ${trigZh} · ${statusZh} · 引导 ${(cur.laneGuidance ?? 1).toFixed(2)} · 虚线=${g.bayLabel}`);
    if (cur.signals) {
      const dims = [
        ['可达性', cur.signals.reachability], ['效率', cur.signals.efficiency],
        ['空间责任', cur.signals.responsibility], ['潜在风险', cur.signals.risk],
        ['可预测性', cur.signals.predictability],
      ];
      grid.hidden = false;
      if (!grid.children.length) {
        for (const h of ['评价项', '置信度 C', '偏差 D', '注意力 A']) {
          const b = document.createElement('b'); b.textContent = h; grid.appendChild(b);
        }
        for (const [name] of dims) {
          const div = document.createElement('div'); div.textContent = name; grid.appendChild(div);
          for (let j = 0; j < 3; j++) grid.appendChild(document.createElement('span'));
        }
      }
      dims.forEach(([, sv], i) => ['C', 'D', 'A'].forEach((key, j) => {
        const cell = grid.children[5 + 4 * i + j];
        if (!cell) return;
        const n = sv?.[key];
        cell.textContent = Number.isFinite(n) ? n.toFixed(2) : '--';
        cell.style.setProperty('--fill', Math.round(100 * (n || 0)) + '%');
      }));
      if (!cur.rightTrafficObserved) lines.push('未观测到右侧交通，保留不确定性');
    }
    if (cur.channels) {
      const bz = cur.channels.bayZone ? `虚线[${cur.channels.bayZone.start.toFixed(0)},${cur.channels.bayZone.solidStart.toFixed(0)}]m` : '无授权虚线区';
      lines.push(`通道 前${fmtChannelsShort(cur.channels.before)} | 障${fmtChannelsShort(cur.channels.atBlock)} | 后${fmtChannelsShort(cur.channels.after)} · ${bz}`);
    }
    if (cur.bayMetrics) {
      const bm = cur.bayMetrics;
      const et = bm.inBayNow ? '已在虚线区' : bm.enterTail != null ? `进入时车尾 ${bm.enterTail.toFixed(1)}m` : '未入虚线';
      const ex = bm.exitNose != null ? `退出时车头 ${bm.exitNose.toFixed(1)}m` : '未退出';
      const em = bm.exitMargin != null ? `实线余 ${bm.exitMargin.toFixed(1)}m` : '实线余 --';
      const intr = bm.maxIntrusion != null ? `最大占用 ${bm.maxIntrusion.toFixed(2)}m` : '';
      lines.push(`预测 · ${et} → ${ex} · ${em} · ${intr}`);
    } else if (cur.waitMetrics) {
      const wm = cur.waitMetrics;
      lines.push(`等待 · 认证停车点 ${wm.stopS.toFixed(1)}m (距障 ${wm.distToObs.toFixed(1)}m · 峰值 ${wm.peakV.toFixed(1)}m/s)`);
    }
    const modePrefix = g.mode === 1 ? '只观察(0/12)' : `试算 ${cur.tried} (新增精算 ${cur.rollouts}/${cur.budget} · 可行 ${cur.feasible})`;
    lines.push(`${modePrefix} · ${stopZh} · 实际执行 ${cur.chosenBranch || '--'}`);
    diagEl.textContent = displayText(lines.join('\n'));
  }

  // ---- UI Synchronization Helpers ----
  function syncAutoObsSwitchUI() {
    const on = !!adObsState.autoSpawn;
    document.getElementById('chkAutoObs').checked = on;
    document.getElementById('chkAutoObsHdr').checked = on;
    const badge = document.getElementById('autoObsBadge');
    badge.textContent = on ? 'ON' : 'OFF';
    badge.classList.toggle('on', on);
  }
  function syncRoadTypeUI() {
    document.querySelectorAll('#roadTypeBar .obs-btn').forEach((b) => {
      b.classList.toggle('primary', b.dataset.road === adObsState.roadType);
    });
  }
  function updateAdObsStatsUI() {
    document.getElementById('statAvoided').textContent = String(adObsState.avoided);
    document.getElementById('statCollision').textContent = String(adObsState.collisions);
    const eD = document.getElementById('statMinDist');
    if (adObsState.collidingNow) { eD.textContent = '0.00m!'; eD.style.color = '#b91c1c'; }
    else if (Number.isFinite(adObsState.curMinDist) && adObsState.curMinDist < 50) {
      eD.textContent = `${adObsState.curMinDist.toFixed(2)}m`;
      eD.style.color = adObsState.curMinDist < 0.35 ? '#d97706' : '#0f766e';
    } else { eD.textContent = '--'; eD.style.color = '#475569'; }
  }
  function updatePlayUI() {
    document.getElementById('btnPlayPause').textContent = playing ? '暂停' : '继续实时';
    document.getElementById('statusDot').classList.toggle('paused', !playing);
    const badge = document.getElementById('liveBadge');
    if (playing && viewIdx === simData.length - 1) {
      badge.textContent = 'LIVE'; badge.style.background = '#dcfce7';
      badge.style.color = '#15803d'; badge.style.borderColor = '#86efac';
    } else {
      badge.textContent = 'HOLD'; badge.style.background = '#fef3c7';
      badge.style.color = '#b45309'; badge.style.borderColor = '#fcd34d';
    }
  }

  const presetSelect = document.getElementById('presetSelect');
  const termModeSelect = document.getElementById('termModeSelect');
  const computeBackendSelect = document.getElementById('computeBackendSelect');
  const btnSwitchOriginal = document.getElementById('btnSwitchOriginal');

  async function loadPresetByIndex(idx) {
    initExtArrow();
    horizonTau = 0.0;
    document.getElementById('lastClickYaw').textContent = '';
    await postApi('/api/preset', { index: idx }, true);
    renderControllers();
    renderAllLayerParams();
    renderScopeHeaders();
    playing = true;
    lastPumpTs = 0; simAccumSec = 0;
    updatePlayUI();
  }

  function renderPresets() {
    const box = document.getElementById('presetGrid');
    box.innerHTML = '';
    if (presetSelect) presetSelect.replaceChildren();
    presets.forEach((pr) => {
      const btn = document.createElement('button');
      btn.className = 'preset-btn';
      const primary = document.createElement('span'), secondary = document.createElement('small');
      bindTerm(primary, pr.name);
      bindTerm(secondary, pr.sub);
      btn.append(primary, secondary);
      btn.addEventListener('click', () => loadPresetByIndex(pr.index));
      box.appendChild(btn);
      if (presetSelect) {
        const opt = new Option(`#${pr.index} ${displayText(pr.name)}`, String(pr.index));
        presetSelect.add(opt);
      }
    });
    if (presetSelect) presetSelect.value = String(currentPresetIdx);
    if (btnSwitchOriginal) btnSwitchOriginal.href = `/original#ad_bypass:${currentPresetIdx}`;
  }
  if (presetSelect) {
    presetSelect.addEventListener('change', () => loadPresetByIndex(Number(presetSelect.value) || 0));
  }
  if (termModeSelect) {
    termModeSelect.addEventListener('change', async () => {
      const mode = clampVal(Number(termModeSelect.value), 0, 3);
      if (mode === getModeNum('igo_terminal_mode', 0, 3)) return;
      horizonTau = 0.0;
      await postApi('/api/param', { key: 'igo_terminal_mode', val: mode, reset: true }, true);
      renderLayerGroup('methodParams', 'method');
    });
  }
  if (computeBackendSelect) {
    computeBackendSelect.addEventListener('change', async () => {
      const [bk, ns] = String(computeBackendSelect.value).split(':').map(Number);
      await postApi('/api/param', { key: 'igo_compute_backend', val: clampVal(bk || 0, 0, 1), reset: false }, true);
      await postApi('/api/param', { key: 'igo_batch_samples', val: clampVal(ns || 18, 18, 512), reset: false }, true);
    });
  }

  const controllerSelect = document.getElementById('controllerSelect');
  async function selectController(id) {
    if (!controllers.some((c) => c.id === id) || (isPairMode() && id !== 'multi_sat_fwd')) {
      controllerSelect.value = currentCtrl;
      return;
    }
    await postApi('/api/ctrl', { ctrl: id }, true);
    renderControllers();
    renderLayerGroup('methodParams', 'method');
    renderScopeHeaders();
  }
  controllerSelect.addEventListener('change', () => selectController(controllerSelect.value));

  function renderControllers() {
    const box = document.getElementById('ctrlGroup');
    box.innerHTML = '';
    controllerSelect.replaceChildren();
    const footer = document.getElementById('modelEqBar');
    footer.textContent = footer.title = wording(plainFlows[currentCtrl], controllerUI[currentCtrl].flow);
    controllers.forEach((c) => {
      const btn = document.createElement('button');
      btn.className = 'seg-btn' + (c.id === currentCtrl ? ' active' : '');
      const view = wording(c, controllerUI[c.id]);
      const option = new Option(view.label, c.id);
      btn.disabled = option.disabled = isPairMode() && c.id !== 'multi_sat_fwd';
      if (btn.disabled) btn.title = option.title = displayText('双车场景需要两套 IGO-SF');
      controllerSelect.add(option);
      btn.setAttribute('aria-pressed', String(c.id === currentCtrl));
      btn.innerHTML = `<span>${view.label}</span><span class="seg-code">${view.code}</span>`;
      btn.addEventListener('click', () => selectController(c.id));
      box.appendChild(btn);
    });
    controllerSelect.value = currentCtrl;
    if (controllerSelect.selectedOptions[0]) controllerSelect.title = controllerSelect.selectedOptions[0].textContent;
    syncModerationUI(); syncFocusUI(); syncWeaveUI(); syncRouteUI(); syncGuidanceUI();
  }

  function bindCurvatureControl(row, numInp, rngInp) {
    const { kVehicle, minTurnRadius, maxSteerDeg, steerRatio, wheelbase } = Sample_Spec;
    const frontDeg = maxSteerDeg / steerRatio;
    const radius = Number.isFinite(minTurnRadius) ? minTurnRadius.toFixed(2) + ' m' : '∞';
    const info = document.createElement('div');
    info.className = 'steering-limits';
    info.title = `方向盘 ±${maxSteerDeg}°，转向比 ${steerRatio}∶1，轴距 ${wheelbase} m。物理曲率上限 = tan(前轮最大转角) / 轴距`;
    info.innerHTML = `<span>物理上限 <b>${kVehicle.toFixed(5)} m⁻¹</b><br>前轮 ±${+frontDeg.toFixed(2)}° · 最小半径 ${radius}</span>
      <button type="button" class="cam-btn">取物理上限</button>`;
    row.appendChild(info);
    const full = info.querySelector('button');
    numInp.id = 'controlCurvature';
    numInp.min = 0; numInp.max = kVehicle.toFixed(5);
    function sync() {
      params.k_max = curvatureLimit(params);
      numInp.value = +params.k_max.toFixed(5);
      rngInp.value = params.k_max;
      full.disabled = Math.abs(params.k_max - kVehicle) < 1e-7;
    }
    function apply(value) {
      if (Number.isFinite(value)) {
        params.k_max = value;
        sync();
        postApi('/api/param', { key: 'k_max', val: params.k_max });
      }
    }
    rngInp.addEventListener('input', () => {
      const k = rngInp.valueAsNumber;
      apply(k >= kVehicle - 1e-12 ? kVehicle : +k.toFixed(5));
    });
    numInp.addEventListener('change', () => apply(numInp.valueAsNumber));
    full.addEventListener('click', () => apply(kVehicle));
    sync();
  }

  function renderLayerGroup(containerId, layerKey) {
    const box = document.getElementById(containerId);
    box.innerHTML = '';
    paramsDef.filter((d) => d.layer === layerKey).forEach((dOrig) => {
      let d = dOrig;
      if (['local_stagger', 'local_solid_delay', 'local_weave_360', 'local_route_seq', 'local_guidance_bay'].includes(adObsState.mode)) {
        if (d.key === 'peer_s') d = { ...d, max: adObsState.mode === 'local_weave_360' ? 200 : 120 };
        if (d.key === 'peer_v') d = { ...d, min: 0 };
        if (d.key === 'kap_0') d = { ...d, min: -0.18, max: 0.18 };
        if (d.key === 'psi_0') d = { ...d, step: 0.1 };
        if (d.key === 'l_0') d = { ...d, step: 0.01 };
      }
      if (['igo_moderation', 'igo_focus', 'igo_weave_focus', 'igo_route_sequence', 'igo_guidance', 'igo_bay_use', 'igo_terminal_mode', 'igo_horizon_mode', 'igo_gmm_mode', 'igo_game_mode', 'igo_compute_backend', 'igo_batch_samples'].includes(d.key)) return;
      if ((d.key === 'term_tail_sec' || d.key === 'term_beta') && (currentCtrl !== 'multi_sat_fwd' || getModeNum('igo_terminal_mode', 0, 3) < 2)) return;
      if (d.key === 'term_plan_sec' && (currentCtrl !== 'multi_sat_fwd' || getModeNum('igo_horizon_mode', 0, 1) !== 1)) return;
      if (d.key.startsWith('eval_') && currentCtrl !== 'multi_sat_fwd') return;
      if (d.key.startsWith('nav_') && !isFollowScene()) return;
      if (d.key.startsWith('think_') && !independentMode()) return;
      if ((d.key.startsWith('flow_') || ['ego_aggr', 'agent_aggr', 'aggr_noise', 'aggr_seed', 'peer_s', 'peer_v'].includes(d.key)) && !isPairMode()) return;

      const row = document.createElement('div');
      row.className = 'param-row';
      row.innerHTML = `
        <div class="param-head">
          <span class="param-name"><span></span> <code></code></span>
          <input class="param-num" type="number" step="${d.step}" value="${params[d.key]}" />
        </div>
        <input type="range" min="${d.min}" max="${d.max}" step="${d.step}" value="${params[d.key]}" />
      `;
      bindTerm(row.querySelector('.param-name span'), d.label);
      bindTerm(row.querySelector('.param-name code'), d.code);
      const numInp = row.querySelector('.param-num');
      const rngInp = row.querySelector('input[type="range"]');
      if (d.key === 'k_max') {
        bindCurvatureControl(row, numInp, rngInp);
        box.appendChild(row);
        return;
      }
      if (d.key === 'peer_s' && isFollowScene()) { rngInp.min = numInp.min = 7; }
      const update = (val) => {
        const num = parseFloat(val);
        if (!Number.isFinite(num)) return;
        const integer = ['nav_right', 'nav_s', 'nav_gap', 'nav_exit', 'think_ms', 'think_iters', 'flow_mode', 'flow_seed', 'aggr_seed', 'obs_robust', 'obs_predict'].includes(d.key);
        const bounded = integer || d.key.startsWith('eval_') || d.key.startsWith('think_') || d.key.startsWith('flow_') || ['ego_aggr', 'agent_aggr', 'aggr_noise', 'aggr_seed', 'peer_s', 'peer_v', 'lead_max', 'obs_amp', 'obs_period', 'obs_mix'].includes(d.key);
        params[d.key] = bounded ? clampVal(integer ? Math.round(num) : num, d.min, d.max) : num;
        if (d.key === 'peer_s' && isFollowScene()) params[d.key] = Math.max(7, params[d.key]);
        numInp.value = params[d.key];
        rngInp.value = Math.max(d.min, Math.min(d.max, params[d.key]));
        postApi('/api/param', { key: d.key, val: params[d.key] });
      };
      rngInp.addEventListener('input', (e) => update(e.target.value));
      numInp.addEventListener('change', (e) => update(e.target.value));
      box.appendChild(row);
    });
  }

  function syncTermUI() {
    const box = document.getElementById('igoTermBox');
    const visible = currentCtrl === 'multi_sat_fwd';
    if (box) box.hidden = !visible;
    const mode = getModeNum('igo_terminal_mode', 0, 3);
    if (termModeSelect) {
      termModeSelect.disabled = !visible;
      termModeSelect.value = String(mode);
    }
    if (!visible || !box) return;
    document.querySelectorAll('#igoTermGroup .mod-btn').forEach((btn) => {
      const selected = Number(btn.dataset.termMode) === mode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
    const hMode = getModeNum('igo_horizon_mode', 0, 1);
    document.querySelectorAll('#igoHorizonGroup .mod-btn').forEach((btn) => {
      const selected = Number(btn.dataset.horizonMode) === hMode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
    const gmmMode = getModeNum('igo_gmm_mode', 0, 1);
    document.querySelectorAll('#igoGmmGroup .mod-btn').forEach((btn) => {
      const selected = Number(btn.dataset.gmmMode) === gmmMode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
    const gameMode = getModeNum('igo_game_mode', 0, 1);
    document.querySelectorAll('#igoGameGroup .mod-btn').forEach((btn) => {
      const selected = Number(btn.dataset.gameMode) === gameMode;
      btn.classList.toggle('active', selected);
      btn.setAttribute('aria-pressed', String(selected));
    });
  }
  function updateTermDiagnostics() {
    const box = document.getElementById('igoTermBox');
    if (!box) return;
    const visible = currentCtrl === 'multi_sat_fwd';
    box.hidden = !visible;
    if (!visible) return;
    const rec = simData[viewIdx];
    const viewCtx = getViewContext(rec);
    const td = viewCtx.terminalDiag;
    const viewTag = document.getElementById('igoTermViewTag');
    viewTag.textContent = viewCtx.isHist && rec ? `冻结回看 t=${rec.t.toFixed(2)}s` : '实时';
    viewTag.classList.toggle('hist', viewCtx.isHist);

    const cEl = document.getElementById('igoTermCost');
    const lEl = document.getElementById('igoTermLyap');
    const bEl = document.getElementById('igoTermBrake');
    const diagEl = document.getElementById('igoTermDiag');
    if (!td) {
      cEl.textContent = '--'; lEl.textContent = '--'; bEl.textContent = '--';
      diagEl.textContent = '等待 IGO-SF 终端与交互轨迹发布诊断';
      return;
    }
    const modeLabels = ['0 原版', '1 二次型Qf', '2 前推+Lyap', '3 完整三层'];
    cEl.textContent = `${(td.terminalCost ?? 0).toFixed(2)} / ${(td.jTail ?? 0).toFixed(2)}`;
    lEl.textContent = `${(td.vRes ?? 0).toFixed(3)}`;
    bEl.textContent = td.mode === 3 ? (td.brakeSafe ? 'SAFE ✓' : `FAIL (viol=${(td.brakeViolation ?? 0).toFixed(2)})`) : '未启用';
    bEl.style.color = td.mode === 3 ? (td.brakeSafe ? '#0f766e' : '#dc2626') : '#64748b';

    const lines = [];
    const ly = td.lyap;
    lines.push(`路线2 · ${modeLabels[td.mode] || td.mode} · J_term=${(td.terminalCost ?? 0).toFixed(3)} (Tail=${(td.jTail ?? 0).toFixed(3)}, V_lyap=${(td.vRes ?? 0).toFixed(3)}, 字典序门控=${td.brakeSafe ? 'PASS' : 'FAIL'})`);
    if (ly) {
      const pTxt = ly.p_lat_diag ? ` P_lat=[${ly.p_lat_diag.join(',')}]` : '';
      lines.push(`Lyapunov解 · y=(${ly.y1.toFixed(3)},${ly.y2.toFixed(3)},${ly.y3.toFixed(3)})${pTxt}`);
    }
    const gmm = viewCtx.plan?.best?.channels?.gmm;
    if (gmm && gmm.enabled) {
      const wTxt = (gmm.weights || []).map((w) => `${Math.round(w * 100)}%`).join('/');
      const lblTxt = (gmm.modeLabels || ['左', '中', '右']).join('/');
      const entTxt = gmm.avgEntropy != null ? ` H=${gmm.avgEntropy.toFixed(2)}` : '';
      lines.push(`GMM(${gmm.softEM ? '联合l-v软EM' : '三模态'}) · 锁定=${gmm.activeLabel} [${lblTxt}]=${wTxt}${entTxt} · 切换=${gmm.switches}${gmm.hysteresisHeld ? ' (迟滞保持)' : ''}`);
    }
    if (viewCtx.interactiveAgents?.length) {
      const ags = viewCtx.interactiveAgents;
      const ag0 = ags[0];
      const cwTxt = ag0.conflictWindow ? `[${ag0.conflictWindow[0].toFixed(1)}, ${ag0.conflictWindow[1].toFixed(1)}]s` : '无冲突';
      const resTxt = ag0.predResidual != null ? `${ag0.predResidual.toFixed(2)}m` : '--';
      const agBrief = ags.slice(0, 3).map((a) => `#${a.agentId}:${a.intentLabel || a.role}(Y${Math.round((a.wYield ?? a.yieldProb ?? 0.5) * 100)}%/A${Math.round((a.wAssert ?? (1 - (a.yieldProb ?? 0.5))) * 100)}%,gap=${(a.minObbGap ?? 0).toFixed(1)}m)`).join(' · ');
      lines.push(`路线1/信念空间博弈 · ${agBrief}`);
      lines.push(`交互指标 · 冲突窗=${cwTxt} · J_inter=${(ag0.interactionCost ?? 0).toFixed(2)} · 预测残差=${resTxt}`);
    } else {
      lines.push(`路线1 · 单车模式 · 帧快照已冻结 (${(viewCtx.obstacles || []).length} 障碍 · 支持 t×τ 双轴回看)`);
    }
    diagEl.textContent = lines.join('\n');
  }

  function renderAllLayerParams() {
    renderLayerGroup('methodParams', 'method');
    renderLayerGroup('ctrlParams', 'ctrl');
    renderLayerGroup('sensorParams', 'sensor');
    renderLayerGroup('plantParams', 'plant');
    syncModerationUI(); syncFocusUI(); syncWeaveUI(); syncRouteUI(); syncGuidanceUI(); syncTermUI();
  }

  function renderScopeHeaders() {
    SCOPES.forEach((sc, i) => {
      const badge = document.getElementById(`scBadge${i}`);
      badge.textContent = displayText(sc.badge);
      badge.className = `mini-tag ${sc.badgeClass}`;
      document.getElementById(`scTitle${i}`).textContent = displayText(sc.title);
      const leg = document.getElementById(`scLeg${i}`);
      leg.innerHTML = sc.series.filter((sr) => !sr.peer || hasPair()).map((sr) => `
        <span class="leg-item">
          <span class="leg-swatch" style="background:${sr.color}; ${sr.dash ? 'border-top:2px dashed ' + sr.color + '; background:transparent;' : ''}"></span>
          ${displayText(sr.name)}
        </span>
      `).join('');
    });
  }

  function redrawAll() {
    if (!simData.length) return;
    drawEvaluationHistory();
    updateModerationDiagnostics();
    updateFocusDiagnostics();
    updateWeaveDiagnostics();
    updateRouteDiagnostics();
    updateGuidanceDiagnostics();
    updateTermDiagnostics();
    const { ctx, w, h } = fitCanvas(document.getElementById('stageCanvas'));
    const trailStart = Math.max(0, viewIdx - 90);
    drawStage(ctx, w, h, simData[viewIdx], params, simData.slice(trailStart, viewIdx + 1));
    drawInteractiveForceArrow(ctx, w, h, simData[viewIdx]);
    for (let i = 0; i < 4; i++) drawScope(i);
    updateMonitorPanels();
  }

  // ---- Python Backend API Bridge ----
  function applyServerState(data) {
    if (!data || data.error) return;
    if (data.controllers) controllers = data.controllers;
    if (data.paramsDef) paramsDef = data.paramsDef;
    if (data.presets) presets = data.presets;
    if (data.presetIdx != null) {
      currentPresetIdx = Number(data.presetIdx);
      if (presetSelect) presetSelect.value = String(currentPresetIdx);
      if (btnSwitchOriginal) btnSwitchOriginal.href = `/original#ad_bypass:${currentPresetIdx}`;
    }
    if (data.ctrl) currentCtrl = data.ctrl;
    if (data.params) params = data.params;
    if (data.evalScales) evalScales = data.evalScales;
    if (data.obsState) {
      const prevProj = adObsState.lastProj;
      adObsState = {
        ...data.obsState,
        curMinDist: data.obsState.curMinDist == null ? Infinity : data.obsState.curMinDist,
        lastProj: prevProj,
      };
      const marginEl = document.getElementById('obsInMargin');
      if (marginEl && document.activeElement !== marginEl && Number.isFinite(adObsState.safeMargin)) {
        marginEl.value = adObsState.safeMargin;
      }
      syncAutoObsSwitchUI();
      syncRoadTypeUI();
      updateAdObsStatsUI();
    }
    adPlanner.lastPlan = data.plan || null;
    cbfRefPts = data.cbfRefPts || null;

    if (Array.isArray(data.recs)) {
      if (!data.incremental) {
        snapshotCache.clear();
        evalCache.clear();
      }
      for (const r of data.recs) {
        if (r.snapshot && r.snapshotId != null) snapshotCache.set(r.snapshotId, r.snapshot);
        if (r.evaluation && r.evalRef != null) evalCache.set(r.evalRef, r.evaluation);
      }
      if (data.incremental && simData.length > 0) {
        for (const r of data.recs) {
          if (r.seq > lastSeq) {
            simData.push(r);
            lastSeq = r.seq;
          }
        }
        const minKeepT = simData[simData.length - 1].t - MAX_HIST_SEC;
        while (simData.length > 2 && simData[0].t < minKeepT) {
          const old = simData.shift();
          if (old?.snapshotId != null && simData[0]?.snapshotId !== old.snapshotId) {
            snapshotCache.delete(old.snapshotId);
            evalCache.delete(old.snapshotId);
          }
        }
      } else {
        simData = data.recs.slice();
        lastSeq = simData.length ? simData[simData.length - 1].seq : -1;
      }
      if (playing || !data.incremental || viewIdx >= simData.length - 1) {
        viewIdx = Math.max(0, simData.length - 1);
      }
    }
    syncModerationUI(); syncFocusUI(); syncWeaveUI(); syncRouteUI(); syncGuidanceUI(); syncTermUI();
    updatePlayUI();
    redrawAll();
  }

  async function postApi(url, body = {}, bumpEpoch = false) {
    if (bumpEpoch) requestEpoch += 1;
    const myEpoch = requestEpoch;
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...body, sinceSeq: lastSeq }),
      });
      const data = await res.json();
      if (myEpoch === requestEpoch) applyServerState(data);
      return data;
    } catch (err) {
      console.error('API error:', url, err);
      return null;
    }
  }

  // ---- V1-V5 Mode Button Handlers ----
  document.querySelectorAll('#igoModGroup .mod-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = clampVal(Number(btn.dataset.mode), 0, 3);
      if (mode === getModeNum('igo_moderation', 3, 3)) return;
      postApi('/api/param', { key: 'igo_moderation', val: mode, reset: true }, true);
    });
  });
  document.querySelectorAll('#igoFocusGroup .focus-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = clampVal(Number(btn.dataset.focus), 0, 2);
      if (mode === getModeNum('igo_focus', 2, 2)) return;
      postApi('/api/param', { key: 'igo_focus', val: mode, reset: true }, true);
    });
  });
  document.querySelectorAll('#igoWeaveGroup .weave-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = clampVal(Number(btn.dataset.weave), 0, 2);
      if (mode === getModeNum('igo_weave_focus', 2, 2)) return;
      postApi('/api/param', { key: 'igo_weave_focus', val: mode, reset: true }, true);
    });
  });
  document.querySelectorAll('#igoRouteGroup .route-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = clampVal(Number(btn.dataset.route), 0, 2);
      if (mode === getModeNum('igo_route_sequence', 2, 2)) return;
      postApi('/api/param', { key: 'igo_route_sequence', val: mode, reset: true }, true);
    });
  });
  document.querySelectorAll('#igoGuidanceGroup .guidance-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const mode = clampVal(Number(btn.dataset.guidance), 0, 2);
      if (mode === getModeNum('igo_guidance', 2, 2)) return;
      postApi('/api/param', { key: 'igo_guidance', val: mode, reset: true }, true);
    });
  });
  document.querySelectorAll('#igoBayUseGroup .bay-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const bay = clampVal(Number(btn.dataset.bay), 0, 1);
      if (bay === getModeNum('igo_bay_use', 0, 1)) return;
      postApi('/api/param', { key: 'igo_bay_use', val: bay, reset: true }, true);
    });
  });
  document.querySelectorAll('#igoTermGroup .mod-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const mode = clampVal(Number(btn.dataset.termMode), 0, 3);
      if (mode === getModeNum('igo_terminal_mode', 0, 3)) return;
      horizonTau = 0.0;
      await postApi('/api/param', { key: 'igo_terminal_mode', val: mode, reset: true }, true);
      renderLayerGroup('methodParams', 'method');
    });
  });
  document.querySelectorAll('#igoHorizonGroup .mod-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const hm = clampVal(Number(btn.dataset.horizonMode), 0, 1);
      if (hm === getModeNum('igo_horizon_mode', 0, 1)) return;
      horizonTau = 0.0;
      await postApi('/api/param', { key: 'igo_horizon_mode', val: hm, reset: true }, true);
      renderLayerGroup('methodParams', 'method');
    });
  });
  document.querySelectorAll('#igoGmmGroup .mod-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const gm = clampVal(Number(btn.dataset.gmmMode), 0, 1);
      if (gm === getModeNum('igo_gmm_mode', 0, 1)) return;
      horizonTau = 0.0;
      await postApi('/api/param', { key: 'igo_gmm_mode', val: gm, reset: true }, true);
    });
  });
  document.querySelectorAll('#igoGameGroup .mod-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const gm = clampVal(Number(btn.dataset.gameMode), 0, 1);
      if (gm === getModeNum('igo_game_mode', 0, 1)) return;
      horizonTau = 0.0;
      await postApi('/api/param', { key: 'igo_game_mode', val: gm, reset: true }, true);
    });
  });

  // ---- Transport, Force & Obstacle Controls ----
  document.getElementById('chkShowObs').addEventListener('change', (e) => { showObs = e.target.checked; redrawAll(); });
  document.getElementById('speedSelect').addEventListener('change', (e) => { speedMul = parseFloat(e.target.value) || 1.0; });
  document.getElementById('btnPlayPause').addEventListener('click', () => {
    playing = !playing;
    if (playing) { viewIdx = Math.max(0, simData.length - 1); horizonTau = 0.0; }
    updatePlayUI(); redrawAll();
  });
  document.getElementById('btnStep').addEventListener('click', async () => {
    playing = false;
    updatePlayUI();
    await postApi('/api/step', { steps: 4, extForce: getActiveExtForce() });
    viewIdx = Math.max(0, simData.length - 1);
    updatePlayUI(); redrawAll();
  });
  document.getElementById('btnReset').addEventListener('click', async () => {
    document.getElementById('lastClickYaw').textContent = '';
    await postApi('/api/reset', { preserveAuto: true }, true);
    playing = true;
    updatePlayUI();
  });

  function releaseAllExtForce() {
    extArrow.active = false; extArrow.activeDur = 0; extArrow.pulseLeft = 0; extArrow.dragMode = null;
    redrawAll();
  }
  const btnKick = document.getElementById('btnKick');
  let kickDownTs = 0, kickBtnHeld = false;
  const startHoldForce = () => {
    kickBtnHeld = true; extArrow.active = true; extArrow.activeDur = 0; extArrow.pulseLeft = 0;
    kickDownTs = performance.now();
    if (!playing) { playing = true; updatePlayUI(); }
    redrawAll();
  };
  const stopHoldForce = () => {
    if (!kickBtnHeld && !extArrow.active) return;
    const wasBtn = kickBtnHeld; kickBtnHeld = false;
    const heldMs = performance.now() - kickDownTs;
    extArrow.active = false;
    if (wasBtn && heldMs < 160) extArrow.pulseLeft = 0.14;
    else extArrow.activeDur = 0;
    redrawAll();
  };
  btnKick.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    try { btnKick.setPointerCapture(e.pointerId); } catch (_) {}
    startHoldForce();
  });
  btnKick.addEventListener('pointerup', stopHoldForce);
  btnKick.addEventListener('pointercancel', releaseAllExtForce);
  btnKick.addEventListener('lostpointercapture', () => { if (kickBtnHeld) stopHoldForce(); });
  window.addEventListener('pointerup', () => {
    if (extArrow.dragMode === 'hold') { extArrow.active = false; extArrow.activeDur = 0; }
    extArrow.dragMode = null;
    if (kickBtnHeld) stopHoldForce();
  });
  window.addEventListener('pointercancel', releaseAllExtForce);
  window.addEventListener('blur', releaseAllExtForce);
  document.addEventListener('visibilitychange', () => { if (document.hidden) releaseAllExtForce(); });

  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && !e.repeat && !document.activeElement.matches('input, select, #btnPackaging')) {
      e.preventDefault();
      extArrow.active = true; extArrow.activeDur = 0;
      if (!playing) { playing = true; updatePlayUI(); }
    }
  });
  window.addEventListener('keyup', (e) => {
    if (e.code === 'Space') { extArrow.active = false; extArrow.activeDur = 0; }
  });

  // ---- Stage Canvas Pointer, Zoom, Pan, Drop/Delete Obstacles ----
  const stageCv = document.getElementById('stageCanvas');
  function distPointToSegment(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1, len2 = dx * dx + dy * dy;
    if (len2 < 1e-6) return Math.hypot(px - x1, py - y1);
    const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / len2));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }
  function updateArrowFromPointer(mx, my) {
    const g = extArrow.lastGeom;
    if (!g) return;
    const dx = mx - g.ax, dy = my - g.ay, dist = Math.hypot(dx, dy);
    if (dist > 6) extArrow.angle = Math.atan2(dy, dx);
    const minPx = 36, maxPx = 116;
    const frac = Math.max(0, Math.min(1, (dist - minPx) / (maxPx - minPx)));
    extArrow.mag = +(extCfg.minF + frac * (extCfg.maxF - extCfg.minF)).toFixed(2);
  }
  stageCv.addEventListener('pointerdown', (e) => {
    const g = extArrow.lastGeom;
    if (!g) return;
    const rect = stageCv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const dHandle = Math.hypot(mx - g.hx, my - g.hy);
    const dShaft = distPointToSegment(mx, my, g.ax, g.ay, g.hx, g.hy);
    if (dHandle <= 15) {
      extArrow.dragMode = 'handle'; stageCv.setPointerCapture(e.pointerId);
      updateArrowFromPointer(mx, my); redrawAll();
    } else if (dShaft <= 15) {
      extArrow.dragMode = 'hold'; extArrow.active = true; extArrow.activeDur = 0;
      stageCv.setPointerCapture(e.pointerId);
      if (!playing) { playing = true; updatePlayUI(); }
      redrawAll();
    } else if (e.button === 0 || e.button === 1) {
      stageCam.panning = true; stageCam.startX = mx; stageCam.startY = my;
      stageCam.basePanX = stageCam.panX; stageCam.basePanY = stageCam.panY; stageCam.movedPx = 0;
      stageCv.setPointerCapture(e.pointerId);
      stageCv.style.cursor = 'grabbing';
    }
  });
  stageCv.addEventListener('wheel', (e) => {
    e.preventDefault();
    const rect = stageCv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    const W = rect.width, H = rect.height;
    const factor = e.deltaY < 0 ? 1.14 : (1 / 1.14);
    const oldZ = stageCam.zoom, newZ = Math.max(0.35, Math.min(3.5, oldZ * factor));
    if (Math.abs(newZ - oldZ) < 1e-4) return;
    const ratio = newZ / oldZ;
    const ax = W * 0.20 + stageCam.panX, ay = H * 0.60 + stageCam.panY;
    stageCam.panX = mx - (mx - ax) * ratio - W * 0.20;
    stageCam.panY = my - (my - ay) * ratio - H * 0.60;
    stageCam.zoom = newZ;
    updateCamReadout(); redrawAll();
  }, { passive: false });
  const applyCenterZoom = (factor) => {
    stageCam.zoom = Math.max(0.35, Math.min(3.5, stageCam.zoom * factor));
    updateCamReadout(); redrawAll();
  };
  document.getElementById('btnZoomIn').addEventListener('click', () => applyCenterZoom(1.2));
  document.getElementById('btnZoomOut').addEventListener('click', () => applyCenterZoom(1 / 1.2));
  document.getElementById('btnCamReset').addEventListener('click', () => { resetStageCam(); redrawAll(); });

  stageCv.addEventListener('contextmenu', (e) => {
    if (!adObsState.lastProj) return;
    e.preventDefault();
    const rect = stageCv.getBoundingClientRect();
    const [wx, wy] = adObsState.lastProj.screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
    postApi('/api/obs/delete', { wx, wy, maxDist: 4.2 });
  });

  const obsYawInput = document.getElementById('obsInYaw');
  const clickYawMode = document.getElementById('obsClickYawMode');
  const clickYawHeader = document.getElementById('obsClickYawModeHdr');
  const lastClickYaw = document.getElementById('lastClickYaw');
  for (const option of clickYawMode.options) clickYawHeader.add(option.cloneNode(true));
  const fixedObstacleYaw = () => clampVal(parseFloat(obsYawInput.value) || 0, -85, 85);
  function syncClickYaw(mode) {
    for (const el of [clickYawMode, clickYawHeader]) {
      el.value = mode;
      el.querySelector('[value="fixed"]').textContent = '固定 ' + fixedObstacleYaw() + '°';
    }
  }
  for (const el of [clickYawMode, clickYawHeader]) el.addEventListener('change', () => syncClickYaw(el.value));
  obsYawInput.addEventListener('input', () => syncClickYaw(clickYawMode.value));
  syncClickYaw('random');

  const sendAutoObs = (on) => postApi('/api/obs/auto', { autoSpawn: !!on });
  document.getElementById('chkAutoObs').addEventListener('change', (e) => sendAutoObs(e.target.checked));
  document.getElementById('chkAutoObsHdr').addEventListener('change', (e) => sendAutoObs(e.target.checked));
  document.getElementById('obsInMargin').addEventListener('change', (e) => {
    const val = parseFloat(e.target.value);
    if (Number.isFinite(val)) postApi('/api/obs/margin', { margin: val });
  });
  document.getElementById('btnAddCustomObs').addEventListener('click', () => {
    const ds = parseFloat(document.getElementById('obsInDs').value) || 28;
    const lVal = parseFloat(document.getElementById('obsInL').value) || 0;
    const yaw = fixedObstacleYaw();
    const len = parseFloat(document.getElementById('obsInLen').value) || 4.6;
    const wid = parseFloat(document.getElementById('obsInWid').value) || 2.0;
    postApi('/api/obs/add', { ds, l: lVal, yawDeg: yaw, len, wid, kind: 'custom' });
  });
  document.querySelectorAll('#roadTypeBar .obs-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      if (isPairMode() && btn.dataset.road !== 'straight') return;
      await postApi('/api/road', { roadType: btn.dataset.road });
      renderAllLayerParams();
    });
  });
  document.getElementById('btnAddSuddenObs').addEventListener('click', () => postApi('/api/obs/sudden'));
  document.getElementById('btnAddRoadblock').addEventListener('click', () => postApi('/api/obs/roadblock'));
  const btnAddDynCar = document.getElementById('btnAddDynCar');
  if (btnAddDynCar) btnAddDynCar.addEventListener('click', () => postApi('/api/obs/dynamic'));
  const btnToggleST = document.getElementById('btnToggleST');
  if (btnToggleST) {
    btnToggleST.addEventListener('click', () => {
      stDiagramMode = !stDiagramMode;
      btnToggleST.style.background = stDiagramMode ? '#1d4ed8' : '';
      btnToggleST.style.color = stDiagramMode ? '#fff' : '';
      const t2 = document.getElementById('scTitle2');
      if (t2) t2.textContent = stDiagramMode ? 'ST 时空图 (Δs vs τ)' : (SCOPES[2]?.title || 'CH3');
      drawScope(2);
    });
  }
  document.getElementById('btnAddRandObs').addEventListener('click', () => postApi('/api/obs/random'));
  document.getElementById('btnClearObs').addEventListener('click', () => {
    lastClickYaw.textContent = '';
    postApi('/api/obs/clear');
  });

  stageCv.addEventListener('pointermove', (e) => {
    const g = extArrow.lastGeom;
    if (!g) return;
    const rect = stageCv.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    if (extArrow.dragMode === 'handle' || extArrow.dragMode === 'hold') {
      updateArrowFromPointer(mx, my); redrawAll(); return;
    }
    if (stageCam.panning) {
      const dx = mx - stageCam.startX, dy = my - stageCam.startY;
      stageCam.movedPx = Math.max(stageCam.movedPx, Math.hypot(dx, dy));
      stageCam.panX = stageCam.basePanX + dx;
      stageCam.panY = stageCam.basePanY + dy;
      stageCv.style.cursor = 'grabbing';
      redrawAll(); return;
    }
    const dHandle = Math.hypot(mx - g.hx, my - g.hy);
    const dShaft = distPointToSegment(mx, my, g.ax, g.ay, g.hx, g.hy);
    if (dHandle <= 15) { extArrow.hoverPart = 'handle'; stageCv.style.cursor = 'grab'; }
    else if (dShaft <= 15) { extArrow.hoverPart = 'body'; stageCv.style.cursor = 'pointer'; }
    else { extArrow.hoverPart = null; stageCv.style.cursor = 'grab'; }
  });

  stageCv.addEventListener('pointerup', (e) => {
    if (stageCam.panning) {
      const wasShortClick = stageCam.movedPx <= 5;
      stageCam.panning = false; stageCv.style.cursor = 'grab';
      if (wasShortClick && e.button === 0 && adObsState.lastProj) {
        const rect = stageCv.getBoundingClientRect();
        const pr = adObsState.lastProj;
        const [wx, wy] = pr.screenToWorld(e.clientX - rect.left, e.clientY - rect.top);
        const { s: sClick, l: lClick } = adRoadCache.worldToFrenet(wx, wy, pr.sPos);
        const roadMin = isFollowScene() && sClick > params.nav_s &&
          (sClick < params.nav_s + BAY_START || sClick > params.nav_s + params.nav_gap)
          ? AD_RIGHT_TURN_DIV_L : AD_ROAD_L_MIN;
        if (lClick >= roadMin && lClick <= AD_ROAD_L_MAX) {
          const yaw = clickYawMode.value === 'random' ? Math.random() * 40 - 20 : fixedObstacleYaw();
          const len = parseFloat(document.getElementById('obsInLen').value) || 4.6;
          const wid = parseFloat(document.getElementById('obsInWid').value) || 2.0;
          lastClickYaw.textContent = '上次单击 ' + yaw.toFixed(1) + '°';
          postApi('/api/obs/click', { wx, wy, yawDeg: yaw, len, wid });
        }
      }
      return;
    }
    if (extArrow.dragMode === 'hold') { extArrow.active = false; extArrow.activeDur = 0; }
    extArrow.dragMode = null;
    redrawAll();
  });
  stageCv.addEventListener('pointercancel', releaseAllExtForce);
  stageCv.addEventListener('lostpointercapture', releaseAllExtForce);

  // ---- CSV Export & Scrubber & Oscilloscope Hover ----
  document.getElementById('btnExport').addEventListener('click', () => {
    const stateNames = ['s', 'l', 'v', 'a', 'epsi', 'kappa'];
    const hdr = ['t', ...stateNames.map((k) => 'true_' + k), ...stateNames.map((k) => 'obs_' + k),
      'yobs_1', 'yobs_2', 'yobs_3', 'yobs_4', 'act_cmd', 'act_real'].join(',') + '\n';
    const body = simData.map((r) => `${r.t.toFixed(4)},${r.s.map((v) => v.toFixed(6)).join(',')},${r.obs.map((v) => v.toFixed(6)).join(',')},${r.y_obs.map((v) => v.toFixed(6)).join(',')},${r.act_cmd.toFixed(6)},${r.act_real.toFixed(6)}`).join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([hdr + body], { type: 'text/csv;charset=utf-8' }));
    a.download = `ch6_ad_bypass_${currentCtrl}_python.csv`;
    a.click();
  });

  document.getElementById('timeScrubber').addEventListener('input', (e) => {
    playing = false;
    viewIdx = Math.min(simData.length - 1, parseInt(e.target.value, 10) || 0);
    updatePlayUI(); redrawAll();
  });
  document.getElementById('horizonScrubber').addEventListener('input', (e) => {
    playing = false;
    horizonTau = (parseInt(e.target.value, 10) || 0) / 20.0;
    updatePlayUI(); redrawAll();
  });
  document.getElementById('btnHorizonZero').addEventListener('click', () => {
    horizonTau = 0.0;
    redrawAll();
  });

  for (let i = 0; i < 4; i++) {
    const cv = document.getElementById(`scope${i}`);
    cv.addEventListener('mousemove', (e) => {
      if (!simData.length) return;
      const rect = cv.getBoundingClientRect();
      const rel = (e.clientX - rect.left - 46) / Math.max(1, rect.width - 56);
      const { tStart, tEnd } = getScopeWindow();
      if (rel < 0 || rel > 1) {
        hoverIdx = null;
        document.getElementById('hoverReadout').textContent = '悬停任意示波器读取真值 / 观测值 / 方法层精确数值';
      } else {
        const targetT = tStart + rel * (tEnd - tStart);
        let best = 0, bestDiff = Infinity;
        for (let k = 0; k < simData.length; k++) {
          const d = Math.abs(simData[k].t - targetT);
          if (d < bestDiff) { bestDiff = d; best = k; }
        }
        hoverIdx = best;
        const r = simData[hoverIdx];
        document.getElementById('hoverReadout').textContent =
          `t=${r.t.toFixed(2)}s | 真值=[${r.s.map((v) => fmt(v, 2)).join(',')}] | 指令=${fmt(r.act_cmd, 3)} → 执行=${fmt(r.act_real, 3)}`;
      }
      for (let k = 0; k < 4; k++) drawScope(k);
    });
    cv.addEventListener('mouseleave', () => {
      hoverIdx = null;
      document.getElementById('hoverReadout').textContent = '悬停任意示波器读取真值 / 观测值 / 方法层精确数值';
      for (let k = 0; k < 4; k++) drawScope(k);
    });
  }
  window.addEventListener('resize', redrawAll);

  // ---- Wall-Clock Paced 50 FPS Step Pump to C-Accelerated Python Backend ----
  function updatePerfBadge(tsNow) {
    fpsFrameTimes.push(tsNow);
    while (fpsFrameTimes.length > 1 && tsNow - fpsFrameTimes[0] > 1000) fpsFrameTimes.shift();
    const el = document.getElementById('perfBadge');
    if (!el) return;
    const fps = fpsFrameTimes.length >= 2
      ? Math.round((fpsFrameTimes.length - 1) * 1000 / Math.max(1, tsNow - fpsFrameTimes[0]))
      : 0;
    const sm = adPlanner.lastPlan?.solveMs;
    el.textContent = `${fps} FPS${Number.isFinite(sm) ? ' · ' + sm.toFixed(1) + 'ms' : ''}`;
  }

  async function pumpLoop(ts) {
    if (!lastPumpTs) lastPumpTs = ts;
    const realDt = Math.min(0.06, Math.max(0, (ts - lastPumpTs) / 1000));
    lastPumpTs = ts;
    if (playing) {
      simAccumSec = Math.min(0.12, simAccumSec + realDt * speedMul);
      if (!stepInFlight && simAccumSec >= 0.02) {
        stepInFlight = true;
        const nSteps = clampVal(Math.round(simAccumSec / 0.005), 4, 24);
        simAccumSec = Math.max(0, simAccumSec - nSteps * 0.005);
        const ef = getActiveExtForce();
        if (ef) {
          const dtChunk = nSteps * 0.005;
          extArrow.activeDur += dtChunk;
          if (extArrow.pulseLeft > 0) {
            extArrow.pulseLeft = Math.max(0, extArrow.pulseLeft - dtChunk);
            if (extArrow.pulseLeft === 0 && !extArrow.active) extArrow.activeDur = 0;
          }
        }
        await postApi('/api/step', { steps: nSteps, extForce: ef });
        updatePerfBadge(performance.now());
        stepInFlight = false;
      }
    }
    requestAnimationFrame(pumpLoop);
  }

  // ---- Boot from Python Server ----
  async function boot() {
    const presetMatch = /^#ad_bypass:(\d+)$/.exec(location.hash);
    const url = presetMatch ? `/api/init?preset=${presetMatch[1]}` : '/api/init';
    const res = await fetch(url);
    const data = await res.json();
    applyServerState(data);
    syncTerminology();
    resetStageCam();
    renderPresets();
    renderControllers();
    renderAllLayerParams();
    renderScopeHeaders();
    updatePlayUI();
    redrawAll();
    requestAnimationFrame(pumpLoop);
  }

  boot();
})();
