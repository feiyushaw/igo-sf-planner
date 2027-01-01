"""V1 Moderation review + V1-V5 diagnostics stats trackers matching `自动驾驶避障试验台.html` 1:1."""

import copy
import math
from typing import Any, Callable, Dict, List, Optional, Sequence

from .prng import clamp

IGO_MOD_MODES = (
    {"value": 0, "key": "plain", "label": "0 原版", "short": "原版"},
    {"value": 1, "key": "shadow", "label": "1 只观察", "short": "只观察"},
    {"value": 2, "key": "strict", "label": "2 严格", "short": "严格"},
    {"value": 3, "key": "tiered", "label": "3 分层", "short": "分层"},
)
IGO_MOD_NAMES = ("gap", "edge", "ay", "progress", "peer")
IGO_MOD_EPS = (0.12, 0.08, 0.75, 1.5, math.log(1.5))

IGO_FOCUS_MODES = (
    {"value": 0, "key": "off", "label": "0 关闭", "short": "关闭"},
    {"value": 1, "key": "observe", "label": "1 只观察", "short": "只观察"},
    {"value": 2, "key": "active", "label": "2 启用", "short": "启用"},
)
IGO_WEAVE_MODES = IGO_FOCUS_MODES
IGO_ROUTE_MODES = IGO_FOCUS_MODES
IGO_GUIDANCE_MODES = IGO_FOCUS_MODES
IGO_BAY_USE_MODES = (
    {"value": 0, "key": "disabled", "label": "0 禁用", "short": "禁用"},
    {"value": 1, "key": "conditional", "label": "1 有条件允许", "short": "有条件允许"},
)


def _int_mode(p: Dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    raw = p.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(clamp(round(float(raw)), lo, hi))
    except (ValueError, TypeError):
        return default


def get_igo_moderation_mode(p: Dict[str, Any]) -> int:
    return _int_mode(p, "igo_moderation", 3, 0, 3)


def get_igo_focus_mode(p: Dict[str, Any]) -> int:
    return _int_mode(p, "igo_focus", 2, 0, 2)


def get_igo_weave_mode(p: Dict[str, Any]) -> int:
    return _int_mode(p, "igo_weave_focus", 2, 0, 2)


def get_igo_route_mode(p: Dict[str, Any]) -> int:
    return _int_mode(p, "igo_route_sequence", 2, 0, 2)


def get_igo_guidance_mode(p: Dict[str, Any]) -> int:
    return _int_mode(p, "igo_guidance", 2, 0, 2)


def get_igo_bay_use_mode(p: Dict[str, Any]) -> int:
    return _int_mode(p, "igo_bay_use", 0, 0, 1)


# ---- V1 Moderation ----
def create_moderation_stats(mode: int = 3) -> Dict[str, Any]:
    m = int(clamp(mode, 0, 3))
    meta = IGO_MOD_MODES[m]
    return {
        "mode": m, "policy": meta["key"], "label": meta["label"],
        "scope": "ego_ordinary_igo_mean", "checks": 0, "anchoredChecks": 0,
        "firstFeasible": 0, "triggers": 0, "costImprovedTriggers": 0,
        "interventions": 0, "yields": 0, "extraRollouts": 0,
        "whyCounts": {k: 0 for k in ("within", "yield", "first", "invalid", "gap", "edge", "ay", "progress", "peer")},
        "actionCounts": {k: 0 for k in ("full", "holdL", "holdV", "holdC", "half", "quarter", "revert")},
        "lastCheck": None, "lastTriggered": None,
    }


def record_moderation_stats(stats: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    meta = IGO_MOD_MODES[row["mode"]]
    stats["mode"] = meta["value"]
    stats["policy"] = meta["key"]
    stats["label"] = meta["label"]
    stats["checks"] += 1
    if row["hasAnchor"]:
        stats["anchoredChecks"] += 1
    if not row["hasAnchor"] and row["verdict"]["why"] == "first":
        stats["firstFeasible"] += 1
    if row["hasAnchor"] and not row["verdict"]["ok"]:
        stats["triggers"] += 1
        if row["score1"] is not None and row["score0"] is not None and row["score1"] < row["score0"]:
            stats["costImprovedTriggers"] += 1
    if row["action"] != "full":
        stats["interventions"] += 1
    if row["verdict"]["why"] == "yield":
        stats["yields"] += 1
    stats["extraRollouts"] += row["extra"]
    why = row["verdict"]["why"]
    if why in stats["whyCounts"]:
        stats["whyCounts"][why] += 1
    if row["action"] in stats["actionCounts"]:
        stats["actionCounts"][row["action"]] += 1
    worst = row["verdict"].get("worst")
    entry = {
        "step": row["step"], "t": row["t"], "it": row["it"], "mode": row["mode"],
        "hasAnchor": row["hasAnchor"], "ok": row["verdict"]["ok"], "why": why,
        "worst": worst if (worst is not None and math.isfinite(worst)) else None,
        "action": row["action"], "extra": row["extra"],
        "score0": row["score0"], "score1": row["score1"], "scoreOut": row["scoreOut"],
    }
    stats["lastCheck"] = entry
    if row["hasAnchor"] and not row["verdict"]["ok"]:
        stats["lastTriggered"] = entry
    return entry


def snapshot_moderation_stats(stats: Optional[Dict[str, Any]], frame_check: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if not stats:
        return None
    out = copy.deepcopy(stats)
    out["frameCheck"] = copy.deepcopy(frame_check) if frame_check else None
    return out


def igo_mod_progress(r: Dict[str, Any]) -> float:
    tt = r["tGrid"]
    X = r["X"]
    j = -1
    for idx, tv in enumerate(tt):
        if tv >= 3.0:
            j = idx
            break
    if j < 0:
        return X[-1][0] - X[0][0]
    if j == 0:
        return 0.0
    f = (3.0 - tt[j - 1]) / max(1e-9, tt[j] - tt[j - 1])
    return X[j - 1][0] + f * (X[j][0] - X[j - 1][0]) - X[0][0]


def igo_mod_costs(r: Dict[str, Any]) -> Optional[List[float]]:
    if not r["valid"]:
        return None
    h = r["env"]["m"]["hard"]
    return [
        max(0.0, h + 0.35 - r["minGap"]),
        max(0.0, h + 0.25 - r["curb"]),
        max(0.0, r["peak"] - 0.55 * r["env"]["p"]["ay_max"]),
        -igo_mod_progress(r),
        math.log1p(r.get("interactionLoss", 0.0)),
    ]


def igo_mod_check(ref: Optional[Sequence[float]], test: Optional[Sequence[float]], scale: float = 1.0, tiered: bool = False) -> Dict[str, Any]:
    if not test:
        return {"ok": False, "why": "invalid", "worst": None}
    if not ref:
        return {"ok": True, "why": "first", "worst": None}
    d = [(test[i] - ref[i]) / (scale * IGO_MOD_EPS[i]) for i in range(5)]
    worst = max(d)
    if tiered and 1.0 < d[3] <= 2.0 and d[4] <= -1.0 and all(z <= 0.0 for z in d[:3]):
        return {"ok": True, "why": "yield", "worst": worst}
    ok = worst <= 1.0 + 1e-10
    why = "within" if ok else IGO_MOD_NAMES[d.index(worst)]
    return {"ok": ok, "why": why, "worst": worst}


def igo_mod_review(
    ctx: Dict[str, Any],
    step: int,
    it: int,
    arrays: List[List[float]],
    proposed: Dict[str, Any],
    exact_fn: Callable[[List[float], List[float], List[float]], Dict[str, Any]],
    score_fn: Callable[[Dict[str, Any]], float],
    mode: int,
) -> Dict[str, Any]:
    active = mode in (2, 3)
    tiered = mode == 3
    state = [list(a) for a in arrays]
    before = ctx["anchor"]
    anchor_costs = igo_mod_costs(before)
    input_costs = igo_mod_costs(proposed)
    verdict = igo_mod_check(anchor_costs, input_costs, 1.0, tiered)
    row: Dict[str, Any] = {
        "step": step, "t": step * 0.005, "it": it, "mode": mode,
        "hasAnchor": bool(before["valid"]), "anchor": anchor_costs,
        "input": input_costs, "verdict": verdict,
        "score0": score_fn(before) if before["valid"] else None,
        "score1": score_fn(proposed) if proposed["valid"] else None,
        "action": "full", "extra": 0,
    }
    kept = proposed
    if before["valid"] and not verdict["ok"] and active:
        choice = None

        def try_step(name: str, ratio: Sequence[float]) -> None:
            nonlocal choice
            a_cand = [
                [ctx["saved"][j][i] + ratio[j % 3] * (state[j][i] - ctx["saved"][j][i]) for i in range(len(state[j]))]
                for j in range(len(state))
            ]
            trial = exact_fn(a_cand[0], a_cand[1], a_cand[2])
            row["extra"] += 1
            if not igo_mod_check(row["anchor"], igo_mod_costs(trial), 1.0, tiered)["ok"]:
                return
            val = score_fn(trial)
            if val >= row["score0"] - 1e-6:
                return
            if choice is None or val < choice["value"]:
                choice = {"a": a_cand, "trial": trial, "value": val, "name": name}

        try_step("holdL", (0.0, 1.0, 1.0))
        try_step("holdV", (1.0, 0.0, 1.0))
        try_step("holdC", (1.0, 1.0, 0.0))
        if choice is None:
            try_step("half", (0.5, 0.5, 0.5))
        if choice is None:
            try_step("quarter", (0.25, 0.25, 0.25))
        state = choice["a"] if choice else [list(x) for x in ctx["saved"]]
        kept = choice["trial"] if choice else before
        row["action"] = choice["name"] if choice else "revert"
        for j, arr in enumerate(arrays):
            arr[:] = state[j]

    if not before["valid"] and proposed["valid"]:
        ctx["anchor"] = proposed
        ctx["saved"] = [list(x) for x in state]
    row["output"] = igo_mod_costs(kept)
    row["scoreOut"] = score_fn(kept) if kept["valid"] else None
    return {"kept": kept, "row": row}


# ---- V2 Focus Stats ----
def create_focus_stats(mode: int = 2) -> Dict[str, Any]:
    m = int(clamp(mode, 0, 2))
    meta = IGO_FOCUS_MODES[m]
    return {
        "mode": m, "policy": meta["key"], "label": meta["label"], "scope": "ego_igo_sf",
        "plans": 0, "rounds": 0, "focusRounds": 0, "repairTriggers": 0,
        "repairGenerated": 0, "repairImproved": 0, "repairFeasible": 0,
        "repairAdopted": 0, "repairExactAdopted": 0,
        "delayTriggers": 0, "delayEvaluated": 0, "delayFeasible": 0, "delayAdopted": 0,
        "issueCounts": {k: 0 for k in ("none", "obs", "curb", "ay", "rule", "stall")},
        "lastFrame": None, "lastActive": None,
    }


def record_focus_frame(stats: Dict[str, Any], f: Dict[str, Any]) -> Dict[str, Any]:
    meta = IGO_FOCUS_MODES[int(clamp(f["mode"], 0, 2))]
    stats["mode"] = meta["value"]
    stats["policy"] = meta["key"]
    stats["label"] = meta["label"]
    stats["plans"] += 1
    stats["rounds"] += f.get("rounds", 0)
    stats["focusRounds"] += f.get("focusRounds", 0)
    stats["repairTriggers"] += f.get("repairTriggers", 0)
    stats["repairGenerated"] += f.get("repairsTried", 0)
    stats["repairImproved"] += f.get("repairsImproved", 0)
    stats["repairFeasible"] += f.get("repairsFeasible", 0)
    stats["repairAdopted"] += f.get("repairsAdopted", 0)
    if f.get("repairExactAdopted"):
        stats["repairExactAdopted"] += 1
    if f.get("delayTriggered"):
        stats["delayTriggers"] += 1
    stats["delayEvaluated"] += f.get("delayEvaluated", 0)
    stats["delayFeasible"] += f.get("delayFeasible", 0)
    if f.get("delayAdopted"):
        stats["delayAdopted"] += 1
    ik = f.get("issue", "none")
    stats["issueCounts"][ik if ik in stats["issueCounts"] else "none"] += 1
    entry = copy.deepcopy(f)
    stats["lastFrame"] = entry
    if entry.get("issue") != "none" or entry.get("delayTriggered") or entry.get("delayAdopted") or entry.get("repairsTried", 0) > 0:
        stats["lastActive"] = entry
    return entry


def snapshot_focus_stats(stats: Optional[Dict[str, Any]], frame: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if not stats:
        return None
    out = copy.deepcopy(stats)
    out["frame"] = copy.deepcopy(frame) if frame else None
    return out


# ---- V3 Weave Stats ----
def create_weave_stats(mode: int = 2) -> Dict[str, Any]:
    m = int(clamp(mode, 0, 2))
    meta = IGO_WEAVE_MODES[m]
    return {
        "mode": m, "policy": meta["key"], "label": meta["label"], "scope": "ego_weave",
        "plans": 0, "weaveFrames": 0, "triggeredFrames": 0, "extraRollouts": 0,
        "maxFrameRollouts": 0, "trials": 0, "feasibleTrials": 0, "improvedTrials": 0,
        "improvedFrames": 0, "revertedFrames": 0, "adoptedFrames": 0,
        "executedFrames": 0, "arbitrationProtectedFrames": 0,
        "stopReasonCounts": {k: 0 for k in ("not_weave", "off", "observe_only", "within_band", "budget_exhausted", "no_gain", "no_feasible", "deferred")},
        "lastFrame": None, "lastActive": None,
    }


def record_weave_frame(stats: Dict[str, Any], f: Dict[str, Any]) -> Dict[str, Any]:
    meta = IGO_WEAVE_MODES[int(clamp(f["mode"], 0, 2))]
    stats["mode"] = meta["value"]
    stats["policy"] = meta["key"]
    stats["label"] = meta["label"]
    stats["plans"] += 1
    if f.get("weaveActive"):
        stats["weaveFrames"] += 1
    if f.get("triggered"):
        stats["triggeredFrames"] += 1
    r_cnt = f.get("rollouts", 0)
    stats["extraRollouts"] += r_cnt
    if r_cnt > stats["maxFrameRollouts"]:
        stats["maxFrameRollouts"] = r_cnt
    stats["trials"] += r_cnt
    for a in f.get("actions") or []:
        if a.get("valid"):
            stats["feasibleTrials"] += 1
        if a.get("accepted"):
            stats["improvedTrials"] += 1
    if f.get("improved"):
        stats["improvedFrames"] += 1
        stats["adoptedFrames"] += 1
    if f.get("reverted"):
        stats["revertedFrames"] += 1
    if f.get("finalChosen"):
        stats["executedFrames"] += 1
    if f.get("arbitrationProtected"):
        stats["arbitrationProtectedFrames"] += 1
    sk = f.get("stopReason", "not_weave")
    stats["stopReasonCounts"][sk if sk in stats["stopReasonCounts"] else "not_weave"] += 1
    entry = copy.deepcopy(f)
    stats["lastFrame"] = entry
    if entry.get("weaveActive") or entry.get("triggered") or entry.get("rollouts", 0) > 0 or entry.get("improved"):
        stats["lastActive"] = entry
    return entry


def snapshot_weave_stats(stats: Optional[Dict[str, Any]], frame: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if not stats:
        return None
    out = copy.deepcopy(stats)
    out["frame"] = copy.deepcopy(frame) if frame else None
    return out


# ---- V4 Route Stats ----
def create_route_stats(mode: int = 2) -> Dict[str, Any]:
    m = int(clamp(mode, 0, 2))
    meta = IGO_ROUTE_MODES[m]
    return {
        "mode": m, "policy": meta["key"], "label": meta["label"], "scope": "ego_route_seq",
        "plans": 0, "navFrames": 0, "triggeredFrames": 0, "continueFrames": 0,
        "extraRollouts": 0, "maxFrameRollouts": 0, "trials": 0, "feasibleTrials": 0,
        "feasibleFrames": 0, "adoptedFrames": 0, "withdrawnFrames": 0,
        "triggerReasonCounts": {k: 0 for k in ("off", "no_nav", "not_left_or_mid", "gate_far", "gate_not_visible", "solid_closed", "already_reachable", "no_single_step", "tight_after_middle", "tight_in_left", "continue_transition", "deferred")},
        "stopReasonCounts": {k: 0 for k in ("not_needed", "off", "observe_only", "good_margin", "feasible", "budget_exhausted", "no_feasible", "withdrawn", "settled", "deferred")},
        "lastFrame": None, "lastActive": None,
    }


def record_route_frame(stats: Dict[str, Any], f: Dict[str, Any]) -> Dict[str, Any]:
    meta = IGO_ROUTE_MODES[int(clamp(f["mode"], 0, 2))]
    stats["mode"] = meta["value"]
    stats["policy"] = meta["key"]
    stats["label"] = meta["label"]
    stats["plans"] += 1
    if f.get("navActive"):
        stats["navFrames"] += 1
    if f.get("triggered"):
        stats["triggeredFrames"] += 1
    if f.get("triggerReason") == "continue_transition":
        stats["continueFrames"] += 1
    r_cnt = f.get("rollouts", 0)
    stats["extraRollouts"] += r_cnt
    if r_cnt > stats["maxFrameRollouts"]:
        stats["maxFrameRollouts"] = r_cnt
    stats["trials"] += f.get("tried", 0)
    stats["feasibleTrials"] += f.get("feasible", 0)
    if f.get("feasible", 0) > 0:
        stats["feasibleFrames"] += 1
    if f.get("adopted"):
        stats["adoptedFrames"] += 1
    if f.get("withdrawn"):
        stats["withdrawnFrames"] += 1
    tk = f.get("triggerReason", "no_nav")
    stats["triggerReasonCounts"][tk if tk in stats["triggerReasonCounts"] else "no_nav"] += 1
    sk = f.get("stopReason", "not_needed")
    stats["stopReasonCounts"][sk if sk in stats["stopReasonCounts"] else "not_needed"] += 1
    entry = copy.deepcopy(f)
    stats["lastFrame"] = entry
    if entry.get("triggered") or entry.get("rollouts", 0) > 0 or entry.get("adopted") or entry.get("withdrawn"):
        stats["lastActive"] = entry
    return entry


def snapshot_route_stats(stats: Optional[Dict[str, Any]], frame: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if not stats:
        return None
    out = copy.deepcopy(stats)
    out["frame"] = copy.deepcopy(frame) if frame else None
    return out


# ---- V5 Guidance Stats ----
def create_guidance_stats(mode: int = 2, bay_use: int = 0) -> Dict[str, Any]:
    m = int(clamp(mode, 0, 2))
    b = int(clamp(bay_use, 0, 1))
    meta = IGO_GUIDANCE_MODES[m]
    bmeta = IGO_BAY_USE_MODES[b]
    return {
        "mode": m, "policy": meta["key"], "label": meta["label"],
        "bayUse": b, "bayPolicy": bmeta["key"], "bayLabel": bmeta["label"],
        "scope": "ego_guidance", "plans": 0, "triggeredFrames": 0, "bayFrames": 0,
        "bayAdoptedFrames": 0, "waitAdoptedFrames": 0, "offcenterAdoptedFrames": 0,
        "handoverFrames": 0, "withdrawnFrames": 0, "extraRollouts": 0,
        "maxFrameRollouts": 0, "trials": 0, "feasibleTrials": 0, "feasibleFrames": 0,
        "triggerReasonCounts": {k: 0 for k in ("off", "clear_straight", "already_solved", "offcenter_straight", "bay_disabled", "bay_not_zone", "bay_entry_blocked", "exit_not_visible", "bay_bypass", "bay_continue", "advance_wait", "deferred")},
        "stopReasonCounts": {k: 0 for k in ("not_needed", "off", "observe_only", "warm_band", "in_band", "feasible", "budget_exhausted", "no_feasible", "handover", "withdrawn", "deferred")},
        "lastFrame": None, "lastActive": None,
    }


def record_guidance_frame(stats: Dict[str, Any], f: Dict[str, Any]) -> Dict[str, Any]:
    meta = IGO_GUIDANCE_MODES[int(clamp(f["mode"], 0, 2))]
    bmeta = IGO_BAY_USE_MODES[1 if f.get("bayUse") else 0]
    stats["mode"] = meta["value"]
    stats["policy"] = meta["key"]
    stats["label"] = meta["label"]
    stats["bayUse"] = bmeta["value"]
    stats["bayPolicy"] = bmeta["key"]
    stats["bayLabel"] = bmeta["label"]
    stats["plans"] += 1
    if f.get("triggered"):
        stats["triggeredFrames"] += 1
    if f.get("triggerReason") in ("bay_bypass", "bay_continue"):
        stats["bayFrames"] += 1
    r_cnt = f.get("rollouts", 0)
    stats["extraRollouts"] += r_cnt
    if r_cnt > stats["maxFrameRollouts"]:
        stats["maxFrameRollouts"] = r_cnt
    stats["trials"] += f.get("tried", 0)
    stats["feasibleTrials"] += f.get("feasible", 0)
    if f.get("feasible", 0) > 0:
        stats["feasibleFrames"] += 1
    if f.get("adopted"):
        ak = f.get("adoptedKind", "")
        if ak in ("bay", "exit"):
            stats["bayAdoptedFrames"] += 1
        elif ak == "wait":
            stats["waitAdoptedFrames"] += 1
        elif ak == "offcenter":
            stats["offcenterAdoptedFrames"] += 1
    if f.get("stopReason") == "handover":
        stats["handoverFrames"] += 1
    if f.get("stopReason") == "withdrawn":
        stats["withdrawnFrames"] += 1
    tk = f.get("triggerReason", "clear_straight")
    stats["triggerReasonCounts"][tk if tk in stats["triggerReasonCounts"] else "clear_straight"] += 1
    sk = f.get("stopReason", "not_needed")
    stats["stopReasonCounts"][sk if sk in stats["stopReasonCounts"] else "not_needed"] += 1
    entry = copy.deepcopy(f)
    stats["lastFrame"] = entry
    if entry.get("triggered") or entry.get("rollouts", 0) > 0 or entry.get("adopted") or entry.get("stopReason") in ("handover", "withdrawn"):
        stats["lastActive"] = entry
    return entry


def snapshot_guidance_stats(stats: Optional[Dict[str, Any]], frame: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    if not stats:
        return None
    out = copy.deepcopy(stats)
    out["frame"] = copy.deepcopy(frame) if frame else None
    return out
