"""Stage A: Multi-Modal Gaussian Mixture IGO (GMM-IGO) for homotopy-preserving trajectory optimization.

Maintains K = 3 persistent Gaussian components corresponding to the 3 lateral homotopy corridors:
  - Mode 0 (`left_pass`   / 左绕):   anchor l ≈ +2.35 m
  - Mode 1 (`center_keep` / 中道控速): anchor l ≈  0.00 m
  - Mode 2 (`right_borrow`/ 右借):   anchor l ≈ -2.35 m

Key mathematical properties:
  1. Stratified antithetic sampling across all K components (batched into 1 C-GCD / Metal-GPU call).
  2. Strict per-component IGO natural-gradient updates from modal elites (zero cross-mode mean collapse).
  3. Boltzmann softmax mixture weight evolution with floor + hysteresis mode-switching lock
     (eliminates frame-to-frame left/right homotopy oscillation on symmetric obstacles).
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .igo_v2_v5 import C_DEF, C_HI, C_LO, L_HI, L_LO, V_HI, V_LO
from .prng import clamp

GMM_K: int = 3
GMM_ANCHOR_L: Tuple[float, float, float] = (2.35, 0.0, -2.35)
GMM_LABELS: Tuple[str, str, str] = ("左绕", "中道", "右借")
GMM_IDS: Tuple[str, str, str] = ("left_pass", "center_keep", "right_borrow")

_C_SIG0: Tuple[float, ...] = (0.75, 0.45, 0.30, 0.25, 0.35, 0.35, 0.70, 0.20, 0.85)
_C_SIG_MIN: Tuple[float, ...] = (0.14, 0.08, 0.08, 0.06, 0.08, 0.08, 0.16, 0.06, 0.12)
_C_SIG_MAX: Tuple[float, ...] = (1.60, 0.85, 0.60, 0.45, 0.60, 0.60, 1.30, 0.65, 1.80)


def get_igo_gmm_mode(p: Optional[Dict[str, Any]]) -> int:
    if not p:
        return 0
    try:
        return 1 if int(round(float(p.get("igo_gmm_mode", 0)))) >= 1 else 0
    except (TypeError, ValueError):
        return 0


def classify_homotopy_mode(l_arr: Sequence[float]) -> int:
    """Classify a lateral knot profile into homotopy mode 0 (left), 1 (center), or 2 (right)."""
    if not l_arr:
        return 1
    n_k = min(3, len(l_arr))
    l_near = sum(float(l_arr[i]) for i in range(n_k)) / n_k
    if l_near > 0.85:
        return 0
    if l_near < -0.85:
        return 2
    return 1


class GMMState:
    """Persistent K=3 Gaussian Mixture state across replanning frames."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.muL: List[Dict[int, float]] = [{}, {}, {}]
        self.sigL: List[Dict[int, float]] = [{}, {}, {}]
        self.muV: List[Dict[int, float]] = [{}, {}, {}]
        self.sigV: List[Dict[int, float]] = [{}, {}, {}]
        self.muC: List[List[float]] = [list(C_DEF) for _ in range(GMM_K)]
        self.sigC: List[List[float]] = [list(_C_SIG0) for _ in range(GMM_K)]
        self.weights: List[float] = [1.0 / GMM_K] * GMM_K
        self.active_mode: int = 1
        self.switches: int = 0
        self.hold_frames: int = 0
        self.last_diag: Optional[Dict[str, Any]] = None

    def extract_window(
        self,
        k0: int,
        M: int,
        l_now: float,
        env_changed: bool,
        lead_cap: float,
        pred_res_expand: bool = False,
    ) -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[float]], List[List[float]], List[List[float]]]:
        """Extract [K][M] (ml, sl, mv, sv) and [K][C_DIM] (mc, sc) windows for current knots."""
        ml_k: List[List[float]] = []
        sl_k: List[List[float]] = []
        mv_k: List[List[float]] = []
        sv_k: List[List[float]] = []
        mc_k: List[List[float]] = []
        sc_k: List[List[float]] = []

        for k in range(GMM_K):
            anc = GMM_ANCHOR_L[k]
            ml = [0.0] * M
            sl = [0.0] * M
            mv = [0.0] * M
            sv = [0.0] * M
            for i in range(M):
                kk = k0 + i
                if kk not in self.muL[k]:
                    # Smooth homotopy prior: blend from current l_now at knot 0 into anchor corridor
                    t_blend = min(1.0, (i + 0.5) / 1.5)
                    ml[i] = clamp(l_now + t_blend * (anc - l_now), L_LO, L_HI)
                    sl[i] = 0.65
                    mv[i] = 0.92 if k != 1 else 0.85
                    sv[i] = 0.22
                else:
                    ml[i] = self.muL[k][kk]
                    sl[i] = max(0.14, self.sigL[k][kk])
                    mv[i] = self.muV[k][kk]
                    sv[i] = max(0.05, self.sigV[k][kk])
                if env_changed:
                    sl[i] = max(sl[i], 0.72)
                    sv[i] = max(sv[i], 0.22)
                if pred_res_expand:
                    sl[i] = max(sl[i], 0.95)
                    sv[i] = max(sv[i], 0.28)
            mc = list(self.muC[k])
            sc = list(self.sigC[k])
            mc[1] = min(mc[1], lead_cap)
            if env_changed:
                for d in range(len(sc)):
                    sc[d] = max(sc[d], _C_SIG0[d] * 0.75)
            ml_k.append(ml)
            sl_k.append(sl)
            mv_k.append(mv)
            sv_k.append(sv)
            mc_k.append(mc)
            sc_k.append(sc)
        return ml_k, sl_k, mv_k, sv_k, mc_k, sc_k

    def sample_proposals(
        self,
        ml_k: Sequence[Sequence[float]],
        sl_k: Sequence[Sequence[float]],
        mv_k: Sequence[Sequence[float]],
        sv_k: Sequence[Sequence[float]],
        mc_k: Sequence[Sequence[float]],
        sc_k: Sequence[Sequence[float]],
        n_pairs_total: int,
        z_table: Sequence[Sequence[float]],
        it: int,
        off_z: int,
        gain: float,
        lead_cap: float,
        M: int,
        max_d: int,
        c_dim: int,
    ) -> List[Dict[str, Any]]:
        """Generate stratified antithetic proposals across all K = 3 GMM components."""
        # Allocate pairs proportional to floored mixture weights so all 3 corridors stay alive
        eff_w = [max(0.20, self.weights[k]) for k in range(GMM_K)]
        sw = sum(eff_w)
        pairs_per_mode = [max(2, int(round(n_pairs_total * (eff_w[k] / sw)))) for k in range(GMM_K)]

        proposals: List[Dict[str, Any]] = []
        mid_k = M // 2
        row_cursor = off_z + it * max(9, n_pairs_total)

        for k in range(GMM_K):
            ml, sl, mv, sv, mc, sc = ml_k[k], sl_k[k], mv_k[k], sv_k[k], mc_k[k], sc_k[k]
            # Always include each component's exact mean as a candidate
            proposals.append({"lA": list(ml), "vA": list(mv), "cA": list(mc), "_gmmMode": k, "_isModeMean": True})
            for mi in range(pairs_per_mode[k]):
                z_row = z_table[(row_cursor + k * 7 + mi) % len(z_table)]
                for sgn in (1.0, -1.0):
                    dzV0 = sgn * z_row[M % max_d]
                    dzV1 = sgn * z_row[(M + 1) % max_d]
                    la = [clamp(ml[i] + sl[i] * gain * sgn * z_row[i % max_d], L_LO, L_HI) for i in range(M)]
                    va = [clamp(mv[i] + sv[i] * gain * (dzV0 if i < mid_k else dzV1), V_LO, V_HI) for i in range(M)]
                    ca = [
                        clamp(mc[d] + sc[d] * gain * sgn * z_row[(M + 2 + d) % max_d], C_LO[d], lead_cap if d == 1 else C_HI[d])
                        for d in range(c_dim)
                    ]
                    proposals.append({"lA": la, "vA": va, "cA": ca, "_gmmMode": k})
        return proposals

    def update_from_population(
        self,
        pop: Sequence[Dict[str, Any]],
        ml_k: List[List[float]],
        sl_k: List[List[float]],
        mv_k: List[List[float]],
        sv_k: List[List[float]],
        mc_k: List[List[float]],
        sc_k: List[List[float]],
        M: int,
        c_dim: int,
        eta_mu: float,
        eta_sig: float,
        eta_mu_c: float,
        eta_sig_c: float,
        lead_cap: float,
        l_now: float,
        update_mean_fn: Any,
        hyst_margin: float = 0.85,
        temp: float = 2.5,
    ) -> Dict[str, Any]:
        """Update each GMM component independently from its own homotopy cluster and pick active mode with hysteresis."""
        # Partition population strictly by homotopy corridor (zero cross-mode mean averaging!)
        mode_feas: List[List[Dict[str, Any]]] = [[], [], []]
        mode_all: List[List[Dict[str, Any]]] = [[], [], []]
        for c in pop:
            mk = classify_homotopy_mode(c["lA"])
            c["_gmmCluster"] = mk
            if isinstance(c.get("res"), dict):
                c["res"]["gmmMode"] = mk
            mode_all[mk].append(c)
            if c["res"]["valid"]:
                mode_feas[mk].append(c)

        mode_scores: List[Optional[float]] = [None, None, None]
        mode_best: List[Optional[Dict[str, Any]]] = [None, None, None]
        mode_feas_cnt: List[int] = [0, 0, 0]

        def _mode_lex_key(c: Dict[str, Any]) -> Tuple[int, float, float]:
            td = c["res"].get("terminalDiag") or {}
            bs = 0 if td.get("brakeSafe", True) else 1
            bv = float(td.get("brakeViolation", 0.0)) if bs else 0.0
            return (bs, bv, float(c["res"]["branchScore"]))

        mode_brake_safe: List[bool] = [False, False, False]
        for k in range(GMM_K):
            feas = sorted(mode_feas[k], key=_mode_lex_key)
            mode_feas_cnt[k] = len(feas)
            if feas:
                mode_best[k] = feas[0]
                mode_scores[k] = float(feas[0]["res"]["branchScore"])
                mode_brake_safe[k] = bool((feas[0]["res"].get("terminalDiag") or {}).get("brakeSafe", True))
                # Prefer brakeSafe candidates strictly inside this homotopy mode
                safe_feas = [c for c in feas if (c["res"].get("terminalDiag") or {}).get("brakeSafe", True)]
                pool = safe_feas if safe_feas else feas
                mu_eff = max(1, min(len(pool), max(2, int(len(pool) * 0.50))))
            else:
                # Mode k currently has no feasible sample: gently pull toward homotopy anchor with healthy sigma
                anc = GMM_ANCHOR_L[k]
                for i in range(M):
                    t_b = min(1.0, (i + 0.5) / 1.5)
                    tgt = clamp(l_now + t_b * (anc - l_now), L_LO, L_HI)
                    ml_k[k][i] = clamp(0.75 * ml_k[k][i] + 0.25 * tgt, L_LO, L_HI)
                    sl_k[k][i] = clamp(max(sl_k[k][i], 0.72), 0.16, 1.40)
                    sv_k[k][i] = clamp(max(sv_k[k][i], 0.24), 0.05, 0.34)
                continue

            wts = [max(1e-3, math.log(mu_eff + 0.5) - math.log(r + 1)) for r in range(mu_eff)]
            ws = sum(wts)
            wts = [w / ws for w in wts]

            for i in range(M):
                tgt_l = sum(wts[r] * pool[r]["lA"][i] for r in range(mu_eff))
                tgt_v = sum(wts[r] * pool[r]["vA"][i] for r in range(mu_eff))
                ol, ov = ml_k[k][i], mv_k[k][i]
                ml_k[k][i] = clamp(ol + update_mean_fn(eta_mu * (tgt_l - ol), 0.42), L_LO, L_HI)
                mv_k[k][i] = clamp(ov + update_mean_fn(eta_mu * (tgt_v - ov), 0.12), V_LO, V_HI)
                vl = sum(wts[r] * (pool[r]["lA"][i] - ol) ** 2 for r in range(mu_eff))
                vv = sum(wts[r] * (pool[r]["vA"][i] - ov) ** 2 for r in range(mu_eff))
                sl_k[k][i] = clamp(math.sqrt((1.0 - eta_sig) * sl_k[k][i] ** 2 + eta_sig * vl), 0.14, 1.45)
                sv_k[k][i] = clamp(math.sqrt((1.0 - eta_sig) * sv_k[k][i] ** 2 + eta_sig * vv), 0.05, 0.34)

            for d in range(c_dim):
                tgt_c = sum(wts[r] * pool[r]["cA"][d] for r in range(mu_eff))
                oc = mc_k[k][d]
                mc_k[k][d] = clamp(oc + update_mean_fn(eta_mu_c * (tgt_c - oc), _C_SIG0[d]), C_LO[d], lead_cap if d == 1 else C_HI[d])
                vc_v = sum(wts[r] * (pool[r]["cA"][d] - oc) ** 2 for r in range(mu_eff))
                sc_k[k][d] = clamp(math.sqrt((1.0 - eta_sig_c) * sc_k[k][d] ** 2 + eta_sig_c * vc_v), _C_SIG_MIN[d], _C_SIG_MAX[d])

        # Softmax mixture weight update
        valid_modes = [k for k in range(GMM_K) if mode_scores[k] is not None]
        if valid_modes:
            j_min = min(mode_scores[k] for k in valid_modes)  # type: ignore[arg-type]
            raw_w = []
            for k in range(GMM_K):
                if mode_scores[k] is None:
                    raw_w.append(0.04)
                else:
                    dj = max(0.0, float(mode_scores[k]) - j_min)
                    lik = math.exp(-min(25.0, dj / max(0.25, temp)))
                    raw_w.append(max(0.05, 0.65 * self.weights[k] + 0.35 * lik))
            sw = sum(raw_w)
            self.weights = [w / sw for w in raw_w]

        # Hysteresis active-mode selection with lexicographic Layer-1 safety priority
        prev_mode = self.active_mode
        hyst_held = False
        chosen_mode = prev_mode
        if valid_modes:
            safe_modes = [k for k in valid_modes if mode_brake_safe[k]]
            cand_modes = safe_modes if safe_modes else valid_modes
            best_raw_mode = min(cand_modes, key=lambda k: float(mode_scores[k]))  # type: ignore[arg-type]
            if prev_mode in cand_modes and best_raw_mode != prev_mode:
                j_prev = float(mode_scores[prev_mode])  # type: ignore[arg-type]
                j_best = float(mode_scores[best_raw_mode])  # type: ignore[arg-type]
                if j_best >= j_prev - hyst_margin:
                    chosen_mode = prev_mode
                    hyst_held = True
                else:
                    chosen_mode = best_raw_mode
            else:
                chosen_mode = best_raw_mode

        return {
            "chosenMode": chosen_mode,
            "prevMode": prev_mode,
            "hystHeld": hyst_held,
            "modeScores": mode_scores,
            "modeBest": mode_best,
            "modeFeasCnt": mode_feas_cnt,
            "validModes": valid_modes,
        }

    def commit_window(
        self,
        k0: int,
        M: int,
        ml_k: Sequence[Sequence[float]],
        sl_k: Sequence[Sequence[float]],
        mv_k: Sequence[Sequence[float]],
        sv_k: Sequence[Sequence[float]],
        mc_k: Sequence[Sequence[float]],
        sc_k: Sequence[Sequence[float]],
        chosen_mode: int,
        mode_scores: Sequence[Optional[float]],
        mode_feas_cnt: Sequence[int],
        hyst_held: bool,
    ) -> Dict[str, Any]:
        """Persist updated K=3 Gaussian Mixture parameters and commit mode switch counter."""
        if chosen_mode != self.active_mode:
            self.switches += 1
            self.hold_frames = 0
        else:
            self.hold_frames += 1
        self.active_mode = chosen_mode

        for k in range(GMM_K):
            for i in range(M):
                kk = k0 + i
                self.muL[k][kk] = float(ml_k[k][i])
                self.sigL[k][kk] = float(sl_k[k][i])
                self.muV[k][kk] = float(mv_k[k][i])
                self.sigV[k][kk] = float(sv_k[k][i])
            for kk in list(self.muL[k].keys()):
                if kk < k0 - 2:
                    self.muL[k].pop(kk, None)
                    self.sigL[k].pop(kk, None)
                    self.muV[k].pop(kk, None)
                    self.sigV[k].pop(kk, None)
            self.muC[k] = list(mc_k[k])
            self.sigC[k] = list(sc_k[k])

        diag = {
            "enabled": True,
            "K": GMM_K,
            "activeMode": int(self.active_mode),
            "activeId": GMM_IDS[self.active_mode],
            "activeLabel": GMM_LABELS[self.active_mode],
            "weights": [round(w, 3) for w in self.weights],
            "modeScores": [round(float(s), 2) if s is not None else None for s in mode_scores],
            "modeFeasible": [int(c) for c in mode_feas_cnt],
            "switches": int(self.switches),
            "holdFrames": int(self.hold_frames),
            "hysteresisHeld": bool(hyst_held),
        }
        self.last_diag = diag
        return diag
