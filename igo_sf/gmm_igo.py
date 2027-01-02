"""True Joint (l, v) Soft-EM Multi-Modal Gaussian Mixture IGO (GMM-IGO).

Maintains K = 3 persistent Gaussian components in joint lateral-longitudinal trajectory
space (l_{1:M}, v_{1:M}, c_{1:9}) with ZERO hard-coded geometric lane-splitting rules:
  1. Stratified antithetic sampling across all K components (batched into 1 C-GCD / Metal-GPU call).
  2. True EM soft posterior responsibilities in joint (l, v) space:
       r_{ik} ∝ π_k · N((l_i, v_i) | μ^{(k)}, Σ^{(k)})
     enabling BOTH lateral homotopy separation (left vs right bypass) AND same-lane
     longitudinal speed-mode separation (assert/beat vs yield/follow) to emerge naturally.
  3. Responsibility-weighted IGO natural-gradient updates with lexicographic Layer-1 safety priority.
  4. Symmetric KL / Mahalanobis collapse repulsion so duplicate components automatically
     re-seed onto distinct high-value corridors or complementary speed regimes.
  5. Scale-free relative hysteresis (4% margin) eliminating frame-to-frame mode chatter.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .igo_v2_v5 import C_DEF, C_HI, C_LO, L_HI, L_LO, V_HI, V_LO
from .prng import clamp

GMM_K: int = 3
# Initial diverse priors across joint (l, v): left-fast, center-yield, right-fast
_INIT_PRIOR_LV: Tuple[Tuple[float, float], ...] = (
    (2.35, 0.94),   # Mode 0: left / fast prior
    (0.00, 0.68),   # Mode 1: center / yield prior
    (-2.35, 0.90),  # Mode 2: right / fast prior
)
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
    """Semantic helper label for UI coloring based on mean near-horizon lateral offset."""
    if not l_arr:
        return 1
    n_k = min(3, len(l_arr))
    l_near = sum(float(l_arr[i]) for i in range(n_k)) / n_k
    if l_near > 0.85:
        return 0
    if l_near < -0.85:
        return 2
    return 1


def _describe_mode(l_mean: float, v_mean: float) -> Tuple[str, str]:
    """Human-readable label describing the emergent (l, v) mode."""
    if l_mean > 0.85:
        return ("left_fast" if v_mean >= 0.78 else "left_yield", "左绕" + ("快" if v_mean >= 0.78 else "让"))
    if l_mean < -0.85:
        return ("right_fast" if v_mean >= 0.78 else "right_yield", "右借" + ("快" if v_mean >= 0.78 else "让"))
    return ("center_assert" if v_mean >= 0.78 else "center_yield", "中道抢行" if v_mean >= 0.78 else "中道礼让")


def _normalized_component_distance(
    ml_a: Sequence[float], mv_a: Sequence[float],
    ml_b: Sequence[float], mv_b: Sequence[float],
    M: int,
) -> float:
    """Dimensionless joint (l, v) separation between two GMM components."""
    n_k = max(1, M)
    dl2 = sum(((ml_a[i] - ml_b[i]) / 1.1) ** 2 for i in range(n_k)) / n_k
    dv2 = sum(((mv_a[i] - mv_b[i]) / 0.22) ** 2 for i in range(n_k)) / n_k
    return math.sqrt(dl2 + dv2)


class GMMState:
    """Persistent K=3 Joint (l, v) Soft-EM Gaussian Mixture state across replanning frames."""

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
            anc_l, anc_v = _INIT_PRIOR_LV[k]
            ml, sl, mv, sv = [0.0] * M, [0.0] * M, [0.0] * M, [0.0] * M
            for i in range(M):
                kk = k0 + i
                if kk not in self.muL[k]:
                    t_blend = min(1.0, (i + 0.5) / 1.5)
                    ml[i] = clamp(l_now + t_blend * (anc_l - l_now), L_LO, L_HI)
                    sl[i] = 0.65
                    mv[i] = anc_v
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
        eff_w = [max(0.20, self.weights[k]) for k in range(GMM_K)]
        sw = sum(eff_w)
        pairs_per_mode = [max(2, int(round(n_pairs_total * (eff_w[k] / sw)))) for k in range(GMM_K)]

        proposals: List[Dict[str, Any]] = []
        mid_k = M // 2
        row_cursor = off_z + it * max(9, n_pairs_total)

        for k in range(GMM_K):
            ml, sl, mv, sv, mc, sc = ml_k[k], sl_k[k], mv_k[k], sv_k[k], mc_k[k], sc_k[k]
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

    def compute_responsibilities(
        self,
        samples: Sequence[Dict[str, Any]],
        ml_k: Sequence[Sequence[float]],
        sl_k: Sequence[Sequence[float]],
        mv_k: Sequence[Sequence[float]],
        sv_k: Sequence[Sequence[float]],
        M: int,
    ) -> Tuple[List[List[float]], float]:
        """Compute true Gaussian Mixture E-step soft responsibilities r_{ik} in joint (l, v) space."""
        n_s = len(samples)
        if n_s == 0:
            return [], 0.0
        n_use = max(1, M)
        resps: List[List[float]] = []
        ent_sum = 0.0
        log_pis = [math.log(max(1e-3, self.weights[k])) for k in range(GMM_K)]

        for c in samples:
            la = c["lA"]
            va = c["vA"]
            log_p = [0.0] * GMM_K
            for k in range(GMM_K):
                dist_acc = 0.0
                log_det = 0.0
                for i in range(n_use):
                    sig_l = max(0.35, sl_k[k][i])
                    sig_v = max(0.10, sv_k[k][i])
                    dl = (la[i] - ml_k[k][i]) / sig_l
                    dv = (va[i] - mv_k[k][i]) / sig_v
                    # Equal weight on lateral & longitudinal normalized coordinates (allows both lateral & speed multimodality)
                    dist_acc += dl * dl + 1.35 * dv * dv
                    log_det += math.log(sig_l * sig_v)
                log_p[k] = log_pis[k] - 0.5 * (dist_acc / n_use) - 0.25 * (log_det / n_use)
            mx = max(log_p)
            exps = [math.exp(max(-30.0, lp - mx)) for lp in log_p]
            sm = sum(exps)
            rk = [e / sm for e in exps]
            resps.append(rk)
            ent_sum += -sum(p * math.log(max(1e-9, p)) for p in rk)
        return resps, ent_sum / n_s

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
        hyst_rel: float = 0.04,
        temp: float = 2.5,
    ) -> Dict[str, Any]:
        """True Soft-EM + IGO natural-gradient update in joint (l, v) space with KL collapse repulsion."""

        def _lex_key(c: Dict[str, Any]) -> Tuple[int, float, float]:
            td = c["res"].get("terminalDiag") or {}
            bs = 0 if td.get("brakeSafe", True) else 1
            bv = float(td.get("brakeViolation", 0.0)) if bs else 0.0
            return (bs, bv, float(c["res"]["branchScore"]))

        # E-step: compute soft posterior responsibilities r_{ik} across ALL samples in joint (l, v) space
        resps_all, avg_ent = self.compute_responsibilities(pop, ml_k, sl_k, mv_k, sv_k, M)
        for idx, c in enumerate(pop):
            dom_k = max(range(GMM_K), key=lambda k: resps_all[idx][k])
            c["_gmmCluster"] = dom_k
            c["_gmmResp"] = resps_all[idx]
            if isinstance(c.get("res"), dict):
                c["res"]["gmmMode"] = dom_k

        # Filter feasible samples (and rank with lexicographic Layer-1 safety priority)
        feas_idx = [i for i, c in enumerate(pop) if c["res"]["valid"]]
        feas_sorted = sorted(feas_idx, key=lambda i: _lex_key(pop[i]))

        # Compute global IGO elite utility weights u_i among feasible samples (purely rank-based, scale-free)
        n_f = len(feas_sorted)
        igo_u: Dict[int, float] = {}
        if n_f > 0:
            mu_global = max(2, int(math.ceil(n_f * 0.65)))
            for rank, idx in enumerate(feas_sorted):
                if rank < mu_global:
                    igo_u[idx] = max(0.05, math.log(mu_global + 0.5) - math.log(rank + 1))
                else:
                    igo_u[idx] = 0.05

        mode_scores: List[Optional[float]] = [None, None, None]
        mode_best: List[Optional[Dict[str, Any]]] = [None, None, None]
        mode_feas_cnt: List[int] = [0, 0, 0]
        mode_brake_safe: List[bool] = [False, False, False]

        # If NO feasible samples exist anywhere in the population, fall back to
        # least-infeasible IGO natural-gradient descent (matching unimodal IGO / CEM / CMA-ES)
        # so the mixture actively deforms out of newly blocked corridors instead of freezing.
        pop_sorted_infeas = sorted(range(len(pop)), key=lambda i: _lex_key(pop[i])) if n_f == 0 else []

        # M-step: per-component responsibility-weighted IGO natural-gradient update
        for k in range(GMM_K):
            # Samples where component k has meaningful responsibility (r_{ik} >= 0.15)
            k_feas = [i for i in feas_sorted if resps_all[i][k] >= 0.15]
            # Prefer brakeSafe candidates inside mode k
            k_safe = [i for i in k_feas if (pop[i]["res"].get("terminalDiag") or {}).get("brakeSafe", True)]
            k_pool = k_safe if k_safe else k_feas
            mode_feas_cnt[k] = len(k_feas)

            if not k_pool:
                if n_f == 0 and pop_sorted_infeas:
                    # Global infeasible-regime recovery: deform component means toward
                    # least-infeasible trajectories while preserving wide exploration std.
                    if k == self.active_mode:
                        inf_pool = pop_sorted_infeas[: max(2, min(len(pop_sorted_infeas), 5))]
                        use_resp = False
                    else:
                        k_inf = [i for i in pop_sorted_infeas if resps_all[i][k] >= 0.15]
                        inf_pool = k_inf[: max(2, min(len(k_inf), 4))] if k_inf else []
                        use_resp = True
                    if inf_pool:
                        mu_inf = len(inf_pool)
                        raw_w = [
                            (resps_all[inf_pool[r]][k] if use_resp else 1.0)
                            * max(1e-3, math.log(mu_inf + 0.5) - math.log(r + 1))
                            for r in range(mu_inf)
                        ]
                        ws = sum(raw_w)
                        if ws > 1e-12:
                            wts = [w / ws for w in raw_w]
                            for i in range(M):
                                tgt_l = sum(wts[r] * pop[inf_pool[r]]["lA"][i] for r in range(mu_inf))
                                tgt_v = sum(wts[r] * pop[inf_pool[r]]["vA"][i] for r in range(mu_inf))
                                ol, ov = ml_k[k][i], mv_k[k][i]
                                ml_k[k][i] = clamp(ol + update_mean_fn(eta_mu * (tgt_l - ol), 0.55), L_LO, L_HI)
                                mv_k[k][i] = clamp(ov + update_mean_fn(eta_mu * (tgt_v - ov), 0.16), V_LO, V_HI)
                                vl = sum(wts[r] * (pop[inf_pool[r]]["lA"][i] - ol) ** 2 for r in range(mu_inf))
                                vv = sum(wts[r] * (pop[inf_pool[r]]["vA"][i] - ov) ** 2 for r in range(mu_inf))
                                sl_k[k][i] = clamp(max(1.45, math.sqrt((1.0 - eta_sig) * sl_k[k][i] ** 2 + eta_sig * vl)), 0.16, 1.85)
                                sv_k[k][i] = clamp(max(0.28, math.sqrt((1.0 - eta_sig) * sv_k[k][i] ** 2 + eta_sig * vv)), 0.06, 0.34)
                            for d in range(c_dim):
                                tgt_c = sum(wts[r] * pop[inf_pool[r]]["cA"][d] for r in range(mu_inf))
                                oc = mc_k[k][d]
                                mc_k[k][d] = clamp(oc + update_mean_fn(eta_mu_c * (tgt_c - oc), _C_SIG0[d]), C_LO[d], lead_cap if d == 1 else C_HI[d])
                                sc_k[k][d] = clamp(max(sc_k[k][d], _C_SIG0[d]), _C_SIG_MIN[d], _C_SIG_MAX[d])
                            continue
                # Gently widen variance so empty component can rediscover a corridor next round
                sl_floor = 1.55 if n_f == 0 else 0.78
                for i in range(M):
                    sl_k[k][i] = clamp(max(sl_k[k][i], sl_floor), 0.16, 1.85)
                    sv_k[k][i] = clamp(max(sv_k[k][i], 0.28 if n_f == 0 else 0.24), 0.06, 0.34)
                continue

            best_i = min(k_pool, key=lambda i: _lex_key(pop[i]))
            mode_best[k] = pop[best_i]
            mode_scores[k] = float(pop[best_i]["res"]["branchScore"])
            mode_brake_safe[k] = bool((pop[best_i]["res"].get("terminalDiag") or {}).get("brakeSafe", True))

            # Within-mode rank weights combined with EM soft responsibility r_{ik}
            k_pool_sorted = sorted(k_pool, key=lambda i: _lex_key(pop[i]))
            mu_k = max(1, min(len(k_pool_sorted), max(2, int(len(k_pool_sorted) * 0.55))))
            raw_w = [
                resps_all[k_pool_sorted[r]][k] * max(1e-3, math.log(mu_k + 0.5) - math.log(r + 1))
                for r in range(mu_k)
            ]
            ws = sum(raw_w)
            if ws <= 1e-12:
                continue
            wts = [w / ws for w in raw_w]

            for i in range(M):
                tgt_l = sum(wts[r] * pop[k_pool_sorted[r]]["lA"][i] for r in range(mu_k))
                tgt_v = sum(wts[r] * pop[k_pool_sorted[r]]["vA"][i] for r in range(mu_k))
                ol, ov = ml_k[k][i], mv_k[k][i]
                ml_k[k][i] = clamp(ol + update_mean_fn(eta_mu * (tgt_l - ol), 0.42), L_LO, L_HI)
                mv_k[k][i] = clamp(ov + update_mean_fn(eta_mu * (tgt_v - ov), 0.14), V_LO, V_HI)
                vl = sum(wts[r] * (pop[k_pool_sorted[r]]["lA"][i] - ol) ** 2 for r in range(mu_k))
                vv = sum(wts[r] * (pop[k_pool_sorted[r]]["vA"][i] - ov) ** 2 for r in range(mu_k))
                sl_k[k][i] = clamp(math.sqrt((1.0 - eta_sig) * sl_k[k][i] ** 2 + eta_sig * vl), 0.14, 1.85)
                sv_k[k][i] = clamp(math.sqrt((1.0 - eta_sig) * sv_k[k][i] ** 2 + eta_sig * vv), 0.05, 0.34)

            for d in range(c_dim):
                tgt_c = sum(wts[r] * pop[k_pool_sorted[r]]["cA"][d] for r in range(mu_k))
                oc = mc_k[k][d]
                mc_k[k][d] = clamp(oc + update_mean_fn(eta_mu_c * (tgt_c - oc), _C_SIG0[d]), C_LO[d], lead_cap if d == 1 else C_HI[d])
                vc_v = sum(wts[r] * (pop[k_pool_sorted[r]]["cA"][d] - oc) ** 2 for r in range(mu_k))
                sc_k[k][d] = clamp(math.sqrt((1.0 - eta_sig_c) * sc_k[k][d] ** 2 + eta_sig_c * vc_v), _C_SIG_MIN[d], _C_SIG_MAX[d])

        # Mode-collapse repulsion: if two components merge in joint (l, v) space, re-seed the weaker one
        for a in range(GMM_K):
            for b in range(a + 1, GMM_K):
                dist_ab = _normalized_component_distance(ml_k[a], mv_k[a], ml_k[b], mv_k[b], M)
                if dist_ab < 0.30:
                    ja = mode_scores[a] if mode_scores[a] is not None else 1e9
                    jb = mode_scores[b] if mode_scores[b] is not None else 1e9
                    weak = b if ja <= jb else a
                    strong = a if weak == b else b
                    # Find feasible sample farthest from the dominant component, else orthogonal (l, v) seed
                    far_cand = None
                    far_d = 0.45
                    for idx in feas_sorted:
                        d_s = _normalized_component_distance(pop[idx]["lA"], pop[idx]["vA"], ml_k[strong], mv_k[strong], M)
                        if d_s > far_d:
                            far_d = d_s
                            far_cand = pop[idx]
                    if far_cand is not None:
                        ml_k[weak] = list(far_cand["lA"])
                        mv_k[weak] = list(far_cand["vA"])
                    else:
                        # Orthogonal speed/lateral re-seed
                        anc_l, anc_v = _INIT_PRIOR_LV[weak]
                        for i in range(M):
                            t_b = min(1.0, (i + 0.5) / 1.5)
                            ml_k[weak][i] = clamp(l_now + t_b * (anc_l - l_now), L_LO, L_HI)
                            mv_k[weak][i] = clamp(0.55 if mv_k[strong][i] > 0.78 else 0.94, V_LO, V_HI)
                    for i in range(M):
                        sl_k[weak][i] = max(sl_k[weak][i], 0.65)
                        sv_k[weak][i] = max(sv_k[weak][i], 0.22)

        # Mixture weight update from responsibility-weighted Boltzmann evidence
        valid_modes = [k for k in range(GMM_K) if mode_scores[k] is not None]
        if valid_modes:
            j_min = min(float(mode_scores[k]) for k in valid_modes)  # type: ignore[arg-type]
            raw_pi = []
            for k in range(GMM_K):
                if mode_scores[k] is None:
                    raw_pi.append(0.05)
                else:
                    dj = max(0.0, float(mode_scores[k]) - j_min)
                    lik = math.exp(-min(25.0, dj / max(0.25, temp)))
                    raw_pi.append(max(0.06, 0.65 * self.weights[k] + 0.35 * lik))
            sw_pi = sum(raw_pi)
            self.weights = [w / sw_pi for w in raw_pi]

        # Scale-free relative hysteresis + lexicographic Layer-1 safety dominance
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
                rel_margin = hyst_rel * max(1.0, abs(j_prev))
                if j_best >= j_prev - rel_margin:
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
            "avgEntropy": avg_ent,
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
        avg_entropy: float = 0.0,
    ) -> Dict[str, Any]:
        """Persist updated K=3 Soft-EM GMM parameters and build diagnostics."""
        if chosen_mode != self.active_mode:
            self.switches += 1
            self.hold_frames = 0
        else:
            self.hold_frames += 1
        self.active_mode = chosen_mode

        mode_means_lv: List[List[float]] = []
        mode_labels: List[str] = []
        mode_ids: List[str] = []
        n_k = max(1, min(3, M))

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
            l_avg = sum(ml_k[k][i] for i in range(n_k)) / n_k
            v_avg = sum(mv_k[k][i] for i in range(n_k)) / n_k
            mode_means_lv.append([round(l_avg, 2), round(v_avg, 2)])
            mid, mlbl = _describe_mode(l_avg, v_avg)
            mode_ids.append(mid)
            mode_labels.append(mlbl)

        diag = {
            "enabled": True,
            "K": GMM_K,
            "softEM": True,
            "activeMode": int(self.active_mode),
            "activeId": mode_ids[self.active_mode],
            "activeLabel": mode_labels[self.active_mode],
            "modeLabels": mode_labels,
            "modeMeansLV": mode_means_lv,
            "weights": [round(w, 3) for w in self.weights],
            "modeScores": [round(float(s), 2) if s is not None else None for s in mode_scores],
            "modeFeasible": [int(c) for c in mode_feas_cnt],
            "switches": int(self.switches),
            "holdFrames": int(self.hold_frames),
            "hysteresisHeld": bool(hyst_held),
            "avgEntropy": round(avg_entropy, 3),
        }
        self.last_diag = diag
        return diag
