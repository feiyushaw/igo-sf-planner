"""Principle-based sampling optimization baselines (CEM, MPPI, Sep-CMA-ES) on the exact
same policy manifold (l_{1:M}, v_{1:M}, c_{0:8}) as IGO-SF for fair scientific comparison.

Zero third-party dependencies (pure Python 3.9+ stdlib).
"""

import math
from typing import Any, Callable, Dict, List, Sequence

from .igo_v2_v5 import C_HI, C_LO, L_HI, L_LO, V_HI, V_LO
from .prng import clamp

OPT_MODE_IGO: int = 0
OPT_MODE_CEM: int = 1
OPT_MODE_MPPI: int = 2
OPT_MODE_CMAES: int = 3

OPT_MODE_NAMES: Dict[int, str] = {
    OPT_MODE_IGO: "IGO-SF",
    OPT_MODE_CEM: "CEM",
    OPT_MODE_MPPI: "MPPI",
    OPT_MODE_CMAES: "Sep-CMA-ES",
}

_C_SIG0 = (0.75, 0.45, 0.30, 0.25, 0.35, 0.35, 0.70, 0.20, 0.85)
_C_SIG_MIN = (0.14, 0.08, 0.08, 0.06, 0.08, 0.08, 0.16, 0.06, 0.12)
_C_SIG_MAX = (1.60, 0.85, 0.60, 0.45, 0.60, 0.60, 1.30, 0.65, 1.80)


def get_igo_opt_mode(p: Any) -> int:
    if not p:
        return OPT_MODE_IGO
    try:
        v = int(round(float(p.get("igo_opt_mode", 0))))
    except (TypeError, ValueError):
        return OPT_MODE_IGO
    return v if v in OPT_MODE_NAMES else OPT_MODE_IGO


def update_cem(
    pop: Sequence[Dict[str, Any]],
    ml: List[float],
    sl: List[float],
    mv: List[float],
    sv: List[float],
    mc: List[float],
    sc: List[float],
    M: int,
    c_dim: int,
    lead_cap: float,
    update_mean_fn: Callable[[float, float], float],
    elite_frac: float = 0.25,
    alpha: float = 0.70,
) -> int:
    """Standard Cross-Entropy Method (CEM): unweighted top-rho elite mean/std refit with smoothing.

    `pop` is assumed pre-sorted by lexicographic safety + cost (best first).
    Returns effective elite count `mu_eff`.
    """
    feas = [c for c in pop if c["res"]["valid"]]
    pool = feas if feas else list(pop)
    if not pool:
        return 1
    mu_eff = min(len(pool), max(1, int(math.ceil(len(pool) * elite_frac))))
    elites = pool[:mu_eff]
    inv_n = 1.0 / mu_eff

    for i in range(M):
        mean_l = sum(c["lA"][i] for c in elites) * inv_n
        mean_v = sum(c["vA"][i] for c in elites) * inv_n
        ol, ov = ml[i], mv[i]
        ml[i] = clamp(ol + update_mean_fn(alpha * (mean_l - ol), 0.50), L_LO, L_HI)
        mv[i] = clamp(ov + update_mean_fn(alpha * (mean_v - ov), 0.16), V_LO, V_HI)
        var_l = sum((c["lA"][i] - mean_l) ** 2 for c in elites) * inv_n
        var_v = sum((c["vA"][i] - mean_v) ** 2 for c in elites) * inv_n
        sl[i] = clamp(math.sqrt((1.0 - alpha) * sl[i] * sl[i] + alpha * var_l), 0.16, 2.10)
        sv[i] = clamp(math.sqrt((1.0 - alpha) * sv[i] * sv[i] + alpha * var_v), 0.06, 0.34)

    for d in range(c_dim):
        mean_c = sum(c["cA"][d] for c in elites) * inv_n
        oc = mc[d]
        mc[d] = clamp(oc + update_mean_fn(alpha * (mean_c - oc), _C_SIG0[d]), C_LO[d], lead_cap if d == 1 else C_HI[d])
        var_c = sum((c["cA"][d] - mean_c) ** 2 for c in elites) * inv_n
        sc[d] = clamp(math.sqrt((1.0 - alpha) * sc[d] * sc[d] + alpha * var_c), _C_SIG_MIN[d], _C_SIG_MAX[d])

    return mu_eff


def update_mppi(
    pop: Sequence[Dict[str, Any]],
    ml: List[float],
    sl: List[float],
    mv: List[float],
    sv: List[float],
    mc: List[float],
    sc: List[float],
    M: int,
    c_dim: int,
    lead_cap: float,
    update_mean_fn: Callable[[float, float], float],
    temperature: float = 4.0,
) -> int:
    """Standard Model Predictive Path Integral (MPPI): Boltzmann exponential importance weights
    with fixed exploration covariance (no variance collapse).

    Returns number of candidates carrying >= 1% weight mass.
    """
    feas = [c for c in pop if c["res"]["valid"]]
    pool = feas if feas else list(pop)
    if not pool:
        return 1
    j_min = min(float(c["res"]["branchScore"]) for c in pool)
    lam = max(0.5, float(temperature))
    raw_w = [math.exp(-min(35.0, max(0.0, float(c["res"]["branchScore"]) - j_min) / lam)) for c in pool]
    ws = sum(raw_w)
    if ws <= 1e-12:
        wts = [1.0 / len(pool)] * len(pool)
    else:
        wts = [w / ws for w in raw_w]

    # MPPI updates the mean directly via exponential importance weighting while keeping
    # exploration std fixed at nominal floor levels.
    for i in range(M):
        tgt_l = sum(wts[r] * pool[r]["lA"][i] for r in range(len(pool)))
        tgt_v = sum(wts[r] * pool[r]["vA"][i] for r in range(len(pool)))
        ol, ov = ml[i], mv[i]
        ml[i] = clamp(ol + update_mean_fn(tgt_l - ol, 0.55), L_LO, L_HI)
        mv[i] = clamp(ov + update_mean_fn(tgt_v - ov, 0.18), V_LO, V_HI)
        sl[i] = 0.72
        sv[i] = 0.20

    for d in range(c_dim):
        tgt_c = sum(wts[r] * pool[r]["cA"][d] for r in range(len(pool)))
        oc = mc[d]
        mc[d] = clamp(oc + update_mean_fn(0.65 * (tgt_c - oc), _C_SIG0[d]), C_LO[d], lead_cap if d == 1 else C_HI[d])
        sc[d] = _C_SIG0[d] * 0.65

    return max(1, sum(1 for w in wts if w >= 0.01))


class SepCMAESState:
    """Separable CMA-ES (Ros & Hansen, PPSN 2008) state over joint (l_{1:M}, v_{1:M}, c_{0:8}).

    Maintains global step-size sigma via Cumulative Step-Size Adaptation (CSA) and
    diagonal covariance matrix C_diag via rank-one + rank-mu evolution path updates.
    """

    def __init__(self) -> None:
        self.dim: int = 0
        self.sigma: float = 1.0
        self.ps: List[float] = []
        self.pc: List[float] = []
        self.c_diag: List[float] = []
        self.gen: int = 0

    def reset(self, dim: int = 0) -> None:
        self.dim = dim
        self.sigma = 1.0
        self.ps = [0.0] * dim
        self.pc = [0.0] * dim
        self.c_diag = [1.0] * dim
        self.gen = 0

    def update(
        self,
        pop: Sequence[Dict[str, Any]],
        ml: List[float],
        sl: List[float],
        mv: List[float],
        sv: List[float],
        mc: List[float],
        sc: List[float],
        M: int,
        c_dim: int,
        lead_cap: float,
        update_mean_fn: Callable[[float, float], float],
    ) -> int:
        n = 2 * M + c_dim
        if self.dim != n:
            self.reset(n)

        feas = [c for c in pop if c["res"]["valid"]]
        pool = feas if feas else list(pop)
        lam_pop = len(pool)
        if lam_pop == 0:
            return 1
        mu = min(lam_pop, max(1, lam_pop // 2))
        raw_w = [max(1e-3, math.log(mu + 0.5) - math.log(r + 1)) for r in range(mu)]
        ws = sum(raw_w)
        wts = [w / ws for w in raw_w]
        mu_eff = 1.0 / sum(w * w for w in wts)

        # Standard Sep-CMA-ES learning rates (Ros & Hansen 2008)
        c_sigma = (mu_eff + 2.0) / (n + mu_eff + 3.0)
        d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_sigma
        c_c = 4.0 / (n + 4.0)
        c_1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
        c_mu_raw = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff))
        # Separable speedup factor (n + 2) / 3
        sep_scale = min(1.0, (n + 2.0) / 3.0 * (c_1 + c_mu_raw)) / max(1e-9, c_1 + c_mu_raw)
        c_1 *= sep_scale
        c_mu = c_mu_raw * sep_scale
        chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        # Base physical coordinate scales so CMA-ES operates in dimensionless space
        base_scale = ([0.85] * M) + ([0.22] * M) + list(_C_SIG0[:c_dim])
        mean_old = list(ml) + list(mv) + list(mc)
        elites_vec = [list(pool[r]["lA"]) + list(pool[r]["vA"]) + list(pool[r]["cA"]) for r in range(mu)]

        mean_new = [sum(wts[r] * elites_vec[r][j] for r in range(mu)) for j in range(n)]
        d_diag = [math.sqrt(max(1e-4, self.c_diag[j])) for j in range(n)]

        # Normalized step y_w in dimensionless coordinates
        y_w = [(mean_new[j] - mean_old[j]) / max(1e-6, self.sigma * base_scale[j]) for j in range(n)]

        # Cumulative step-size adaptation (CSA) path p_sigma
        cs_coeff = math.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff)
        for j in range(n):
            self.ps[j] = (1.0 - c_sigma) * self.ps[j] + cs_coeff * (y_w[j] / d_diag[j])
        norm_ps = math.sqrt(sum(v * v for v in self.ps))

        self.gen += 1
        h_sig = 1.0 if (norm_ps / math.sqrt(max(1e-9, 1.0 - (1.0 - c_sigma) ** (2 * self.gen))) < (1.4 + 2.0 / (n + 1.0)) * chi_n) else 0.0

        # Covariance evolution path p_c
        cc_coeff = h_sig * math.sqrt(c_c * (2.0 - c_c) * mu_eff)
        for j in range(n):
            self.pc[j] = (1.0 - c_c) * self.pc[j] + cc_coeff * y_w[j]

        # Diagonal covariance matrix update (rank-one + rank-mu)
        delta_h = (1.0 - h_sig) * c_c * (2.0 - c_c)
        for j in range(n):
            rank_mu_j = sum(
                wts[r] * ((elites_vec[r][j] - mean_old[j]) / max(1e-6, self.sigma * base_scale[j])) ** 2
                for r in range(mu)
            )
            self.c_diag[j] = clamp(
                (1.0 - c_1 - c_mu) * self.c_diag[j]
                + c_1 * (self.pc[j] * self.pc[j] + delta_h * self.c_diag[j])
                + c_mu * rank_mu_j,
                0.04,
                6.25,
            )

        # Global step-size sigma update
        self.sigma = clamp(self.sigma * math.exp(clamp((c_sigma / d_sigma) * (norm_ps / chi_n - 1.0), -0.6, 0.6)), 0.18, 2.2)

        # Write updated mean & std back into planner arrays
        for i in range(M):
            ml[i] = clamp(mean_old[i] + update_mean_fn(mean_new[i] - mean_old[i], 0.50), L_LO, L_HI)
            mv[i] = clamp(mean_old[M + i] + update_mean_fn(mean_new[M + i] - mean_old[M + i], 0.16), V_LO, V_HI)
            sl[i] = clamp(self.sigma * base_scale[i] * math.sqrt(self.c_diag[i]), 0.14, 2.10)
            sv[i] = clamp(self.sigma * base_scale[M + i] * math.sqrt(self.c_diag[M + i]), 0.05, 0.34)
        for d in range(c_dim):
            j = 2 * M + d
            mc[d] = clamp(mean_old[j] + update_mean_fn(mean_new[j] - mean_old[j], _C_SIG0[d]), C_LO[d], lead_cap if d == 1 else C_HI[d])
            sc[d] = clamp(self.sigma * base_scale[j] * math.sqrt(self.c_diag[j]), _C_SIG_MIN[d], _C_SIG_MAX[d])

        return mu
