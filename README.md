# IGO-SF Planner

**Saturation-Forwarding Information-Geometric Optimization (IGO-SF) Motion Planner & Interactive Autonomous Driving Workbench**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0891b2?style=flat-square)](https://feiyushaw.github.io/igo-sf-planner/)
[![Status](https://img.shields.io/badge/Status-v0.9--beta%20Research%20Prototype-7c3aed?style=flat-square)](docs/optimization_design.md)
[![Zero Dependencies](https://img.shields.io/badge/Python-3.9%2B%20stdlib%20only-2563eb?style=flat-square)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669?style=flat-square)](LICENSE)

> **Scope note:** This repository is a **multimodal motion planning research workbench** built on a 6D kinematic Frenet vehicle model (`v <= 18 m/s`) and synthetic internal test scenarios — not a production L4 Robotaxi planner.
>
> **Interactive Browser Demo (60 FPS, zero install):**
> 👉 **[https://feiyushaw.github.io/igo-sf-planner/](https://feiyushaw.github.io/igo-sf-planner/)**
> Click on the road to drop rotated obstacles, hold `Space` to apply continuous lateral/longitudinal disturbances, drag the dual-axis `t × τ` replay scrubber, and compare single-peak IGO, responsibility-weighted multimodal GMM-IGO, belief-conditioned reactive multi-agent rollout, Spatial 6D iLQR, and Reactive CBF across 37 presets.

---

## Core Technical Highlights

1. **Nested Saturation-Forwarding Control + IGO Trajectory Optimization (`igo_sf/multi_sat.py`)**
   - Grounded in Sepulchre, Janković & Kokotović, *Constructive Nonlinear Control* (Chapter 6 forwarding coordinates $y_1, y_2, y_3$ with smooth $C^2$ nested saturations).
   - Jointly optimizes spatial knots $(l_{1:M}, v_{1:M})$ and controller timing/saturation parameters $c_{1:9}$ on the statistical manifold via antithetic IGO natural-gradient updates.
   - Includes 3 baseline solvers for head-to-head comparison: **Spatial 6D Dual-Loop iLQR** (`ilqr_satfwd`, `ilqr_hardclip`) and **Reactive Saturation-Forwarding CBF** (`satfwd_cbf`).

2. **3-Layer Terminal Evaluation with Consistent Interaction Branches (`igo_sf/terminal_eval.py`)**
   - **Layer 1 (Lexicographic Jerk-Limited Braking Feasibility Gate)**: Runs a deterministic discrete-time closed-loop emergency stop rollout from $x_N$ to $v = 0$ (continuing the evolved Yield/Assert dual interaction branches whenever coupled mode is active) and ranks candidates lexicographically by `(valid, brakeSafe, brakeViolation, score)`—zero hand-tuned exterior penalty weights. *(Note: this is a discrete rollout feasibility check, not a formal robust invariant-set or reachability-tube certificate.)*
   - **Layer 2 (Frozen Nominal Rollout $J_{\text{tail}}$)**: Rolls out a fixed stabilizing saturation-forwarding law $\pi_{\text{nom}}$ for $T_{\text{tail}} = 2.0\text{ s}$ (also continuing the evolved dual interaction branches) reusing the exact main-horizon stage cost $\ell(x, u)$ (Rollout-based MPC).
   - **Layer 3 (Analytical Continuous Lyapunov Residual $V_{\text{res}}$)**: Solves the closed-form continuous Lyapunov equations $A_{\text{cl}}(v)^T P(v) + P(v) A_{\text{cl}}(v) = -Q_{\text{stage}}(v)$ (residual $< 10^{-12}$) for both 3D lateral and 2D longitudinal closed-loop nominal dynamics with **signed** longitudinal velocity error $\Delta v = v - v_{\text{road}}$ (strictly positive definite for both underspeed and overspeed), wrapped in a bounded-gradient log envelope:
     $$V_{\text{res}}(\tilde{x}) = c_{\text{sat}} \ln\!\left(1 + \frac{\tilde{x}^T P(v)\tilde{x}}{c_{\text{sat}}}\right)$$

3. **Responsibility-Weighted Rank-Based Multimodal GMM-IGO (`igo_sf/gmm_igo.py`)**
   - Maintains $K = 3$ persistent diagonal Gaussian components in joint $(l, v)$ trajectory space without hard-coded geometric lane splits.
   - Near-horizon soft posterior responsibilities $r_{ik}$, rank-based IGO natural-gradient updates, elite Boltzmann component weight updates, normalized $(l, v)$ collapse repulsion, and scale-free `4%` relative mode hysteresis enable both lateral homotopy separation and same-lane longitudinal speed-mode separation.

4. **Belief-Conditioned Action-Dependent Multi-Agent Reactive Model (`igo_sf/coupled_game.py`)**
   - Online per-vehicle 3-intent Bayesian posterior tracker (`yield` $p=0.85$, `neutral` $p=0.45$, `assert` $p=0.05$) projected onto dual rollout branches with weights $w_Y = P(\text{yield}) + 0.5 P(\text{neutral})$ and $w_A = P(\text{assert}) + 0.5 P(\text{neutral})$.
   - Stackelberg-inspired leader–follower closed-loop response model (smooth $C^1$ logistic gap-claim + inter-agent convoy IDM; not a full bi-level equilibrium solver) rolled out synchronously across **both main rollout and terminal evaluation (Layer 1 & Layer 2)** with chance-constrained hard OBB clearance ($w_A \ge 0.15$) and CVaR assertive tail risk.

5. **Interactive Trajectory Publishing & Dual-Axis `t × τ` Replay (`igo_sf/interactive_pub.py`)**
   - Publishes per-agent belief-space dual modal paths (`[Yield, Assert]`), expected trajectories, amber conflict windows, and closed-loop prediction residuals, alongside an interactive **ST Space-Time Diagram** and immutable per-frame snapshots.

6. **Native C (12-Core GCD) & Apple Silicon Metal GPU Acceleration**
   - **Zero third-party Python dependencies** (`stdlib` only).
   - `_fast_rollout.c`: Bit-exact (`< 1e-8` vs Python) IEEE-754 double C rollout engine with macOS Grand Central Dispatch multi-core batching.
   - `_metal_rollout.m`: Native Apple Silicon Metal GPU kernel compiling at runtime via `Metal.framework` + Unified Memory (`MTLResourceStorageModeShared`), supporting large-batch parallel rollouts (`2.9×–3.7×` faster than 12-core CPU-C at $N \ge 256$).

---

## Quick Start (Managed with `uv`)

This project uses [`uv`](https://docs.astral.sh/uv/) for Python version management (`.python-version` pinned to `3.13`, compatible with Python `>=3.9`) with **zero third-party runtime dependencies**.

### 1. Sync Environment & Launch Interactive Web Workbench
```bash
# Sync virtual environment & install editable `igo-sf` CLI
uv sync

# Launch Web Workbench (default preset #0 on http://127.0.0.1:8765)
uv run igo-sf --serve

# Launch directly on Preset #36 (Multi-Car Belief-Space Coupled Game)
uv run igo-sf --serve --preset 36
```

### 2. Headless CLI Simulation & Preset Inspection
```bash
# List all 37 presets and 4 controllers
uv run igo-sf --list

# Run headless simulation with Mode 3 (3-layer terminal) and print KPIs
uv run igo-sf --preset 2 --terminal-mode 3 --duration 4.0
```

### 3. Run Unit Tests & Benchmarks
```bash
# Full 55-test suite
uv run python -m unittest discover -s tests -v

# 4-way ablation (GMM-IGO x Belief-Space Coupled Game across 5 presets)
uv run python benchmarks/bench_gmm_game_ablation.py

# 11-preset x 3-mode parallel golden regression gate
uv run python benchmarks/run_golden_suite.py

# CPU-C (GCD) vs Apple Silicon Metal GPU throughput benchmark (macOS)
uv run python benchmarks/bench_cpu_vs_metal.py
```

> Plain `python3 run.py --serve` or `python3 -m igo_sf --serve` also works directly without `uv` since runtime dependencies are empty (`dependencies = []`).

---

## Statistical Validation & Benchmarks (Purely Principle-Based)

### 1. Phase 3 Multi-Seed Statistical Evaluation (`10 seeds × 4 randomized scenarios × 6 planners = 240` paired `10.0 s` trials)

Full per-scenario tables and honest trade-off analysis: **[docs/phase3_validation_report.md](docs/phase3_validation_report.md)**.

| Method (Pure Principle-Based) | Coll-Free (%) | MinGap Mean / Min (m) | Worst Curb (m) | Avg Speed (m/s) | RMS Jerk (m/s³) | Steer TV | Solve Mean / P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| iLQR (Spatial 6D) | 100.0% | 1.79 / 0.08 | -0.396 | 7.73 ± 0.52 | 5.84 | 0.793 | 92.9 / 113.4 |
| CEM | 100.0% | 0.46 / 0.07 | 0.272 | 10.34 ± 0.50 | 2.98 | 0.172 | 8.5 / **15.9** |
| MPPI | 100.0% | 0.44 / 0.12 | **0.277** | 10.26 ± 0.64 | 3.22 | 0.176 | 9.7 / 17.2 |
| Sep-CMA-ES | 100.0% | **0.49** / 0.17 | 0.139 | **10.34 ± 0.55** | 3.02 | 0.180 | **8.5** / 16.0 |
| IGO-SF (Unimodal) | 100.0% | 0.47 / **0.19** | 0.266 | 10.28 ± 0.56 | 3.05 | 0.179 | 10.6 / 19.8 |
| GMM-IGO (Multimodal) | 100.0% | 0.47 / 0.14 | 0.229 | 10.20 ± 0.58 | **2.81** | **0.170** | 11.7 / 27.2 |

> Key takeaways: (1) All 5 sampling planners on the saturation-forwarding manifold strongly outperform Spatial 6D iLQR (`0` curb violations vs `-0.396 m`, `+33%` speed, `-50%` jerk, `8–11×` faster). (2) `IGO-SF (Uni)` achieves the largest worst-case OBB clearance (`0.19 m`); `GMM-IGO` achieves the lowest overall RMS jerk (`2.81 m/s³`) and Steering TV (`0.170`), and leads every metric on symmetric multimodal scenarios (`S2`: `10.52 ± 0.17 m/s`, `0.46 m` worst gap, `2.02 m/s³` jerk), at ~`1.38×` solve-time overhead vs unimodal CEM/Sep-CMA-ES.

### 2. Deterministic Internal Preset Ablation (`benchmarks/bench_gmm_game_ablation.py`, 5 Presets × 4 Configs)

| Preset | Configuration | Collisions | Avg Speed (m/s) | Steer TV | Mode Switches | Solve (ms/replan) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `#35` Symmetric Frontal | Single-Peak IGO | 0 | 7.65 | 0.1995 | — | 90.5 |
| `#35` Symmetric Frontal | **Joint Soft-EM GMM-IGO** | **0** | **9.76 (+27.6%)** | **0.1499 (-24.9%)** | **3** | 154.8 |
| `#34` Multi-Car Cut-In | Single-Peak + Open-Loop | 0 | 9.57 | 0.0576 | — | 17.5 |
| `#34` Multi-Car Cut-In | **GMM + Belief-Space Game** | **0** | **10.24** | 0.0879 | **3** (vs 6) | 20.9 |
| `#36` Multi-Car Game | Single-Peak + Coupled Game | 0 | 10.43 | 0.1397 | — | 16.4 |
| `#36` Multi-Car Game | **GMM + Belief-Space Game** | **0** | 9.56 | **0.0632 (-54.8%)** | **0** | **18.8** |

### Terminal Cost Mode Ablation (`benchmarks/run_ablation.py`, Zero-Magic-Number Refactor, 5 Presets)
- **Mode 3 (Lexicographic Layer-1 + Nominal Tail + Closed-Form Lyapunov $P(v)$)**: `0` total collisions, `100.0%` terminal brake safety across all presets, `0.366 m` worst curb clearance, `9.09 m/s` mean speed (vs `8.41 m/s` on baseline Mode 0; S-curve `#2` reaches `10.03 m/s`).

---

## Repository Structure

```text
igo-sf-planner/
├── pyproject.toml                  # PEP 621 project metadata & `igo-sf` CLI entrypoint (uv-managed)
├── uv.lock                         # Reproducible uv lockfile
├── .python-version                 # Default Python version managed by uv (3.13)
├── run.py                          # Convenience CLI wrapper -> `igo_sf.cli:main`
├── igo_sf/                         # Core Python package (stdlib-only)
│   ├── __main__.py / cli.py        # `uv run igo-sf` / `python -m igo_sf` CLI
│   ├── multi_sat.py                # IGO-SF main planner & lane/pair orchestration
│   ├── gmm_igo.py                  # Joint (l, v) Soft-EM 3-component GMM-IGO
│   ├── coupled_game.py             # Belief-Space dual-branch Stackelberg game & Bayesian tracker
│   ├── terminal_eval.py            # 3-layer terminal evaluation & closed-form Lyapunov P(v)
│   ├── interactive_pub.py          # Interactive agent dual-branch publisher & frozen snapshots
│   ├── ilqr_spatial.py             # Spatial 6D dual-loop iLQR baseline
│   ├── reactive_cbf.py             # Saturation-forwarding reactive CBF baseline
│   ├── igo_v2_v5.py / v1_v5_stats.py  # Focus repair, weave, route-seq & bay guidance modules
│   ├── pair.py / plant.py / road.py / geometry.py / perception.py / evaluation.py / specs.py
│   ├── _fast_rollout.c / fast_accel.py    # Native C double-precision RK2/RK4 + GCD batch engine
│   ├── _metal_rollout.m / metal_accel.py  # Native Apple Silicon Metal GPU batch engine
│   └── workbench.py / workbench_server.py / workbench_ui.html / workbench_client.js
├── tests/                          # 8 test suites (55 tests covering Python, C, Metal GPU & Phase 3 baselines)
├── benchmarks/                     # Ablation, golden regression & CPU-vs-Metal benchmarks
├── docs/
│   ├── optimization_design.md      # Full theory mapping, math specs & roadmap
│   └── phase3_validation_report.md # 240-trial multi-seed statistical benchmark report
├── scripts/build_standalone_html.py # Standalone GitHub Pages HTML builder
└── .github/workflows/ci.yml        # GitHub Actions CI (Ubuntu + macOS)
```

> **Branch layout**: `main` tracks clean source code only (no large compiled HTML binaries); the live browser demo is hosted on the orphan `gh-pages` branch.
> **Detailed mathematical & architectural specification**: see [docs/optimization_design.md](docs/optimization_design.md).
