# Lookahead PLATO paper facts

This note was produced from source, completed experiment artifacts, and quick environment/repository lookups only. No training was run and `manifests/test.json` was not opened.

## 1. Shared simulator and MPC physics

- Mass: **M = 1.0 kg**; pitch inertia: **I = 0.1 kg m²**; gravity: **g = 9.81 m/s²**. The same `QuadrotorParams` object is passed to the environment and MPPI rollout dynamics. Sources: `src/lookahead_plato/physics.py:L16-L27`, `src/lookahead_plato/env.py:L51-L65`, `src/lookahead_plato/mppi.py:L60-L70`.
- Actions are normalized independently in `[-1, 1]` and mapped to physical rotor thrusts in `[0, 9] N`: `f_i = 0 + 0.5(a_i + 1)(9 - 0) = 4.5(a_i + 1) N`. Source: `src/lookahead_plato/physics.py:L60-L67`.
- With action/thrust ordering `[left, right]`, total thrust is `T = f_l + f_r` and torque is **`τ = 0.3(f_r - f_l)`**. Source: `src/lookahead_plato/physics.py:L36-L46`.
- Pitch convention: positive torque is positive/nose-up pitch; a larger right thrust produces positive torque. The horizontal equation is `ẍ = -T sin(pitch)/M`, so positive pitch accelerates toward negative world x. Sources: `src/lookahead_plato/physics.py:L38-L44`, `src/lookahead_plato/physics.py:L72-L77`.

## 2. Sensors and observation normalization

- The observation has 24 elements: body-frame velocity (2), `[sin(pitch), cos(pitch), pitch_rate]` (3), 16 body-frame range rays, body-frame unit goal direction (2), and normalized goal distance (1). Sources: `src/lookahead_plato/observations.py:L51-L71`, `src/lookahead_plato/policy.py:L18-L22`.
- Range rays have **4.0 m maximum range** and are returned divided by that maximum into `[0, 1]`. Source: `src/lookahead_plato/observations.py:L14-L18`, `src/lookahead_plato/observations.py:L46-L49`.
- The 16 ray angles are `linspace(-π, π, 16, endpoint=False)`: **−π, −7π/8, −3π/4, −5π/8, −π/2, −3π/8, −π/4, −π/8, 0, π/8, π/4, 3π/8, π/2, 5π/8, 3π/4, 7π/8 rad**. They are body-relative: their world direction is `[cos(pitch + ray_angle), sin(pitch + ray_angle)]`. At zero pitch, 0 points along +x and positive angles rotate toward +z. Sources: `src/lookahead_plato/observations.py:L11-L12`, `src/lookahead_plato/observations.py:L36-L40`.
- Fixed policy-input divisors are: body velocity **[5, 5]**; `[sin(pitch), cos(pitch)]` **[1, 1]**; pitch rate **10**; all 16 ranges **1**; goal-direction components **[1, 1]**; goal-distance feature **1**. The goal-distance feature has already been divided by 4.0 by the observation function. Sources: `src/lookahead_plato/policy.py:L18-L22`, `src/lookahead_plato/policy.py:L90-L98`, `src/lookahead_plato/observations.py:L65-L71`.

## 3. Task generation and validation geometry

- A boundary exit occurs when `x < -0.75`, `x > 5.75`, `z < 0.15`, or `z > 4.75`. Sources: `src/lookahead_plato/tasks.py:L20-L26`, `src/lookahead_plato/env.py:L39-L45`.
- Each task has one obstacle with radius sampled uniformly from **[0.34, 0.42] m**. Its x coordinate is sampled uniformly from **[1.65, 2.85] m**. Source: `src/lookahead_plato/tasks.py:L42-L50`.
- The start is fixed, not sampled: `[x, x_dot, z, z_dot, pitch, pitch_rate] = [0, 0, 1.15, 0, 0, 0]`; the goal is also fixed, not sampled: `(4.5, 1.15)`. Source: `src/lookahead_plato/tasks.py:L42-L60`.
- Even task indices use `side = +1`, placing the obstacle above the straight-line height: `z = 1.15 + U(0.05, 0.22)`. Odd indices use `side = -1`, placing it below: `z = 1.15 - U(0.05, 0.22)`. Thus odd validation tasks differ by obstacle side/height only; neither goal nor start alternates. Source: `src/lookahead_plato/tasks.py:L45-L49`.

| Task | Obstacle center `(x, z)` m | Radius m | Goal `(x, z)` m | Evidence |
|---|---:|---:|---:|---|
| validation-000 | (1.7639907395538867, 1.2910869743102633) | 0.41341413864907683 | (4.5, 1.15) | `manifests/validation.json:L12-L29` |
| validation-001 | (2.8277590186665638, 0.9557006783452318) | 0.39969158847699165 | (4.5, 1.15) | `manifests/validation.json:L42-L59` |
| validation-002 | (2.1413059780047483, 1.2960355384604019) | 0.34671255259827893 | (4.5, 1.15) | `manifests/validation.json:L70-L88` |
| validation-003 | (2.4262757909682326, 1.0556061212559211) | 0.4098826511280642 | (4.5, 1.15) | `manifests/validation.json:L100-L118` |
| validation-004 | (1.6981755111042096, 1.3684833518177046) | 0.3954510992588529 | (4.5, 1.15) | `manifests/validation.json:L129-L147` |
| validation-005 | (2.667412151092228, 0.9793367821484629) | 0.3455804638854164 | (4.5, 1.15) | `manifests/validation.json:L158-L176` |
| validation-006 | (1.7875398093120247, 1.2287993376189) | 0.4177869360196108 | (4.5, 1.15) | `manifests/validation.json:L187-L204` |
| validation-007 | (2.718915578631086, 1.0813420685019135) | 0.3420120711623126 | (4.5, 1.15) | `manifests/validation.json:L216-L233` |
| validation-008 | (2.038635982162149, 1.2693695240802985) | 0.36103653727849044 | (4.5, 1.15) | `manifests/validation.json:L244-L260` |
| validation-009 | (1.787748974955105, 1.0848486033938505) | 0.37353625235914634 | (4.5, 1.15) | `manifests/validation.json:L273-L289` |

## 4. Collection/training update schedule

In all three implementations below, the enhanced student is initialized once per seed/arm, then the returned trained parameters replace the current policy. It is therefore **fine-tuned cumulatively, not re-initialized at every budget checkpoint**.

- **(a) `scaled_campaign` (P1):** requested budgets are `(1000, 5000, 10000)`. One initial enhanced policy is created before the budget loop; at every budget it trains from the current student. Therefore 1k→5k is **one 4k-label collection round + one student update**, and 5k→10k is **one 5k-label collection round + one student update**. Sources: `src/lookahead_plato/campaign.py:L43-L46`, `src/lookahead_plato/campaign.py:L159-L166`, `src/lookahead_plato/campaign.py:L184-L211`.
- **(b) enhanced `priority_10k`:** this is **not a continuous 1k→5k→10k campaign**. Its saved manifest requested only `[10000]`; the reusable campaign code first creates a fixed 1k bootstrap, then the sole 10k loop iteration collects the remaining 9k labels and performs one student update. Thus it has **no 1k→5k update and no 5k→10k update**; it has one direct **1k→10k** continuation/update. Sources: `runs/enhanced_campaign/priority_10k/campaign_manifest.json:L23-L40`, `src/lookahead_plato/campaign.py:L76-L90`, `src/lookahead_plato/campaign.py:L184-L211`.
- **(c) `matched_horizon`:** budgets are `(1000, 5000, 10000)`. The student is initialized once per arm/seed outside the loop, then continually trained; 1k→5k is **one 4k-label collection round + one update**, and 5k→10k is **one 5k-label collection round + one update**. Sources: `src/lookahead_plato/matched_horizon.py:L42-L45`, `src/lookahead_plato/matched_horizon.py:L182-L193`, `src/lookahead_plato/matched_horizon.py:L195-L240`.

## 5. Teacher sweep agreement-policy checkpoint

For each seed, the sweep builds one enhanced policy by loading that seed's **scaled-campaign BC 5k dataset** (`runs/scaled_campaign/main/seed_{seed}/bc/requested_5000/dataset.npz`), initializing an enhanced policy, and training it once. It saves this as `runs/enhanced_campaign/seed_{seed}/base_bc5k_policy.npz`. Sources: `enhanced_teacher_sweep.py:L29-L44`.

That policy is **held fixed during the sweep**: it is created once before the nested method/λ loops, then passed unchanged to each `MPPIController` agreement term. Sources: `enhanced_teacher_sweep.py:L50-L60`, `enhanced_teacher_sweep.py:L102-L110`.

## 6. Runtime environment

- CPU/OS: **Linux 6.17.0-35-generic, x86_64, glibc 2.39**. Python: **3.13.11** (Anaconda build; GCC 14.3.0). Source: `results/paper_runtime_provenance.txt:L1-L3`.
- GPU: **NVIDIA GeForce RTX 4090** at JAX device `cuda:0`. JAX default-device lookup reports platform `gpu`; the campaign code uses JAX arrays/PRNG/training and does not force CPU placement. Thus JAX work was GPU-targeted in this environment; there is no separate per-run device log. Sources: `results/paper_runtime_provenance.txt:L4-L7`, `src/lookahead_plato/campaign.py:L15-L16`, `src/lookahead_plato/campaign.py:L160-L165`.
- Versions: **JAX 0.12.1**, **jaxlib 0.12.1**, **NumPy 2.5.5**, matplotlib 3.11.2, PyYAML 6.0.4, pytest 9.2.0. **Optax and Flax are not installed**. Sources: `results/paper_runtime_provenance.txt:L4-L12`.
- Declared project constraints are `jax[cuda12]>=0.5.3`, `numpy>=1.26`, `matplotlib>=3.8`, and `PyYAML>=6.0`. Source: `pyproject.toml:L1-L13`.

## 7. Repository provenance

- Remote: **https://github.com/taratt/LookaheadPlato.git** for both fetch and push. Source: `results/paper_runtime_provenance.txt:L13-L14`.
- Current commit: **071ca1a1c7919a6608f7df27bdefc5286a9a67ed**. Source: `results/paper_runtime_provenance.txt:L15-L15`.
- The specified revision **071ca1a1c7919a6608f7df27bdefc5286a9a67ed** is in the current history (it is the current `HEAD`). Source: `results/paper_runtime_provenance.txt:L15-L16`.
