# Implementation status

## Current phase: Milestones 1–2 environment adapter and unadapted-expert gate — complete

The approved local JAX refactor is implemented in `src/lookahead_plato/`. No student, dataset collection, BC/DAgger/PLATO training, or final-environment evaluation was started.

### Critical blocker recorded

The originally proposed BR-MPPI primary upstream cannot serve as the experimental environment: its so-called planar quadrotor is a five-state direct-acceleration/yaw-rate model rather than a six-state underactuated rotor/thrust system. BR-MPPI integration is paused.

### Upstream audit and approved replacement

The full comparison and pinned revisions are in `UPSTREAM.md`.

- JAX MPPI-CBF has an actual six-state nonlinear planar quadrotor, gravity, total-thrust/torque input, JAX `lax.scan`, and `vmap` candidate batching. Its unmodified notebook executed successfully on CPU as a smoke test.
- Safe-Control-Gym has an actual six-state PyBullet/CasADi planar quadrotor with two directly commanded thrust groups. Its nonlinear CasADi MPC smoke test completed 10 steps with IPOPT optimal solutions, zero reported constraint violation, no failure, and RMSE 0.383. This short stabilization run is not a navigation reliability result.
- Safe-Control-Gym is not the primary recommendation because its runtime is NumPy/PyBullet/CasADi rather than JAX-batched sampling MPPI; adapting it into BR-MPPI would require reimplementing batched dynamics and create avoidable integration work.
- The JAX MPPI-CBF notebook was refactored into a project-local JAX package. Full provenance, MIT attribution, pin, and modification list are in `UPSTREAM.md`.

### Commands actually run

```bash
# JAX MPPI-CBF demonstration
cd upstream/jax-mppi_cbf
uv run --with 'jax[cpu]' --with numpy --with matplotlib --with nbconvert --with ipykernel \
  jupyter nbconvert --to notebook --execute planar_quadrotor_mppi_cbf.ipynb \
  --ExecutePreprocessor.timeout=300 \
  --output=planar_quadrotor_mppi_cbf.executed.ipynb --output-dir=/tmp

# Safe-Control-Gym two-dimensional nonlinear-MPC smoke test
cd ../safe-control-gym
uv run --with 'casadi>=3.7' --with pybullet --with 'gymnasium==0.28.1' \
  --with munch --with PyYAML --with dict-deep --with termcolor --with matplotlib \
  --with numpy --with imageio --with torch --with scipy python -c "..."
```

The Safe-Control-Gym command was run with its 2D stabilization and MPC override files, `n_steps=10`, and `algo_config.max_iterations=2`; the full executable command and output are retained in the session log.

### Implemented physics, action, timing, and task interface

1. State order is `[x, x_dot, z, z_dot, pitch, pitch_rate]`; dynamics are nonlinear, underactuated, direct-thrust equations with gravity.
2. Action is two nonnegative rotor-group thrusts, each in `[0, 9] N`. Internally, `total = left + right` and `torque = 0.3 * (right - left)`. The same normalized affine `[−1,1]^2` conversion is used by MPPI and the agreement interface. There is no low-level attitude stabilization controller.
3. Physics integration is 0.01 s RK4; commands are zero-order held for a 0.05 s control interval (five physics steps). The frozen initial MPPI horizon is 40 control steps = 2.0 s, so `L=5` will span 0.25 s.
4. Manifests are deterministic and split by seed/layout: 60 train (`seed=10`), 30 validation (`seed=1010`), and 50 held-out test (`seed=2010`). They contain one geometrically feasible circular obstacle per task. No controller result was used to filter them.
5. Success requires a 0.25 m goal tolerance, speed ≤0.45 m/s, and |pitch| ≤0.30 rad. Collisions, bounds, and the shared 200-step timeout are retained separately. The 24-value student observation contains only body velocity, attitude/rate, 16 body-frame range rays, and relative goal direction/distance.

### Automated checks

Command:

```bash
uv sync --extra dev
uv run pytest
```

Result: 5 passed. The tests cover hover equilibrium, torque and horizontal-acceleration signs, action bounds and round trip, scalar/batched parity, deterministic disjoint manifests, 24 finite local observations, clean prediction equivalence, and future-range-only noise.

### Expert gate results

Commands:

```bash
uv run python -m lookahead_plato.experiments generate-tasks
uv run python -m lookahead_plato.experiments smoke-expert
uv run python -m lookahead_plato.experiments validate-expert \
  --manifest manifests/validation.json --samples 512 --horizon 40
```

- Hover: success in one control step; near-zero pitch and speed.
- Unobstructed flight: success in 43 steps, maximum |pitch| 0.597 rad, maximum speed 3.395 m/s.
- Single-circle avoidance: success in 53 steps, minimum clearance 0.020 m, maximum |pitch| 0.581 rad, maximum speed 3.752 m/s.
- Validation: 30/30 success (target ≥27), 0 collisions, 0 timeouts, 0 boundary exits, worst clearance 0.0113 m. This CPU validation took 136.9 s, including repeated per-task JAX compilation. Warm per-decision medians in saved episodes are approximately 5.2 ms; example p95 was 6.0 ms.

Raw episode state/action traces are in `runs/expert_validation/validation.json`; a representative direct-rotor trajectory/control plot is `runs/expert_validation/validation-000.png`. The traces include large pitch excursions, independent thrust differences, acceleration, and braking, confirming the expert is not a point-mass or hidden-stabilizer policy.

### Frozen Milestone-1 settings and remaining work

The initial physics/control interval, 2.0 s horizon, task manifests, shared soft circle penalty, action bounds, and validation configuration are frozen for the upcoming primary learning pilot. Any change requires a fresh validation manifest/result and documented justification.

The current gate is an initial reliability result, not a claim of safety: the smallest clearances are close to contact. Before full comparisons, inspect validation traces and tune only with a new validation run if a larger safety margin is required.

The mandatory predicted-range-noise mismatch experiment and mean on-policy imitation-error L2 norm remain required. Present-step and Lookahead PLATO are now implemented as MPPI adaptations; the mismatch experiment remains pending.

## Milestone 3: student, BC, and DAgger pilot — pipeline validated; full experiments blocked

### Implemented

- The student is the required deterministic `24 → 64 ReLU → 64 ReLU → 2 Tanh` JAX MLP. Its final bias initializes the normalized output at rotor hover.
- The cumulative dataset stores observation, normalized unadapted-expert label, diagnostic state, executed action, task/episode/iteration IDs, and collection-controller type. Policy inputs cannot consume the diagnostic fields.
- BC executes the same unadapted-expert action that is stored as its label. DAgger uses the common expert-only bootstrap, then executes the student alone (`beta=0`) while a distinct unadapted MPPI controller labels the same pre-action state.
- Student-only evaluation never uses MPC for control. A separate expert controller is queried only after choosing each student action to calculate on-policy normalized-action L2 error; those calls are logged as diagnostic queries and are not training labels.

### Small frozen-manifest pilot

Command:

```bash
uv run python -m lookahead_plato.train --output-dir runs/bc_dagger_pilot
```

The pilot used the first eight frozen training tasks, the first ten frozen validation tasks, 80 common bootstrap labels, and two 80-label collection updates (240 total labels/method). It did not access the held-out test manifest. MPPI, physics, task, and student settings were unchanged from the validated expert configuration.

| Method | Labels | Student success | Student collisions | Mean on-policy action L2 | Training collisions |
|---|---:|---:|---:|---:|---:|
| BC | 240 | 0/10 | 10/10 | 0.955 | 0 / 240 |
| DAgger | 240 | 0/10 | 10/10 | 0.845 | 1 / 80 (12.5 per 1,000 steps) |

This is a negative pilot result, not a full comparison. Learning-curve data and raw episodes are in `runs/bc_dagger_pilot/pilot.json`, with `learning_curves.png` and `student_trajectories.png` providing the requested plots. Per-update supervised training took 0.017–1.011 s (the first update includes JAX compilation). Expert-label planning had a median warm latency of about 5.2 ms. Evaluation wall times include offline diagnostic expert queries and compilation, so they are not student-inference timing measurements.

### Label consistency diagnostic

At the fixed initial state of a frozen training task, ten fresh MPPI controllers with different PRNG seeds produced normalized-label standard deviations `[0.431, 0.361]`, RMS deviation `0.377`, and maximum pairwise L2 difference `1.462`. This is substantial label noise relative to the normalized action range and likely contributed to the poor small-budget result.

### Pre-scale diagnosis: label variation, supervision, and scaled pilots

The original 240-label result was not sufficient to isolate a cause: it contains only 12 s of control data and disproportionately samples initial acceleration. The new diagnostics use only saved successful validation traces and the frozen train/validation manifests; the held-out test manifest remains unused.

- At five state types selected from a successful expert obstacle flight (hover, acceleration, closest obstacle passage, recovery, and goal braking), fresh-controller/fresh-seed normalized-label RMS deviations with the shared 512-sample MPPI were respectively `0.352`, `0.241`, `0.242`, `0.199`, and `0.199`. Maximum pairwise action L2 differences ranged from `0.721` to `1.747`.
- To isolate warm-start influence, the query PRNG key was held fixed while the controller nominal sequence was created from zero, short, or full preceding trajectory prefixes. The corresponding RMS deviations were `0.000`, `0.172`, `0.694`, `0.480`, and `0.539`. Thus sampling noise is material, but nominal-plan history is independently material during obstacle avoidance, recovery, and braking. Fixing a seed would not make the labels deterministic across normal closed-loop use.
- Candidate expert changes were checked on the first ten frozen validation tasks. `K=512`, two MPPI update iterations achieved 10/10 success, no collisions, and 4.5 mm worst clearance; `K=1024`, one update achieved 10/10, no collisions, and 3.4 mm worst clearance. The 1024-sample consistency check improved hover/avoidance variation but worsened acceleration/braking variation, while increasing compute. Neither configuration gave a clear safety or consistency improvement over the established 30/30 validation configuration, so **the shared expert remains K=512 with one update**. No method-specific expert change was adopted.
- The 80-example supervision check confirmed 24D observation / 2D normalized-label alignment, bounded labels, nonzero parameter updates (squared change `376.3`), and loss reduction from `0.3640` to `0.0147` (mean action L2 `0.1206`) after 5,000 full-batch fitting steps. This verifies target alignment, gradient flow, and convergence, although it does not perfectly interpolate inherently variable MPPI labels. Student inputs now use explicit physical scales: body velocity `/5` and pitch-rate `/10`; all other sensor and goal features retain their native normalized scales.

Complete-trajectory datasets now finish an episode before honoring the next label-budget check. This ensures every collection contains braking and stabilization states. The following pilots use the first eight frozen training tasks and first ten frozen validation tasks, no test tasks:

- BC at requested 1,000 labels collected 1,043 whole-trajectory labels: training MSE `0.310`, 0/10 student successes, 9 collisions, and on-policy action-L2 `0.896`.
- BC at requested 5,000 labels collected 5,051 whole-trajectory labels: training MSE `0.277`, 3/10 successes, 7 collisions, and action-L2 `0.810`. This is meaningful learning relative to the 1k and 240-label failures, but it remains too unreliable for a primary result.
- BC at requested 10,000 labels collected 10,053 whole-trajectory labels: training MSE `0.276`, 0/10 successes, 10 collisions, and action-L2 `0.892`. More raw labels did not provide a monotonic improvement, so label budget alone is not the remaining bottleneck.
- Matched-budget DAgger collected 5,055 labels in one expert bootstrap and four student-executed whole-episode rounds. It achieved 6/10 success, 4 collisions, and action-L2 `0.822`. Student collection collisions dropped from 29.3 and 28.4 per 1,000 steps in its first two DAgger rounds to 8.4 in the final round. This is a pilot comparison only, not a full experimental result.

Student inference and diagnostic expert queries are measured separately. A warmed, synchronized CPU forward benchmark recorded 162 µs median and 180 µs p95 student inference (`runs/diagnostics/latency.json`). Offline diagnostic-MPC queries had a 6.24 ms median in both 5k pilots and were never used for student control. The pre-change pilot forward-pass measurements (about 0.38–0.40 ms) are retained only as dispatch-era diagnostics; future pilot reports use the synchronized metric. Existing older pilot wall-clock figures include diagnostic queries and must not be interpreted as policy latency.

## Milestone 4: present-step and Lookahead PLATO pilot

The unadapted expert is frozen at its validated configuration: horizon 40, 512 bounded candidate sequences, one MPPI update per action, temperature 3.0, and unchanged warm-start/PRNG behavior. Its 30/30 validation result remains the expert gate. No label averaging, seed fixing, action smoothing, external safety controller, privileged student input, or dynamics simplification was added.

### Implementation and invariants

- `MPPIController` now has an optional adapted objective. The common task cost is unchanged; the extra term is exactly `lambda / L * sum_{k=0}^{L-1} ||u_k - pi(o_hat_k)||^2` in bounded normalized rotor-action coordinates. Both action coordinates are summed, rather than silently averaged.
- Present-step PLATO uses `L=1`; Lookahead PLATO uses `L=5`. At index `k`, the candidate's bounded action is compared to the student evaluated at that candidate's **pre-action** state. The measured current observation is evaluated once and broadcast across candidates; future predicted observations are flattened and evaluated on device.
- In every PLATO collection episode, the adapted teacher and unadapted labeler are distinct controllers with independent PRNG keys and warm-start sequences. The adapted teacher supplies the action executed in the environment; the unadapted expert supplies the label at the same actual pre-action state. Hypothetical rollout labels are never stored.
- Agreement tests cover temporal indexing, uniform `1/L` normalization, L=1 independence from future-state corruption, `lambda=0` equivalence with the unadapted controller, and a batched active-L=5 controller. The test suite has 10 passing tests.

### Matched requested-budget pilot

`runs/plato_pilot_timed/pilot.json` is a development pilot using only the first eight frozen training tasks and first ten frozen validation tasks. Every method used the same 253-label common expert bootstrap and two requested 200-label whole-episode collection rounds, identical student initialization, student architecture, training configuration (10 epochs, batch size 128), task distribution, and frozen unadapted labeler. Since episodes are never truncated, actual final labels differ slightly and are reported rather than hidden: BC 698, DAgger 677, present-step PLATO 697, and Lookahead PLATO 706.

The adapted methods used the prespecified `lambda_agree=100`, without test-manifest tuning. Final student-only validation was 0/10 successes for all methods at this deliberately small budget. Final mean on-policy normalized action L2 was BC `0.918`, DAgger `0.783`, present-step PLATO `0.907`, and Lookahead `0.883`. These values are descriptive only; no method-outperformance claim follows from the small pilot.

Training collection collisions were zero for BC, present-step PLATO, and Lookahead PLATO; DAgger had six collisions in its first student-executed round and zero in its second. Per-update training plus evaluation timings, raw final trajectories, and learning curves are stored with the pilot; `runs/plato_pilot_timed/student_trajectories.png` renders the representative validation flights. Collection-time median execution-controller cost was 6.30 ms for the unadapted BC expert, no MPC call for DAgger, 6.02 ms for L=1, and 7.02 ms for L=5 in the final adapted rounds. Student-only evaluation uses no adapted controller and remains separated from offline diagnostic-MPC timing.

Fresh-seed label variation persists in all actual collected state distributions. At the final round, mean normalized-label RMS variation over five sampled collected states was BC `0.304`, DAgger `0.285`, present-step PLATO `0.271`, and Lookahead `0.260`; mean maximum pairwise L2 differences were `1.302`, `1.184`, `1.079`, and `1.083`. These finite-sample state-distribution differences do not establish that adaptation reduces inconsistency, and they do not remove the previously measured warm-start dependence.

### Current status and next work

The four-method pipeline is now implemented and validated without touching the held-out test set. This pilot neither requires baseline success nor treats Lookahead PLATO superiority as an acceptance criterion. Expert inconsistency is retained as an experimental characteristic and limitation, not a defect claimed to be solved by PLATO.

Before any final comparison, scale the four methods with predeclared matched requested budgets and multiple training seeds, then perform the mandatory predicted-range observation-noise mismatch experiment. Keep the expert frozen and retain raw actual label counts, stochasticity diagnostics, and safety/collision reporting. Do not use held-out test tasks for tuning.
