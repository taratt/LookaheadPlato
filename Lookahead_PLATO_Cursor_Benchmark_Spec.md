# Lookahead PLATO — benchmark-based implementation specification for Cursor Agent (revised v2)

## 1. Assignment and research objective

Act as a research software engineer implementing an end-to-end, reproducible imitation learning course project by extending an existing research implementation, starting from an initially empty project directory. Build working code, tests, experiment commands, plots, and documentation, not merely a design or pseudocode. Inspect any existing repository files first and preserve unrelated work. Proceed milestone by milestone, run tests as you implement, and report actual results and unresolved issues. Do not fabricate experiment results, silently change the method, or claim success from an untested implementation.

**Research question:** Does an MPC teacher that anticipates its student's actions at predicted future observations produce a better sensor-based student policy, at the same expert-label budget, than a teacher that considers only the current student action? What are the trade-offs in training safety, computational cost, and sensitivity to observation-model error?

This project extends the idea in Kahn et al., *PLATO: Policy Learning using Adaptive Trajectory Optimization* (ICRA 2017). Original proposal: MPPI-based PLATO-style imitation learning on PointMaze. Instructor feedback: PointMaze is too simple a control task to convincingly demonstrate distillation of a sophisticated teacher. Revised design: a **planar (2D) quadrotor**, with two independently controlled rotor thrusts, nonlinear underactuated dynamics, gravity, inertia, stability requirements, and obstacle avoidance. Do not implement PointMaze, AntMaze, HumanoidMaze, a new simulator, maze generation, waypoint planning, or learned dynamics as part of the initial project.

The proposed contribution is the multi-step student-agreement objective, not a new MPC solver or a new drone simulator. The MPPI version is a PLATO-inspired approximation, not an exact reproduction of original maximum-entropy iLQG PLATO. Do not claim that PLATO's original theoretical guarantees transfer.

References and scope:
- Original PLATO: https://arxiv.org/abs/1603.00622
- **Primary upstream:** https://github.com/tkkim-robot/br-mppi (paper: https://arxiv.org/abs/2506.07325; project page: https://www.taekyung.me/br-mppi). Reuse its planar quadrotor model, analytic obstacle geometry, randomized navigation task generator, standard/penalty MPPI implementation, tuned configs where applicable, regression tests and visualizations. The repository is an existing research implementation, not a standardized imitation-learning benchmark. Our observation interface and interactive learning protocol are extensions.
- Alternative implementation reference: https://github.com/Zi-ang-Cao/jax-mppi_cbf (planar quadrotor MPPI demo).
- Established control benchmark reference: https://github.com/learnsyslab/safe-control-gym (https://arxiv.org/abs/2109.06325). Its native stabilization/tracking tasks are not the same obstacle-navigation task; do not claim otherwise or switch without documenting the methodological change.
- Related distillation work: GCImOpt, https://proceedings.mlr.press/v331/goikoetxea26a.html (offline trajectory imitation including planar quadrotor stabilization; not the same interactive learning task).

**No offline dataset is required:** BC collects expert trajectories; DAgger and both PLATO variants collect fresh labels at states visited by their respective data-collection policies. The benchmark task manifests are fixed, not the resulting training dataset.

## 1A. Milestone 0 — upstream audit and reproduction (do this first)

Do not write custom physics or MPPI before this milestone. Inspect the upstream README, actual code, configuration, tests, dependencies and license. Pin a commit SHA and record its URL, dependency lock, platform and license/permission status in `UPSTREAM.md`. If licensing is unclear, do not redistribute upstream code; keep a separate local checkout and document permissions before any redistribution. Preserve a clean upstream checkout and keep adaptations in a separate package or documented small patch series. The following commands reflect the public README; verify flags and dependencies on the pinned revision before executing:

```bash
git clone https://github.com/tkkim-robot/br-mppi.git upstream/br-mppi
cd upstream/br-mppi
git rev-parse HEAD
uv sync --extra dev
uv run python examples/basic_demo.py --help
uv run python examples/basic_demo.py --robot planar_quadrotor --algo penalty_mppi --headless
uv run python examples/random_benchmark.py --help
uv run python examples/random_benchmark.py --robot planar_quadrotor --algo penalty_mppi --trials 30
uv run pytest
```

Use an appropriate subset of upstream tests if the full suite is too expensive; log exactly which tests ran. If an example fails, diagnose the actual failure rather than assuming it works or inventing an API. The upstream README documents the robot/controller choices and benchmark script, but availability of a tuned penalty-MPPI configuration and its performance must be checked in code and by running it. Do not assume BR-MPPI paper results apply to penalty MPPI.

Produce a short audit containing: state ordering, coordinate conventions, physical action bounds and hover command, actual integration step and control frequency, dynamics functions, scene generator and geometry types, success/violation/timeout criteria, cost and terminal cost, controller sampling/weighting and action projection, nominal-plan reset behavior, JAX PRNG handling, and exact hook for adding per-candidate costs at pre-action states. Identify whether the baseline uses a low-level controller, barrier projection or shield; verify that the two policy outputs genuinely control the two physical thrust inputs (or an equivalent invertible thrust/torque representation). If upstream has a hidden low-level stabilizer, do not silently treat high-level commands as direct rotor control. Record this as a blocker if direct underactuated control cannot be exposed without a major rewrite.

**Controller selection:** start with upstream `penalty_mppi` with analytic geometry (no neural SDF). Prefer a common soft-penalty objective with no runtime shield or projection, so L=1 vs L=5 differs only by agreement horizon. If the baseline has no usable configuration, try upstream standard `mppi` with a shared obstacle penalty. Tune only on validation. Do not use BR-MPPI's barrier-rate algorithm as the default merely because it is the repository name. If a common unshielded expert cannot reach the reliability gate, first simplify the task distribution or use the alternative JAX MPPI reference with the same methodology. If those fail, report the blocker and propose Safe-Control-Gym stabilization/tracking or another planar control benchmark for approval; do not silently change the task, solver, or research question. No custom simulator rewrite unless explicitly justified and approved.

**Stack:** prefer upstream JAX throughout, with a small JAX MLP and Optax or a compatible training library, avoiding per-rollout JAX/PyTorch transfers. Verify CPU execution first; use CUDA-enabled JAX on an available NVIDIA GPU for full runs. Do not port to PyTorch simply because the initial proposal used it. No GPU is required for the audit or smoke tests; GPU support and runtime must be measured, not assumed. Upstream tuning utilities may require CUDA; use a modest validation sweep if they do not run on CPU.

## 2. Non-negotiable methodology

1. There are two logically independent MPC controllers in PLATO-style methods. The **adapted teacher** chooses the action executed in the simulator; the **unadapted expert** provides the supervised action label at the same pre-action state. Never train on adapted-teacher actions as labels.
2. Lookahead queries the current frozen student on observations predicted at **candidate teacher trajectory states**, not on a separate rollout of student dynamics.
3. At planning step zero, use the actual measured observation for all candidates. Only future observations come from the approximate observation model.
4. Use the same expert, task objective, student architecture, task splits, environment and label budgets for every method. Report planning/training compute separately; do not claim equal compute.
5. Final evaluation executes the student alone. No MPC correction, privileged map, safety override, or teacher action is allowed to enter the deployed student. Offline expert queries for diagnostics are permitted but cannot change its actions or training data.
6. Tune on train/validation tasks only. Do not choose hyperparameters or difficulty after seeing test results. Keep all failures and report them. Never synthesize successful numbers or discard seeds.

## 3. Environment: reuse the upstream planar quadrotor navigation task

### 3.1 Dynamics and actions

Use the upstream six-state planar quadrotor dynamics (position in a vertical plane, pitch, two translational velocities, angular velocity) and two control inputs. Verify actual dimensions, state ordering, action semantics, integration, mass/inertia, gravity, limits and hover equilibrium from code. Keep native parameters and geometry initially; do not import the previous custom simulator's numerical values. Use the upstream simulator and planning model consistently in the primary experiment. No learned dynamics or dynamics mismatch is required.

Expose a documented two-dimensional normalized action `u` in [-1,1]^2 for the student, labels, agreement and DAgger. Define a single invertible affine conversion from bounded native action coordinates (or an equivalent well-defined thrust parameterization); use it consistently. Verify that normalized zero need not equal hover; initialize student output near the actual normalized hover command. If native feasible actions are coupled, implement a common feasible-action mapping and compare the actions actually simulated, labeled and executed. Do not silently clip or modify states to hide instability. Validate hover, torque/tilt signs, batch/scalar equivalence, action conversion, finite trajectories, and time-step conventions using upstream tests plus adapter tests.

### 3.2 Tasks, geometry and termination

Start from upstream fixed-scene and randomized planar-quadrotor navigation environments. Use analytic obstacle geometry; retain native obstacle types (circles, rectangles, or other shapes as actually provided). Reuse upstream collision/clearance and rendering functions where feasible. Do not invent a circular-only environment if upstream uses different shapes. First reproduce hover/unobstructed flight if supported, then obstacle navigation. Use only geometrically feasible layouts, avoid traps requiring information unavailable to a local-sensor student, and document any restricted generation parameters. Preserve the upstream generator and deterministic task seeds wherever possible.

Generate immutable train/validation/test task manifests (scene geometry, initial state, goal, task ID, seed and relevant parameters). Hold out obstacle layouts, not merely trajectory seeds. No post-hoc filtering based on controller or student success. Use 30 prespecified validation tasks and 50 held-out test tasks for the main difficulty, unless explicitly reduced and reported as a pilot. Validate the expert before learning (see Section 6). Use the same tasks and episode rules for all methods.

Prefer native success, collision/violation and timeout criteria, and record exact code/thresholds. If native goal success is position-only, report terminal velocity and attitude and optionally a separately specified stable-goal metric (goal tolerance plus bounded speed/pitch/angular rate maintained for a fixed time). If changing primary success semantics, apply the same rule to every method and report the change as an extension. Terminate on a shared prespecified safety violation and log actual contact separately when available. Distinguish safety-margin violations from physical collisions. Count timeouts and nonfinite failures explicitly; if success and violation coincide, violation takes precedence. Verify whether native checks cover swept motion or only discrete states; add a shared conservative swept check only if required and document it. Do not invent collision results if geometry lacks contact fidelity.

Primary experiment: one validated native difficulty family. Optional easy/hard comparison: vary initial translational speed or another control-relevant parameter on paired scenes while keeping nominal physics and observations fixed; validate the expert in both before learning. Avoid confounding changes in control difficulty with scene complexity. Do not implement a new maze/waypoint planner.

### 3.3 Student observations (our extension)

Implement `observe(state, task)` and `predict_observation(state, task, mismatch_config)` as distinct interfaces. The actual observation is initially noiseless and the nominal predictor matches it exactly. Only future predicted observations are corrupted in the mismatch experiment. The student never receives absolute position, obstacle map, candidate trajectories or teacher actions. Use a fixed 24-dimensional sensor-like observation:
- Two body-frame translational velocity components.
- sin(pitch), cos(pitch), and angular rate (three values).
- Sixteen equally spaced body-frame range rays over 360 degrees, clipped and normalized by a configured max range.
- Two body-frame unit goal-direction components and one normalized goal distance (three values); zero direction at the goal. Assume a relative goal measurement is available at deployment and state this explicitly.

Use upstream coordinate/angle conventions, geometry and scales. Transform velocities and goal displacement with the inverse body-to-world rotation. Ray cast against all relevant native obstacle shapes/boundaries, reusing upstream geometric primitives if available; implement and test only missing sensor-specific intersections. Do not use ground-truth map fields directly as policy inputs. Rays measure from the drone center; collision uses native footprint and margin separately. Define inside-obstacle/no-hit behavior, fixed max range, normalization and scale choices on train/validation only. Batch in JAX using `vmap`/array broadcasting; mask padded obstacles if variable-length scenes require it. Check true vs nominal predicted observations on identical states, coordinate rotation, range limits, and numerical stability. Use simple scenes where local observations can plausibly distinguish the expert's decisions; report partial-observability/label ambiguity as a limitation rather than promising that local inputs uniquely determine expert actions.

## 4. MPPI expert and adapted teacher

Reuse the chosen upstream MPPI implementation (Section 1A) and its native task objective, sampling distribution, noise/control cost, temperature, bounded-action behavior, terminal cost and warm starts. Inspect the actual rollout implementation and add the smallest possible hook for student agreement, preserving the original solver. Do not replace MPPI with random shooting, CEM or selecting the lowest-cost sample. Test that the hook disabled reproduces upstream costs and actions for identical states, nominal plans and random perturbations. In particular, the upstream running cost may use post-transition states, while agreement must use pre-action states. Preserve upstream task-cost indexing and add agreement independently at the correct index.

Let `H` be the native planning horizon, `K` the sample count, and `eta` the MPPI temperature. Use a distinct `lambda_agree` for agreement. Start from the validated upstream settings rather than hard-coded values from the old custom simulator. Require H>=5 for the primary comparison; tune and freeze shared settings on validation if needed. Keep expert and adapted teacher controller state (nominal plan, keys, warm start) logically independent; reset between episodes. Keep a separate RNG/controller for evaluation diagnostics. Use JAX pure functions and explicit PRNG keys where possible; avoid recompilation every control step or iteration, and do not capture stale student weights in a JIT closure.

### 4.1 Shared task cost

Use the same upstream goal, stability/effort and obstacle-penalty costs, as actually implemented, for every expert and adapted controller. Document exact terms, weights, units, and terminal handling. If penalty MPPI is inadequate, modify the shared cost or validated task distribution once, before method comparisons; document any differences from upstream. An obstacle penalty does not guarantee safety. Do not add a shield or hidden fallback to only one method. If any common planner-internal constraint/projection is necessary, explain and control it, and ensure the student is still evaluated without any MPC or privileged safety filter. Measure failures rather than assuming safety.

### 4.2 Agreement objective (central contribution)

For each candidate action sequence `U = [u_0, ..., u_{H-1}]`, roll out predicted states with `s_hat[0]=s_t` and `s_hat[k+1]=f(s_hat[k],u[k])`. Define

```text
C(U) = C_task(U)
       + (lambda_agree / L) * sum_{k=0}^{L-1}
           || u[k] - student(o_hat[k]) ||_2^2

o_hat[0] = actual observation o_t
o_hat[k] = predict_observation(s_hat[k], task), k >= 1
```

`L` is the number of agreement steps, not the MPC horizon. Use uniform weights 1/L, including the current step. Do not average the squared error over the two action coordinates unless the scaling is explicitly corrected. The normalized action space matches the original proposal's identity-covariance squared-distance surrogate. No claim of implementing PLATO's full KL or covariance-weighted training.

- Unadapted expert: `lambda_agree=0` (no observation-model or student evaluation needed).
- Present-step PLATO-style teacher: `L=1`.
- Lookahead PLATO-style teacher: `L=5` primary; `L=H` optional ablation, and smaller intermediate L optional.

Compute `student(o_t)` once and broadcast across samples. For future steps, batch predicted observations and policy forward passes across candidate trajectories on the device. A per-horizon batched call is acceptable; a `[K,L,24]` flattened batched call is preferred if memory/rollout interface permits. Avoid one Python call per sample. Use pure JAX inference (no gradient computation through planning); the student parameters are frozen throughout each data-collection iteration and passed explicitly to compiled functions. No separate student dynamics rollout. The plan is optimized with the teacher's candidate actions; the network is queried only to score those actions. Use the **actual bounded normalized actions** corresponding to each simulated trajectory in the agreement cost, not unbounded perturbations or physical thrusts. Use only the first optimized action for execution, then replan.

Mandatory indexing test: construct a known two-step trajectory and a deterministic mock student whose output depends on state; verify the agreement at step k compares `u[k]` to the student evaluated at `s_hat[k]`, not `s_hat[k+1]`. Test lambda=0 equivalence using identical nominal controls and perturbations, and L=1 invariance to any future observation corruption. A separate `lambda_agree=0` call should skip all prediction/student work.

## 5. Student and online imitation learning

Student network: 24 inputs -> Linear(64) -> ReLU -> Linear(64) -> ReLU -> Linear(2) -> Tanh. Output normalized actions. Use deterministic mean actions (no policy sampling necessary); initial output near the actual normalized hover action. Train with supervised MSE against unadapted expert labels. Use Adam (initial lr=1e-3), minibatch 256, 10 epochs per update as configurable initial choices. Use the same architecture, initialization scheme, optimizer/update schedule, batch sampling rules and data normalization for all methods. Train on the cumulative dataset. Keep the student persistent across iterations; document this warm-start choice. No RL, policy gradients or backpropagation through MPPI.

Dataset schema: observation, expert action label, task ID, episode ID, iteration, pre-action state (for diagnostics only), executed action, controller type, termination info, seed. Store observation and label from the **same state before execution**. Never include diagnostic fields as network inputs. Log exact number of training labels.

Use a common expert-only bootstrap iteration for all methods, including BC. For each method and seed, start from identical initialized weights and identical bootstrap dataset; count bootstrap labels toward the total. Thereafter freeze the student during collection, collect a fixed number of labeled environment steps per iteration, then train on all aggregated samples. A terminated episode is followed by the next predefined training task/start; no arbitrary mid-trajectory resets. Use the same deterministic task order for methods where feasible; different episode lengths naturally produce different state distributions.

Implement four methods with a shared training loop:

| Method | Action executed during collection | Supervised label |
|---|---|---|
| BC | Unadapted expert | Same expert action (one query) |
| DAgger | beta * expert_action + (1-beta) * student_action | Unadapted expert action |
| PLATO-style | Adapted MPPI, L=1 | Separate unadapted expert action |
| Lookahead PLATO | Adapted MPPI, L=5 | Separate unadapted expert action |

For DAgger set beta=1 for the common bootstrap, then beta=0 as the primary schedule (matches an option in the proposal). A decaying beta schedule is an optional sensitivity experiment, not selected after viewing test results. Document that this is an action-interpolation schedule when intermediate beta is used. In all methods, obtain label and executed action before stepping simulator; for BC and DAgger reuse the single expert query. For PLATO-style methods, maintain independent nominal plans for the labeler and adapted teacher. The expert query uses the current actual state, not the predicted future state or the adapted action. Both see full state and task map. Never use expert labels from hypothetical rollout states as extra training samples.

Pseudocode:

```python
for iteration in range(num_iterations):
    frozen_params = student_params  # no updates during collection
    for each_labeled_step in iteration_budget:
        s, task = env.state, env.task
        o = env.observe()
        expert_u = expert.command(s, task)  # independent unadapted planner
        if method == 'bc' or iteration == 0:
            executed_u = expert_u
        elif method == 'dagger':
            executed_u = beta * expert_u + (1-beta) * student(o)
        else:
            executed_u = adapted_teacher.command(s, task, o, student, L, lambda_agree)
        dataset.append(o, expert_u, metadata=...)
        env.step(executed_u)
        log_outcome_and_reset_if_terminated()
    train_student_on_all_data(student, dataset)
    save_checkpoint_and_metrics()
```

The pseudocode is conceptual; implement proper shape/device handling, independent RNGs, controller resets, and budget accounting. Checkpoint student after each iteration. Initial experiment budget suggestion: 10 iterations × 1,000 labels including bootstrap, with learning curves at each checkpoint; adjust globally after timing a pilot. Smoke runs must use drastically smaller budgets and must be identified as smoke tests, not final results.

## 6. Validation, experiments and metrics

### 6.1 Expert-first gate (do not skip)

After upstream reproduction, run the chosen expert on the available hover/unobstructed checks, fixed-scene obstacle navigation and randomized tasks with the project adapter and common episode rules. Save trajectories with state/action traces and render sample success/failure episodes. Use 30 prespecified validation tasks per retained difficulty family, with a target of at least 90% success (27/30), and report margin violations and timeouts. This is a validation target, not an assumption. Record planner latency and demonstrate that the task genuinely requires tilt, coordinated thrust, and braking. If the gate fails, diagnose cost scale, horizon, MPPI sampling, integration, task feasibility and stabilization. Tune on validation or simplify the task generator and regenerate/freeze splits before any main comparisons. Do not silently replace the drone with a point mass. If the planar drone cannot be made reliable, follow the fallback sequence in Section 1A and report the blocker; do not silently change environments.

### 6.2 Hyperparameter selection

Freeze the shared expert and student training settings before method-specific tuning. Tune lambda_agree independently for L=1 and L=5 on validation tasks, using the same candidate budget and a shared search range. Start from zero and increase on a logarithmic grid (e.g., relative to the observed scale of cumulative task cost); document the actual grid. Following the proposal, identify the region where the adapted teacher's task cost begins to rise, then compare nearby values and pick a prespecified validation criterion (e.g., student success first, safety violation rate as tie-breaker). Include lambda=0 as a sanity/reference setting. Report sensitivity to lambda; if possible compare L values at a common lambda as well. Do not confuse MPPI temperature eta with lambda_agree. Do not tune on test tasks or choose a favorable seed. Keep the number of tuning trials comparable between L values.

### 6.3 Primary comparison

Run BC, DAgger, PLATO-style (L=1), and Lookahead PLATO (L=5), on identical frozen train/validation/test task manifests. Use three independent training seeds (e.g., 42, 43, 44), the same initial student per seed and common bootstrap data, and 50 prespecified held-out tasks per difficulty family per seed, or a clearly documented smaller pilot. All checkpoints are evaluated with the student acting alone and no online training. Store raw per-episode results. Use identical label budget checkpoints across methods. If time is limited, complete the four-method comparison on one validated difficulty first, then extend to two difficulty levels and additional robustness tests. Do not present a pilot as a full experiment.

The instructor's feedback motivates showing that the teacher is sophisticated and the task actually requires nontrivial control. Report expert performance on the same test tasks, plus teacher/student runtime and representative state/action traces. For the optional second difficulty family, keep task geometry paired where feasible and perform separate matched training runs, or explicitly label a mixed-difficulty training design and its limitations. Analyze whether changes in control difficulty alter the benefit of future agreement rather than presuming an improvement.

### 6.4 Observation-model mismatch (robustness)

Keep the simulator, actual observations, trained network architecture, dynamics, expert task objective, and real observation at k=0 unchanged. Corrupt only predicted future range observations in adapted planning (k>=1). Study one factor at a time:
- Add Gaussian noise to predicted normalized ranges (e.g., std 0, 0.02, 0.05, 0.10; clip to [0,1]).
- Rotate predicted sensor directions by a fixed angular miscalibration (e.g., 0, 5, 10, 20 degrees); implement before ray casting.
- Drop predicted rays (e.g., probability 0, 0.1, 0.25, 0.5), replacing with maximum range.

Use fixed or seeded mismatch streams, preferably fixed masks/noise per planning call and shared across candidate trajectories when appropriate to avoid injecting unnecessary candidate-dependent optimization noise. Record the exact implementation. Each mismatch level must be applied **during training of a separate student** under the same label budget; corrupting only test-time observations would answer a different research question. The L=1 method is unaffected by future observation corruption by construction. Reuse its matching reference results if equivalence tests pass. Start with range noise if compute is limited, then add the other mismatch families. Do not retune lambda per corruption level in the primary robustness experiment; use the clean selected lambda to assess degradation.

### 6.5 Metrics

Record per method, seed, checkpoint, difficulty and mismatch setting:
- Student success, safety-margin violation, timeout and numerical failure rates; mean time to goal among successful episodes, explicitly conditional on success.
- Training safety-margin violations per 1,000 executed simulator steps; also raw counts and denominators, actual contact counts where detectable.
- Sample efficiency: student performance vs number of expert training labels. Optional AUC over the common label grid, with the integration rule documented. Never include evaluation-only expert calls in training-label counts.
- On-policy imitation error: query the unadapted expert at states encountered by the independently deployed student and compute mean squared normalized-action difference. This is an error proxy, not a direct measurement of state-distribution distance. Keep queries offline or in a separate noninterfering controller; count diagnostic queries separately. Report episode/task aggregation convention, and recognize that early termination affects visited states.
- Expert label variability: repeat expert queries at representative frozen states with fresh independent seeds and common nominal initialization; report action variance or RMS deviation. This is a diagnostic, not additional training data.
- Expert success and violation rates on matching held-out tasks.
- Expert labeling time, adapted planning time, total training compute, number of MPC calls, student-only inference time, and optionally observation preprocessing time. Separate JAX compilation time from steady-state latency; use warmups and `block_until_ready()` for asynchronous device timing, record device and batch size, report median and p95 as well as mean when feasible. Compare equivalent single-decision workloads and label what is included. Do not present a controller speed ratio without measured timings.

Report mean and standard error over independent training seeds (SE = sample std / sqrt(n), undefined for n=1); show individual seed values. Do not treat correlated steps or repeated test episodes as independent training runs. Avoid claims of statistical significance without appropriate analysis. Negative results are valid; discuss whether safety, mismatch, cost, saturation or inadequate teacher performance explain them, without claiming causality unsupported by data.

## 7. Suggested repository architecture

Use a small modular Python package with clear dataclass/config interfaces. Exact filenames can change if necessary, but responsibilities must remain separate.

```text
lookahead-plato/
  README.md
  pyproject.toml                  # pinned/tested dependencies and package entry points
  configs/
    smoke.yaml
    default.yaml
    full.yaml
  src/lookahead_plato/
    __init__.py
    config.py
    upstream_adapter.py           # pinned native dynamics, geometry, controller APIs
    geometry.py                   # reuse native geometry; add missing sensor helpers
    tasks.py                      # upstream task generator + frozen manifests
    env.py                        # state, reset, step, observations, termination
    observations.py               # true/predicted observations + mismatch models
    costs.py                      # shared task + lookahead agreement objective
    mppi.py                       # minimal upstream agreement hook, two controller roles
    policy.py                     # student MLP and supervised training
    dataset.py                    # cumulative labeled observations
    train.py                      # shared imitation learning loop
    evaluate.py                   # independent student and expert evaluation
    experiments.py                # validation, tuning and experiment orchestration
    plots.py                      # learning curves, safety, robustness, timing
    visualize.py                  # drone trajectory and episode visualization
  tests/
    test_physics.py
    test_geometry.py
    test_observations.py
    test_mppi.py
    test_agreement.py
    test_training.py
    test_reproducibility.py
  runs/                           # ignored by git except README/example schemas
  UPSTREAM.md                     # provenance, license, API audit, reproduction logs
  IMPLEMENTATION_STATUS.md
```

Use the pinned upstream-compatible Python and JAX/JAXLIB versions, Optax or equivalent, NumPy, PyYAML, Matplotlib, pytest, and optionally pandas. Use uv or an equivalent locked environment. Avoid unnecessary extra dependencies. Keep dependencies minimal. Pin actual tested versions in a lock file or requirements export. Use explicit `--device cpu|cuda|auto`; fail clearly for unsupported explicitly requested devices, and document actual device selection. Store a resolved config, dependency versions, git revision when available, seed, task manifest, logs, raw results, and checkpoints in each run directory. Use named experiment/run IDs, never overwrite completed results silently. Provide meaningful errors and resume/checkpoint support if practical. Keep output files out of source code.

Provide working documented commands of the following form (implement the corresponding entry points, or document equivalent real commands; no nonexistent flags in the README):

```bash
uv sync --extra dev
uv run pytest -q
uv run python -m lookahead_plato.experiments generate-tasks --config configs/default.yaml
uv run python -m lookahead_plato.experiments validate-expert --config configs/default.yaml --device auto
uv run python -m lookahead_plato.experiments smoke --config configs/smoke.yaml --device cpu
uv run python -m lookahead_plato.experiments tune --config configs/default.yaml --device auto
uv run python -m lookahead_plato.experiments compare --config configs/full.yaml --device auto
uv run python -m lookahead_plato.experiments mismatch --config configs/full.yaml --device auto
uv run python -m lookahead_plato.plots --run-dir runs/<experiment_id>
```

The full experiment command must use frozen, saved validation-selected settings and manifests, not silently tune on test data. Make small CPU smoke tests feasible. Do not start long full training runs until the expert gate and smoke tests pass; document measured pilot runtime and resource requirements before launching large jobs. On systems without CUDA, use a reduced CPU smoke run and provide CUDA instructions for full experiments rather than pretending a GPU is available.

## 8. Tests and acceptance criteria

Implement automated tests for at least the following:

| Area | Required behavior |
|---|---|
| Physics | Native hover command at level orientation; tilt/torque signs according to native convention; action mapping round-trip; action bounds; batch/scalar consistency; adapter matches upstream dynamics. |
| Geometry | Known native obstacle/boundary ray intersections; tangent/miss cases; rotation convention; no-hit range; swept collision with high-speed obstacle crossing if implemented; clearance margin; boundary cases. |
| Observations | Exactly 24 finite inputs; correct body-frame transforms; no absolute position/map inputs; clean true and predicted observations agree; mismatch modifies only future prediction inputs. |
| Tasks | Deterministic regeneration; disjoint manifest IDs/layouts; valid starts/goals; no hidden outcome-based filtering. |
| MPPI | Unmodified upstream equivalence with agreement disabled; action bounds; warm-start/reset behavior; no NaN weights; simple benchmark improves objective; independent labeler/adapted state and RNG. |
| Agreement | Correct pre-action indexing; actual o_t at k=0; L=1 unaffected by predictor corruption; identical constant per-step errors give the same normalized cost for all L; lambda=0 reproduces unadapted objective/action with matched random perturbations; no student rollout. |
| Training | Dataset stores unadapted expert labels even when adapted actions differ; all methods count labels equally; student weights frozen during collection and fresh weights visible to compiled planning after update; BC bootstrap shared; DAgger endpoints correct; student-only evaluation makes no controlling expert calls. |
| Safety and logging | Same termination rules across methods; success and violation precedence; all failure categories and denominators retained; checkpoint loading; repeatable tiny CPU run within reasonable numerical tolerance. |

Use mocks or deterministic perturbations for exact invariants. For stochastic expert behavior, use tolerances and representative validation tasks instead of assuming deterministic identical GPU executions. Test that the policy cannot consume diagnostic privileged fields. An end-to-end smoke run must exercise all four methods, produce checkpoint files and raw metrics, and generate at least a learning-curve plot without requiring CUDA.

## 9. Deliverables and order of implementation

Complete the following milestones in order, updating `IMPLEMENTATION_STATUS.md` with actual commands, outputs, assumptions, tests, blockers, and next steps:

0. **Upstream audit:** pin and reproduce BR-MPPI planar quadrotor demos/benchmark and tests; write UPSTREAM.md; choose a viable unadapted solver.
1. **Environment adapter:** reuse drone physics, geometry, task generation, termination and visualization; add sensors, task manifests and common normalized action interface. Validate against upstream.
2. **Expert:** reuse upstream MPPI and shared objective, tune only as needed on validation, and meet the expert reliability gate. Save example flights and failure diagnostics.
3. **Student and baselines:** implement supervised learning, common bootstrap, BC and DAgger; verify dataset and label budget accounting.
4. **PLATO-style teacher:** implement L=1 with separate unadapted labels; test all invariants.
5. **Lookahead:** implement future observation prediction and multi-step agreement (L=5); add batching, indexing and mismatch tests.
6. **Experiments:** run smoke tests, then validation tuning and the matched four-method comparison, followed by mismatch and difficulty studies as resources permit.
7. **Analysis:** produce plots/tables and reproducibility instructions, including negative results, actual compute cost and limitations.

Final deliverables:
- Complete source code, configs, tests, and README with installation, smoke test, training, evaluation, and visualization commands.
- Frozen task manifests, resolved experimental settings, seed-level raw data, checkpoints, and machine-readable summaries.
- Learning curves (success vs labels), final success/violation comparison, training safety vs labels, teacher/student timing, on-policy label error, and observation mismatch results. Include difficulty results if completed.
- Representative expert and student trajectory visualizations, including failures.
- Short implementation notes explaining the MPPI integration, pre-action indexing, two-controller label separation, assumptions, and deviations from original PLATO.

Priority if constrained: reliable expert > correct four-method implementation and tests > clean primary comparison > safety and timing > sensor mismatch > second difficulty / full-horizon ablation. The original proposal includes the mismatch experiment, so retain at least a small range-noise study where feasible and clearly report any uncompleted work. Do not expand to 3D drones or additional robot families before the core study works.

## 10. Start here

Begin with Milestone 0, not a new simulator. Inspect the upstream checkout and license, reproduce its planar quadrotor example and benchmark, run tests, and write the audit. Then build only the necessary adapter and sensor interface, validate against upstream, and meet the expert gate before student training. Make reasonable implementation choices within this specification, but record changes to research-relevant assumptions and numerical settings. Do not declare that the project is completed until the code has been executed and the relevant tests and experiments have actually been run.
