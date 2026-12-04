# Upstream audit — control-environment alternatives

Audit date: 2026-11-25. This document records source inspection and execution only; no imitation-learning environment has been selected or implemented.

## Repositories and provenance

| Candidate | Pinned revision | License | Clean checkout |
|---|---|---|---|
| BR-MPPI | [`b8978f1b4f30dc8c3990d28b0e42ebcb7cae6fd1`](https://github.com/tkkim-robot/br-mppi/tree/b8978f1b4f30dc8c3990d28b0e42ebcb7cae6fd1) | No license file was present in the checkout; do not redistribute its code. | Yes |
| Safe-Control-Gym | [`6b5391d014f36fdfa0f9d22d92c77387e5274308`](https://github.com/learnsyslab/safe-control-gym/tree/6b5391d014f36fdfa0f9d22d92c77387e5274308) | MIT | Yes |
| JAX MPPI-CBF playground | [`e273ec3b8a87dc0746eca260a11db475e8e00f72`](https://github.com/Zi-ang-Cao/jax-mppi_cbf/tree/e273ec3b8a87dc0746eca260a11db475e8e00f72) | MIT | Yes |

## Disqualification of the original primary upstream

BR-MPPI's `robots/planar_quadrotor.py` is not a rotor-level planar quadrotor. It defines the five-state vector `[x, y, yaw, vx, vy]`, accepts three controls `[ax_cmd, ay_cmd, yaw_rate]`, and directly integrates world-frame acceleration plus yaw rate. It contains no gravity, attitude-thrust coupling, two rotor thrusts, or six-state underactuated dynamics. It must not be presented as the required planar-quadrotor benchmark. BR-MPPI's JAX MPPI implementation and generic analytic-circle geometry can still be consulted, but no integration work should proceed on that basis.

## A. JAX MPPI-CBF playground

### Actual implementation

The complete planar-quadrotor implementation is an executable notebook, `planar_quadrotor_mppi_cbf.ipynb`, rather than a Python package.

- State: `[y, y_dot, z, z_dot, phi, phi_dot]`.
- Action: `[u1, u2]`, total thrust and torque. This is an acceptable equivalent to two thrust inputs only after a documented, invertible mapping to bounded left/right aggregate thrusts is introduced.
- Dynamics: `y_ddot = -u1*sin(phi)/m`, `z_ddot = -g + u1*cos(phi)/m`, `phi_ddot = u2/Ixx`; the supplied values are `m=1`, `Ixx=0.1`, `g=9.81`, and `dt=0.01`.
- No low-level attitude stabilizer is called. The MPPI command directly enters the dynamics.
- Candidate rollout batching already uses `jax.lax.scan` over a horizon and `jax.vmap(single_sample_cost)` over the 1,000 sampled action sequences.
- The planner uses a running quadratic state/control cost, terminal quadratic cost, two circular discrete-CBF penalties, and a pitch penalty. It has no runtime CBF-QP/shield.

### Material gaps before it can be the project expert

1. The notebook samples `U + Gaussian noise` without action bounds, so thrust can become physically invalid. Add a common bounded rotor-thrust mapping before simulation and use the actual bounded normalized action in both MPPI and agreement costs.
2. The `lax.scan` discards the state trace. Emit pre-action states, add the 24-dimensional sensor predictor/raycasting, and add the agreement term in the scan before each state transition. The existing `vmap` then naturally batches it across candidates.
3. Refactor the notebook into a tested JAX package; add explicit PRNG/controller reset, task manifests, analytic obstacle scenes, termination/clearance metrics, and two independent controller instances.
4. The existing two-obstacle point-to-point demonstration is not a randomized navigation benchmark and has no reliability test suite.

### Execution

Executed the unmodified notebook headlessly on CPU:

```bash
uv run --with 'jax[cpu]' --with numpy --with matplotlib --with nbconvert --with ipykernel \
  jupyter nbconvert --to notebook --execute planar_quadrotor_mppi_cbf.ipynb \
  --ExecutePreprocessor.timeout=300 \
  --output=planar_quadrotor_mppi_cbf.executed.ipynb --output-dir=/tmp
```

Result: exit 0; the closed-loop six-second MPPI-CBF demonstration completed and generated its notebook figures. JAX reported CPU execution because the installed runtime was CPU-only. The notebook does not print final state, collision status, or success metrics, so this is an execution smoke test, not evidence of expert reliability.

## B. Safe-Control-Gym dynamics + BR-MPPI planner

### Actual implementation

Safe-Control-Gym's 2D quadrotor is physically appropriate:

- State order: `[x, x_dot, z, z_dot, theta, theta_dot]` in `safe_control_gym/envs/gym_pybullet_drones/quadrotor.py`.
- Inputs: `[T1, T2]`, the thrusts of the two opposing motor pairs. `quadrotor_utils.py:cmd2pwm()` maps each to two physical motors, not to a hidden attitude controller.
- Symbolic dynamics include nonlinear pitch coupling, gravity, and torque:
  `x_ddot=sin(theta)(T1+T2)/m`,
  `z_ddot=cos(theta)(T1+T2)/m-g`,
  `theta_ddot=length(T2-T1)/(sqrt(2) Iyy)`.
- The PyBullet environment receives thrust commands, clips them to physical motor limits, and converts them to RPM. Its normalised action option is an affine scale around hover, not a stabilizing controller.
- The paired CasADi symbolic model is suitable as a fidelity reference, but the PyBullet simulator and CasADi functions are NumPy/CasADi based, not JAX-vectorized.

### Integration assessment

Reusing these dynamics in BR-MPPI would require a new JAX implementation of the dynamics, bounded action mapping, and batched geometry/termination. Calling PyBullet or CasADi once per MPPI candidate would eliminate device batching and create planner/simulator mismatch. This path preserves the desired physics but is materially more work than A, while still requiring a planner integration layer.

## C. Safe-Control-Gym nonlinear MPC

Safe-Control-Gym's `controllers/mpc/mpc.py` builds a single CasADi `Opti` nonlinear program with RK-discretized dynamics, quadratic running/terminal costs, optional state/input constraints, and warm starts. It directly controls the two physical thrust-group inputs and provides no attitude stabilization layer.

It does not simulate an MPPI candidate batch; it solves one NLP per decision. Adding a frozen JAX student/range-ray agreement objective would require reimplementing the student and ray geometry in CasADi or a supported differentiable external interface, plus building a navigation scene generator and obstacle constraints. GPU acceleration for this MPC path is not provided. It is therefore a fallback only if sampling MPPI cannot meet the reliability gate.

## Recommendation

Choose path A for the next implementation decision, conditional on a small JAX refactor proving bounded rotor-equivalent controls and reliable validation performance. It is the only candidate with the required nonlinear six-state physics, direct dynamic control, JAX execution, and pre-existing batched MPPI candidate simulation. Use Safe-Control-Gym (path B) as the equations/action-semantics reference and optional physics-validation oracle, not as the primary runtime. Do not use its MPC path (C) unless A fails the documented expert-reliability gate.

## Approved local refactor (Milestone 1)

Path A was approved after this audit. The implementation is a new local package in `src/lookahead_plato/`; neither upstream checkout is imported at runtime or modified.

- `physics.py` retains the JAX playground's six-state nonlinear equations, changes the action interface from unbounded total-thrust/torque to direct bounded `[left, right]` rotor-group thrusts, and derives total thrust and torque as `T_left + T_right` and `lever_arm * (T_right - T_left)`. The lever arm is 0.3 m and positive torque is positive pitch.
- `mppi.py` preserves the upstream `lax.scan`-per-rollout and `vmap`-over-candidates design, with 512 bounded normalized candidate sequences. Circle CBF-style penalties are soft shared task-cost terms only; no shield, QP filter, or attitude controller is present.
- `tasks.py`, `env.py`, and `observations.py` are new project code: deterministic circular-obstacle manifests, common termination/clearance handling, and the specified 24-dimensional local observation/prediction interface.
- `visualize.py` renders state and direct rotor-command traces from raw validation data.
- `policy.py`, `dataset.py`, and `train.py` are new project code for the specified deterministic 24→64→64→2 student, common-bootstrap BC/DAgger pilot, cumulative labels, and offline diagnostic expert queries. `plot_pilot.py` renders student-only pilot traces.

The JAX MPPI-CBF notebook remains the source of the adapted dynamics/controller architecture and is attributed under its MIT license. The local implementation does not claim exact reproduction of that notebook, original PLATO, or any theoretical safety guarantee.
