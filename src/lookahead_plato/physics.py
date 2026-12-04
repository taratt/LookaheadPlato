"""Direct rotor-thrust planar-quadrotor dynamics.

State ordering is ``[x, x_dot, z, z_dot, pitch, pitch_rate]``.  The two
actions are nonnegative left/right aggregate rotor thrusts in newtons.  There
is no attitude controller: the two thrusts enter the equations directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class QuadrotorParams:
    mass: float = 1.0
    inertia: float = 0.1
    gravity: float = 9.81
    lever_arm: float = 0.3
    thrust_min: float = 0.0
    thrust_max: float = 9.0
    physics_dt: float = 0.01
    control_dt: float = 0.05
    body_radius: float = 0.20

    @property
    def hover_rotor_thrust(self) -> float:
        return self.mass * self.gravity / 2.0


def clip_rotor_thrusts(thrusts: jax.Array, params: QuadrotorParams) -> jax.Array:
    """Apply the only action projection used by simulation and planning."""
    return jnp.clip(jnp.asarray(thrusts), params.thrust_min, params.thrust_max)


def rotor_to_total_torque(thrusts: jax.Array, params: QuadrotorParams) -> tuple[jax.Array, jax.Array]:
    """Map [left, right] thrust to total thrust and positive nose-up torque.

    Positive pitch produces negative horizontal acceleration under the adopted
    ``x_ddot = -T sin(pitch)/mass`` convention.  A larger right thrust produces
    positive pitch torque: ``tau = lever_arm * (right - left)``.
    """
    left, right = jnp.moveaxis(clip_rotor_thrusts(thrusts, params), -1, 0)
    return left + right, params.lever_arm * (right - left)


def total_torque_to_rotor(total: jax.Array, torque: jax.Array, params: QuadrotorParams) -> jax.Array:
    """Invert the affine action representation before clipping to actuators."""
    left = 0.5 * (total - torque / params.lever_arm)
    right = 0.5 * (total + torque / params.lever_arm)
    return clip_rotor_thrusts(jnp.stack((left, right), axis=-1), params)


def normalize_action(thrusts: jax.Array, params: QuadrotorParams) -> jax.Array:
    """Map feasible rotor thrusts to [-1, 1]^2 with one shared affine map."""
    span = params.thrust_max - params.thrust_min
    return 2.0 * (clip_rotor_thrusts(thrusts, params) - params.thrust_min) / span - 1.0


def denormalize_action(action: jax.Array, params: QuadrotorParams) -> jax.Array:
    """Map normalized policy/MPPI actions to feasible physical rotor thrusts."""
    action = jnp.clip(jnp.asarray(action), -1.0, 1.0)
    return clip_rotor_thrusts(
        params.thrust_min + 0.5 * (action + 1.0) * (params.thrust_max - params.thrust_min),
        params,
    )


def continuous_dynamics(state: jax.Array, thrusts: jax.Array, params: QuadrotorParams) -> jax.Array:
    """Nonlinear underactuated dynamics with gravity and direct rotor inputs."""
    x, x_dot, z, z_dot, pitch, pitch_rate = jnp.asarray(state)
    total, torque = rotor_to_total_torque(thrusts, params)
    x_ddot = -total * jnp.sin(pitch) / params.mass
    z_ddot = total * jnp.cos(pitch) / params.mass - params.gravity
    pitch_ddot = torque / params.inertia
    return jnp.array((x_dot, x_ddot, z_dot, z_ddot, pitch_rate, pitch_ddot))


def rk4_step(state: jax.Array, thrusts: jax.Array, params: QuadrotorParams, dt: float | None = None) -> jax.Array:
    """One scalar physics integration step; supports leading batch dimensions."""
    step_dt = params.physics_dt if dt is None else dt
    f = lambda x: continuous_dynamics(x, thrusts, params)
    k1 = f(state)
    k2 = f(state + 0.5 * step_dt * k1)
    k3 = f(state + 0.5 * step_dt * k2)
    k4 = f(state + step_dt * k3)
    return state + step_dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def control_step(state: jax.Array, thrusts: jax.Array, params: QuadrotorParams) -> jax.Array:
    """Integrate a zero-order-held rotor command over one control interval."""
    steps = round(params.control_dt / params.physics_dt)
    if not abs(steps * params.physics_dt - params.control_dt) < 1e-12:
        raise ValueError("control_dt must be an integer multiple of physics_dt")
    def body(_, _step):
        return rk4_step(_, thrusts, params), None
    return jax.lax.scan(body, jnp.asarray(state), xs=None, length=steps)[0]


batched_control_step = jax.vmap(control_step, in_axes=(0, 0, None))
