"""Local 24-dimensional sensor observations and predicted-range mismatch hooks."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .tasks import NavigationTask

RAY_ANGLES = jnp.linspace(-jnp.pi, jnp.pi, 16, endpoint=False)


@dataclass(frozen=True)
class ObservationConfig:
    max_range: float = 4.0


def _circle_arrays(task: NavigationTask) -> tuple[jax.Array, jax.Array]:
    return (
        jnp.array([(circle.x, circle.z) for circle in task.obstacles]),
        jnp.array([circle.radius for circle in task.obstacles]),
    )


def range_rays(state: jax.Array, task: NavigationTask, config: ObservationConfig = ObservationConfig()) -> jax.Array:
    """Return normalized body-frame ranges to task circles; max range means no hit."""
    centers, radii = _circle_arrays(task)
    return range_rays_arrays(state, centers, radii, config)


def range_rays_arrays(
    state: jax.Array, centers: jax.Array, radii: jax.Array, config: ObservationConfig = ObservationConfig()
) -> jax.Array:
    """Array-only raycast used by shared MPPI JIT kernels."""
    position = jnp.stack((state[..., 0], state[..., 2]), axis=-1)
    pitch = state[..., 4]
    angles = pitch[..., None] + RAY_ANGLES
    directions = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)
    offset = position[..., None, None, :] - centers
    b = jnp.sum(directions[..., :, None, :] * offset, axis=-1)
    c = jnp.sum(offset * offset, axis=-1) - radii**2
    discriminant = b**2 - c
    root = jnp.sqrt(jnp.maximum(discriminant, 0.0))
    near = -b - root
    valid = (discriminant >= 0.0) & (near >= 0.0)
    distance = jnp.min(jnp.where(valid, near, config.max_range), axis=-1)
    return jnp.clip(distance / config.max_range, 0.0, 1.0)


def observe(state: jax.Array, task: NavigationTask, config: ObservationConfig = ObservationConfig()) -> jax.Array:
    """Return [body velocity(2), sin/cos/rate(3), rays(16), relative goal(3)]."""
    centers, radii = _circle_arrays(task)
    return observe_arrays(state, jnp.asarray(task.goal), centers, radii, config)


def observe_arrays(
    state: jax.Array, goal: jax.Array, centers: jax.Array, radii: jax.Array,
    config: ObservationConfig = ObservationConfig(),
) -> jax.Array:
    """Array-only local observation for dynamic task geometry."""
    x_dot, z_dot, pitch, pitch_rate = state[..., 1], state[..., 3], state[..., 4], state[..., 5]
    c, s = jnp.cos(pitch), jnp.sin(pitch)
    # World -> body inverse rotation for the x-z plane.
    body_velocity = jnp.stack((c * x_dot + s * z_dot, -s * x_dot + c * z_dot), axis=-1)
    goal_delta = goal - jnp.stack((state[..., 0], state[..., 2]), axis=-1)
    goal_body = jnp.stack((c * goal_delta[..., 0] + s * goal_delta[..., 1], -s * goal_delta[..., 0] + c * goal_delta[..., 1]), axis=-1)
    goal_distance = jnp.linalg.norm(goal_body, axis=-1, keepdims=True)
    direction = jnp.where(goal_distance > 1e-6, goal_body / jnp.maximum(goal_distance, 1e-6), jnp.zeros_like(goal_body))
    return jnp.concatenate(
        (body_velocity, jnp.stack((s, c, pitch_rate), axis=-1), range_rays_arrays(state, centers, radii, config), direction, goal_distance / config.max_range),
        axis=-1,
    )


def predict_observation(
    state: jax.Array,
    task: NavigationTask,
    *,
    range_noise_std: float = 0.0,
    key: jax.Array | None = None,
    range_noise: jax.Array | None = None,
    config: ObservationConfig = ObservationConfig(),
) -> jax.Array:
    """Nominal sensor predictor; only predicted ranges may receive future noise."""
    result = observe(state, task, config)
    if range_noise is not None:
        return result.at[..., 5:21].set(jnp.clip(result[..., 5:21] + range_noise, 0.0, 1.0))
    if range_noise_std == 0.0:
        return result
    if key is None:
        raise ValueError("a PRNG key is required for nonzero predicted range noise")
    noise = jax.random.normal(key, result[..., 5:21].shape) * range_noise_std
    return result.at[..., 5:21].set(jnp.clip(result[..., 5:21] + noise, 0.0, 1.0))
