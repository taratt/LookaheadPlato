"""Shared episode rules for direct-thrust navigation."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from .observations import ObservationConfig, observe
from .physics import QuadrotorParams, control_step
from .tasks import NavigationTask


@dataclass(frozen=True)
class EpisodeConfig:
    goal_tolerance: float = 0.25
    stable_speed_limit: float = 0.45
    stable_pitch_limit: float = 0.30
    collision_margin: float = 0.03
    max_steps: int = 200


@dataclass(frozen=True)
class Termination:
    success: bool
    collision: bool
    boundary: bool
    timeout: bool


def clearance(state: jnp.ndarray, task: NavigationTask, params: QuadrotorParams) -> float:
    position = state[jnp.array((0, 2))]
    if not task.obstacles:
        return float("inf")
    values = [jnp.linalg.norm(position - jnp.array((circle.x, circle.z))) - circle.radius - params.body_radius for circle in task.obstacles]
    return float(jnp.min(jnp.asarray(values)))


def termination(state: jnp.ndarray, task: NavigationTask, params: QuadrotorParams, config: EpisodeConfig, steps: int) -> Termination:
    collision = clearance(state, task, params) < -config.collision_margin
    xmin, xmax, zmin, zmax = task.bounds
    boundary = bool(state[0] < xmin or state[0] > xmax or state[2] < zmin or state[2] > zmax)
    distance = jnp.linalg.norm(state[jnp.array((0, 2))] - jnp.asarray(task.goal))
    stable = jnp.linalg.norm(state[jnp.array((1, 3))]) <= config.stable_speed_limit and abs(state[4]) <= config.stable_pitch_limit
    success = bool(distance <= config.goal_tolerance and stable and not collision and not boundary)
    return Termination(success, collision, boundary, bool(steps >= config.max_steps and not success and not collision and not boundary))


class NavigationEnv:
    """Thin stateful wrapper; controller action is always direct rotor thrust."""

    def __init__(self, task: NavigationTask, params: QuadrotorParams = QuadrotorParams(), episode: EpisodeConfig = EpisodeConfig()):
        self.task, self.params, self.episode = task, params, episode
        self.state = jnp.asarray(task.initial_state, dtype=jnp.float32)
        self.steps = 0

    def reset(self) -> jnp.ndarray:
        self.state = jnp.asarray(self.task.initial_state, dtype=jnp.float32)
        self.steps = 0
        return self.state

    def observation(self, config: ObservationConfig = ObservationConfig()) -> jnp.ndarray:
        return observe(self.state, self.task, config)

    def step(self, rotor_thrusts: jnp.ndarray) -> tuple[jnp.ndarray, Termination]:
        self.state = control_step(self.state, rotor_thrusts, self.params)
        self.steps += 1
        return self.state, termination(self.state, self.task, self.params, self.episode, self.steps)
