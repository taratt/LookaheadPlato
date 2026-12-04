import jax
import jax.numpy as jnp
import numpy as np

from lookahead_plato.observations import observe, predict_observation
from lookahead_plato.physics import (
    QuadrotorParams,
    batched_control_step,
    clip_rotor_thrusts,
    control_step,
    denormalize_action,
    normalize_action,
    rotor_to_total_torque,
    total_torque_to_rotor,
)
from lookahead_plato.policy import init_policy, policy_action, train_supervised
from lookahead_plato.tasks import generate_tasks


def test_hover_equilibrium_and_action_round_trip():
    params = QuadrotorParams()
    state = jnp.array((0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
    hover = jnp.array((params.hover_rotor_thrust, params.hover_rotor_thrust))
    next_state = control_step(state, hover, params)
    np.testing.assert_allclose(np.asarray(next_state), np.asarray(state), atol=2e-6)
    np.testing.assert_allclose(denormalize_action(normalize_action(hover, params), params), hover)


def test_rotor_torque_and_horizontal_acceleration_signs():
    params = QuadrotorParams()
    _, positive_torque = rotor_to_total_torque(jnp.array((2.0, 4.0)), params)
    _, negative_torque = rotor_to_total_torque(jnp.array((4.0, 2.0)), params)
    assert float(positive_torque) > 0
    assert float(negative_torque) < 0
    pitched = jnp.array((0.0, 0.0, 1.0, 0.0, 0.2, 0.0))
    next_state = control_step(pitched, jnp.array((params.hover_rotor_thrust,) * 2), params)
    assert float(next_state[1]) < 0  # positive pitch accelerates toward negative x by convention


def test_action_limits_and_scalar_batch_parity():
    params = QuadrotorParams()
    assert np.all(np.asarray(clip_rotor_thrusts(jnp.array((-1.0, 20.0)), params)) == np.array((0.0, 9.0)))
    states = jnp.array(((0.0, 0.0, 1.0, 0.0, 0.0, 0.0), (0.5, 0.1, 1.2, -0.2, 0.1, 0.0)))
    actions = jnp.array(((4.9, 4.9), (4.0, 5.5)))
    batch = batched_control_step(states, actions, params)
    scalar = jnp.stack((control_step(states[0], actions[0], params), control_step(states[1], actions[1], params)))
    np.testing.assert_allclose(batch, scalar, atol=1e-6)


def test_task_manifests_are_deterministic_and_disjoint():
    first = generate_tasks("validation", 30, 1010)
    second = generate_tasks("validation", 30, 1010)
    test = generate_tasks("test", 50, 2010)
    assert first == second
    assert {task.task_id for task in first}.isdisjoint({task.task_id for task in test})
    assert all(task.obstacles for task in first)


def test_observation_has_only_local_24_inputs_and_nominal_prediction_matches():
    task = generate_tasks("validation", 1, 1010)[0]
    state = jnp.asarray(task.initial_state)
    actual = observe(state, task)
    predicted = predict_observation(state, task)
    assert actual.shape == (24,)
    assert bool(jnp.all(jnp.isfinite(actual)))
    np.testing.assert_allclose(actual, predicted)
    noisy = predict_observation(state, task, range_noise_std=0.1, key=jax.random.PRNGKey(1))
    np.testing.assert_allclose(actual[:5], noisy[:5])
    np.testing.assert_allclose(actual[21:], noisy[21:])


def test_supplied_predicted_range_noise_changes_only_ranges():
    task = generate_tasks("validation", 1, 1010)[0]
    state = jnp.asarray(task.initial_state)
    clean = predict_observation(state, task)
    noisy = predict_observation(state, task, range_noise=jnp.full((16,), 0.2))
    np.testing.assert_allclose(clean[:5], noisy[:5])
    np.testing.assert_allclose(clean[21:], noisy[21:])
    assert bool(jnp.all((noisy[5:21] >= 0.0) & (noisy[5:21] <= 1.0)))


def test_student_shape_hover_initialization_and_supervised_update():
    params = QuadrotorParams()
    policy = init_policy(jax.random.PRNGKey(0), params)
    prediction = policy_action(policy, jnp.zeros((3, 24)))
    hover = normalize_action(jnp.array((params.hover_rotor_thrust,) * 2), params)
    np.testing.assert_allclose(prediction, np.tile(np.asarray(hover), (3, 1)), atol=1e-5)
    trained, metrics = train_supervised(
        policy, jnp.zeros((4, 24)), jnp.tile(hover, (4, 1)), key=jax.random.PRNGKey(1)
    )
    assert metrics["mse"] < 1e-7
    assert policy_action(trained, jnp.zeros((1, 24))).shape == (1, 2)
