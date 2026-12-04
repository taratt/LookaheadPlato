import jax.numpy as jnp
import numpy as np

from lookahead_plato.mppi import MPPIConfig, MPPIController, agreement_cost
from lookahead_plato.physics import QuadrotorParams, normalize_action
from lookahead_plato.tasks import generate_tasks


def test_agreement_uses_pre_action_state_and_uniform_step_weighting():
    # observation_fn exposes the state value; the mock student's first action
    # coordinate is therefore a unique marker for the temporal index.
    pre_action_states = jnp.array(((1.0,), (2.0,), (99.0,)))
    actions = jnp.array(((0.0, 0.0), (1.0, 0.0), (0.0, 0.0)))
    observation_fn = lambda state: state
    student = lambda observation: jnp.concatenate((observation[..., :1], jnp.zeros_like(observation[..., :1])), axis=-1)

    # k=0: (0 - 1)^2; k=1: (1 - 2)^2; lambda/L = 3/2.
    value = agreement_cost(
        pre_action_states, actions, student, observation_fn, agreement_steps=2, lambda_agree=3.0
    )
    np.testing.assert_allclose(value, 3.0)


def test_l1_is_independent_of_future_states_and_zero_skips_student():
    actions = jnp.array(((0.2, -0.1), (0.9, 0.4)))
    student = lambda observation: jnp.concatenate((observation[..., :1], jnp.zeros_like(observation[..., :1])), axis=-1)
    first = agreement_cost(
        jnp.array(((0.5,), (2.0,))), actions, student, lambda state: state,
        agreement_steps=1, lambda_agree=2.0,
    )
    future_corrupted = agreement_cost(
        jnp.array(((0.5,), (999.0,))), actions, student, lambda state: state,
        agreement_steps=1, lambda_agree=2.0,
    )
    np.testing.assert_allclose(first, future_corrupted)
    skipped = agreement_cost(
        jnp.array(((0.5,),)), actions, lambda _observation: (_ for _ in ()).throw(RuntimeError()),
        lambda state: state, agreement_steps=1, lambda_agree=0.0,
    )
    np.testing.assert_allclose(skipped, 0.0)


def test_disabled_adaptation_reproduces_unadapted_mppi_action():
    task = generate_tasks("train", 1, 10)[0]
    physics = QuadrotorParams()
    config = MPPIConfig(horizon=8, samples=32)
    plain = MPPIController(task, physics, config, seed=9)
    disabled = MPPIController(
        task, physics, config, seed=9,
        student_actions=lambda _observation: jnp.zeros(2), agreement_steps=5, lambda_agree=0.0,
    )
    state = jnp.asarray(task.initial_state)
    action_plain, _ = plain.command(state)
    action_disabled, _ = disabled.command(state)
    np.testing.assert_allclose(action_plain, action_disabled)
    hover = normalize_action(jnp.array((physics.hover_rotor_thrust,) * 2), physics)
    assert hover.shape == (2,)


def test_enabled_lookahead_batches_candidate_predictions():
    task = generate_tasks("train", 1, 11)[0]
    controller = MPPIController(
        task, QuadrotorParams(), MPPIConfig(horizon=8, samples=32), seed=4,
        student_actions=lambda observation: jnp.zeros((*observation.shape[:-1], 2)),
        agreement_steps=5, lambda_agree=10.0,
    )
    action, diagnostics = controller.command(jnp.asarray(task.initial_state))
    assert action.shape == (2,)
    assert np.isfinite(diagnostics["best_cost"])


def test_l1_is_invariant_to_future_range_noise():
    task = generate_tasks("train", 1, 12)[0]
    config = MPPIConfig(horizon=8, samples=32)
    student = lambda observation: jnp.zeros((*observation.shape[:-1], 2))
    clean = MPPIController(
        task, QuadrotorParams(), config, seed=7, student_actions=student,
        agreement_steps=1, lambda_agree=10.0, predicted_range_noise_std=0.0,
    )
    noisy = MPPIController(
        task, QuadrotorParams(), config, seed=7, student_actions=student,
        agreement_steps=1, lambda_agree=10.0, predicted_range_noise_std=0.2,
    )
    action_clean, diagnostics_clean = clean.command(jnp.asarray(task.initial_state))
    action_noisy, diagnostics_noisy = noisy.command(jnp.asarray(task.initial_state))
    np.testing.assert_allclose(action_clean, action_noisy)
    np.testing.assert_allclose(diagnostics_clean["best_cost"], diagnostics_noisy["best_cost"])


def test_unadapted_expert_is_invariant_to_mismatch_option():
    task = generate_tasks("train", 1, 13)[0]
    config = MPPIConfig(horizon=8, samples=32)
    plain = MPPIController(task, QuadrotorParams(), config, seed=8)
    configured = MPPIController(
        task, QuadrotorParams(), config, seed=8,
        student_actions=lambda observation: jnp.zeros((*observation.shape[:-1], 2)),
        agreement_steps=5, lambda_agree=0.0, predicted_range_noise_std=0.2,
    )
    action_plain, diagnostics_plain = plain.command(jnp.asarray(task.initial_state))
    action_configured, diagnostics_configured = configured.command(jnp.asarray(task.initial_state))
    np.testing.assert_allclose(action_plain, action_configured)
    np.testing.assert_allclose(diagnostics_plain["best_cost"], diagnostics_configured["best_cost"])
