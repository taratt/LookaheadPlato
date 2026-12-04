import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path

from lookahead_plato.history import ObservationHistoryBuffer, build_observation_histories
from lookahead_plato.learnability_ablation import resolve_dataset_path
from lookahead_plato.policy import (
    EnhancedTrainConfig,
    init_silu_policy,
    load_policy_checkpoint,
    parameter_count,
    policy_action,
    save_policy_checkpoint,
    supervised_loss,
    train_enhanced_supervised,
)


def test_variant_dimensions_bounds_and_parameter_counts():
    large = init_silu_policy(jax.random.PRNGKey(0), input_dim=24, hidden_dims=(256, 256, 128))
    history = init_silu_policy(jax.random.PRNGKey(1), input_dim=120, hidden_dims=(128, 128, 64))
    assert parameter_count(large) == 105_346
    assert parameter_count(history) == 40_386
    assert policy_action(large, jnp.zeros((2, 24))).shape == (2, 2)
    values = policy_action(history, jnp.zeros((2, 120)))
    assert bool(jnp.all(values <= 1.0)) and bool(jnp.all(values >= -1.0))


def test_huber_loss_is_elementwise_and_uses_delta():
    params = init_silu_policy(jax.random.PRNGKey(2), input_dim=24, hidden_dims=(128, 128, 64))
    observations = jnp.zeros((1, 24))
    prediction = policy_action(params, observations)
    labels = prediction + jnp.array([[0.1, 0.5]])
    expected = (0.5 * 0.1**2 + (0.2 * 0.3 + 0.5 * 0.2**2)) / 2.0
    np.testing.assert_allclose(
        supervised_loss(params, observations, labels, loss_name="huber", huber_delta=0.2),
        expected,
        rtol=1e-5,
    )


def test_history_is_causal_padded_and_boundary_isolated():
    observations = np.array([[1.0], [2.0], [3.0], [9.0], [10.0]], dtype=np.float32)
    histories = build_observation_histories(
        observations,
        np.array(["a", "a", "a", "b", "b"]),
        np.array([0, 0, 0, 0, 0]),
        np.array([0, 0, 0, 0, 0]),
        steps=3,
    )
    np.testing.assert_array_equal(histories[0], [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(histories[2], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(histories[3], [9.0, 9.0, 9.0])
    assert 10.0 not in histories[2]  # no future information


def test_history_buffer_matches_training_window_convention():
    buffer = ObservationHistoryBuffer(steps=3)
    np.testing.assert_array_equal(buffer.append(np.array([1.0])), [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(buffer.append(np.array([2.0])), [1.0, 1.0, 2.0])
    buffer.reset()
    np.testing.assert_array_equal(buffer.append(np.array([9.0])), [9.0, 9.0, 9.0])


def test_enhanced_checkpoint_and_history_training_round_trip(tmp_path):
    params = init_silu_policy(jax.random.PRNGKey(3), input_dim=120, hidden_dims=(128, 128, 64))
    observations = jnp.zeros((8, 120))
    labels = jnp.zeros((8, 2))
    trained, info = train_enhanced_supervised(
        params, observations[:6], labels[:6], observations[6:], labels[6:],
        key=jax.random.PRNGKey(4),
        config=EnhancedTrainConfig(max_epochs=2, early_stopping_patience=2),
    )
    path = tmp_path / "history_policy.npz"
    save_policy_checkpoint(path, trained, {"variant": "history"})
    restored, metadata = load_policy_checkpoint(path)
    assert metadata["variant"] == "history"
    np.testing.assert_allclose(policy_action(trained, observations), policy_action(restored, observations))
    assert info["epochs_completed"] >= 1


def test_selected_plato_dataset_resolution_uses_saved_archives():
    root = Path("runs/scaled_campaign/main")
    l1 = resolve_dataset_path(root, "plato_l1", 5_000, 42, profile="selected_plato")
    l5 = resolve_dataset_path(root, "lookahead_l5", 10_000, 44, profile="selected_plato")
    assert l1.exists() and "plato_l1_lambda_10" in str(l1)
    assert l5.exists() and "priority_10k" in str(l5)
