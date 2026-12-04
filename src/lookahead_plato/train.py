"""Validated small-pilot BC and DAgger loop; no test-manifest access."""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from .dataset import ImitationDataset
from .env import EpisodeConfig, NavigationEnv, clearance
from .history import ObservationHistoryBuffer
from .mppi import MPPIConfig, MPPIController
from .physics import QuadrotorParams, denormalize_action, normalize_action
from .policy import (
    EnhancedTrainConfig, Params, TrainConfig, init_enhanced_policy, init_policy, policy_action,
    train_enhanced_supervised, train_supervised, trajectory_validation_split,
)
from .tasks import NavigationTask, read_manifest


PILOT_CONFIG = MPPIConfig(horizon=40, samples=512)
PILOT_TRAIN = TrainConfig(epochs=10, batch_size=128)
PLATO_LAMBDA = 100.0


def _expert_label(controller: MPPIController, state: jax.Array, params: QuadrotorParams) -> tuple[np.ndarray, float]:
    physical, diagnostics = controller.command(state)
    return np.asarray(normalize_action(physical, params)), float(diagnostics["latency_ms"])


def collect_steps(
    dataset: ImitationDataset,
    tasks: list[NavigationTask],
    params: Params | None,
    *,
    method: str,
    iteration: int,
    label_budget: int,
    seed: int,
    physics: QuadrotorParams,
    controller_config: MPPIConfig,
    agreement_steps: int = 0,
    lambda_agree: float = 0.0,
    predicted_range_noise_std: float = 0.0,
) -> dict[str, object]:
    """Collect whole episodes with an independent unadapted labeler.

    ``plato_l1`` and ``lookahead_l5`` execute an adapted MPPI controller.  It
    has its own PRNG key and warm-start sequence; labels always come from the
    separate unadapted controller at the actual pre-action state.
    """
    labels = 0
    episode_id = 0
    task_cursor = 0
    collisions = 0
    executed_steps = 0
    label_latencies: list[float] = []
    execution_controller_latencies: list[float] = []
    while labels < label_budget:
        task = tasks[task_cursor % len(tasks)]
        environment = NavigationEnv(task, physics, EpisodeConfig(max_steps=200))
        state = environment.reset()
        labeler = MPPIController(task, physics, controller_config, seed=seed + 1000 * episode_id + 1)
        adapted = None
        if method in ("plato_l1", "lookahead_l5"):
            assert params is not None
            adapted = MPPIController(
                task, physics, controller_config, seed=seed + 1000 * episode_id + 2,
                student_params=params,
                agreement_steps=agreement_steps, lambda_agree=lambda_agree,
                predicted_range_noise_std=predicted_range_noise_std,
            )
        while True:
            observation = environment.observation()
            label_normalized, latency = _expert_label(labeler, state, physics)
            if method == "bc":
                executed = denormalize_action(jnp.asarray(label_normalized), physics)
                controller_name = "expert"
                execution_controller_latencies.append(latency)
            elif method == "dagger":
                assert params is not None
                student_normalized = policy_action(params, observation)
                executed = denormalize_action(student_normalized, physics)
                controller_name = "student"
            else:
                assert adapted is not None
                executed, adapted_diagnostics = adapted.command(state)
                execution_controller_latencies.append(float(adapted_diagnostics["latency_ms"]))
                controller_name = f"adapted_l{agreement_steps}"
            dataset.append(
                observation=np.asarray(observation),
                expert_action=label_normalized,
                state=np.asarray(state),
                executed_action=np.asarray(executed),
                task_id=task.task_id,
                episode_id=episode_id,
                iteration=iteration,
                controller=controller_name,
            )
            state, done = environment.step(executed)
            labels += 1
            executed_steps += 1
            label_latencies.append(latency)
            if done.success or done.collision or done.boundary or done.timeout:
                collisions += int(done.collision)
                break
        task_cursor += 1
        episode_id += 1
    return {
        "labels": labels,
        "executed_steps": executed_steps,
        "training_collisions": collisions,
        "collisions_per_1000_steps": 1000.0 * collisions / executed_steps,
        "median_label_ms": float(np.median(label_latencies)),
        "median_execution_controller_ms": (
            float(np.median(execution_controller_latencies)) if execution_controller_latencies else None
        ),
        "agreement_steps": agreement_steps,
        "lambda_agree": lambda_agree,
        "predicted_range_noise_std": predicted_range_noise_std,
    }


def run_bc_budget(
    train_manifest: Path,
    validation_manifest: Path,
    output_dir: Path,
    *,
    requested_labels: int,
    validation_tasks: int = 10,
) -> dict[str, object]:
    """Collect whole expert episodes until a requested BC budget is met."""
    train_tasks = read_manifest(train_manifest)[:8]
    validation = read_manifest(validation_manifest)[:validation_tasks]
    physics = QuadrotorParams()
    dataset = ImitationDataset()
    collection = collect_steps(
        dataset, train_tasks, None, method="bc", iteration=0, label_budget=requested_labels,
        seed=60_000 + requested_labels, physics=physics, controller_config=PILOT_CONFIG,
    )
    observations, labels = dataset.arrays()
    student = init_policy(jax.random.PRNGKey(42))
    started = time.perf_counter()
    student, training = train_supervised(
        student, jnp.asarray(observations), jnp.asarray(labels), key=jax.random.PRNGKey(43),
        config=TrainConfig(epochs=50, batch_size=256),
    )
    train_seconds = time.perf_counter() - started
    evaluation, episodes = evaluate_student(
        student, validation, physics=physics, controller_config=PILOT_CONFIG, seed=70_000 + requested_labels
    )
    result = {
        "requested_labels": requested_labels,
        "actual_labels": dataset.size,
        "whole_episodes": True,
        "collection": collection,
        "training": training,
        "training_seconds": train_seconds,
        "evaluation": evaluation,
        "episodes": episodes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset.save(output_dir / f"bc_{dataset.size}_dataset.npz")
    (output_dir / f"bc_{requested_labels}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_dagger_budget(
    train_manifest: Path,
    validation_manifest: Path,
    output_dir: Path,
    *,
    requested_labels: int,
    bootstrap_labels: int = 1_000,
    validation_tasks: int = 10,
) -> dict[str, object]:
    """DAgger with whole episodes and the same total independent-label budget as BC."""
    train_tasks = read_manifest(train_manifest)[:8]
    validation = read_manifest(validation_manifest)[:validation_tasks]
    physics = QuadrotorParams()
    dataset = ImitationDataset()
    student = init_policy(jax.random.PRNGKey(42))
    records: list[dict[str, object]] = []
    collected = 0
    iteration = 0
    while collected < requested_labels:
        budget = min(bootstrap_labels, requested_labels - collected)
        method = "bc" if iteration == 0 else "dagger"
        collection = collect_steps(
            dataset, train_tasks, None if method == "bc" else student, method=method, iteration=iteration,
            label_budget=budget, seed=80_000 + iteration * 1_000, physics=physics,
            controller_config=PILOT_CONFIG,
        )
        collected = dataset.size
        observations, labels = dataset.arrays()
        started = time.perf_counter()
        student, training = train_supervised(
            student, jnp.asarray(observations), jnp.asarray(labels), key=jax.random.PRNGKey(90 + iteration),
            config=TrainConfig(epochs=500, batch_size=8_192),
        )
        records.append({
            "iteration": iteration, "method": method, "labels": dataset.size, "collection": collection,
            "training": training, "training_seconds": time.perf_counter() - started,
        })
        iteration += 1
    evaluation, episodes = evaluate_student(
        student, validation, physics=physics, controller_config=PILOT_CONFIG, seed=95_000
    )
    result = {
        "requested_labels": requested_labels,
        "actual_labels": dataset.size,
        "whole_episodes": True,
        "records": records,
        "evaluation": evaluation,
        "episodes": episodes,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset.save(output_dir / f"dagger_{dataset.size}_dataset.npz")
    (output_dir / f"dagger_{requested_labels}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def evaluate_student(
    params: Params,
    tasks: list[NavigationTask],
    *,
    physics: QuadrotorParams,
    controller_config: MPPIConfig,
    seed: int,
    diagnostic_expert: bool = True,
    history_steps: int = 1,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Execute the student alone; expert queries only form offline diagnostics."""
    episodes: list[dict[str, object]] = []
    all_inference_ms: list[float] = []
    final_distances: list[float] = []
    for index, task in enumerate(tasks):
        environment = NavigationEnv(task, physics, EpisodeConfig(max_steps=200))
        label_diagnostic = MPPIController(task, physics, controller_config, seed=seed + index) if diagnostic_expert else None
        state = environment.reset()
        states = [np.asarray(state).tolist()]
        actions: list[list[float]] = []
        l2_errors: list[float] = []
        inference_ms: list[float] = []
        diagnostic_expert_ms: list[float] = []
        history = ObservationHistoryBuffer(history_steps) if history_steps > 1 else None
        started = time.perf_counter()
        minimum_clearance = clearance(state, task, physics)
        while True:
            observation = environment.observation()
            inference_started = time.perf_counter()
            policy_observation = history.append(np.asarray(observation)) if history is not None else observation
            student_normalized = jax.block_until_ready(policy_action(params, policy_observation))
            latency_ms = 1_000.0 * (time.perf_counter() - inference_started)
            inference_ms.append(latency_ms)
            all_inference_ms.append(latency_ms)
            if label_diagnostic is not None:
                # The separate controller never supplies an executed action.
                expert_normalized, diagnostic_latency = _expert_label(label_diagnostic, state, physics)
                diagnostic_expert_ms.append(diagnostic_latency)
                l2_errors.append(float(jnp.linalg.norm(student_normalized - jnp.asarray(expert_normalized))))
            physical = denormalize_action(student_normalized, physics)
            state, done = environment.step(physical)
            minimum_clearance = min(minimum_clearance, clearance(state, task, physics))
            states.append(np.asarray(state).tolist())
            actions.append(np.asarray(physical).tolist())
            if done.success or done.collision or done.boundary or done.timeout:
                break
        final_distances.append(float(np.linalg.norm(np.asarray(state)[[0, 2]] - np.asarray(task.goal))))
        episodes.append(
            {
                "task_id": task.task_id,
                "success": done.success,
                "collision": done.collision,
                "boundary": done.boundary,
                "timeout": done.timeout,
                "steps": len(actions),
                "min_clearance": minimum_clearance,
                "on_policy_imitation_l2": float(np.mean(l2_errors)) if l2_errors else None,
                "on_policy_imitation_l2_sum": float(np.sum(l2_errors)) if l2_errors else None,
                "on_policy_imitation_l2_count": len(l2_errors),
                "episode_wall_ms_including_diagnostics": 1000.0 * (time.perf_counter() - started),
                "median_student_inference_ms": float(np.median(inference_ms)),
                "p95_student_inference_ms": float(np.percentile(inference_ms, 95)),
                "median_diagnostic_expert_ms": float(np.median(diagnostic_expert_ms)) if diagnostic_expert_ms else None,
                "state_trace": states,
                "action_trace": actions,
            }
        )
    summary = {
        "tasks": len(tasks),
        "successes": sum(bool(row["success"]) for row in episodes),
        "success_rate": float(np.mean([row["success"] for row in episodes])),
        "collisions": sum(bool(row["collision"]) for row in episodes),
        "boundaries": sum(bool(row["boundary"]) for row in episodes),
        "timeouts": sum(bool(row["timeout"]) for row in episodes),
        "on_policy_imitation_l2_sum": float(np.sum([row["on_policy_imitation_l2_sum"] for row in episodes])) if diagnostic_expert else None,
        "on_policy_imitation_l2_count": sum(row["on_policy_imitation_l2_count"] for row in episodes) if diagnostic_expert else 0,
        "mean_on_policy_imitation_l2": (
            float(np.sum([row["on_policy_imitation_l2_sum"] for row in episodes])
                  / max(1, sum(row["on_policy_imitation_l2_count"] for row in episodes)))
            if diagnostic_expert else None
        ),
        "median_student_inference_ms": float(np.median([row["median_student_inference_ms"] for row in episodes])),
        "p95_student_inference_ms": float(np.percentile(all_inference_ms, 95)),
        "mean_min_clearance": float(np.mean([row["min_clearance"] for row in episodes])),
        "mean_final_goal_distance": float(np.mean(final_distances)),
        "median_diagnostic_expert_ms": float(np.median([row["median_diagnostic_expert_ms"] for row in episodes])) if diagnostic_expert else None,
        "mean_episode_wall_ms_including_diagnostics": float(np.mean([row["episode_wall_ms_including_diagnostics"] for row in episodes])),
        "diagnostic_expert_queries": sum(row["steps"] for row in episodes) if diagnostic_expert else 0,
    }
    return summary, episodes


def expert_label_consistency(task: NavigationTask, state: jax.Array, physics: QuadrotorParams, config: MPPIConfig) -> dict[str, object]:
    """Measure MPPI label variation from fresh controller seeds and warm starts."""
    actions = []
    for seed in range(10):
        controller = MPPIController(task, physics, config, seed=50_000 + seed)
        action, _ = _expert_label(controller, state, physics)
        actions.append(action)
    values = np.asarray(actions)
    return {
        "state": np.asarray(state).tolist(),
        "queries": len(actions),
        "mean_normalized_action": values.mean(axis=0).tolist(),
        "std_normalized_action": values.std(axis=0, ddof=1).tolist(),
        "rms_deviation": float(np.sqrt(np.mean((values - values.mean(axis=0)) ** 2))),
        "max_pairwise_l2": float(np.max(np.linalg.norm(values[:, None] - values[None, :], axis=-1))),
    }


def _plot_learning_curves(records: dict[str, list[dict[str, object]]], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for method, values in records.items():
        labels = [row["labels"] for row in values]
        axes[0].plot(labels, [row["evaluation"]["success_rate"] for row in values], marker="o", label=method)
        axes[1].plot(labels, [row["evaluation"]["mean_on_policy_imitation_l2"] for row in values], marker="o", label=method)
    axes[0].set(xlabel="expert labels", ylabel="student success rate", ylim=(-0.05, 1.05))
    axes[1].set(xlabel="expert labels", ylabel="mean on-policy action L2")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def run_pilot(
    train_manifest: Path,
    validation_manifest: Path,
    output_dir: Path,
    *,
    bootstrap_labels: int = 80,
    iteration_labels: int = 80,
    iterations: int = 2,
    validation_tasks: int = 10,
) -> dict[str, object]:
    """Run a deliberately small BC/DAgger pipeline-validation pilot."""
    train_tasks = read_manifest(train_manifest)[:8]
    validation = read_manifest(validation_manifest)[:validation_tasks]
    physics = QuadrotorParams()
    output_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = ImitationDataset()
    bootstrap_collection = collect_steps(
        bootstrap, train_tasks, None, method="bc", iteration=0, label_budget=bootstrap_labels,
        seed=1, physics=physics, controller_config=PILOT_CONFIG,
    )
    bootstrap.save(output_dir / "common_bootstrap.npz")
    consistency = expert_label_consistency(train_tasks[0], jnp.asarray(train_tasks[0].initial_state), physics, PILOT_CONFIG)
    methods: dict[str, list[dict[str, object]]] = {}
    for method_index, method in enumerate(("bc", "dagger")):
        dataset = ImitationDataset(
            list(bootstrap.observations), list(bootstrap.expert_actions), list(bootstrap.states),
            list(bootstrap.executed_actions), list(bootstrap.task_ids), list(bootstrap.episode_ids),
            list(bootstrap.iterations), list(bootstrap.controllers),
        )
        student = init_policy(jax.random.PRNGKey(42))
        records: list[dict[str, object]] = []
        # Both methods begin from identical parameters and the identical common bootstrap.
        for iteration in range(iterations + 1):
            if iteration > 0:
                collection = collect_steps(
                    dataset, train_tasks, student, method=method, iteration=iteration,
                    label_budget=iteration_labels, seed=10_000 * method_index + iteration,
                    physics=physics, controller_config=PILOT_CONFIG,
                )
            else:
                collection = bootstrap_collection
            observations, labels = dataset.arrays()
            started = time.perf_counter()
            student, training = train_supervised(
                student, jnp.asarray(observations), jnp.asarray(labels),
                key=jax.random.PRNGKey(1_000 * method_index + iteration), config=PILOT_TRAIN,
            )
            train_seconds = time.perf_counter() - started
            evaluation, episodes = evaluate_student(
                student, validation, physics=physics, controller_config=PILOT_CONFIG,
                seed=20_000 + 1_000 * method_index + iteration,
            )
            records.append({
                "iteration": iteration,
                "labels": dataset.size,
                "collection": collection,
                "training": training,
                "training_seconds": train_seconds,
                "evaluation": evaluation,
                "episodes": episodes,
            })
        dataset.save(output_dir / f"{method}_dataset.npz")
        methods[method] = records
    _plot_learning_curves(methods, output_dir / "learning_curves.png")
    result = {
        "pilot": {
            "train_tasks": [task.task_id for task in train_tasks],
            "validation_tasks": [task.task_id for task in validation],
            "held_out_test_tasks_accessed": False,
            "bootstrap_labels": bootstrap_labels,
            "iteration_labels": iteration_labels,
            "iterations": iterations,
            "mppi": asdict(PILOT_CONFIG),
            "student": asdict(PILOT_TRAIN),
        },
        "expert_label_consistency": consistency,
        "methods": methods,
    }
    (output_dir / "pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _copy_dataset(dataset: ImitationDataset) -> ImitationDataset:
    return ImitationDataset(
        list(dataset.observations), list(dataset.expert_actions), list(dataset.states),
        list(dataset.executed_actions), list(dataset.task_ids), list(dataset.episode_ids),
        list(dataset.iterations), list(dataset.controllers),
    )


def collected_state_label_variability(
    dataset: ImitationDataset,
    start_index: int,
    tasks: list[NavigationTask],
    physics: QuadrotorParams,
    config: MPPIConfig,
    *,
    states_per_method: int = 5,
) -> dict[str, object]:
    """Fresh-seed expert variation at actual states added by one method."""
    end = dataset.size
    indices = np.linspace(start_index, end - 1, min(states_per_method, end - start_index), dtype=int)
    task_by_id = {task.task_id: task for task in tasks}
    rows = [
        expert_label_consistency(task_by_id[dataset.task_ids[index]], jnp.asarray(dataset.states[index]), physics, config)
        for index in indices
    ]
    return {
        "states_sampled": len(rows),
        "mean_rms_deviation": float(np.mean([row["rms_deviation"] for row in rows])),
        "mean_max_pairwise_l2": float(np.mean([row["max_pairwise_l2"] for row in rows])),
        "per_state": rows,
    }


def run_plato_pilot(
    train_manifest: Path,
    validation_manifest: Path,
    output_dir: Path,
    *,
    bootstrap_labels: int = 400,
    iteration_labels: int = 400,
    iterations: int = 3,
    validation_tasks: int = 10,
    lambda_agree: float = PLATO_LAMBDA,
    methods_to_run: tuple[str, ...] = ("bc", "dagger", "plato_l1", "lookahead_l5"),
    training_seed: int = 42,
    student_variant: str = "original",
) -> dict[str, object]:
    """Matched-budget BC, DAgger, present-step, and L=5 PLATO pilot.

    Each method receives the identical common bootstrap and same requested
    per-round label budget.  Whole-episode collection means final actual
    counts can differ; those counts are retained in every record.
    """
    train_tasks = read_manifest(train_manifest)[:8]
    validation = read_manifest(validation_manifest)[:validation_tasks]
    physics = QuadrotorParams()
    output_dir.mkdir(parents=True, exist_ok=True)
    bootstrap = ImitationDataset()
    bootstrap_collection = collect_steps(
        bootstrap, train_tasks, None, method="bc", iteration=0, label_budget=bootstrap_labels,
        seed=110_000, physics=physics, controller_config=PILOT_CONFIG,
    )
    bootstrap.save(output_dir / "common_bootstrap.npz")
    method_settings = {
        "bc": (0, 0.0),
        "dagger": (0, 0.0),
        "plato_l1": (1, lambda_agree),
        "lookahead_l5": (5, lambda_agree),
    }
    methods: dict[str, list[dict[str, object]]] = {}
    for method_index, method in enumerate(methods_to_run):
        agreement_steps, method_lambda = method_settings[method]
        dataset = _copy_dataset(bootstrap)
        student = (
            init_enhanced_policy(jax.random.PRNGKey(training_seed))
            if student_variant == "enhanced" else init_policy(jax.random.PRNGKey(training_seed))
        )
        records: list[dict[str, object]] = []
        for iteration in range(iterations + 1):
            before = dataset.size
            if iteration == 0:
                collection = bootstrap_collection
                variability = collected_state_label_variability(dataset, 0, train_tasks, physics, PILOT_CONFIG)
            else:
                collection = collect_steps(
                    dataset, train_tasks, student, method=method, iteration=iteration,
                    label_budget=iteration_labels, seed=training_seed * 100_000 + 10_000 * method_index + iteration,
                    physics=physics, controller_config=PILOT_CONFIG,
                    agreement_steps=agreement_steps, lambda_agree=method_lambda,
                )
                variability = collected_state_label_variability(
                    dataset, before, train_tasks, physics, PILOT_CONFIG
                )
            observations, labels = dataset.arrays()
            started = time.perf_counter()
            if student_variant == "enhanced":
                train_x, train_y, valid_x, valid_y = trajectory_validation_split(
                    jnp.asarray(observations), jnp.asarray(labels), np.asarray(dataset.task_ids),
                    np.asarray(dataset.episode_ids), np.asarray(dataset.iterations),
                )
                student, training = train_enhanced_supervised(
                    student, train_x, train_y, valid_x, valid_y,
                    key=jax.random.PRNGKey(training_seed * 1_000 + iteration), config=EnhancedTrainConfig(),
                )
            else:
                student, training = train_supervised(
                    student, jnp.asarray(observations), jnp.asarray(labels),
                    key=jax.random.PRNGKey(training_seed * 1_000 + iteration), config=PILOT_TRAIN,
                )
            evaluation, episodes = evaluate_student(
                student, validation, physics=physics, controller_config=PILOT_CONFIG,
                seed=training_seed * 10_000 + 10_000 * method_index + iteration,
            )
            records.append({
                "iteration": iteration,
                "labels": dataset.size,
                "collection": collection,
                "training": training,
                "training_seconds": time.perf_counter() - started,
                "evaluation": evaluation,
                "label_variability_on_collected_states": variability,
            })
            # Trajectories are retained only at each final evaluation to keep pilot JSON manageable.
            if iteration == iterations:
                records[-1]["episodes"] = episodes
        dataset.save(output_dir / f"{method}_dataset.npz")
        methods[method] = records
    _plot_learning_curves(methods, output_dir / "learning_curves.png")
    result = {
        "pilot": {
            "train_tasks": [task.task_id for task in train_tasks],
            "validation_tasks": [task.task_id for task in validation],
            "held_out_test_tasks_accessed": False,
            "bootstrap_labels_requested": bootstrap_labels,
            "iteration_labels_requested": iteration_labels,
            "iterations": iterations,
            "mppi": asdict(PILOT_CONFIG),
            "student": asdict(PILOT_TRAIN),
            "student_variant": student_variant,
            "plato_lambda_agree": lambda_agree,
            "agreement_normalization": "lambda/L * sum_{k=0}^{L-1} ||u_k - pi(o_hat_k)||^2",
        },
        "methods": methods,
    }
    (output_dir / "pilot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, default=Path("manifests/train.json"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("manifests/validation.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/bc_dagger_pilot"))
    parser.add_argument("--bc-labels", type=int, default=None)
    parser.add_argument("--dagger-labels", type=int, default=None)
    parser.add_argument("--plato-pilot", action="store_true")
    parser.add_argument("--bootstrap-labels", type=int, default=400)
    parser.add_argument("--iteration-labels", type=int, default=400)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--lambda-agree", type=float, default=PLATO_LAMBDA)
    args = parser.parse_args()
    if sum(value is not None for value in (args.bc_labels, args.dagger_labels)) + int(args.plato_pilot) > 1:
        parser.error("choose one pilot method")
    if args.plato_pilot:
        result = run_plato_pilot(
            args.train_manifest, args.validation_manifest, args.output_dir,
            bootstrap_labels=args.bootstrap_labels, iteration_labels=args.iteration_labels,
            iterations=args.iterations, lambda_agree=args.lambda_agree,
        )
        for method, records in result["methods"].items():
            print(method, records[-1]["labels"], records[-1]["evaluation"])
    elif args.bc_labels is None and args.dagger_labels is None:
        result = run_pilot(args.train_manifest, args.validation_manifest, args.output_dir)
        for method, records in result["methods"].items():
            final = records[-1]
            print(method, final["labels"], final["evaluation"])
    elif args.bc_labels is not None:
        result = run_bc_budget(
            args.train_manifest, args.validation_manifest, args.output_dir, requested_labels=args.bc_labels
        )
        print(json.dumps(result["evaluation"], indent=2))
    else:
        result = run_dagger_budget(
            args.train_manifest, args.validation_manifest, args.output_dir, requested_labels=args.dagger_labels
        )
        print(json.dumps(result["evaluation"], indent=2))


if __name__ == "__main__":
    main()
