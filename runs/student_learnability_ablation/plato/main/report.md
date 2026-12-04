# Student Learnability Ablation

Validation-only results on the frozen 30-task manifest.

## Aggregate success

| Method | Labels | Enhanced baseline | Larger MLP | Huber | Observation history |
|---|---:|---:|---:|---:|---:|
| lookahead_l5 | 5,000 | 25.6% | 30.0% | 3.3% | 32.2% |
| lookahead_l5 | 10,000 | 26.7% | 26.7% | 17.8% | 31.1% |
| plato_l1 | 5,000 | 37.8% | 36.7% | 37.8% | 38.9% |
| plato_l1 | 10,000 | 26.7% | 31.1% | 0.0% | 28.9% |

## Per-variant metrics

- `lookahead_l5/10000/enhanced_baseline`: success 26.7% (std 25.2%), validation action L2 0.7251, p95 inference 0.545 ms, parameters 28,098.
- `lookahead_l5/10000/huber_delta_0_2`: success 17.8% (std 28.0%), validation action L2 0.7241, p95 inference 0.509 ms, parameters 28,098.
- `lookahead_l5/10000/larger_mlp`: success 26.7% (std 20.0%), validation action L2 0.7263, p95 inference 0.544 ms, parameters 105,346.
- `lookahead_l5/10000/observation_history`: success 31.1% (std 27.1%), validation action L2 0.7248, p95 inference 0.994 ms, parameters 40,386.
- `lookahead_l5/5000/enhanced_baseline`: success 25.6% (std 16.8%), validation action L2 0.7311, p95 inference 0.533 ms, parameters 28,098.
- `lookahead_l5/5000/huber_delta_0_2`: success 3.3% (std 3.3%), validation action L2 0.7297, p95 inference 0.542 ms, parameters 28,098.
- `lookahead_l5/5000/larger_mlp`: success 30.0% (std 14.5%), validation action L2 0.7318, p95 inference 0.565 ms, parameters 105,346.
- `lookahead_l5/5000/observation_history`: success 32.2% (std 15.8%), validation action L2 0.7349, p95 inference 0.989 ms, parameters 40,386.
- `plato_l1/10000/enhanced_baseline`: success 26.7% (std 3.3%), validation action L2 0.7265, p95 inference 0.513 ms, parameters 28,098.
- `plato_l1/10000/huber_delta_0_2`: success 0.0% (std 0.0%), validation action L2 0.7253, p95 inference 0.529 ms, parameters 28,098.
- `plato_l1/10000/larger_mlp`: success 31.1% (std 21.7%), validation action L2 0.7252, p95 inference 0.553 ms, parameters 105,346.
- `plato_l1/10000/observation_history`: success 28.9% (std 25.0%), validation action L2 0.7259, p95 inference 0.963 ms, parameters 40,386.
- `plato_l1/5000/enhanced_baseline`: success 37.8% (std 34.2%), validation action L2 0.7359, p95 inference 0.576 ms, parameters 28,098.
- `plato_l1/5000/huber_delta_0_2`: success 37.8% (std 35.3%), validation action L2 0.7382, p95 inference 0.543 ms, parameters 28,098.
- `plato_l1/5000/larger_mlp`: success 36.7% (std 32.1%), validation action L2 0.7371, p95 inference 0.539 ms, parameters 105,346.
- `plato_l1/5000/observation_history`: success 38.9% (std 40.0%), validation action L2 0.7379, p95 inference 0.941 ms, parameters 40,386.

## Measured conclusions

- Larger MLP: success change versus control across the four method/budget conditions = +4.4 pp, +0.0 pp, -1.1 pp, +4.4 pp.
- Huber: success change versus control across the four method/budget conditions = -22.2 pp, -8.9 pp, +0.0 pp, -26.7 pp.
- Observation history: success change versus control across the four method/budget conditions = +6.7 pp, +4.4 pp, +1.1 pp, +2.2 pp.
- Capacity: improved BC at both budgets and DAgger at 10k, but strongly degraded DAgger at 5k; it is not a consistent closed-loop improvement.
- Huber: did not improve BC or 5k DAgger, but substantially improved 10k DAgger. This is evidence of a condition-specific robust-regression benefit, not proof that it resolves multimodal labels.
- Observation history: improved both BC conditions and 10k DAgger, but degraded 5k DAgger. Its larger input dimension also raises parameter count, so this is not a pure memory-only comparison.
- Supervised action L2 alone is not a reliable proxy for closed-loop success: variants with similar validation L2 have materially different success rates across seeds and datasets.
- The best observed success is Huber δ=0.2 on 10k DAgger. It should be the first configuration considered for offline retraining on saved PLATO/Lookahead data, subject to confirmation on those datasets.

## Reproduction

```bash
uv run pytest
uv run python -m lookahead_plato.learnability_ablation --output runs/student_learnability_ablation/main
```

Code changes: configurable SiLU policy capacity and parameter counting; Huber objective and comparable supervised metrics; causal saved-trajectory histories plus deployment buffers; expanded validation metrics; resumable ablation runner; JSON/CSV/Markdown reports and plots.
