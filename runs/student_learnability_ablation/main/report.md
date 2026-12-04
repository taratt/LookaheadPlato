# Student Learnability Ablation

Validation-only results on the frozen 30-task manifest.

## Aggregate success

| Method | Labels | Enhanced baseline | Larger MLP | Huber | Observation history |
|---|---:|---:|---:|---:|---:|
| bc | 5,000 | 21.1% | 22.2% | 6.7% | 26.7% |
| bc | 10,000 | 35.6% | 43.3% | 28.9% | 41.1% |
| dagger | 5,000 | 47.8% | 14.4% | 21.1% | 40.0% |
| dagger | 10,000 | 33.3% | 41.1% | 77.8% | 51.1% |

## Per-variant metrics

- `bc/10000/enhanced_baseline`: success 35.6% (std 5.1%), validation action L2 0.6746, p95 inference 0.518 ms, parameters 28,098.
- `bc/10000/huber_delta_0_2`: success 28.9% (std 22.7%), validation action L2 0.6730, p95 inference 0.523 ms, parameters 28,098.
- `bc/10000/larger_mlp`: success 43.3% (std 3.3%), validation action L2 0.6729, p95 inference 0.539 ms, parameters 105,346.
- `bc/10000/observation_history`: success 41.1% (std 21.7%), validation action L2 0.6767, p95 inference 0.932 ms, parameters 40,386.
- `bc/5000/enhanced_baseline`: success 21.1% (std 18.4%), validation action L2 0.6788, p95 inference 0.541 ms, parameters 28,098.
- `bc/5000/huber_delta_0_2`: success 6.7% (std 8.8%), validation action L2 0.6798, p95 inference 0.521 ms, parameters 28,098.
- `bc/5000/larger_mlp`: success 22.2% (std 23.4%), validation action L2 0.6799, p95 inference 0.599 ms, parameters 105,346.
- `bc/5000/observation_history`: success 26.7% (std 14.5%), validation action L2 0.6844, p95 inference 0.906 ms, parameters 40,386.
- `dagger/10000/enhanced_baseline`: success 33.3% (std 12.0%), validation action L2 0.7311, p95 inference 0.516 ms, parameters 28,098.
- `dagger/10000/huber_delta_0_2`: success 77.8% (std 15.8%), validation action L2 0.7195, p95 inference 0.522 ms, parameters 28,098.
- `dagger/10000/larger_mlp`: success 41.1% (std 21.4%), validation action L2 0.7289, p95 inference 0.534 ms, parameters 105,346.
- `dagger/10000/observation_history`: success 51.1% (std 6.9%), validation action L2 0.7242, p95 inference 0.941 ms, parameters 40,386.
- `dagger/5000/enhanced_baseline`: success 47.8% (std 3.8%), validation action L2 0.7628, p95 inference 0.524 ms, parameters 28,098.
- `dagger/5000/huber_delta_0_2`: success 21.1% (std 33.7%), validation action L2 0.7393, p95 inference 0.522 ms, parameters 28,098.
- `dagger/5000/larger_mlp`: success 14.4% (std 16.4%), validation action L2 0.7644, p95 inference 0.551 ms, parameters 105,346.
- `dagger/5000/observation_history`: success 40.0% (std 20.3%), validation action L2 0.7534, p95 inference 0.960 ms, parameters 40,386.

## Measured conclusions

- Larger MLP: success change versus control across the four method/budget conditions = +1.1 pp, +7.8 pp, -33.3 pp, +7.8 pp.
- Huber: success change versus control across the four method/budget conditions = -14.4 pp, -6.7 pp, -26.7 pp, +44.4 pp.
- Observation history: success change versus control across the four method/budget conditions = +5.6 pp, +5.6 pp, -7.8 pp, +17.8 pp.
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
