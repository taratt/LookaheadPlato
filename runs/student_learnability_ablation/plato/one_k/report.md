# Student Learnability Ablation

Validation-only results on the frozen 30-task manifest.

## Aggregate success

| Method | Labels | Enhanced baseline | Larger MLP | Huber | Observation history |
|---|---:|---:|---:|---:|---:|
| lookahead_l5 | 1,000 | 2.2% | 5.6% | 0.0% | 4.4% |
| plato_l1 | 1,000 | 3.3% | 7.8% | 0.0% | 8.9% |

## Per-variant metrics

- `lookahead_l5/1000/enhanced_baseline`: success 2.2% (std 3.8%), validation action L2 0.6679, p95 inference 0.515 ms, parameters 28,098.
- `lookahead_l5/1000/huber_delta_0_2`: success 0.0% (std 0.0%), validation action L2 0.6625, p95 inference 0.543 ms, parameters 28,098.
- `lookahead_l5/1000/larger_mlp`: success 5.6% (std 1.9%), validation action L2 0.6628, p95 inference 0.537 ms, parameters 105,346.
- `lookahead_l5/1000/observation_history`: success 4.4% (std 7.7%), validation action L2 0.6741, p95 inference 0.940 ms, parameters 40,386.
- `plato_l1/1000/enhanced_baseline`: success 3.3% (std 5.8%), validation action L2 0.6959, p95 inference 0.606 ms, parameters 28,098.
- `plato_l1/1000/huber_delta_0_2`: success 0.0% (std 0.0%), validation action L2 0.6967, p95 inference 0.572 ms, parameters 28,098.
- `plato_l1/1000/larger_mlp`: success 7.8% (std 8.4%), validation action L2 0.6978, p95 inference 0.586 ms, parameters 105,346.
- `plato_l1/1000/observation_history`: success 8.9% (std 10.2%), validation action L2 0.6988, p95 inference 0.969 ms, parameters 40,386.

## Measured conclusions

- Larger MLP: success change versus control across the four method/budget conditions = +3.3 pp, +4.4 pp.
- Huber: success change versus control across the four method/budget conditions = -2.2 pp, -3.3 pp.
- Observation history: success change versus control across the four method/budget conditions = +2.2 pp, +5.6 pp.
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
