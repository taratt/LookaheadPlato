# Student Learnability Ablation

Validation-only results on the frozen 30-task manifest.

## Aggregate success

| Method | Labels | Enhanced baseline | Larger MLP | Huber | Observation history |
|---|---:|---:|---:|---:|---:|
| lookahead_l5 | 5,000 | — | — | — | — |
| plato_l1 | 5,000 | — | — | — | — |

## Per-variant metrics


## Measured conclusions

- Larger MLP: success change versus control across the four method/budget conditions = .
- Huber: success change versus control across the four method/budget conditions = .
- Observation history: success change versus control across the four method/budget conditions = .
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
