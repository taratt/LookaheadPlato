# Student Learnability Ablation

Validation-only results on the frozen 30-task manifest.

## Aggregate success

| Method | Labels | Enhanced baseline | Larger MLP | Huber | Observation history |
|---|---:|---:|---:|---:|---:|
| lookahead_l5 | 1,000 | 2.2% | 5.6% | 0.0% | 4.4% |
| lookahead_l5 | 5,000 | 25.6% | 30.0% | 3.3% | 32.2% |
| lookahead_l5 | 10,000 | 26.7% | 26.7% | 17.8% | 31.1% |
| plato_l1 | 1,000 | 3.3% | 7.8% | 0.0% | 8.9% |
| plato_l1 | 5,000 | 37.8% | 36.7% | 37.8% | 38.9% |
| plato_l1 | 10,000 | 26.7% | 31.1% | 0.0% | 28.9% |
