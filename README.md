# Lookahead PLATO

This repository implements Lookahead PLATO, an adaptive MPPI teaching method for learning sensor-based rotor-level control of an underactuated planar quadrotor. Unlike present-step PLATO, it penalizes teacher–student disagreement along predicted future observations of each candidate MPC plan, while a separate unadapted MPPI controller supplies expert labels.

The benchmark includes reproducible task generation, BC, DAgger, PLATO-1, Lookahead-5, student learnability ablations, and frozen held-out evaluations. In the matched 10k-label experiment, Lookahead-5 achieved the highest mean held-out success (43.3%) versus PLATO-1 (39.3%) and no agreement (23.3%); a Huber-loss DAgger ablation reached 80.7% on the held-out set.
