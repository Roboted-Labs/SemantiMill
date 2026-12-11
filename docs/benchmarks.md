# Benchmark status

## Scripted MuJoCo baseline

The contact baseline was run with MuJoCo 4.1.0, Python 3.12.13, and the external MuJoCo Menagerie SO-101 scene at commit [`526cc497b73413ecd990200b926be9357c6e6b26`](https://github.com/google-deepmind/mujoco_menagerie/commit/526cc497b73413ecd990200b926be9357c6e6b26). The same independent shape scorer evaluated every episode. The board and pieces are generic synthetic fixtures, not a RobotEd kit model.

| Target | Fixture | Gripper close target | Seeds | Result |
| --- | --- | ---: | ---: | ---: |
| Teal triangle | `shape_sorting_trial.json` | 0 rad | 0–9 | 10/10 successes |
| Teal circle | `shape_sorting_circle_trial.json` | 0.05 rad | 0–9 | 10/10 successes |
| Teal square | `shape_sorting_square_trial.json` | 0 rad | 0–9 | 10/10 successes |
| Orange triangle | `shape_sorting_orange_triangle_trial.json` | 0 rad | 0–9 | 10/10 successes |
| Orange circle | `shape_sorting_orange_circle_trial.json` | 0.05 rad | 0–9 | 10/10 successes |
| Orange square | `shape_sorting_orange_square_trial.json` | 0 rad | 0–9 | 10/10 successes |

All six fixtures contain six pieces, leave the selected target's adjacent start cell empty, use up to ±1 mm independent x/y reset jitter, wrist roll 0 rad, and 110 mm transport clearance. All 60 episodes placed the target center inside its matching pocket and kept the five non-target centers within the 1 mm preservation tolerance. The circle uses a 0.05 rad close target; square and triangle use 0 rad.

This result applies only to these procedural scenes, scripted controller, sparse fixtures, and pinned simulator/model versions. A denser reset arrangement disturbed neighboring pieces during earlier experiments. The board is a flat collision plate and the shapes omit printed chamfers. This is not a learned-policy, camera-perception, physical, or sim-to-real result. The scorer checks object centers rather than full-footprint fit.

## Gymnasium and PPO integration checks

The environment passed Gymnasium's environment checker with all six fixtures. Repeated resets with the same seed returned identical observations; no-op steps remained within declared observation bounds. A 256-step PPO integration smoke run with Gymnasium 1.2.3, Stable-Baselines3 2.9.2, PyTorch 2.15.0 CPU, MuJoCo 4.1.0, and the Menagerie commit above completed and evaluated six episodes, scoring **0/6**. This short run checks that training and evaluation execute; it is not a learning benchmark. No learned policy has demonstrated sorting success.

Reproduce the scripted and PPO commands in the [simulation guide](simulation.md). PPO evaluation uses new seeds but the same fixture definitions; it does not test held-out layouts or object geometry. Menagerie and its revision are external and are not vendored.

## What this project does not benchmark

There are no physical SemantiMill trials. The parser and scorer have no reported real-world success rate. No reset reliability, camera accuracy, policy generalization, safety, or operator-time benchmark has been measured. No simulation result predicts physical performance.

The 23 dependency-free software unit tests cover the original geometric placement evaluator and the shape-sorting parser/scorer, including success, failure, and invalid evidence. They do not cover the optional Gymnasium code; the separate simulator checks above exercise that path but are not an automated regression suite. See [methodology](methodology.md) and [limitations](limitations.md) for evidence boundaries.
