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

## Rendered-image perception and contact control

The V2 integration test rendered each of the six known shape/color targets from a synthetic fixed overhead MuJoCo camera, localized the target through the OpenCV detector, sent the detected XY to the scripted contact controller, and scored the final MuJoCo state. All six cases succeeded at seed 0; maximum target localization error was 1.493 mm. This is a single-seed integration check on generic procedural shapes. It does not use the RobotEd wrist camera or measured kit geometry and is not physical performance evidence. See [the V2 guide](v2-camera-guided-pick-place.md).

## Synthetic image sensitivity check

`python examples/experiment_synthetic_v2_vision_robustness.py` applies 18 deterministic pixel-domain changes to the same clean synthetic six-shape image and runs the configured detector. It accepted the full inventory in 17/18 scenarios. The rejected case was the orange triangle under Gaussian blur with sigma 3 pixels; the detector reported an unclassifiable colored region and refused a complete-scene plan. Accepted cases covered the defined uniform value scales (0.65–1.4), saturation scales (0.5–1.0), hue shifts (±4 and ±8 OpenCV units), blur sigma up to 2 pixels, and seeded Gaussian noise sigma up to 15 intensity levels.

This experiment demonstrates deterministic software behavior on one ideal raster and one illustrative color profile. It does not model camera optics, shadows, glare, color casts, physical piece finishes, wrist-camera occlusion, or real lighting, and it is not evidence of physical camera robustness. Use it as a repeatable software check only.

## Offline SO-101 IK mapping smoke check

The optional `semantimill.so101_kinematics` path solved the eight ordered contact stages of one synthetic triangle pick/place plan against the external SO-101 MuJoCo model. The test used an in-memory illustrative joint/gripper mapping and base-frame targets selected to lie over the generic simulator board. All eight targets met the solver's 4 mm position-residual limit; the maximum observed position residual was 1.04 mm. Tool-tilt residuals were reported but not used as a pass gate; the maximum was 0.069 in the solver's axis-component metric.

This checks plan parsing, model IK, local command mapping, and configured joint-range rejection. It did not simulate the plan as a continuous path, include the board or pieces in the IK model, check collisions, use live joint readings, or compare commands with either physical arm. The illustrative calibration is not a physical mapping. This is a kinematics smoke check, not a manipulation success result.

An additional CLI smoke ran a temporary generated synthetic RGB frame through `v2_plan`, then through the saved-plan IK CLI with a temporary illustrative camera/robot profile and kinematics map. It produced eight candidate targets with a maximum position residual of 0.742 mm. Maximum tool-tilt residual was 0.09276, which remains a diagnostic without a validated acceptance threshold. All temporary image/profile/plan files were removed with the test directory.

## Saved-image plan execution

A synthetic six-piece RGB frame was passed through the OpenCV detector and V2 planner to produce a saved eight-waypoint plan. That same plan was run with MuJoCo 4.1.0, the external SO-101 Menagerie scene with the integrated wrist-mount visual, and the generic sparse trial fixture. Seeds 0 through 9 applied up to 1 mm independent x/y jitter to the simulated object reset while keeping the saved image plan fixed. With a synthetic triangle grasp-yaw offset, shape-specific simulated gripper target, and model-tuned approach/release clearances, all 10 episodes passed the geometric scorer and the 15-degree upright check. No non-target object exceeded the 1 mm displacement tolerance.

Across all 10 episodes, contact diagnostics reported zero robot-to-neighbor, robot-to-board, and robot self-contact observations. The target was upright at final settle. This establishes a collision-free result only for this generic synthetic model. The scorer still uses object centers for pocket membership and does not measure full-footprint containment or recessed-pocket fit. The run used one synthetic camera/profile, one target, one task fixture, one saved image, and 10 small-jitter seeds. It is not a perception-robustness estimate or evidence about the RobotEd camera, actual kit, or real arm. The simulator gripper settings and 2 mm source-descent/24 mm place-release offsets are not hardware calibration. Reproduce it using the [simulation guide](simulation.md#saved-image-plan-execution).

## Six-target saved-plan check

Date: 2026-12-12. Each target used the synthetic RGB frame and profile from `examples/make_synthetic_v2_mujoco_trial.py`, its own saved plan from `semantimill.v2_plan`, and the matching sparse fixture. Each run used MuJoCo 4.1.0, the external SO-101 Menagerie scene, and seeds 0–9 with 1 mm jitter. A run counts as clean only if it passes the geometric scorer, finishes upright, and reports no robot-board, neighbor or self-contact.

| Target | Clean runs | Observed failures |
| --- | --- | --- |
| Teal triangle | 10/10 | — |
| Teal circle | 0/10 | Target outside pocket; robot-board contact on every seed |
| Orange circle | 0/10 | Target outside pocket; robot-board contact on every seed |
| Teal square | 0/10 | Target outside pocket and non-target displacement; one seed rejected as unreachable (4.9 mm residual) |
| Orange square | 0/10 | Target outside pocket and non-target displacement; one seed rejected as unreachable (5.1 mm residual) |
| Orange triangle | 0/10 | Target outside pocket, non-target displacement and board contact |

Only the teal-triangle settings were tuned, using per-shape grasp-yaw, gripper-hold and clearance constants. The other targets used the generic defaults. The failures are the same on every seed, so they come from the plan and settings rather than from reset jitter. This is one synthetic fixture and does not support any claim about physical grasping or RobotEd pieces.

## Gymnasium and PPO integration checks

The environment passed Gymnasium's environment checker with all six fixtures. Repeated resets with the same seed returned identical observations; no-op steps remained within declared observation bounds. A 256-step PPO integration smoke run with Gymnasium 1.2.3, Stable-Baselines3 2.9.2, PyTorch 2.15.0 CPU, MuJoCo 4.1.0, and the Menagerie commit above completed and evaluated six episodes, scoring **0/6**. This short run checks that training and evaluation execute; it is not a learning benchmark. No learned policy has demonstrated sorting success.

Reproduce the scripted and PPO commands in the [simulation guide](simulation.md). PPO evaluation uses new seeds but the same fixture definitions; it does not test held-out layouts or object geometry. Menagerie and its revision are external and are not vendored.

## What this project does not benchmark

There are no physical SemantiMill trials. The parser and scorer have no reported real-world success rate. No reset reliability, camera accuracy, policy generalization, safety, or operator-time benchmark has been measured. No simulation result predicts physical performance.

The offline suite currently discovers 49 tests: 46 passed and three optional MuJoCo tests were skipped in the lightweight environment. Coverage includes geometric placement, shape sorting, synthetic vision, capture-device handling, homography/profile calibration, saved-frame inspection, target selection, dry-run planning, SO-101 preflight, joint bounds, and local kinematics mapping. The opt-in saved-plan integration now covers ten jitter seeds; the separate kinematics module tests cover all four model-mapping checks, including the eight-waypoint smoke check. The rendered-vision integration separately passed six synthetic cases at one seed. These checks do not cover physical camera or hardware behavior. See [methodology](methodology.md) and [limitations](limitations.md) for evidence boundaries.
