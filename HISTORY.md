# SemantiMill project history

SemantiMill explores affordable, repeatable semantic manipulation research in a physical environment. This history records implemented work and evidence; proposed hardware and future experiments are not milestones.


### 2026-12-13 - Cup-task screenshots and highlight reel in the docs

- Added MuJoCo stills and a compressed highlight video under `docs/images/cup-task/` (overhead view, grasps, successes, and a correct refusal), linked from the README and the simulation guide. Simulation only.

### 2026-12-13 - Fewer missed grasps in the simulated cup task

- Diagnosed the missed grasps on development seeds. Two causes were fixed in the wrist-camera correction: close to the table the gripper's shadow made the target too dark to detect, and a nearby cup rim could hide part of the target and bias its position. The wrist camera now accepts shaded target pixels, and a look in which the target appears smaller than in the previous, more distant look is not trusted.
- Results, 100 episodes per run, camera perception: development seeds 1 to 182 unchanged at 48/59; development seeds 183 to 347 from 40/56 to 43/56; validation, not used for tuning, from 49/69 to 51/69 (Wilson 95 % interval 0.625 to 0.828), with missed grasps down from 10 to 8.
- Still open: next to a cup, no top-down grasp may keep the gripper clear of the rim, and the wrist camera's oblique view leaves a position error of several millimetres in some poses.

### 2026-12-13 - Simulated cup task, end to end

- Added the offline pipeline for "Put the [colour] [shape] into the cup": instruction parser, attribute grounding with fail-closed refusals, a randomised scene sampler with fixed splits (scene-spec-3, split-2), a MuJoCo renderer with overhead and wrist cameras and ground-truth records, palette perception, a geometric pick-and-place planner, a closed-loop simulated executor, an evaluation harness with Wilson intervals, and a viewer and video recorder.
- Two-cup scenes use a fixed rule: the referent must fit; the roomiest cup wins, the nearest among similarly roomy cups wins, and choices within measurement error of the tie margins are refused.
- Results, 100 episodes per run, camera perception, success over episodes that should be acted on: development seeds used for tuning 48/59; fresh development seeds 40/56; validation 49/69 (Wilson 95 % interval 0.594 to 0.804). With simulator truth instead of perception, development 54/59. Missed grasps are the largest single cause of failure. These are simulation results; the gates have not been frozen and held-out episodes have not been run.
- A wrist-camera measurement of cup rim height was tried and dropped: its error was larger than that of the assumed height.
- No physical camera, kit, arm, or LeRobot action was used.

### 2026-12-12 - Direction change to language-conditioned sim-to-real, and a six-target simulation check

- Samuel set a new direction: a bounded instruction such as "Put the blue square into the cup" should be grounded in the camera image, executed by the arm, and learned and tuned in simulation before any supervised real-arm trials. The plan is recorded in [the language-conditioned manipulation plan](docs/language-conditioned-manipulation.md). It supersedes the earlier known-shape scope for future work; it is a proposal and nothing in it is implemented.
- Ran the saved-image plan through the MuJoCo planner for all six fixed-layout shape and colour fixtures, with 10 seeds each and 1 mm jitter. Only the teal triangle passed (10/10). The other five failed on every seed or on some seeds, with target-outside-pocket, non-target displacement, or board-contact results. The per-shape settings tuned for the teal triangle do not transfer to the other shapes. Details are in [the benchmark notes](docs/benchmarks.md#six-target-saved-plan-check).

### 2026-12-11 - Saved-image V2 plan execution in MuJoCo

- Added a simulator-only runner for all eight saved image-plan waypoints, placement scoring, stage traces, and model-contact diagnostics. Close/release stages hold the arm pose while commanding only the gripper.
- Added a reproducible sparse synthetic RGB/profile generator, `v2_plan --output`, and the `semantimill-mujoco-plan` command.
- The generated teal-triangle plan scored 10/10 across seeds 0 through 9 with up to 1 mm reset jitter and no scored non-target displacement. Each run recorded a gripper collision-proxy touch with the adjacent teal square; one run also recorded board contact. The simulated path is not collision-free, and the scorer does not check full object fit or orientation.
- The lightweight suite passed 48 discovered tests: 45 passed and three optional MuJoCo tests skipped. In the external MuJoCo environment, the saved-plan test passed and the SO-101 kinematics tests passed 4/4.
- All inputs and calibration were synthetic. No physical camera, kit, arm, or LeRobot action was used. No commit, push, release, or publication.

### 2026-12-11 - MuJoCo grasp and placement contact follow-up

- Added a per-shape grasp-yaw offset to the portable profile and applied a synthetic triangle grasp angle of 28 degrees for the sparse MuJoCo fixture. The simulated gripper now uses a wider open target and triangle hold target tuned to this model.
- Added a 2 mm source descent adjustment and 24 mm simulator-only place/release clearance. The test plan now passes seeds 0–9 with up to 1 mm object jitter, leaves the triangle upright, and reports zero robot-to-board, robot-to-neighbor, or robot self-contact observations.
- Added per-stage target orientation and tool-midpoint diagnostics. The saved-plan score now fails if the target finishes more than 15 degrees from upright; the earlier position-only score could report success for a tipped piece.
- The 10/10 result is limited to one synthetic image/profile, one generic scene, one object, and ten small-jitter seeds. It does not establish RobotEd kit fit, physical gripper calibration, camera accuracy, or hardware behavior.

### 2026-12-11 — SO-101 model-based IK dry run

- Added an optional command that consumes the saved V2 contact-waypoint plan, solves positions against the external SO-101 MuJoCo model, maps the model angles into candidate LeRobot targets using an explicitly selected local calibration file, and rejects targets outside the local command ranges.
- Kept the command offline: it does not read a live arm pose, build a timed or collision-checked path, access a camera or serial port, or send an action.
- The lightweight suite now runs 46 tests: 44 pass and two optional MuJoCo integrations skip. In the MuJoCo 4.1.0 environment, the four kinematics tests passed, including eight synthetic plan waypoints with maximum position residual 1.04 mm. Tool tilt is reported, not certified; maximum observed residual was 0.069.
- An end-to-end temporary synthetic RGB-to-plan-to-IK CLI smoke produced eight candidate targets with maximum position residual 0.742 mm; tool-tilt residual reached 0.09276 and remains unvalidated.
- The test mapping and board targets are illustrative only. No RobotEd camera/kit or physical SO-101 calibration, motion, or grasp was tested.

### 2026-12-11 — Portable V2 package and saved-frame diagnostics

- Added standard Python package metadata, pinned optional vision, MuJoCo, and training extras, and command-line entry points. The requirements files now refer to the same extras.
- Moved the licensed upstream wrist-mount asset inside the Python package and verified that the built wheel contains the mesh and its license. The MuJoCo camera composer now locates the asset relative to the installed package.
- Added `semantimill.v2_inspect` to render detected centers, labels, and rejection reasons over a saved frame. It performs no camera/robot I/O and does not create a motion plan.
- Verified a pure-Python wheel install in a fresh temporary virtual environment and exercised installed CLI entry points. The offline suite ran 35 tests: 34 passed, one optional MuJoCo integration skipped. The six-case rendered-vision integration result remains from the separate MuJoCo environment.
- The synthetic detector sensitivity sweep accepted 17/18 image-space variants; strong blur caused a safe rejection. These are software-only checks. No physical camera, RobotEd kit, or arm result is claimed.

## 2026 — Foundation

### 2026-12-10 — Offline placement-evaluation foundation

- Added a small Python model for placement tasks, planar object positions, rectangular zones, and scene snapshots.
- Added a deterministic evaluator that separates scored success/failure from invalid inputs, plus synthetic tests and an offline example.
- No robot, camera, language model, physical trial, or self-reset mechanism is implemented. The example is not an experimental result.
- Evidence: 14 unit tests pass on CPython 3.12.13 and 3.13.14; `pytest -q` passes on 3.13.14; the offline demo runs. No release or physical benchmark is claimed.

### 2026-12-10 — Hardware and portability roadmap

- Recorded SO-ARM100 as the upstream base reference and RobotEd's Waveshare SO-ARM101 full kit as the planned hardware target.
- Selected RobotEd's circle/square/triangle Shapes Training Kit concept as the first software task family; physical parts and fit remain unvalidated. The broader SO-101 Lab Pack objects are deferred.
- Documented a clean-clone architecture around optional LeRobot integration, read-only diagnostics, per-user calibration, and explicit hardware actions. No hardware integration was added.

### 2026-12-11 — Offline shape-sorting V1 slice

- Added a deterministic instruction grammar for teal/orange circle, square, and triangle tasks, plus a scorer for matching-pocket placement and protected non-target objects.
- Added circle, rectangle, and triangle pocket geometry, a JSON command-line evaluator, and a synthetic six-object trial example. Its coordinates and tolerance are demonstration-only; no RobotEd geometry was copied or asserted as measured.
- Added a read-only setup doctor for host software, serial-port candidates, and optional calibration-file checks. It does not open ports or change motor state.
- Documented the scope and limitations. No tests were run for this new path, and no robot, camera, model, reset mechanism, or physical trial was involved.

### 2026-12-11 — MuJoCo feasibility and architecture plan

- Loaded the external MuJoCo Menagerie SO-101 scene with the owner's separate MuJoCo interpreter and advanced one 5 ms step. This was a model smoke experiment only, not a SemantiMill task benchmark.
- Added an optional `python -m semantimill.mujoco_model` inspector for external MJCF files. It reports joints, actuator control ranges, camera metadata, and optionally advances in-memory state. Its `--roboted-wrist-camera` option replaces the stock fixed-jaw/wrist-roll mesh with the integrated mount STL used by RobotEd's wrist-camera accessory, removes Menagerie's separate camera body, and adds a 32 mm module placeholder.
- Documented a future task adapter around the dependency-free evaluator and a synthetic task scene. Linked the current LeRobot simulation interfaces and SO-101 tabletop example as references; neither implements the RobotEd Shapes Training Kit task.
- No manipulation task scene, policy or training loop was added. The external Menagerie checkout was not modified or copied into the repository; the standalone simulator and its original viewer were left unchanged.

### 2026-12-11 — Synthetic MuJoCo shape scene and state bridge

- Added `python -m semantimill.mujoco_shapes`, which composes an explicitly synthetic board, six circle/square/triangle free pieces, and matching pocket outlines around the external SO-101 MJCF. Seeded start jitter is deterministic; the RobotEd-compatible wrist-camera mount is optional.
- Added simulator-state conversion from named MuJoCo object bodies to the core task's millimeter-coordinate scene, plus a bridge to the existing scorer. The no-action status is diagnostic and explicitly ineligible as a policy result.
- Scene composition and a zero-step snapshot were manually exercised using the supplied MuJoCo 4.1.0 environment. No policy, contact-based manipulation, training loop, physical dimensions, hardware, or sim-to-real result is claimed.

### 2026-12-11 — Scripted MuJoCo shape-sorting baseline

- Added an optional deterministic contact-based SO-101 pick-and-place controller that uses simulator target state and sends the resulting initial/final scenes through the existing evaluator. Circle, square, and triangle tasks each have a portable sparse-reset example; the circle uses a separate close target.
- Updated the procedural board and pieces to a generic synthetic shape profile. The collision model uses a flat board plate; recesses and rounded board edges are not contact-modeled.
- Changed the example to a sparse six-piece simulation fixture with an empty cell adjacent to the teal triangle target. This avoids the neighbor collisions observed in a denser layout; it is not a measured physical reset pattern.
- The initial sparse baseline experiment covered three fixtures; the final generic-profile rerun below is the current public result. No learned policy, camera perception, physical hardware, or sim-to-real result is claimed.
- No unit tests were added or run. The public checkout remains local; no commit, push, or publication occurred.

### 2026-12-11 — Gymnasium training interface and complete sparse shape/color sweep

- Added three orange-target trial fixtures to complement the teal circle, square, and triangle cases. The scripted baseline passed seeds 0–9 on each of the six sparse fixtures: 60/60 simulation successes with ±1 mm per-axis start jitter.
- Added a Gymnasium environment with seeded reset sampling, normalized privileged-state observations, bounded Cartesian tool actions, an IK bridge to SO-101 position actuators, shaped simulation rewards, and independent scorer-based success. Added an optional Stable-Baselines3 PPO training/evaluation command.
- Gymnasium's environment checker passed with all six fixtures, repeated resets with the same seed returned identical observations, and a 256-step PPO integration smoke run across all fixtures completed with 0/6 scorer successes. This is an integration check, not a policy benchmark; no learned policy has demonstrated sorting.
- Verified with Gymnasium 1.2.3, Stable-Baselines3 2.9.2, PyTorch 2.15.0 CPU, MuJoCo 4.1.0, and MuJoCo Menagerie commit `526cc497b73413ecd990200b926be9357c6e6b26`. The model and simulator remain external dependencies.
- Cloned the committed branch into a clean local Git checkout and verified all 14 existing unit tests, the offline demo, read-only doctor, an orange-circle MuJoCo baseline, and the Gymnasium checker across all six fixtures.
- The policy sees ground-truth object poses and labels; this result is simulation-only and provides no camera, physical, or sim-to-real evidence. The board collision and piece contacts remain approximate. No new unit tests were added; the existing suite covers only the original placement evaluator.

### 2026-12-11 — Generic-profile rerun and portability review

- Replaced all task-board and piece dimensions in the public fixtures and simulator with a generic illustrative profile. The profile is not a product model and must be measured against physical parts before any fit or compatibility claim.
- Reran the scripted baseline on all six shape/color fixtures for seeds 0–9; each scored 10/10 (60/60 total) on the current sparse layouts.
- Added nine dependency-free tests for instruction parsing and shape scoring, including invalid-trial handling. All 23 unit tests, Gymnasium's checker, deterministic reset checks, declared observation bounds, offline examples, read-only doctor, and optional PPO integration smoke passed or completed. The PPO smoke completed 256 steps and scored 0/6; no learned sorting success is established.
- A fresh local Git clone passed the core checks on the same host. This does not establish portability on another PC or physical hardware support. No physical or camera-perception trial was run.
