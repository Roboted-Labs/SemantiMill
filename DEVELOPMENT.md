# Development

## Current software

The repository contains a dependency-free Python task/scoring package, an optional OpenCV known-shape detector and dry-run contact planner for saved images, and optional MuJoCo tools for scene composition, scripted contact control, a Gymnasium environment, and PPO training/evaluation. It has no live camera driver, physical robot executor, dataset recorder, or physical-cell controller. The PPO policy receives privileged simulator state; no learned sorting success or physical grasp has been established.

## Requirements and local commands

- Python 3.12 or newer
- No third-party Python dependencies for the offline core
- Optional simulator dependencies are pinned in `requirements-simulation.txt`
- Optional Gymnasium/PPO dependencies are pinned in `requirements-training.txt`
- Optional saved-image perception dependency is pinned in `requirements-vision.txt`
- Optional LeRobot/Feetech hardware dependency is pinned in `requirements-hardware.txt`

The repository is installable from a clone using `python -m pip install -e .`. The base package has no third-party runtime dependencies. Install optional features with `python -m pip install -e ".[vision]"`, `python -m pip install -e ".[simulation]"`, `python -m pip install -e ".[training]"`, or `python -m pip install -e ".[hardware]"`; the matching requirements files install those same pinned extras. The hardware extra enables a guarded follower connection/read-only session. The simulation extra enables the saved-waypoint IK dry run. Physical motion remains unimplemented.

Run from the repository root:

```console
python -m unittest discover -s tests -v
python -m semantimill.demo
python -m semantimill.shape_evaluate examples/shape_sorting_trial.json
python -m semantimill.doctor --leader-id YOUR_LEADER_ID --follower-id YOUR_FOLLOWER_ID
```

The offline suite covers placement and shape scoring, synthetic image detection, capture and calibration commands, target selection, dry-run planning, SO-101 readiness, joint-space bounds, and local kinematics mapping. A pure-Python wheel was installed in a fresh temporary virtual environment on this host; this is not second-PC acceptance. The rendered-vision test passed six synthetic targets at one seed. The tuned saved RGB-to-eight-waypoint MuJoCo plan passed 10/10 seeds with up to 1 mm reset jitter, upright placement, and no reported robot contact with the board, neighboring objects, or itself in the generic model. The ground-truth baseline passed six fixtures for 10 seeds each. The Gymnasium environment passed its checker, and a 256-step PPO smoke run scored 0/6. See [benchmark status](docs/benchmarks.md). No camera calibration or SO-101 motion path has been tested on hardware.

## Layout

```text
semantimill/             Offline task, vision, dry-run planning, and simulation modules
tests/                   Deterministic unit tests
docs/                    Architecture, methodology, benchmark and safety notes
examples/                Synthetic JSON trial inputs
```

## SO-ARM101 setup direction

The planned arm is RobotEd's Waveshare SO-ARM101 Full Kit, based on the upstream SO-ARM100/SO-ARM101 design. V2 targets the known circle, square, and triangle pieces in the RobotEd Shapes Training Kit, with the supported teal/orange variants. Saved-image detection and geometry-level grasp planning are implemented; physical calibration and actuation are not. A future hardware install should be optional and use a documented LeRobot version and its Feetech support; the offline package must remain installable without that stack.

The portability target is a clean clone on another computer, with no references to the RobotEd source checkout or machine-specific paths. The read-only `doctor` command reports software, visible serial-port candidates, and requested local calibration-file presence. It does not open ports or configure motor EEPROM, calibrate, enable torque, or move the arm. Motor setup/calibration and physical commands need distinct explicit steps. Store ports and arm calibration outside Git, in local user configuration. See the [roadmap](docs/roadmap.md) and [architecture](docs/architecture.md) for acceptance conditions.

The upstream LeRobot 0.7.1 Feetech workflow has been used to configure and hand-calibrate a RobotEd Waveshare SO-101 leader/follower pair on Windows 11. That is a one-host historical setup result. This repository's optional adapter targets the published LeRobot 0.7.0 package and has not been used with physical hardware; the arms are currently unavailable. Do not claim SemantiMill hardware support until its clean-clone and supervised connection/motion path has been checked.

`semantimill.evaluation` accepts task metadata and an explicit scene snapshot. The V2 image path reads a saved RGB image only; its CLI does not open a camera or invoke a robot. Its waypoints are jaw contact-center targets. `semantimill.so101_kinematics` maps them to candidate targets with a local calibration. `semantimill.mujoco_plan` simulates the waypoints against the external model and scores the final scene; neither module uses a live physical pose or sends actions. The caller must keep any future physical ground-truth source outside the policy's writable scope; this repository does not yet enforce that isolation.

## Validation and experiments

The tests cover geometric placement, shape sorting, synthetic known-shape vision, calibration/profile parsing, target resolution, workspace bounds, and optional rendered-vision integration. The saved-plan MuJoCo experiment separately passed 10/10 episodes at one synthetic target/profile with up to 1 mm object jitter, upright placement, and zero reported robot-to-board, robot-to-neighbor, or self contacts. The six-case rendered-vision check and scripted baselines are separate experiments. The PPO smoke run did not demonstrate learning. No physical robot or camera experiment has been run.

Before a future physical test, the hardware, calibration, workspace, independent stop, controller limits, supervision level, and run budget must be reviewed and approved. No physical-control command is currently available in this package.

## Contribution and release workflow

Keep changes scoped to a completed objective, run relevant offline checks, inspect the full diff, and update the related documentation. Preserve the existing Apache-2.0 license and required third-party notices. Do not add hardware credentials, calibration files, raw personal media, local experiment logs, or private project records to Git. Public pushes and releases require an authorized scope and a final privacy, attribution, and evidence review.
