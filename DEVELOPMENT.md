# Development

## Current software

The repository contains a dependency-free Python task/scoring package and optional MuJoCo tools for scene composition, a scripted contact baseline, a Gymnasium environment, and a Stable-Baselines3 PPO training/evaluation entry point. It has no physical robot driver, camera perception, dataset recorder, or physical-cell controller. The training policy receives privileged simulator state; no learned sorting success has been established.

## Requirements and local commands

- Python 3.12 or newer
- No third-party Python dependencies for the offline core
- Optional simulator dependencies are pinned in `requirements-simulation.txt`
- Optional Gymnasium/PPO dependencies are pinned in `requirements-training.txt`

Run from the repository root:

```console
python -m unittest discover -s tests -v
python -m semantimill.demo
python -m semantimill.shape_evaluate examples/shape_sorting_trial.json
python -m semantimill.doctor --leader-id YOUR_LEADER_ID --follower-id YOUR_FOLLOWER_ID
```

The dependency-free suite covers the original placement scorer and the V1 shape instruction/scorer contract. The read-only doctor and optional simulator are checked separately. The optional MuJoCo baseline was exercised with MuJoCo 4.1.0 and the external SO-101 Menagerie scene; six generic shape/color fixtures passed 10 seeds each. The Gymnasium environment passed its API checker, and a 256-step PPO integration smoke run scored 0/6, not a policy benchmark; see [benchmark status](docs/benchmarks.md). The package has been exercised on Windows 11; other platforms have not been verified. The SemantiMill SO-101 hardware path is not implemented or tested.

## Layout

```text
semantimill/             Offline task parsing, geometry, and evaluation primitives
tests/                   Deterministic unit tests
docs/                    Architecture, methodology, benchmark and safety notes
examples/                Synthetic JSON trial inputs
```

## SO-ARM101 setup direction

The current supported behavior is still offline only. The planned arm is RobotEd's Waveshare SO-ARM101 full kit, based on the upstream SO-ARM100/SO-ARM101 design. A future hardware install should be optional and use a documented LeRobot version and its Feetech support; the offline package must remain installable without that stack.

The portability target is a clean clone on another computer, with no references to the RobotEd source checkout or machine-specific paths. The read-only `doctor` command reports software, visible serial-port candidates, and requested local calibration-file presence. It does not open ports or configure motor EEPROM, calibrate, enable torque, or move the arm. Motor setup/calibration and physical commands need distinct explicit steps. Store ports and arm calibration outside Git, in local user configuration. See the [roadmap](docs/roadmap.md) and [architecture](docs/architecture.md) for acceptance conditions.

The upstream LeRobot 0.7.1 Feetech workflow has been used to configure and hand-calibrate a RobotEd Waveshare SO-101 leader/follower pair on Windows 11. That is a one-host historical setup result; this repository still has no hardware adapter or in-package connection command, and the arms are currently unavailable. Do not claim SemantiMill hardware support until its own clean-clone and supervised connection path has been checked.

`semantimill.evaluation` accepts task metadata and an explicit scene snapshot. It does not read camera data or invoke a policy. The caller must keep any future ground-truth source outside the policy's writable scope; this repository does not yet enforce that isolation.

## Validation and experiments

The unit tests cover the original geometric placement evaluator and the shape-sorting parser/scorer, including success, failure, and invalid evidence. The example inputs are synthetic task fixtures. Separate MuJoCo experiments passed 10/10 scripted episodes for each of the six shape/color target fixtures on sparse layouts. The short PPO integration smoke run did not demonstrate learning. These are not physical robot experiments or evidence of semantic perception. Record actual commands and outcomes when validation is performed; do not label unavailable hardware checks as passed.

Before a future physical test, the hardware, calibration, workspace, independent stop, controller limits, supervision level, and run budget must be reviewed and approved. No physical-control command is currently available in this package.

## Contribution and release workflow

Keep changes scoped to a completed objective, run relevant offline checks, inspect the full diff, and update the related documentation. Preserve the existing Apache-2.0 license and required third-party notices. Do not add hardware credentials, calibration files, raw personal media, local experiment logs, or private project records to Git. Public pushes and releases require an authorized scope and a final privacy, attribution, and evidence review.
