# SemantiMill

SemantiMill is an open-source research project exploring repeatable semantic manipulation experiments in a low-cost physical research cell, starting with the SO-101 robotic arm.

## Status

This project is an offline and simulation prototype. Its current code identifies and moves known RobotEd Shapes Training Kit pieces with a RobotEd Waveshare SO-ARM101 Full Kit; the planned direction is language-conditioned pick-and-place trained in simulation, described below. The current code includes a deterministic instruction grammar and scorer, saved-image shape detection, an eight-stage grasp planner, and a MuJoCo runner for saved plans. The tuned synthetic image-to-plan-to-MuJoCo trial scored 10/10 over 1 mm object jitter, finished upright, and reported no robot contact with the board, neighboring pieces, or itself. This result applies to one generic synthetic fixture and is not physical evidence. No calibrated physical-camera pipeline or real-arm control is implemented.

## Research direction

The planned direction is language-conditioned pick-and-place: a bounded instruction such as "Put the blue square into the cup" is parsed, the referent and destination are found in the camera image, the object is grasped and placed, and an independent scorer checks the result. The system would be trained and tuned in simulation on randomised scenes, then tested on the SO-ARM101 in supervised stages. No part of this has been validated on hardware. See [the language-conditioned manipulation plan](docs/language-conditioned-manipulation.md) and [the roadmap](docs/roadmap.md).

<p align="center">
  <img src="docs/images/cup-task/grasp-two-cups-seed20.png" alt="Simulated SO-101 grasping a blue square next to two cups, with the wrist-camera inset" width="720" />
</p>

<p align="center">
  <img src="docs/images/cup-task/success-two-cups-seed20.png" alt="Same episode after a successful place" width="360" />
  <img src="docs/images/cup-task/refusal-ambiguous-seed24.png" alt="Correct refusal when two teal circles match the instruction" width="360" />
</p>

Simulation only: the [highlight reel](docs/images/cup-task/highlights.mp4) and [more stills](docs/images/cup-task/) are MuJoCo renders with camera perception, not physical-arm evidence.

Parts of the current code are reusable for this direction: the task model and scorer, the known-colour OpenCV detector, the eight-stage planner and the MuJoCo runner. In simulation, the planner works for one fixed-layout case (the teal triangle, 10/10 seeds) and fails for the other five shape and colour cases tested on 2026-12-12. Physical camera calibration, kit measurements, arm-specific calibration, LeRobot actuation and hardware acceptance remain outstanding.

Existing work already covers autonomous policy evaluation, robot-mediated free-object reset, SO-101 benchmarking, automated scene switching, and broad robot-research loops. V1 makes no novelty claim. See [methodology and related work](docs/methodology.md).

## What is implemented

- A small Python model for planar object positions, rectangular zones, placement tasks, and immutable scene snapshots.
- A deterministic evaluator that checks whether an identified object's supplied ground-truth position falls inside a target zone.
- A bounded parser for teal/orange circle, square, and triangle placement instructions.
- An optional OpenCV vision path for saved RGB images: HSV color segmentation, known-shape classification, complete-inventory checks, planar image-to-board calibration, unique-target resolution, and fail-closed dry-run planning. See [the V2 guide](docs/v2-camera-guided-pick-place.md).
- A saved-frame inspection command that writes an annotated image and lists detected pieces or rejection reasons; it creates no grasp plan and accesses no camera or robot.
- A read-only SO-101 setup preflight and an optional LeRobot follower session that exposes joint readings only. The explicit connection call acknowledges LeRobot's motor-configuration writes; the session never sends actions.
- An optional MuJoCo SO-101 IK dry run that maps saved contact waypoints into candidate LeRobot joint targets using an explicitly supplied, local calibration file. It checks model reachability and local command ranges.
- An optional MuJoCo plan runner that consumes the saved eight-waypoint image plan, drives the external SO-101 model through its position servos, and reports placement score and geometry contacts. It uses synthetic board/calibration data and does not connect to a physical camera or arm.
- A pure joint-space trajectory validator that checks measured per-installation limits and subdivides supplied joint targets into bounded steps.
- A saved-image homography calibration command that writes a separately named local profile from measured landmarks, checks reprojection error, and performs no camera or robot I/O.
- A one-frame UVC capture command that requires an explicit camera device index and never opens robot ports.
- A repeatable synthetic image sensitivity example covering brightness, saturation, hue, blur, and noise changes; its results are software-only and do not model the RobotEd wrist camera.
- A local JSON profile schema for measured camera, board, kit, robot transform, and workspace values. The included profile is synthetic-only and must not be used to command hardware.
- A shape-sorting evaluator that checks target placement and whether non-target objects stayed within an explicit displacement tolerance.
- A read-only doctor command that reports Python/OS, optional LeRobot/Feetech versions, visible serial-port candidates, and requested local calibration-file presence.
- An optional MuJoCo MJCF inspector and in-memory camera-mount composer. It replaces the stock fixed-jaw/wrist-roll mesh with the integrated 32 × 32 mm wrist-camera mount used by RobotEd's accessory, removes Menagerie's separate camera assembly, and adds a generic module placeholder; camera calibration remains unimplemented.
- An optional procedural MuJoCo shape-board scene and scripted contact baseline, scored by the same core evaluator. Six six-piece fixtures cover circle, square, and triangle targets in teal and orange; each passed 10/10 seeds with up to 1 mm reset jitter. A separate rendered-RGB integration passed six of six targets at one seed; detected camera coordinates drove the contact controller, with maximum simulated localization error 1.493 mm. These are generic synthetic simulation results, not RobotEd kit, physical-camera, or sim-to-real evidence.
- An optional Gymnasium environment with seeded resets, bounded Cartesian tool actions, an IK-to-actuator bridge, privileged simulator-state observations, and scorer-based episode results. A 256-step Stable-Baselines3 PPO integration smoke test completed, but it scored 0/6 and is not a performance benchmark; no learned policy has demonstrated sorting. See [simulation setup and limits](docs/simulation.md).
- A simulated cup task for the language-conditioned direction: "Put the [colour] [shape] into the cup" with randomised scenes (1 to 6 pieces, 1 or 2 cups, table, lighting, camera and arm-calibration variation) and fixed development, validation and held-out splits. A palette detector (no learned model) finds pieces and cups in the overhead render, a fixed rule chooses the piece and the cup or refuses, a geometric planner and a closed-loop simulated arm (wrist-camera corrections, contact-detecting descent) do the pick and place, and a scorer checks the result from simulator truth. On 100 validation episodes, not used for tuning, 51 of the 69 that should be acted on succeeded (Wilson 95 % interval 0.62 to 0.83); every instruction naming two or more matching pieces was refused. This is below the proposed gates, and held-out episodes have not been run. `python -m semantimill.sim_watch` shows an episode in a MuJoCo window or records it as a video; see [the simulation guide](docs/simulation.md#watch-a-cup-task-episode).
- Explicit `success`, `failure`, and `invalid` outcomes so missing scoring inputs are not counted as policy failures.
- Synthetic offline examples and a JSON command-line evaluator.

The shape evaluator uses caller-supplied object identities and positions as ground truth. The saved-image detector covers only a configured known inventory and requires local camera/board calibration. The MuJoCo plan runner checks upright placement and contacts for this generic model; its collision-free result does not establish a collision-free route on RobotEd hardware. There is no continuous calibrated camera pipeline, live-pose hardware trajectory, or physical actuation adapter. The instruction parser only accepts the documented small grammar; it is not a general language model. The Gymnasium policy receives privileged simulator poses and labels, not camera images.

## Quickstart

Requires Python 3.12 or newer. From the repository root:

```console
python -m pip install -e .
python -m unittest discover -s tests -v
python -m semantimill.demo
python -m semantimill.shape_evaluate examples/shape_sorting_trial.json
python -m semantimill.doctor
```

The base install has no third-party runtime dependencies. From a clone, install only the features you need with `python -m pip install -e ".[vision]"`, `python -m pip install -e ".[simulation]"`, `python -m pip install -e ".[training]"`, or `python -m pip install -e ".[hardware]"`. The matching `requirements-*.txt` files install the same pinned extras. The offline examples use synthetic inputs and no hardware, camera, network service, or GPU. To run the optional simulator, provide an external SO-101 Menagerie scene path; see [the simulation guide](docs/simulation.md). See also [the V1 task contract](docs/shapes-v1.md), [development instructions](DEVELOPMENT.md), and [architecture](docs/architecture.md).

## Research and safety

- [Methodology and related work](docs/methodology.md)
- [Project roadmap and SO-ARM101 portability plan](docs/roadmap.md)
- [Language-conditioned manipulation plan (proposed)](docs/language-conditioned-manipulation.md)
- [V2 known-shape perception and pick-and-place](docs/v2-camera-guided-pick-place.md)
- [MuJoCo simulation plan and current evidence](docs/simulation.md)
- [Current benchmark status](docs/benchmarks.md)
- [Current limitations](docs/limitations.md)
- [Safety boundaries](docs/safety.md)

Physical camera integration, a supervised LeRobot/Feetech motion executor, and physical trials are not implemented. Do not infer real-world recognition, grasp success, or safety from the offline detector or MuJoCo experiments.

## Project lead and context

SemantiMill was initiated by [Samuel Hills](https://samuelhills.ch/). RobotEd is the practical robotics context for the project; see [RobotEd](https://roboted.ch/). The repository does not claim that RobotEd or any other organization is the legal publisher or owner of SemantiMill.

## Project records

- [Project history](HISTORY.md)
- [Development guide](DEVELOPMENT.md)

## License

The repository's own code is Apache-2.0. The wrist-mount STL under `semantimill/assets/third_party/` retains its upstream Apache-2.0 notice and provenance; other third-party projects and hardware designs retain their own terms.
