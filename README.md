# SemantiMill

SemantiMill is an open-source research project exploring repeatable semantic manipulation experiments in a low-cost physical research cell, starting with the SO-101 robotic arm.

## Status

This project is an offline and simulation prototype. It includes a deterministic instruction grammar, a geometric scorer, an optional SO-101 MuJoCo scene, a scripted contact-based baseline, and a Gymnasium interface with an optional PPO trainer. It does not connect to a physical robot or use camera observations. No learned sorting success, physical manipulation, open-ended language understanding, or self-resetting operation has been established.

## Research direction

V1 establishes a portable task and scoring workflow around a RobotEd SO-101 shape-sorting board. It starts with one color/shape placement per episode and a human-reset scene. Environment-driven randomization and reduced reset labor remain later research questions, not capabilities already achieved.

Existing work already covers autonomous policy evaluation, robot-mediated free-object reset, SO-101 benchmarking, automated scene switching, and broad robot-research loops. V1 makes no novelty claim. See [methodology and related work](docs/methodology.md).

## What is implemented

- A small Python model for planar object positions, rectangular zones, placement tasks, and immutable scene snapshots.
- A deterministic evaluator that checks whether an identified object's supplied ground-truth position falls inside a target zone.
- A bounded parser for teal/orange circle, square, and triangle placement instructions.
- A shape-sorting evaluator that checks target placement and whether non-target objects stayed within an explicit displacement tolerance.
- A read-only doctor command that reports Python/OS, optional LeRobot/Feetech versions, visible serial-port candidates, and requested local calibration-file presence.
- An optional MuJoCo MJCF inspector and in-memory camera-mount composer. It replaces the stock fixed-jaw/wrist-roll mesh with the integrated 32 × 32 mm wrist-camera mount used by RobotEd's accessory, removes Menagerie's separate camera assembly, and adds a generic module placeholder; camera calibration remains unimplemented.
- An optional procedural MuJoCo shape-board scene and scripted contact baseline, scored by the same core evaluator. Six six-piece fixtures cover circle, square, and triangle targets in teal and orange; each passed 10/10 seeds with up to 1 mm reset jitter. This is simulation evidence for those sparse fixtures only, not a learned-policy, physical-compatibility, or sim-to-real result.
- An optional Gymnasium environment with seeded resets, bounded Cartesian tool actions, an IK-to-actuator bridge, privileged simulator-state observations, and scorer-based episode results. A 256-step Stable-Baselines3 PPO integration smoke test completed, but it scored 0/6 and is not a performance benchmark; no learned policy has demonstrated sorting. See [simulation setup and limits](docs/simulation.md).
- Explicit `success`, `failure`, and `invalid` outcomes so missing scoring inputs are not counted as policy failures.
- Synthetic offline examples and a JSON command-line evaluator.

The shape evaluator uses caller-supplied object identities and positions as ground truth. Its instruction parser only accepts the documented small grammar; it is not a general language model. The evaluator/parser do not perform perception or physical manipulation. The simulation policy receives privileged object poses and labels, not camera images.

## Quickstart

Requires Python 3.12 or newer. From the repository root:

```console
python -m unittest discover -s tests -v
python -m semantimill.demo
python -m semantimill.shape_evaluate examples/shape_sorting_trial.json
python -m semantimill.doctor
```

The offline examples use synthetic inputs and no hardware, camera, network service, or GPU. To run the optional simulator, install the pinned simulation dependencies and provide an external SO-101 Menagerie scene path; see [the simulation guide](docs/simulation.md). See also [the V1 task contract](docs/shapes-v1.md), [development instructions](DEVELOPMENT.md), and [architecture](docs/architecture.md).

## Research and safety

- [Methodology and related work](docs/methodology.md)
- [Project roadmap and SO-ARM101 portability plan](docs/roadmap.md)
- [MuJoCo simulation plan and current evidence](docs/simulation.md)
- [Current benchmark status](docs/benchmarks.md)
- [Current limitations](docs/limitations.md)
- [Safety boundaries](docs/safety.md)

No hardware integration or physical trial is currently available. Do not infer that future hardware use is safe from the offline evaluator or synthetic example.

## Project lead and context

SemantiMill was initiated by [Samuel Hills](https://samuelhills.ch/). RobotEd is the practical robotics context for the project; see [RobotEd](https://roboted.ch/). The repository does not claim that RobotEd or any other organization is the legal publisher or owner of SemantiMill.

## Project records

- [Project history](HISTORY.md)
- [Development guide](DEVELOPMENT.md)

## License

The repository's own code is Apache-2.0. The wrist-mount STL under `assets/third_party/` retains its upstream Apache-2.0 notice and provenance; other third-party projects and hardware designs retain their own terms.
