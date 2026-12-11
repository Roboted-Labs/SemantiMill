# Architecture

## Current implementation

The offline implementation has two pure paths over explicit inputs:

```text
PlacementTask + SceneSnapshot -> PlacementEvaluation
instruction + initial/final shape scenes -> ShapeSortingTask -> ShapeSortingEvaluation
```

`PlacementTask` carries an instruction and object/zone identifiers. `SceneSnapshot` carries planar object positions and axis-aligned target zones. `evaluate_placement` checks only whether the identified object's point lies inside the named zone. Zone edges count as inside. A missing object or zone returns `invalid`, which is not eligible for a task success-rate denominator.

The shape-sorting path parses a bounded instruction into color, shape, and matching pocket. It scores the selected object's final center and whether all other identified objects stayed within a caller-specified millimeter tolerance. A missing or ambiguous target, changed object set/identity, or changed board geometry returns `invalid`; a misplaced target or displaced non-target returns `failure`.

The parser and evaluator do not establish the identity or position of a real object, measure a grasp, or communicate with hardware. Their JSON input must come from a trustworthy source. The included shape trial uses synthetic coordinates and is not measured RobotEd geometry.

The read-only `python -m semantimill.doctor` command reports host metadata, optional LeRobot/Feetech package versions, serial-port candidates, and calibration-file presence when arm IDs are supplied. It does not open serial ports or alter motor state.

## Optional simulation layer

MuJoCo is optional and outside the dependency-free task core. The `python -m semantimill.mujoco_model` inspector loads an external MJCF and reports its joint, actuator, and camera interfaces. With `--roboted-wrist-camera`, it replaces Menagerie's stock fixed-jaw/wrist-roll mesh on the gripper link with the upstream integrated mount STL used by RobotEd's accessory, removes the separate Menagerie camera assembly, and seats a generic 32 × 32 mm module placeholder against the mount STL's camera face. The sensor points toward the jaw gap; its optical center and field of view remain provisional, and module/collision details are not calibrated.

The `python -m semantimill.mujoco_shapes` composer adds a generic procedural 200 × 140 × 8 mm board, six circle/square/triangle pieces, and outlines for the task's pockets. Those dimensions and placements are illustrative software fixtures, not measurements or a digital twin of a RobotEd product. The board collision is a flat plate; recesses and rounded corners are visual/scoring features only. Seeded start jitter is deterministic. The named-body state bridge converts simulator centers to `ShapeSortingScene` positions in millimeters for the dependency-free evaluator. `python -m semantimill.mujoco_baseline` adds a scripted, contact-based pick-and-place baseline. `python -m semantimill.mujoco_gym` adds a Gymnasium API with privileged structured observations, bounded Cartesian actions, IK-based joint targets, and scorer-based termination; `python -m semantimill.mujoco_train` adds optional PPO training. Six generic scripted shape/color fixtures each passed 10/10 sparse seeds on the flat-plate model. A short PPO integration smoke run completed but scored 0/6; no learned sorting success has been demonstrated. All evidence is simulation-only. Details and limits are in [the simulation guide](simulation.md).

```mermaid
flowchart LR
    Task[Portable SemantiMill task] --> Policy[Scripted or trained policy]
    Policy --> SimAdapter[Optional MuJoCo adapter]
    SimAdapter --> Sim[SO-101 plus synthetic task scene]
    Sim --> State[Simulator poses]
    State --> Core[Dependency-free evaluator]
    Core --> SimRecord[Simulation-only result]
    State -. later, different adapter .-> Physical[Protected physical ground truth]
    Physical --> Core
```

MuJoCo, Menagerie, Gymnasium, Stable-Baselines3, and rendered camera support are not core dependencies. The Gymnasium policy has privileged access to target identity, labels, and pose, and its shaped reward uses simulator state. A future camera/perception policy and protected evaluator boundary are separate work. Simulation and physical trial records must remain distinguishable.

## Conceptual cell

This sketch reflects the research direction only. It is not to scale, does not set dimensions, and is not an assembly or safety plan.

```mermaid
flowchart TB
    subgraph cell[Conceptual contained tabletop cell — layout unvalidated]
        camera[Fixed overhead camera]
        arm[SO-101 follower on stationary mount]
        subgraph workspace[Reachable manipulation area]
            zoneA[Zone A]
            zoneB[Zone B]
            objects[Lightweight test objects]
        end
        tray[Separate reset/randomization tray]
        supports[Compliant tray supports]
        actuators[Independently bounded actuators — proposed]
        boundary[Physical containment and independent stop — required before operation]
        camera -. observes .-> zoneA
        camera -. observes .-> zoneB
        arm --> zoneA
        arm --> zoneB
        tray --> supports --> actuators
        boundary -. bounds .-> zoneA
        boundary -. bounds .-> zoneB
    end
```

The tray and actuator arrangement is unbuilt and unvalidated. Reach, object escape, vibration, power, heat, noise, camera calibration, guards, and stop behavior must be assessed on actual hardware before any physical design is approved.

## Proposed physical research architecture

The following is conceptual and not implemented:

```mermaid
flowchart TD
    A[Task and trial specification] --> B[Policy proposes a bounded action]
    B --> C[Trusted execution and safety boundary]
    C --> D[SO-101 and contained environment]
    D --> E[Observations and telemetry]
    E --> F[Protected independent evaluator]
    F --> G[Immutable trial record]
    G --> H[Offline comparison and failure analysis]
    H -. next candidate, after checks .-> A
```

The research policy must not have direct authority over actuators, safety limits, or scoring ground truth. An execution boundary and protected evaluator are design requirements for future physical work, not capabilities provided by this repository. Hardware-specific limits and stop behavior require review and validation on the actual cell.

## Possible module boundaries

The offline task parser and placement evaluators exist. Later modules should be introduced when their interfaces and safety conditions are concrete:

- Optional simulation adapter: load an external SO-101 MJCF model, add a synthetic task environment, and report simulator state through the same evaluator.
- Perception and semantic grounding: transform camera observations into policy-visible scene estimates. The current grammar only handles a small explicit set of shape instructions.
- Policy: select an object and propose bounded motion goals.
- Trusted execution: validate commands and provide the only path to physical actuation.
- Environment reset: offer bounded, prevalidated reset profiles and verify the resulting scene.
- Independent evaluation: score against protected object identity and state, not model explanations.
- Orchestration and records: run bounded experiments and retain every outcome, intervention, and safety event.

## SO-ARM100 reference and SO-ARM101 target

Use [TheRobotStudio's SO-ARM100 repository](https://github.com/TheRobotStudio/SO-ARM100) as the base reference for the original design and its evolution. Its current project guidance identifies SO-ARM101 as the next-generation arm, so the planned physical target is RobotEd's SO-101 Full Kit: its current build guide shows Waveshare SO-ARM101 SE electronics with RobotEd printed frame parts. The SE leader and powered follower use different servo roles. Recheck the physical package revision before setup; see RobotEd's [kit page](https://roboted.ch/en/shop/so-101-robot-arm-kit) and [build guide](https://roboted.ch/en/builds/so-101).

The V1 software profile uses the selected circle/square/triangle Shapes Training Kit concept with teal/orange variants. RobotEd's broader [SO-101 Lab Pack](https://roboted.ch/en/institutions) contains additional object families, which can be added after V1. Physical contents, dimensions, and pocket geometry remain unverified; no RobotEd CAD is bundled.

## Portable host and robot setup

The public checkout must be self-contained: no source import from the RobotEd workspace, no absolute paths, and no committed port names or per-arm calibration. A fresh clone should install the core offline package first. An optional hardware extra can then provide a thin adapter over a documented, version-pinned LeRobot API. The upstream SO-ARM repository remains the source for arm build documents; LeRobot remains the control and calibration implementation unless a concrete gap justifies another backend.

Keep hardware setup in separate layers:

1. **Core:** task/object definitions, offline evaluator, and portable trial-record schemas.
2. **Diagnostics:** host/Python/dependency checks and OS-specific enumeration of possible serial ports. This path is read-only and must not contact motors.
3. **Upstream setup:** user-guided selection of leader/follower, motor configuration and calibration through the documented LeRobot process. EEPROM changes and calibration are explicit operations, never side effects of import, install, doctor, or connect.
4. **Adapter:** an optional LeRobot boundary that validates robot role/configuration and reports connection readiness. No arm moves merely because a connection was opened.
5. **Execution:** future bounded task commands through a trusted execution boundary with a physical, independent stop path.
6. **Evaluation:** independent scoring from protected scene ground truth and append-only trial outcomes.

Store calibration in LeRobot's standard per-user location and local project settings in an ignored directory if needed. Machine-specific paths must be resolved at runtime. On a second computer, the clone and install should be sufficient to run offline software; hardware use additionally needs that computer's USB access and the same physical arms' calibration or an explicit recalibration. A host/robot combination is supported only after a clean-clone and supervised hardware check on that combination.

The exact setup steps, clean-clone acceptance criteria, and roadmap are in [the project roadmap](roadmap.md). The read-only doctor enumerates likely serial-port candidates. Hardware connection/handshake, physical camera support, an optional LeRobot adapter, and physical trials are not implemented in the current repository.
