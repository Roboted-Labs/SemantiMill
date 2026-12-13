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

`semantimill.so101` adds a no-I/O follower preflight and a separately invoked read-only joint-observation session. The preflight checks the explicit port against the OS-visible list, exact pinned LeRobot version, and local follower calibration file. LeRobot 0.7.0's `connect(calibrate=False)` still runs motor configuration, which writes operating modes and motor settings; the wrapper requires explicit acknowledgement of those writes and the default torque-disable behavior on disconnect. It never calls `send_action`. `semantimill.so101_motion` validates complete joint targets against supplied local joint limits and subdivides them into bounded increments.

`semantimill.so101_kinematics` is an offline bridge from saved V2 contact waypoints through the external SO-101 MuJoCo model to candidate LeRobot joint positions. It requires a user-supplied local mapping for model joint directions/offsets/ranges, jaw yaw to wrist roll, and gripper values. It rejects unreachable positions and mapped joint values outside those local ranges. It does not use a live follower pose or call `send_action`. The mapping has only been exercised with an in-memory illustrative calibration in simulation; no physical joint map is established.

`semantimill.mujoco_plan` consumes the saved eight-waypoint image plan, solves each waypoint against the external SO-101 model, commands the simulated position actuators, and records target placement, protected-object displacement, target orientation, tool position, and geometry contacts. Closing and releasing change only the gripper target while the arm holds its pose. A saved synthetic triangle plan passed 10/10 seeded episodes with up to 1 mm object jitter, finished upright, and recorded zero robot-to-board, robot-to-neighbor, or self contacts. This fixture uses a 28-degree source grasp, a -90-degree destination jaw angle, a 0.4 rad simulated open target, a 0.12 rad triangle hold target, a 2 mm source-descent adjustment, and a 24 mm place/release offset. These values are tuned to the generic scene, not the physical arm. The score checks upright orientation but still relies on center-in-pocket placement; the path has no camera or hardware I/O and does not establish a physical tool mapping.

The hardware extra pins LeRobot 0.7.0 with Feetech support, following the [official SO-101 setup guide](https://huggingface.co/docs/lerobot/en/so101) and [0.7.0 package metadata](https://pypi.org/project/lerobot/0.7.0/). The [pinned follower source](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/robots/so_follower/so_follower.py) confirms that connect configures motor modes/PID and that action dispatch writes goal positions. This dependency is optional and separate from the offline core.

## V2 known-shape perception and grasp planning

Superseded as the project direction on 2026-12-12 by [the language-conditioned manipulation plan](language-conditioned-manipulation.md). The known-colour detector and planner remain reusable components; the fixed-inventory assumptions described here do not carry over.

The optional `semantimill.vision_shapes` layer accepts RGB pixels and a local profile. It segments configured HSV color bands, classifies known circle/square/triangle contours, maps centers through a planar image-to-board homography, and compares detections against the expected inventory. Missing, duplicated, clipped, low-confidence, overlapping, or unknown regions make the scene invalid for target selection. `semantimill.v2_inspect` annotates a saved frame with detections and issues without creating a motion plan. `semantimill.v2_plan` parses the bounded instruction and prints a dry-run plan from a saved image; it opens no camera or robot. `semantimill.v2_capture` can save one frame from a camera device selected explicitly by the operator, without opening robot ports. `semantimill.v2_calibrate` fits a homography from measured landmarks in a saved frame and writes a separate profile copy with image size and reprojection error.

`semantimill.grasp_planning` maps the detected target, measured board-to-robot transform, and local kit geometry into workspace-checked jaw contact-center waypoints. Profiles can include a shape-specific jaw-yaw offset for grasping. These waypoints are not flange poses or motor commands. One-frame capture from an explicitly selected camera and saved-image homography fitting are available. The optional IK dry run maps saved waypoints using an external robot model and local calibration. The MuJoCo plan runner reports a collision-free route in its one tuned sparse synthetic fixture, but the sample profile is not calibrated to RobotEd hardware. There is no continuous camera stream, wrist-camera pose enforcement, collision-free hardware path, live-pose trajectory, or physical executor. The local camera/kit profile examples are synthetic and carry no RobotEd dimensions or physical calibration.

The integration experiment in `semantimill.mujoco_vision` renders a generic synthetic board from a fixed top-down camera, applies the same detector, passes its estimated target XY into the simulated contact controller, and scores the final state from MuJoCo. Six shape/color cases passed at one seed with a maximum localization error of 1.493 mm. Separately, a saved RGB fixture produced a plan that ran through all eight stages and scored 10/10 under 1 mm object jitter with upright placement and no reported robot contacts in the generic model. Neither path uses the RobotEd wrist-camera view or validates physical hardware. See the [V2 guide](v2-camera-guided-pick-place.md).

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

MuJoCo, Menagerie, Gymnasium, Stable-Baselines3, and OpenCV are optional dependencies. The Gymnasium policy has privileged access to target identity, labels, and pose, and its shaped reward uses simulator state. The rendered-vision contact experiment is a separate path from PPO. A physical camera pipeline and protected evaluator boundary remain future work. Simulation and physical trial records must remain distinguishable.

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

The V2 software profile targets the selected circle/square/triangle Shapes Training Kit pieces with teal/orange variants. RobotEd's broader [SO-101 Lab Pack](https://roboted.ch/en/institutions) contains additional object families, which are outside current scope. Physical contents, dimensions, and pocket geometry remain unverified; no RobotEd CAD is bundled.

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

The exact setup steps, clean-clone acceptance criteria, and roadmap are in [the project roadmap](roadmap.md). The read-only doctor enumerates likely serial-port candidates. A guarded, explicitly invoked LeRobot follower connection and read-only observation adapter are implemented, but they have not been tested with hardware. Physical camera support, motion execution, and physical trials remain open.
