# Project roadmap

This roadmap starts from the open SO-ARM100 project, then narrows the target to the SO-ARM101 hardware and training objects available through RobotEd. The offline placement and V1 shape-sorting contracts are implemented locally; hardware connection, teleoperation, and physical scoring remain unimplemented.

## 1. Establish the hardware and task baseline

### Arm reference: SO-ARM100, then SO-ARM101

Begin by understanding the [TheRobotStudio SO-ARM100 repository](https://github.com/TheRobotStudio/SO-ARM100): its original arm design, mechanical parts, build instructions, and relationship to the LeRobot software stack. The same upstream repository now presents SO-ARM101 as the next-generation design and labels the SO-100 documentation as deprecated. Use SO-ARM100 as the historical/base reference, and use SO-ARM101 as the project’s planned physical arm.

The planned hardware is RobotEd’s **SO-101 Full Kit**, using its current Waveshare SO-ARM101 SE electronics configuration with RobotEd’s printed frame parts. The SE setup has encoder-only units in the leader and powered servos in the follower, so software setup must identify the two roles separately. Recheck the delivered kit and revision before connecting it; supplier packages can change. RobotEd describes the full kit as configured electronics plus printed structural parts on its [kit page](https://roboted.ch/en/shop/so-101-robot-arm-kit), and documents the current SE build in its [assembly guide](https://roboted.ch/en/builds/so-101).

### First task objects: RobotEd Shapes Training Kit

The V1 software profile follows the RobotEd Shapes Training Kit concept selected for this project: circle, square, and triangle objects, with teal and orange variants, sorted into matching pockets. Each episode moves one selected color/shape object while treating the remaining pieces as protected distractors. This avoids asking two same-shape objects to occupy the same pocket in one episode.

The configured labels are task metadata only. The simulation uses generic illustrative dimensions and a synthetic pocket layout; it is not a model of the physical board. Measure the delivered parts and verify provenance before claiming physical compatibility or adding product geometry. See the [V1 task contract](shapes-v1.md).

RobotEd's broader [SO-101 Lab Pack](https://roboted.ch/en/institutions) describes additional cubes, blocks, cylinders, a container, a handle, and a manipulation tray. Defer those object families until the first shape-sorting task is repeatable; each needs measured geometry and its own task contract.

## 2. Keep the first software layer offline and portable

Retain a small, platform-independent research core for task definitions, shape metadata, trial records, and independent scoring. It must run from a clean Git clone without RobotEd repository files, a machine-specific source path, an attached robot, a camera, or a GPU.

The physical setup should be layered on top of that core:

```mermaid
flowchart TD
    Clone[Fresh SemantiMill clone] --> Install[Install documented Python environment]
    Install --> Check[SemantiMill doctor: versions, OS, optional dependencies, serial-port visibility]
    Check --> Guide[Guided SO-101 setup using upstream assembly and LeRobot instructions]
    Guide --> Cal[Per-arm motor setup and calibration, explicitly confirmed]
    Cal --> Adapter[Optional SemantiMill adapter for the supported LeRobot API]
    Adapter --> Arm[RobotEd Waveshare SO-ARM101 leader and follower]
    Arm --> Trial[Supervised bounded task run]
    Trial --> Score[Independent evaluator and local trial record]
```

The doctor/check command is intended to be diagnostic and read-only: report the host environment, installed software, visible USB serial ports, and whether expected local calibration files exist. It should not write motor EEPROM, calibrate, enable torque, or move an arm. Any command that changes motor configuration or requests motion must be a separate, explicit step with clear prompts.

## 3. Use upstream arm setup, add SemantiMill readiness checks

Do not fork or reimplement the SO-ARM100/101 mechanical repository. Follow its current SO-101 assembly guidance for the arm and Hugging Face LeRobot’s SO-101 workflow for software, Feetech support, port selection, motor IDs, and calibration. SemantiMill should add a thin optional adapter only after the upstream API/version is pinned and tested.

The setup experience should make the two arm roles clear:

1. Identify the leader and follower USB adapters on the current computer.
2. Confirm that motor IDs and baud rates match the selected kit’s setup; changing them is an explicit hardware-writing operation.
3. Run the upstream calibration for each arm and assign stable local names.
4. Let SemantiMill check software/configuration readiness, then start only an explicitly selected, supervised task mode.

The exact COM port or `/dev/tty*` path is machine-specific and must not be committed. Calibration is specific to an arm and is stored outside the public repository using LeRobot’s normal per-user configuration location. A second PC should clone and install the project, repeat readiness checks, and either use existing calibration for the same physical arms or recalibrate them; it should never depend on files from the first PC’s checkout.

## 4. Define portability through a clean-clone acceptance target

“Works on another PC” means a new user can:

1. Clone the public repository and install the documented core environment without editing source paths.
2. Run the offline example and checks without RobotEd’s private workspace or local data.
3. Ask the doctor to report missing Python packages, unsupported/unverified host setup, and visible serial-port candidates without touching motor state.
4. Follow the same upstream setup guide to configure the correct leader/follower ports and their own local calibration.
5. Connect through the supported LeRobot API and run a bounded, supervised baseline once the hardware path has passed review.

Initially, document a tested compatibility matrix rather than claiming every OS works. Keep operating-system-specific port discovery behind a small interface. Test the core on Windows and Linux; only list a host/arm combination as hardware-supported after it has been physically checked. Do not commit serial-port names, calibration data, personal device identifiers, raw recordings, or local experiment output.

## Optional MuJoCo simulation workstream

The separate MuJoCo environment loads the external Menagerie SO-101 scene. SemantiMill includes a dependency-isolated inspector, an in-memory wrist-mount composer, a procedural generic shape-board scene, a simulator-state bridge, a scripted contact baseline, a Gymnasium environment, and an optional PPO trainer. Six six-piece scripted fixtures cover the three target shapes in both colors; each scored 10/10 across seeds 0–9 with up to 1 mm reset jitter and leaves the target's adjacent cell empty. Board recesses and corner radii are visual only. The Gymnasium observation contains privileged simulator state, not camera perception. A short PPO integration smoke scored 0/6; no learned sorting success, calibrated camera, physical result, or sim-to-real evidence has been established.

Keep the simulation path parallel to hardware work and optional for a clean clone. The contact baseline is a deterministic experiment, while the PPO trainer is a separate learning path and currently has no reported successful policy. The Gymnasium action/observation schema is implemented. Continue with denser start arrangements, improve board/object contacts, and compare the scripted and learned controllers under the same scorer. Do not assume the public cube-and-box SO-101 scene represents the Shapes Training Kit task. See [the simulation guide](simulation.md).

## V2 — connect and safely operate the real arm pair

V2's goal is that a fresh PC can connect the SO-101 leader/follower pair and use them to **grip and move a real training object**. A human operates the leader; SemantiMill checks readiness, launches the supervised session, and records the outcome. V2 must end with at least one physically verified pick-and-place of a known lightweight piece into its matching pocket. Teleoperation by itself is only an intermediate check. V2 does not promise autonomous target recognition or policy-driven sorting; those belong to V3.

Keep the SO-ARM100 repository as the mechanical/build reference and use Hugging Face LeRobot's SO-101/Feetech implementation for device communication and teleoperation. SemantiMill should add a small adapter and setup guide around a version that has been tested with this kit, not replace LeRobot's motor bus. The current upstream [SO-101 guide](https://huggingface.co/docs/lerobot/so101) documents the Feetech extra, port selection, motor setup and separate calibration steps.

Build V2 in these stages:

1. **Portable install:** choose and pin a LeRobot + Feetech version after testing it on the supported Windows host. Keep it an optional hardware extra so the offline evaluator and MuJoCo workflow do not need to install it. Provide copyable setup commands for a clean clone.
2. **Detect:** extend the doctor to report OS, LeRobot/Feetech versions, visible USB serial candidates and local calibration-file presence. Detection must not open a motor bus or change device state. Store leader/follower port selection in ignored, per-user configuration; never commit COM paths or calibration.
3. **Verify:** let the operator select a port and role, then perform an explicitly named communication check. Report whether all expected motors respond with the expected model/IDs and close the bus cleanly. This is a hardware communication check, not a motion test. If the chosen LeRobot version has no stable read-only public check, isolate the minimal adapter behind tests and document its upstream dependency.
4. **Configure and calibrate:** stop if motor IDs/baud do not match. Do not launch motor setup automatically: LeRobot's SO-101 guide says this procedure configures each motor individually and writes its ID/baud to EEPROM. Calibration is a separate, user-guided operation for leader and follower. Reuse local LeRobot calibration for these same physical arms when available; on another PC, transfer it outside Git or recalibrate.
5. **Operate:** after an explicit user confirmation, use the upstream leader/follower teleoperation path with bounded relative targets, a clear disconnect command and the independently reviewed physical stop. First confirm the follower mirrors safe small movements; then the operator uses the leader to grasp and place one measured training object. Do not start a policy, camera pipeline, recording upload, or autonomous motion as a side effect of connection.
6. **Record acceptance:** locally record software versions, arm role/port aliases, handshake result, calibration presence and the supervised pick-and-place outcome. The operator can verify the physical final state for this first demo; do not represent that as camera measurement. Keep device serials, calibration values, recordings and raw camera media out of Git.

V2 acceptance requires all of the following on a fresh Windows PC with the actual arm pair: install from the documented instructions; distinguish both controller ports; verify all six motors on each arm without EEPROM, calibration, torque or motion changes during preflight; confirm the correct per-arm calibration; complete and stop a bounded supervised leader/follower session; use it to physically grasp and place a measured training piece in its matching pocket; record the result; and repeat the offline tests without the hardware extra. A same-PC clone or a simulator run is not a substitute for this hardware check.

One upstream behavior must be reviewed at the pinned version: the current LeRobot SO-101 follower configuration documents position-mode PID gains that are written at connect time and provides `max_relative_target` to limit per-command target changes. SemantiMill must disclose any connection-time writes, require explicit confirmation for them, and test the selected motion limit before describing connection as ready. See the upstream [follower configuration](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/config_so_follower.py). The connection, motor setup, calibration and teleoperation actions stay distinct.

### V3 — make the robot sort the requested shape

V2 proves a person can command a real grasp and place. V3 makes the robot select and move the requested piece: measure the delivered Shapes Training Kit board and objects, select and calibrate the actual wrist camera, map camera images to object shape/color/pose, and provide a protected source of physical scoring truth. Record demonstrations with the leader/follower pair, then compare a trained policy against teleoperation and simulation using the same scorer. Start with one shape/color instruction and one target per run. Keep perception, physical ground truth and actuation boundaries explicit; only claim autonomous sorting after held-out physical trials succeed under a frozen protocol.

### V4 — build a 3D hypothesis and use it to grasp unfamiliar objects

After known-shape sorting works, explore open-set object modeling as an explicit perception-and-action loop: capture RGB-D observations; segment an unfamiliar object; build a partial 3D model and, if useful, complete unseen regions as clearly marked hypotheses; propose grasp affordances; reject grasps outside the robot's reach or that collide in the measured scene; execute a supervised attempt; then use visual lift/placement evidence and available joint/gripper feedback to update the estimate. If the model is too uncertain, gather another view or ask for human teleoperation instead of guessing.

This direction already has substantial prior work; see [3D object and grasp research](methodology.md#3d-object-hypotheses-and-grasp-planning-reviewed-on-2026-12-11). Compare grasping from observed depth directly against reconstruction-conditioned planning to test whether shape completion helps on the target objects. Do not treat generated geometry as ground truth or claim general object understanding from a handful of successful grasps. The present wrist-camera placeholder is not a calibrated RGB-D sensor, and this V4 work requires a selected depth source, camera calibration, and uncertainty-aware physical evaluation.

## 5. Milestones and exit conditions

| Milestone | Work | Exit condition |
| --- | --- | --- |
| M0 — Offline foundation | Task and placement evaluator; synthetic examples; current docs | Runs from a clean clone without hardware; scope and synthetic evidence are explicit. **Verified in a clean local Git clone on Windows 11: 23 unit tests, offline demo, and doctor passed.** The optional shape-sorting simulation is exercised separately; no physical evidence. |
| M1 — SO-ARM100/101 baseline review | Map upstream design, current SO-101 instructions, RobotEd kit revision, controller and software requirements | Public hardware/software bill of materials and source/licence references are recorded; no guessed port, revision, or calibration assumptions. **Research started.** |
| M2 — Portable setup design | Add install instructions, host compatibility matrix, read-only doctor, and local-data rules | Clean-clone acceptance procedure is documented; setup does not depend on another repository path. **Offline and simulation paths verified in a fresh local Git clone on Windows 11 using external MuJoCo/Menagerie dependencies. A different PC and physical setup remain unverified.** |
| M3 — Simulation scene slice | Load external SO-101 MJCF, optionally replace the stock wrist mesh with the integrated wrist-camera mount, compose task geometry, and map object state to the scorer | **Implemented locally.** Scene compiles and emits seeded state snapshots; core dependency stays MuJoCo-free. Board recesses and camera optics remain approximate. |
| M4 — Simulation policy workflow | Establish a contact baseline, Gymnasium interface, and optional training/evaluation path; improve contact realism and layouts | **Scripted baseline: 60/60 across six sparse fixtures. Gymnasium API and PPO loop implemented and smoke-trained; no learned sorting success yet.** Dense starts, realistic contact geometry, camera observations, and LeRobot integration remain open. No physical-transfer claim. |
| M5 — Hardware readiness (V2) | Verify actual kit/revision, host OS, serial adapters, power, workspace and independent stop | Supported kit/host pair and physical limits are recorded; supervised operations reviewed before movement. **Blocked until the arms are available again.** |
| M6 — LeRobot connection and teleoperation (V2) | Optional pinned adapter, distinct detect/verify/configure/calibrate/operate steps, port and local calibration handling | Fresh-PC check confirms both buses/calibration; bounded supervised teleoperation then completes one real, scored pick-and-place. No implicit EEPROM write, calibration or motion. **Not implemented or physically tested.** |
| M7 — Shape-based task baseline (V1 offline; V3 autonomous) | V1 instruction grammar, scene schema and independent scorer; measured board/camera profile and policy-controlled physical baseline | **Offline contract implemented and tested.** Autonomous physical work requires V2 acceptance, measured kit geometry, camera calibration and held-out evaluation. |
| M8 — Research comparison | Compare fixed scenes, object randomization, and reset approaches against measured criteria | Protocol is frozen in advance; report reset reliability, scene diversity, time, operator interventions, failures, and safety events. |
| M9 — Release and publication | Review evidence, attribution, licences, privacy, reproducibility and clean-clone setup | Release contains only supported claims and public-safe project files; publication occurs only under an authorized release scope. |
| M10 — 3D hypotheses and open-set grasping (V4) | Compare direct grasp planning from observed RGB-D with grasp planning over uncertainty-labelled shape completion; use active observation and attempt feedback | Held-out novel-object trials show whether completion improves verified grasp/place performance on the supported arm; uncertain predictions can defer safely. No generality claim without broad evaluation. |

V2 and later hardware work require the physical arms and a hardware/safety review. This roadmap does not itself authorize EEPROM changes, calibration, torque enable, actuation, purchases, physical trials, data uploads, or publication.

## References

- [TheRobotStudio SO-ARM100/SO-ARM101 repository](https://github.com/TheRobotStudio/SO-ARM100)
- [Waveshare SO-ARM100/101 product and package comparison](https://www.waveshare.com/so-arm100-3dp-parts-kit.htm)
- [Waveshare SO-ARM100/101 assembly wiki](https://www.waveshare.com/wiki/SO-ARM100/101_Kit_Aassembly)
- [RobotEd SO-101 Full Kit and current SE build guide](https://roboted.ch/en/builds/so-101)
- [RobotEd SO-101 Lab Pack](https://roboted.ch/en/institutions)
- [Hugging Face LeRobot SO-101 setup](https://huggingface.co/docs/lerobot/so101)
- [Hugging Face LeRobot installation and optional Feetech extra](https://huggingface.co/docs/lerobot/installation)
