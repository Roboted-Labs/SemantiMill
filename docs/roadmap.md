# Project roadmap

SemantiMill's current direction is **language-conditioned pick-and-place with simulation-first development**: a bounded instruction such as "Put the blue square into the cup" is parsed, the referent and destination are found in the camera image, the object is grasped and placed, and an independent scorer checks the result. Simulation is used to build and tune the system; the real SO-101 is then tested in supervised stages. The design is in [the language-conditioned manipulation plan](language-conditioned-manipulation.md).

Earlier work is kept where it still fits: the offline task core and scorer, the portable setup checks, the MuJoCo scene and planner, and the known-colour OpenCV detector. Nothing in this roadmap has been validated on hardware yet.

## 1. Hardware and setup baseline

### Arm and kit

The planned arm is RobotEd's **SO-101 Full Kit**, using the current Waveshare SO-ARM101 SE electronics with RobotEd's printed frame parts. The SE setup has encoder-only units in the leader and powered servos in the follower, so software must identify the two roles separately. Recheck the delivered kit and revision before connecting it. RobotEd describes the kit on its [kit page](https://roboted.ch/en/shop/so-101-robot-arm-kit) and documents the current SE build in its [assembly guide](https://roboted.ch/en/builds/so-101).

The SO-ARM100 repository is the historical reference for the mechanical design. Do not fork or reimplement it: follow its current SO-101 guidance and Hugging Face LeRobot's SO-101 workflow for software, Feetech support, port selection, motor IDs and calibration.

### Setup rules

- The read-only doctor command reports the host environment, installed software, visible USB serial ports and whether expected local calibration files exist. It writes nothing to motors.
- Changing motor IDs, baud rates or EEPROM, calibrating, enabling torque and sending motion are each separate, explicit steps.
- Serial-port names, calibration data and device identifiers stay on the local machine.
- "Works on another PC" means a clean clone, a documented install, the doctor run, the same upstream setup on that machine, and a supervised bounded run. It never depends on files from the first PC.

## 2. Language-conditioned sim-to-real (current direction)

| Phase | Work | Exit condition |
| --- | --- | --- |
| P1 Parser | Bounded grammar for "[colour] [shape] into the [container]"; task specification; refusal of out-of-grammar input | G1: all tests pass; out-of-grammar inputs are refused |
| P2 Grounding and pose | Mask-based colour and shape checks; referent and destination matching with fail-closed ambiguity; table-plane pose and orientation | Unit tests on synthetic masks; ambiguous scenes refused |
| P3 Scene generator | Randomised MuJoCo scenes (shapes, colours, cups, lighting, camera and arm jitter) with exported ground truth; fixed train, validation and held-out splits | Deterministic seeds; exported labels checked; splits frozen before tuning |
| P4 Perception model | Evaluate a pretrained open-vocabulary detector and segmenter zero-shot on held-out synthetic renders; fine-tune only if a predeclared gate fails | G2 met, or the failure is documented |
| P5 Planner and simulation evaluation | Geometry-derived grasp and place rules; replace per-shape constants; evaluate on held-out randomised episodes | G3 met with confidence interval |
| P6 Real measurement | Measure camera, table, objects, cups and arm calibration; update the simulator; record remaining differences | Measured profile in local configuration; simulator updated |
| P7 Real perception | Hand-labelled real images, no motion | G4 met |
| P8 Supervised real motion | Staged motion: pre-grasp, close, lift, full pick-and-place; failure-driven iteration | G5 met stage by stage; every failure categorised |

Track B (a learned policy trained in simulation) is started only if Track A fails in a way planning cannot fix. The current PPO path uses privileged state and is not a foundation for it.

## 3. Milestones

| Milestone | Work | Status |
| --- | --- | --- |
| M0 Offline foundation | Task model, scorer, synthetic examples, docs | Implemented; 23 unit tests passed in a clean local clone at the V1 commit. |
| M1 Hardware baseline review | Upstream design, SO-101 instructions, kit revision, software requirements | Research started. |
| M2 Portable setup | Install instructions, compatibility matrix, read-only doctor, local-data rules | Offline and simulation paths verified in a local clone on Windows 11. Another PC and the physical setup are unverified. |
| M3 Simulation scene | Load the external SO-101 model, compose task geometry, map state to the scorer | Implemented locally. |
| M4 Simulation planner | Eight-stage planner and MuJoCo plan runner on saved plans | Implemented. Six fixed-layout shape cases tested: only the teal triangle passes (10/10 seeds). The other five fail (recorded 2026-12-12). |
| M5 Parser and grounding (P1–P2) | Bounded instruction parser; mask-based attribute checks; referent and destination matching | Not started. |
| M6 Randomised simulation (P3–P5) | Scene generator; open-vocabulary zero-shot evaluation; geometry-derived planner; held-out evaluation | Not started. |
| M7 Real measurement and perception (P6–P7) | Calibrate the camera and kit; hand-labelled real perception check | Blocked: arms and camera not available. |
| M8 Supervised real motion (P8) | Staged real pick-and-place with independent scoring | Blocked: requires hardware and safety review. |
| M9 Reset and comparison | Automated reset, randomised layouts, measured reset reliability and interventions | Later. Requires a separate reset design and review. |
| M10 Release | Clean-clone verification, licence and attribution review, public claims limited to measured results | Not started. Requires explicit release approval. |

Hardware work, calibration that moves a motor, purchases, physical trials, data uploads and publication each need explicit approval. This roadmap does not authorise any of them.

## References

- [TheRobotStudio SO-ARM100/SO-ARM101 repository](https://github.com/TheRobotStudio/SO-ARM100)
- [Waveshare SO-ARM100/101 product and package comparison](https://www.waveshare.com/so-arm100-3dp-parts-kit.htm)
- [Waveshare SO-ARM100/101 assembly wiki](https://www.waveshare.com/wiki/SO-ARM100/101_Kit_Aassembly)
- [RobotEd SO-101 Full Kit and current SE build guide](https://roboted.ch/en/builds/so-101)
- [RobotEd SO-101 Lab Pack](https://roboted.ch/en/institutions)
- [Hugging Face LeRobot SO-101 setup](https://huggingface.co/docs/lerobot/so101)
- [Hugging Face LeRobot installation and optional Feetech extra](https://huggingface.co/docs/lerobot/installation)
