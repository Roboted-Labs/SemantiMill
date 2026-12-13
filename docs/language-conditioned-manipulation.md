# Language-conditioned manipulation plan

Status: **partly implemented, in simulation only** (see the status table at the end). Nothing in this document has been run on the physical SO-101 arms or the RobotEd camera. Simulation results are labelled as simulation and are not evidence of real performance.

## Goal

Give the robot a bounded instruction such as "Put the blue square into the cup." The system should:

1. Parse the instruction into a referent (a blue square) and a destination (a cup).
2. Find the referent and the destination in the camera image.
3. Grasp the referent and place it in the destination.
4. Report success with an independent check.

"Zero-shot" in this plan means the system needs no real demonstrations or real-world training for the object, colour or cup it is asked to handle. Learning and tuning happen in simulation on randomised scenes. The real arm is then tested in supervised stages, and changes come from logged failures.

## Pipeline

```mermaid
flowchart LR
    I[Instruction] --> P[Bounded parser: TaskSpec]
    C[Camera image] --> D[Open-vocabulary detector and segmenter]
    P --> G[Grounding: referent and destination]
    D --> G
    G --> Q[Pose: table position, orientation, size]
    Q --> Pl[Grasp and place planner]
    Pl --> B[Trusted execution boundary]
    B --> A[SO-101 arm]
    A --> E[Independent scorer]
```

### 1. Instruction parser

- Accepts a bounded grammar, `Put the [colour] [shape or object] into the [container]`, with fixed lists of colours, shapes and containers.
- Output is a task specification with a `referent` (colour, shape, category) and a `destination` (category, colour).
- Anything outside the grammar is refused, not guessed.
- Deterministic and unit-tested. A language model may propose a parse later, but refusal rules and grounding stay deterministic.

### 2. Perception

- An open-vocabulary detector takes text prompts (for example "cup" or "square block") and returns candidate boxes and masks. A segmenter refines the masks.
- Attributes are checked on the mask, not taken from the prompt alone:
  - colour: HSV statistics of the masked pixels, in calibrated colour bins;
  - shape: contour vertex count, circularity and fit residuals.
- Fail closed: zero matching referents, or more than one, produces a refusal, not a guess.
- No detector model has been selected. Licence, weights and local GPU memory must be verified before any model is used.

### 3. Pose

- Table-plane position from a calibrated image-to-table homography at object-top height.
- Orientation from the minimum-area rectangle of the mask.
- Size from the mask extent and measured object dimensions.

### 4. Planning

- Grasp pose from the referent pose. Gripper opening is object width plus a measured margin.
- Place pose above the destination centre. Clearance comes from the container's measured rim height.
- Planner rules are functions of geometry and measured constants. There are no per-object constants.
- The existing eight-stage planner and MuJoCo plan runner are the starting point.

### 5. Execution

- Only the trusted execution boundary (validated joint limits, workspace checks and stop behaviour) may command hardware. Research code proposes targets and never drives servos directly.

### 6. Scoring

- Simulation: the scorer uses simulator ground truth.
- Real trials: placement is checked by a separate, predeclared procedure, and a human label is recorded with each trial.
- The scorer and the policy code do not share a writable path.

## Simulation as the training ground

The simulator is where the system is built and tuned. On its own it is not evidence of real performance.

Each episode of the randomised scene generator would vary:

- 1 to 6 objects from a shape palette (circle, square, triangle) and a colour palette (teal, orange, blue, plus distractor colours);
- object size within about ±10 %, and mass and friction ranges;
- 1 to 2 cups with several diameters and heights, placed in the reachable area;
- table texture, lighting, and camera pose and intrinsics jitter;
- arm joint offset, backlash, gripper-hold noise and actuation delay.

Every render exports ground truth: object identities, poses, masks and cup pose. Perception labels therefore come from the simulator for free.

Two control tracks are planned:

- **Track A (default):** the modular pipeline above. Planner parameters are tuned over randomised scenes; the rules stay geometric.
- **Track B (only if Track A fails in a way planning cannot fix):** a learned policy trained on the same randomised scenes. The existing Gymnasium environment and PPO trainer are the starting point, but they use privileged simulator state and have not yet learned sorting (0/6 in a smoke run), so they are not a foundation.

Splits are fixed before tuning. Scene seeds, object instances, colour and shape combinations, and cup geometries are divided into development, validation and held-out test sets. Held-out sets are never used for tuning.

## From simulation to the real arm

1. **Measure the real system.** Camera intrinsics and pose, table height, object and cup dimensions, and arm calibration. Update the simulator from these measurements and record each remaining difference.
2. **Perception without motion.** Hand-label a real image set from the RobotEd camera. Measure identification accuracy and refusals by attribute. Nothing moves in this stage.
3. **Staged supervised motion.** Each stage has its own gate:
   1. move to pre-grasp and return;
   2. close on an object without lifting;
   3. lift and return;
   4. full pick and place into the cup.
4. **Failure-driven iteration.** Every failure gets one category: identification, grounding, pose, grasp, transport, placement, release, safety stop, or operator intervention. Each failure is either reproduced in simulation and fixed with a randomisation or planner change, or recorded as a limitation. Fixes are checked on simulation gates and on a fresh real set, never on the trials that motivated them.
5. **Reset.** Objects are reset by hand at first. Automated reset is a later milestone.

## Evaluation gates (proposed starting values)

These values are proposals. They must be confirmed and frozen in the experiment registry before each run. They are not results.

| Gate | Test | Proposed threshold |
| --- | --- | --- |
| G1 Parser | Grammar tests, in-grammar and out-of-grammar inputs | All in-grammar inputs parsed; all out-of-grammar inputs refused |
| G2 Perception, simulation | Referent identification on held-out synthetic scenes | At least 95 % correct; refusals reported separately |
| G3 Pick-and-place, simulation | Held-out randomised episodes | At least 90 % success over at least 200 episodes, with a 95 % confidence interval |
| G4 Perception, real | Hand-labelled real images, no motion | At least 90 % correct over at least 100 images |
| G5 Supervised real | Staged motion (above) | Each stage meets its predeclared criterion before the next starts |

Report every episode and attempt, including refusals, exclusions and interventions. Do not claim significance from small samples. The sim-to-real gap is the difference between simulated and real success on matched scene conditions.

## What this document does not claim

- It does not describe general language understanding. The grammar is bounded.
- It does not cover open-world objects. Only the palette, and whatever the detector reliably identifies as measured, are in scope.
- It is not a novelty claim. Language-conditioned manipulation and simulation-trained perception are active research areas. The intended contribution is a reproducible, low-cost SO-101 protocol with a measured sim-to-real gap.
- It implies no physical success.

## Main risks

- Sim-to-real gap: lighting, colour under real light, camera noise, servo backlash and gripper compliance.
- Detector licence, weights and local GPU memory.
- Cup geometry: rim detection, occlusion by objects, transparent or reflective cups.
- Grasp slip, tipping, and objects placed too close together.
- Learned components bypassing the trusted limits. They must not.

## Status by component

| Component | Status |
| --- | --- |
| Fixed-grammar parser for teal/orange shapes | Implemented |
| Parser for "[colour] [shape] into the [container]" | Implemented |
| Known-colour OpenCV perception | Implemented for synthetic and MuJoCo-rendered images; not calibrated |
| Palette perception for the cup task (NumPy, no learned model) | Implemented for MuJoCo renders; fallback until a detector passes licence review; cup rim height is assumed, not measured |
| Open-vocabulary detection and segmentation | Not started; no model selected |
| Randomised scene generator with exported ground truth | Implemented in MuJoCo: overhead and wrist renders, instance masks, ground-truth records; ranges are placeholders until measured |
| Geometry-derived grasp and place parameters | Implemented for the cup task, in simulation only |
| Cup-task simulation evaluation | Implemented. Validation split, 100 episodes, not used for tuning: 49 of 69 actionable episodes succeeded (Wilson 95 % interval 0.59 to 0.80). Not a gate result; G2 and G3 are not met; held-out episodes not run |
| Eight-stage planner and MuJoCo plan runner | Implemented; in simulation only the teal triangle passes (10/10 seeds) |
| Gymnasium environment and PPO | Implemented; 0/6 smoke result, privileged state |
| Trusted execution boundary | Validators implemented; no live executor |
| Real camera and kit calibration | Not started; hardware not available |
