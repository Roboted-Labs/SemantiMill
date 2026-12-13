# V2 known-shape perception and pick-and-place

> Superseded as the project direction on 2026-12-12 by [the language-conditioned manipulation plan](language-conditioned-manipulation.md). This page describes the earlier known-shape prototype and remains accurate for the code that exists.

## Goal and current status

V2 targets the RobotEd Waveshare SO-ARM101 Full Kit and the known circle, square, and triangle pieces in RobotEd's Shapes Training Kit. The intended task is one explicitly requested teal/orange shape per run, placed into its matching pocket. The project is not pursuing generated 3D models of unfamiliar objects.

The offline image-to-plan path is implemented. It accepts one saved RGB image, checks the configured inventory, finds the uniquely requested piece, maps its center into board coordinates, and produces workspace-checked contact-center waypoints. A saved synthetic frame has driven all eight plan stages through the SO-101 MuJoCo position servos and independent scorer. Ten seeded runs with up to 1 mm object jitter scored 10/10, finished upright, and reported no robot contact with the board, neighboring pieces, or itself in the generic model. This is software and simulation evidence only. No physical camera, physical arm, or RobotEd kit geometry was calibrated in this checkout, and there is no hardware actuation adapter.

## Data flow

```mermaid
flowchart LR
    RGB[Saved RGB image] --> Seg[HSV color segmentation]
    Seg --> Shape[Contour shape classification]
    Shape --> Inventory[Complete known-inventory and confidence checks]
    Inventory --> Task[Bounded shape/color instruction]
    Task --> Target[Unique target resolution]
    Target --> Board[Camera-to-board homography]
    Board --> Robot[Measured board-to-robot transform]
    Robot --> Plan[Workspace-checked contact-center waypoints]
    Render[MuJoCo rendered RGB] --> Seg
    Plan --> IK[MuJoCo IK dry-run and local joint mapping]
    Plan --> Sim[Eight-stage MuJoCo plan simulation]
    Sim --> Score[Independent placement and contact report]
    IK -. no actuation executor .-> Arm[RobotEd Waveshare SO-ARM101]
```

`semantimill.v2_plan` does not open a camera, open a serial port, invoke LeRobot, or move hardware. `semantimill.so101_kinematics` maps saved waypoints to candidate joint targets using an explicitly selected local mapping profile. `semantimill.mujoco_plan` is a separate simulation-only command that executes all eight plan stages in the external model, then reports placement and model contacts. Neither command accesses a camera or physical robot.

## Fail-closed perception

`KnownShapeDetector` uses per-color HSV intervals and contour geometry to classify the supported circles, approximately square quadrilaterals, and approximately equilateral triangles. A local profile supplies the thresholds and expected inventory. `resolve_unique_target` returns an object only when every expected object was detected once and there are no unresolved image issues. Missing pieces, duplicates, clipped objects, overlapping color masks, low confidence, unsupported contours, or an ambiguous target reject the entire plan.

Color bounds depend on the camera, lighting, exposure, white balance, object finish, and background. Calibrate the bounds from images produced by the intended physical camera in its intended observation pose. Do not reuse the synthetic profile's values as hardware calibration. The current detector is a known-set color/contour method, not a learned detector; heavy occlusion, glare, shadows, touching pieces, or an unmodeled background can produce a safe rejection or a wrong proposal and need physical evaluation.

## Camera-to-board calibration

The profile's `camera.object_plane.image_to_board_homography` maps pixel positions into millimetres in the board frame. Use at least four measured, non-collinear pixel/board correspondences. For center localization, the calibration landmarks should be on the visible top surface plane of the pieces, not just the board surface; otherwise camera parallax shifts raised-object estimates. Record the image resolution and reject images whose size differs from the calibrated size.

The fitting API validates the maximum reprojection error:

```python
from semantimill.vision_shapes import fit_planar_homography

calibration = fit_planar_homography(
    image_points_px=[(x1, y1), (x2, y2), (x3, y3), (x4, y4)],
    board_points_mm=[(X1, Y1), (X2, Y2), (X3, Y3), (X4, Y4)],
    plane_z_mm=MEASURED_OBJECT_TOP_HEIGHT_MM,
    max_reprojection_error_mm=2.0,
)
print(calibration.matrix)
```

Replace the placeholders with measurements. Store the resulting matrix, plane height, image size, and measured error in a user-owned profile. If the camera moves on the wrist between captures, a single static homography is not valid unless the arm returns to the same calibrated observation pose; a future wrist-camera workflow must account for arm pose and camera extrinsics.

For a reusable local profile, prepare a landmark JSON with corresponding pixel and measured board coordinates:

```json
{
  "image_points_px": [[120, 80], [520, 85], [510, 390], [115, 385], [315, 82], [310, 388]],
  "board_points_mm": [[-100, 60], [100, 60], [100, -60], [-100, -60], [0, 60], [0, -60]]
}
```

Use at least four non-collinear points; six or more help expose measurement error. After saving an image at the intended observation pose, create a calibrated profile copy:

```powershell
python -m semantimill.v2_calibrate `
  --profile local/v2-profile.json `
  --image local/calibration-frame.png `
  --landmarks local/board-landmarks.json `
  --output local/v2-profile-calibrated.json `
  --plane-z-mm 20 `
  --max-error-mm 2
```

The command writes only the explicitly named output profile and reports the landmark reprojection error. It does not capture an image or connect to the arm. The example coordinates above are a format illustration; replace them with measurements from the actual camera frame and board.

To smoke-test this workflow, first generate the synthetic image with `examples/make_synthetic_v2_image.py`, then use `examples/v2_landmarks.synthetic.json`. Both files are explicitly illustrative and must not be used as hardware calibration.

```powershell
python examples/make_synthetic_v2_image.py --output outputs/v2-synthetic-scene.png
python -m semantimill.v2_calibrate `
  --profile examples/v2_profile.synthetic.json `
  --image outputs/v2-synthetic-scene.png `
  --landmarks examples/v2_landmarks.synthetic.json `
  --output outputs/v2-profile-calibrated.synthetic.json `
  --plane-z-mm 20 `
  --max-error-mm 0.1
```

## Robot and kit profile

`examples/v2_profile.synthetic.json` documents the profile schema, but all its values are illustrative. Create a private profile for the actual kit and arm. Measure the three pocket centers, object heights, grasp-center heights, pocket floor offsets, shape-specific jaw-yaw offsets, the board-to-robot-base transform, and a conservative reachable workspace. `kit_geometry.grasp_yaw_offset_deg` adjusts the detected shape orientation for the jaw angle used at pickup; calibrate it for the actual gripper and objects. Keep local measurements and calibration files out of Git. The board frame is millimetres with +Z normal to a level board; the current transform accepts only an upright board and robot +Z vertical.

The planner emits **jaw contact-center** positions, jaw yaw, and open/closed states for pregrasp, descend, close, lift, transfer, place, release, and retreat. Those are geometry targets, not SO-101 tool-flange poses or motor commands. Before physical use, measure the tool/contact offset, map contact targets through the selected LeRobot-compatible SO-101 kinematics, validate full trajectories and collisions, and add bounded execution, current-pose checks, operator supervision, and an independent stop. None of those physical execution steps is implemented here.

## Offline dry run

Install the optional vision dependency and generate an illustrative image:

```powershell
python -m pip install -r requirements-vision.txt
python examples/make_synthetic_v2_image.py --output outputs/v2-synthetic-scene.png
python -m semantimill.v2_plan outputs/v2-synthetic-scene.png `
  --profile examples/v2_profile.synthetic.json `
  --instruction "Move the teal triangle to the triangle pocket." `
  --output outputs/v2-plan.json
```

The output is marked `dry_run_only`. The synthetic image and synthetic profile check serialization, parsing, inventory validation, target choice, and waypoint bounds; they are not measurements or evidence that real objects will be identified.

## Full-plan synthetic MuJoCo check

`examples/make_synthetic_v2_mujoco_trial.py` creates an illustrative RGB image and matching profile for the sparse simulator fixture. Pass the image to `semantimill.v2_plan --output` to save its eight-stage plan, then run `semantimill.mujoco_plan` from a Python environment that has MuJoCo and an external SO-101 Menagerie scene. Reproduction commands are in [the simulation guide](simulation.md#saved-image-plan-execution).

The tuned saved-image experiment scored 10/10 across seeds 0 through 9 with up to 1 mm simulated object jitter. Each episode placed the target center in the pocket, finished within 15 degrees of upright, kept other object centers within the configured displacement tolerance, and reported no robot-to-board, robot-to-neighbor, or self contacts. The model uses a triangle grasp-yaw offset, a shape-specific simulated gripper target, a 2 mm source-descent adjustment, and a 24 mm place/release clearance. These settings were tuned to this generic fixture and are not physical calibration. The scorer does not check full piece containment or recess fit, and this synthetic camera/profile is not physical evidence.

To inspect the detector's output visually without creating a grasp plan, run:

```powershell
python -m semantimill.v2_inspect local/camera-frame.png `
  --profile local/v2-profile-calibrated.json `
  --overlay local/camera-frame-inspected.png
```

The overlay marks detected centers and confidence and draws any localized rejection issues. The JSON report includes all detected identities and issue reasons. Inspection reads only the saved image and profile; save real images, overlays, and calibration profiles under a local, untracked directory.

To repeat the synthetic image sensitivity check:

```powershell
python examples/experiment_synthetic_v2_vision_robustness.py
```

It runs 18 fixed brightness, saturation, hue, blur, and noise variants against the same illustrative six-object raster. The current profile accepts 17; a heavily blurred orange triangle is rejected fail-closed. These image-space transforms are not a camera model or a substitute for a real wrist-camera frame. See [benchmark details](benchmarks.md#synthetic-image-sensitivity-check).

When the physical camera is available and enumerates as a UVC device, capture one frame by supplying its device index explicitly:

```powershell
python -m semantimill.v2_capture `
  --device 0 `
  --output local/camera-frame.png `
  --width 640 `
  --height 480
```

The command opens only the chosen camera, discards warm-up frames, saves one image, and releases the device. It does not scan or auto-select cameras and does not access robot ports. Device index, resolution support, and the RobotEd camera's UVC compatibility still need checking on the actual PC.

## MuJoCo rendered-vision experiment

Install the pinned simulation requirements and the optional vision dependency into the Python environment used for MuJoCo. From the repository root, set the external Menagerie scene path and invoke all six shape/color trials:

```powershell
$MujocoPythonPath = "path\to\MuJoCo\python.exe"
$MenagerieScene = "path\to\mujoco_menagerie\robotstudio_so101\scene.xml"
& $MujocoPythonPath -m pip install -r requirements-simulation.txt
& $MujocoPythonPath -m pip install -r requirements-vision.txt
& $MujocoPythonPath -m semantimill.mujoco_vision `
  --scene $MenagerieScene `
  --trial examples/shape_sorting_trial.json `
  --trial examples/shape_sorting_circle_trial.json `
  --trial examples/shape_sorting_square_trial.json `
  --trial examples/shape_sorting_orange_triangle_trial.json `
  --trial examples/shape_sorting_orange_circle_trial.json `
  --trial examples/shape_sorting_orange_square_trial.json `
  --seed 0
```

The integration test renders a 640 × 480 frame from a synthetic fixed top-down MuJoCo camera, segments it with the same OpenCV detector, estimates the target center, feeds camera-derived XY and configured shape height to the simulated contact controller, and scores final positions from simulator state. MuJoCo supplies the scene and contact dynamics; the motion target does not use simulator target XY/Z. The six current fixtures passed 6/6 at seed 0; the maximum target localization error was 1.493 mm. This is a one-seed integration check over generic synthetic pieces and one scripted controller. It is not an evaluation of the RobotEd wrist camera, real kit shapes, a learned policy, hardware, or sim-to-real transfer. The wrist-camera mount is modeled separately and still uses provisional sensor assumptions; see [the simulation guide](simulation.md#so-101-wrist-camera).

## SO-101 connection boundary

The optional hardware extra pins LeRobot 0.7.0 with Feetech support. The no-I/O preflight checks a caller-selected port, LeRobot version, and local follower calibration file:

```powershell
python -m pip install -r requirements-hardware.txt
python -m semantimill.so101 --port YOUR_FOLLOWER_PORT --follower-id YOUR_LOCAL_FOLLOWER_ID
```

Preflight only enumerates OS-visible port names and checks local metadata/files; it does not open the bus or query motors. The Python `connect_follower_for_reading` boundary is a separate explicit operation. It requires acknowledgement that LeRobot's `connect(calibrate=False)` still configures motor modes/PID/torque parameters, and that `disconnect()` disables torque by default. It requires an existing per-PC calibration and never calls `send_action`. The returned session exposes joint readings only.

`semantimill.so101_motion` checks full joint-space targets against local joint ranges and divides them into bounded increments. `semantimill.so101_kinematics` adds an offline conversion from saved contact waypoints through the external MuJoCo model to candidate LeRobot targets. Run it only with a local calibration file created for the specific arm:

```powershell
python -m pip install -e ".[vision,simulation]"
python -m semantimill.v2_plan `
  path\to\calibrated-frame.png `
  --profile .semantimill\v2-profile.json `
  --instruction "Move the teal triangle to the triangle pocket" `
  > .semantimill\plan.json
python -m semantimill.so101_kinematics `
  .semantimill\plan.json `
  --scene $MenagerieScene `
  --calibration .semantimill\so101-kinematics.json
```

The local kinematics file must supply, for each of the five arm joints, the measured direction, zero offset and allowed LeRobot degree range; it must also map jaw yaw to wrist roll, and provide a model angle plus LeRobot percentage for open and shape-specific closed gripper states. Its schema is:

```json
{
  "schema_version": 1,
  "joint_mappings": {
    "shoulder_pan": {"direction": null, "offset_deg": null, "command_range_deg": [null, null]},
    "shoulder_lift": {"direction": null, "offset_deg": null, "command_range_deg": [null, null]},
    "elbow_flex": {"direction": null, "offset_deg": null, "command_range_deg": [null, null]},
    "wrist_flex": {"direction": null, "offset_deg": null, "command_range_deg": [null, null]},
    "wrist_roll": {"direction": null, "offset_deg": null, "command_range_deg": [null, null]}
  },
  "jaw_yaw_to_wrist_roll": {"direction": null, "offset_rad": null},
  "gripper": {
    "open": {"model_rad": null, "lerobot_percent": null},
    "closed_by_shape": {
      "circle": {"model_rad": null, "lerobot_percent": null},
      "square": {"model_rad": null, "lerobot_percent": null},
      "triangle": {"model_rad": null, "lerobot_percent": null}
    }
  },
  "max_joint_step_deg": null,
  "max_gripper_step_percent": null
}
```

Replace every `null` with measured, finite values before use; the command rejects an incomplete profile. Do not copy the synthetic test values into this file. The tool refuses to solve positions outside the model's position tolerance or joint commands outside the local ranges.

The result is marked `kinematics_dry_run_only` and contains candidate joint targets and position/tool-tilt residuals. It starts every IK solve from the model's default pose, does not use a live follower observation, and does not create a timed path or check collisions along the full arm trajectory. The tool-tilt residual is reported for review; it is not validated as safe. The candidate targets have not been compared with the physical SO-101. There is still no physical actuation command, and no hardware behavior has been tested in this checkout.

To watch one camera-guided run in the interactive MuJoCo viewer, run a single fixture and add `--viewer`:

```powershell
& $MujocoPythonPath -m semantimill.mujoco_vision `
  --scene $MenagerieScene `
  --trial examples/shape_sorting_trial.json `
  --seed 0 `
  --viewer
```

The viewer opens on the SO-101 and synthetic board, plays the detected-target pick-and-place at approximately real-time pace, then stays open at the final state. Close the viewer window to let the command exit. The simulated motion uses the target center estimated from the rendered image; it does not use the RobotEd wrist camera.

## Next V2 acceptance gates

1. Calibrate the actual RobotEd camera module and its physical placement; verify that its wrist observation pose provides an adequately complete, low-occlusion view of the known kit pieces.
2. Measure one delivered Waveshare SO-ARM101 Full Kit board, its pockets, and pieces, then create a private camera/kit/robot profile.
3. Evaluate detection and localization on held-out physical images across expected lighting, object rotations, and clutter; report every rejection and error.
4. The pinned optional LeRobot/Feetech extra, no-I/O preflight, explicitly acknowledged follower connection, read-only joint observation boundary, and model-based IK dry run are implemented. Next measure the physical SO-101 joint mapping and build/test bounded trajectories from live joint observations. Keep detect, verify, configure, calibrate, and operate as distinct actions.
5. Complete a supervised, physically scored pick-and-place of each supported shape/color under a reviewed stop/workspace protocol. Re-test a clean clone on another PC without RobotEd checkout paths or committed calibration.

Until these gates are met, V2 is a camera-to-plan prototype with a MuJoCo rendered-vision integration result, not a working real-arm object-grasping system.
