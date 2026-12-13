# MuJoCo simulation

## Purpose and status

MuJoCo provides an optional way to develop the SO-101 task while the physical arms are away. The simulation code is separate from the dependency-free task evaluator. It loads a user-supplied Menagerie scene, composes the board and objects in memory, and sends simulator-derived object centers through the same evaluator used by the offline trial format.

This checkout has been run with MuJoCo 4.1.0, Python 3.12.13, and the external `robotstudio_so101/scene.xml` from MuJoCo Menagerie commit [`526cc497b73413ecd990200b926be9357c6e6b26`](https://github.com/google-deepmind/mujoco_menagerie/commit/526cc497b73413ecd990200b926be9357c6e6b26). The Gymnasium interface was checked with Gymnasium 1.2.3; the optional PPO trainer uses Stable-Baselines3 2.9.2 and PyTorch 2.15.0 CPU. The Menagerie checkout and simulator installation stay outside this repository. A clone needs the optional dependencies and its own scene path only when the simulation commands are used.

A deterministic, contact-based pick-and-place controller is implemented in `semantimill.mujoco_baseline`. `semantimill.mujoco_gym` exposes the task through the Gymnasium `reset`/`step` API, and `semantimill.mujoco_train` provides an optional PPO training and seeded-evaluation entry point. The scripted controller and Gymnasium action controller are separate experiments. No policy has yet demonstrated successful sorting after training.

## SO-101 wrist camera

Menagerie's stock wrist-camera assembly is not treated as the RobotEd accessory. With `--roboted-wrist-camera`, the scene composer replaces the fixed-jaw/wrist-roll visual mesh with the integrated 32 × 32 mm replacement mount, removes Menagerie's separate camera body, and adds a generic camera-module visual and sensor to the gripper link. The scene is built in memory; the external Menagerie files are not changed.

The generic module thickness, lens, sensor center, and 61° field of view are visualization assumptions. The selected UVC module, camera intrinsics, and physical extrinsics have not been measured. The mount and module have no added collision geometry; SO-101 gripper collision proxies remain approximate. Rendered frames are not calibrated observations. The bundled mount asset's source and license are recorded in [`semantimill/assets/third_party/the-robot-studio-so-arm100/README.md`](../semantimill/assets/third_party/the-robot-studio-so-arm100/README.md).

## Shape-board scene

`semantimill.mujoco_shapes` generates an original procedural scene from the task JSON. It does not import RobotEd CAD. All dimensions and placements below are generic simulator values chosen to make the software runnable; they are not measured from, fitted to, or a faithful model of a RobotEd kit.

- Board: 200 × 140 × 8 mm, with a 200 × 120 mm start field.
- Pieces: 34 mm circle, 28 mm square, and 30 mm equilateral triangle; each is 20 mm high.
- Matching circular, square, and triangular destinations use the generic geometry in `examples/shape_sorting_trial.json`.
- The board and reset locations use the board-centered millimeter task frame mapped to world x = 0.290 m, y = 0 m.

The board is currently one flat collision plate. The start field and pocket boundaries are visual outlines; recess depth, board corner radii, and pocket walls are not collision-modeled. Object solids omit chamfers and use approximate friction. The evaluator checks object centers against pocket geometry and checks protected-object center displacement; it does not test full-footprint fit. The scene is a generic task fixture, not a digital twin or physical-kit compatibility model.

The baseline example keeps all six colored pieces on the board but leaves the target triangle's adjacent reset cell empty. That is a collision-aware simulation fixture, not a measured or asserted physical reset layout. Each piece receives deterministic independent x/y jitter bounded by `--jitter-mm` for its seed.

## Scripted baseline evidence

The baseline moves the uniquely identified target shape, closes the SO-101 gripper, lifts it, carries it above the board, and releases it in the matching destination. It uses simulator ground truth to locate the target; it is not a vision policy. Its outcomes are labeled as simulation evidence and passed through the core scorer.

With the wrist-mount scene enabled, wrist roll 0 rad, 110 mm transport clearance, 1 mm maximum reset jitter per axis, and seeds 0 through 9, each of six target fixtures (circle, square, and triangle in teal and orange) scored **10 successes in 10 simulated episodes**, 60/60 total. The circle uses a 0.05 rad close target; the square and triangle use 0 rad. Every episode placed the target inside the pocket and kept all five other pieces within the 1 mm preservation tolerance. This small result applies only to these models, controller settings, fixtures, and software version. It does not predict physical success or establish sim-to-real fidelity. A denser reset arrangement disturbed neighboring pieces, so each current fixture leaves the target's adjacent cell empty.

## Rendered-vision pick-and-place integration

`semantimill.mujoco_vision` runs a separate rendered-image-to-controller experiment. It composes a synthetic fixed top-down RGB camera, renders the six pieces, uses the V2 OpenCV detector to identify the requested target and estimate its board-frame center, supplies the detected XY and configured shape height to the contact controller, and scores the resulting MuJoCo state. The motion target does not use the simulator's target XY or target Z. MuJoCo supplies the synthetic object set and contact dynamics, localization comparison, and final scoring.

The six shape/color fixtures passed **6/6 at seed 0**, with maximum target-center localization error **1.493 mm**. This is a single-seed integration check, not a performance estimate. The current rendering uses generic procedural pieces and a calibrated synthetic overhead camera model. It does not use the wrist-camera sensor or its provisional optics and does not validate the RobotEd camera, physical shapes, or any hardware. The ground-truth scripted sweep above is a different experiment and must not be combined with this result.

## Saved image-plan execution

`semantimill.mujoco_plan` drives all eight waypoints from a saved V2 image plan through the external SO-101 model's position servos. The close and release stages hold the arm pose while commanding the gripper. For the tuned synthetic fixture, it adds a 2 mm source-descent adjustment and 24 mm to the planned place/release tool height to clear the flat board and approximate gripper collision proxies. It records object-placement scores, final uprightness, stage poses, and geometry contacts. Placement score and collision diagnostics remain separate: a geometrically valid task can still report a contact in other plans.

To reproduce and view the synthetic end-to-end experiment, install the vision dependencies into one Python environment and use an environment with MuJoCo and the external Menagerie scene for simulation. Remove `--viewer` to run headless:

```powershell
$VisionPythonPath = ".venv\Scripts\python.exe"
$MujocoPythonPath = "path\to\MuJoCo\python.exe"
$MenagerieScene = "path\to\mujoco_menagerie\robotstudio_so101\scene.xml"
& $VisionPythonPath -m pip install -r requirements-vision.txt
& $VisionPythonPath examples/make_synthetic_v2_mujoco_trial.py
& $VisionPythonPath -m semantimill.v2_plan `
  outputs/synthetic-v2-mujoco/scene.png `
  --profile outputs/synthetic-v2-mujoco/profile.json `
  --instruction "Move the teal triangle to the triangle pocket" `
  --output outputs/synthetic-v2-mujoco/plan.json
& $MujocoPythonPath -m semantimill.mujoco_plan `
  outputs/synthetic-v2-mujoco/plan.json `
  --scene $MenagerieScene `
  --trial examples/shape_sorting_trial.json `
  --seed 0 `
  --jitter-mm 1 `
  --viewer
```

`examples/make_synthetic_v2_mujoco_trial.py` creates a synthetic image/profile aligned to the generic sparse task fixture. Its 60 mm pregrasp and 110 mm lift/transport clearances are simulation settings, not measured hardware values. The generated saved image plan passed 10/10 seeds with up to 1 mm reset jitter, finished upright, and reported zero robot-to-neighbor, robot-to-board, or self contacts. The model-specific setup uses a synthetic triangle grasp-yaw offset, shape-specific gripper target, 2 mm source-descent adjustment, and 24 mm place/release clearance. These settings are not hardware calibration. The scorer checks object centers and upright orientation, not full piece containment or recessed-pocket fit. See [benchmark details](benchmarks.md#saved-image-plan-execution).

## Run the simulation

From the repository root, use the Python interpreter that has MuJoCo installed and supply the external Menagerie path:

```powershell
$MujocoPythonPath = "path\to\MuJoCo\python.exe"
$MenagerieScene = "path\to\mujoco_menagerie\robotstudio_so101\scene.xml"
& $MujocoPythonPath -m semantimill.mujoco_baseline `
  --scene $MenagerieScene `
  --roboted-wrist-camera `
  --seed 0
```

The default task is the teal triangle. The other five shape/color fixtures are `examples/shape_sorting_circle_trial.json`, `examples/shape_sorting_square_trial.json`, and `examples/shape_sorting_orange_{triangle,circle,square}_trial.json`. The controller selects the shape-specific gripper close target automatically. To reproduce the sweep, invoke the baseline for seeds 0 through 9 for each of the six trial files.

The command prints a JSON episode record with the scorer outcome and stage trace. Add `--viewer` to open a MuJoCo viewer at the final state. The lower-level scene/state diagnostic is available as:

```powershell
& $MujocoPythonPath -m semantimill.mujoco_shapes `
  --scene $MenagerieScene `
  --roboted-wrist-camera `
  --seed 0 `
  --steps 20
```

The baseline requires only MuJoCo and the supplied Menagerie scene at runtime. Neither is installed, downloaded, or modified by SemantiMill. The core scorer and offline commands do not import MuJoCo.

To reproduce the rendered-vision integration, install `requirements-vision.txt` into the same Python environment and pass each fixture to the experiment:

```powershell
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

The command exits nonzero unless every supplied trial scores success and prints each detection, position error, controller input source, and final score. Optional `--image-dir outputs/rendered-v2` saves the synthetic RGB frames for inspection. Install `requirements-vision.txt` only in the selected MuJoCo Python environment; the core package remains OpenCV-free.

### Watch a cup-task episode

`semantimill.sim_watch` runs one randomised "Put the [colour] [shape] into the cup" episode and shows it in a MuJoCo window, in real time by default, with the instruction, status and a wrist-camera inset. Held-out seeds are refused.

Example stills and a short captioned reel are in [`docs/images/cup-task/`](images/cup-task/):

![Two-cup grasp with wrist inset](images/cup-task/grasp-two-cups-seed20.png)

![Correct refusal when two teal circles match](images/cup-task/refusal-ambiguous-seed24.png)

![Overhead camera view of a randomised scene](images/cup-task/overhead-seed330.png)

[highlights.mp4](images/cup-task/highlights.mp4) — six development episodes (successes and one correct refusal). These are simulation renders, not physical-arm evidence.

```powershell
& $MujocoPythonPath -m semantimill.sim_watch --scene $MenagerieScene --seed 6
```

`--speed 0.5` slows playback; `--mode oracle` replaces perception with simulator truth. To make a video, record frames without a window, then encode them with any interpreter that has OpenCV:

```powershell
& $MujocoPythonPath -m semantimill.sim_watch --scene $MenagerieScene --seed 6 --record outputs/watch-seed6 --no-viewer
python -m semantimill.sim_watch --encode outputs/watch-seed6 --out outputs/watch-seed6.mp4
```

## Gymnasium observations and actions

`SO101ShapeSortingEnv` takes an external Menagerie scene and one or more portable trial JSON files. It samples a configured trial on reset, applies deterministic per-seed x/y jitter, and reuses the compiled model between episodes. The observation is a 76-element normalized vector containing six joint positions and velocities, tool position, the six objects' 3D centers and shape/color/target labels, and the target pocket/task labels. These are privileged simulator values, not camera or language-model inputs.

The four-element continuous action is `(dx, dy, dz, gripper)`. Each Cartesian component requests up to 20 mm of tool-midpoint motion; the last element interpolates between open and the shape-specific close target. A damped-least-squares IK helper maps the bounded goal to SO-101 position-actuator targets. Reward shaping uses simulator state, and final episode success comes from the independent shape evaluator. This is a high-level simulation control interface; it is not a trained motor policy or a hardware-control API.

## Install and run

Use Python 3.12 or newer and the pinned optional dependencies from the repository root:

```powershell
$MujocoPythonPath = "path\to\MuJoCo\python.exe"
$MenagerieScene = "path\to\mujoco_menagerie\robotstudio_so101\scene.xml"
& $MujocoPythonPath -m pip install -r requirements-training.txt
& $MujocoPythonPath -m semantimill.mujoco_gym `
  --scene $MenagerieScene `
  --trial examples/shape_sorting_trial.json `
  --episodes 2 `
  --seed 7
```

The random-action command is an API smoke example; its success rate is not a policy benchmark. Train PPO across the included sparse fixtures and evaluate on separate reset seeds with:

```powershell
& $MujocoPythonPath -m semantimill.mujoco_train `
  --scene $MenagerieScene `
  --trial examples/shape_sorting_trial.json `
  --trial examples/shape_sorting_circle_trial.json `
  --trial examples/shape_sorting_square_trial.json `
  --trial examples/shape_sorting_orange_triangle_trial.json `
  --trial examples/shape_sorting_orange_circle_trial.json `
  --trial examples/shape_sorting_orange_square_trial.json `
  --timesteps 10000 `
  --episodes 20 `
  --seed 42
```

The trainer saves the policy zip and JSON evaluation record under ignored `outputs/` by default. Evaluation changes the seed but uses the same configured fixture definitions, so it tests reset jitter within those sparse layouts rather than held-out layouts or generalization. Install only the simulation requirements for a scripted baseline. The Gymnasium and Stable-Baselines3 versions are pinned to a mutually compatible stable pair; see the [Gymnasium environment API](https://gymnasium.farama.org/api/env/) and [Stable-Baselines3 custom environment guide](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html).

## Architecture and next work

The simulator composes the arm and task geometry in memory. A named-body state adapter converts MuJoCo world positions to the task's millimeter frame. The evaluator remains a separate function from the policy, but the current Gymnasium observation and shaping reward both use privileged simulator state; this is not a camera policy or a protected process boundary.

The current simulation does not model recessed-pocket contact, rounded board edges, the RobotEd camera mount's added collisions, calibrated camera optics, real servo dynamics, or measured material friction. The saved-plan runner reports contacts from the stock SO-101 gripper collision proxies and checks target uprightness; its tuned triangle route is collision-free only in the one generic fixture used for the 10-seed experiment. The Gymnasium interface is defined and a PPO trainer runs, but the policy has not solved the task. Next simulation work is to add measured kit geometry and test other pieces, placements, and layouts. Compare later simulation results with separately labeled physical trials only after the hardware returns and model parameters are measured.

## References

- [MuJoCo Python documentation](https://mujoco.readthedocs.io/en/stable/python.html)
- [MuJoCo Menagerie SO-101 model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
- [LeRobot simulation guide](https://huggingface.co/docs/lerobot/simulation)
- [LeRobot SO-101 tabletop environment](https://huggingface.co/lerobot/so101-tabletop-mujoco)
- [Gymnasium environment API](https://gymnasium.farama.org/api/env/)
- [Stable-Baselines3 custom environment guide](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)
