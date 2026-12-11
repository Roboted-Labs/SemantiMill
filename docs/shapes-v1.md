# V1 shape-sorting task

## Scope

V1 establishes a portable task and scoring contract for a shape-sorting task inspired by the project's RobotEd use case, plus optional MuJoCo scripted and Gymnasium policy workflows. The configured object labels are `circle`, `square`, and `triangle`, each in `teal` and `orange`. Simulation dimensions and layout are generic illustrative values; they are not measured from or fitted to the physical kit. No RobotEd CAD or calibration data is included.

One episode selects one uniquely identified color/shape pair and places it in the matching shape pocket. Every other object is protected and must stay within the task's explicit displacement tolerance. For example:

> Move the teal triangle to the triangle pocket. Leave the other pieces in place.

The deterministic parser supports `move`, `place`, or `put`; the two configured colors; the three shapes; and a matching pocket. It can also accept the optional clause to leave other pieces in place. Unsupported or ambiguous instructions return an error instead of being guessed. This is a small task grammar, not open-ended language understanding.

## Offline command

From the repository root, with Python 3.12 or newer:

```console
python -m semantimill.shape_evaluate examples/shape_sorting_trial.json
```

The command reads a JSON trial and prints a JSON result. Exit codes are `0` for success, `1` for a scored failure, and `2` for malformed or invalid trial evidence. It opens no serial ports and does not access a camera, model, robot, or network service.

The six companion simulation fixtures cover every shape/color target: [`teal triangle`](../examples/shape_sorting_trial.json), [`teal circle`](../examples/shape_sorting_circle_trial.json), [`teal square`](../examples/shape_sorting_square_trial.json), [`orange triangle`](../examples/shape_sorting_orange_triangle_trial.json), [`orange circle`](../examples/shape_sorting_orange_circle_trial.json), and [`orange square`](../examples/shape_sorting_orange_square_trial.json).

The JSON example defines generic board/pocket geometry and a sparse simulator reset fixture. It leaves the teal triangle's adjacent start cell empty because the dense layout disturbed neighboring pieces in simulation. Its object reset positions and 1 mm preservation tolerance are not validated physical setup values.

## Trial input contract

Each file contains:

- `coordinate_unit`: must be `mm`.
- `task_id` and `instruction`.
- `preservation_tolerance_mm`: explicit maximum center displacement allowed for every non-target object.
- `initial_scene` and `final_scene`, each with identified objects and board pockets.
- Each object has a stable `object_id`, shape, color, and planar center (`x_mm`, `y_mm`).
- Each pocket has its shape and geometry: circle center/radius, square bounds, or triangle vertices.

The scorer returns `invalid` when the selected object is absent or ambiguous, an object is missing or changes identity, or pocket geometry changes between snapshots. Those cases are excluded from a success-rate denominator. A target outside its matching pocket or a non-target displacement beyond tolerance is a scored `failure`.

The evaluator uses caller-supplied ground truth. It checks object centers against the configured pocket region; it does not check the full object footprint. The scripted simulation baseline and Gymnasium environment receive target identity and pose directly from simulator state. A PPO training script is included; a 256-step integration smoke run scored 0/6 and is not evidence of learning performance. V1 does not yet supply camera perception, a learned policy with demonstrated task success, a teleoperation recorder, or a trial database. Pocket bounds and tolerances must be checked against physical parts before any hardware result is reported.

## V1 build sequence

1. Keep the task and evaluator independent of robot-specific dependencies.
2. Use the optional MuJoCo scripted contact baseline to exercise one shape/color pick-and-place while the arms are unavailable. The six documented generic fixtures each pass 10/10 seeds in simulation, with an adjacent reset cell empty; this is not physical evidence. A Gymnasium/PPO training loop exists, but no learned sorting success has been demonstrated.
3. Provide a read-only, portable setup check for Python, optional LeRobot/Feetech availability, serial-port candidates, and local calibration presence. **Implemented as `python -m semantimill.doctor` and run from the fresh local Git clone; no serial ports were opened.**
4. After the arms return and a hardware review is complete, add a thin, version-pinned LeRobot adapter and supervised leader-to-follower recording.
5. Add a separate physical ground-truth source and compare its errors against known board measurements before reporting physical scores.

Automated physical resetting, camera-based perception, open-ended language models, and unattended operation are later milestones. V1 includes a simulation training interface, but does not yet demonstrate a learned policy that sorts successfully.
