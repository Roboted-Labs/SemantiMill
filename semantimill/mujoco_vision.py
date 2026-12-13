"""MuJoCo-rendered vision-to-motion integration experiment (simulation only)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .evaluation import Point2D
from .mujoco_baseline import run_trial
from .mujoco_shapes import (
    BOARD_ORIGIN_WORLD_M,
    BOARD_TOP_Z_M,
    BOARD_X_MM,
    BOARD_Y_MM,
    OBJECT_HEIGHT_M,
    OVERHEAD_CAMERA_FOVY_DEG,
    OVERHEAD_CAMERA_Z_M,
    _compose_model,
    capture_task_scene,
)
from .shape_evaluate import load_trial
from .shape_sorting import ShapeColor, ShapeSortingScene
from .vision_shapes import (
    ColorThreshold,
    HSVBand,
    InventoryEntry,
    KnownShapeDetector,
    PlanarHomography,
    ShapeVisionConfig,
    fit_planar_homography,
    resolve_unique_target,
)


def _known_camera_profile(truth_scene: ShapeSortingScene, width: int, height: int) -> ShapeVisionConfig:
    """Create calibration from the simulated camera pose and board landmarks."""

    focal_px = height / (2.0 * math.tan(math.radians(OVERHEAD_CAMERA_FOVY_DEG) / 2.0))
    camera_z = OVERHEAD_CAMERA_Z_M
    camera_x, camera_y = BOARD_ORIGIN_WORLD_M

    def project_board_point(x_mm: float, y_mm: float, plane_z_m: float):
        distance = camera_z - plane_z_m
        if distance <= 0:
            raise ValueError("camera plane must be above the rendered workspace")
        x_m = x_mm / 1000.0
        y_m = y_mm / 1000.0
        pixel_x = width / 2.0 + focal_px * x_m / distance
        pixel_y = height / 2.0 - focal_px * y_m / distance
        return pixel_x, pixel_y

    board_points = (
        (-BOARD_X_MM / 2.0, -BOARD_Y_MM / 2.0),
        (BOARD_X_MM / 2.0, -BOARD_Y_MM / 2.0),
        (BOARD_X_MM / 2.0, BOARD_Y_MM / 2.0),
        (-BOARD_X_MM / 2.0, BOARD_Y_MM / 2.0),
    )

    def plane(z_m: float) -> PlanarHomography:
        pixels = tuple(project_board_point(x, y, z_m) for x, y in board_points)
        return fit_planar_homography(
            pixels,
            board_points,
            plane_z_mm=z_m * 1000.0,
            max_reprojection_error_mm=0.05,
        )

    # The camera is directly over the center of the board. Use a homography at
    # the visible top faces of the pieces so perspective/parallax is modeled.
    object_plane = plane(BOARD_TOP_Z_M + OBJECT_HEIGHT_M)
    return ShapeVisionConfig(
        color_thresholds=(
            ColorThreshold(ShapeColor.TEAL, (HSVBand((65, 70, 25), (110, 255, 255)),)),
            ColorThreshold(ShapeColor.ORANGE, (HSVBand((0, 85, 25), (28, 255, 255)),)),
        ),
        object_plane=object_plane,
        expected_inventory=tuple(
            InventoryEntry(item.shape, item.color, 1)
            for item in truth_scene.objects
        ),
        min_component_area_px=80,
        min_confidence=0.52,
        open_kernel_px=3,
        # The synthetic start row leaves only a narrow gap between one same-color
        # pair. Closing with a larger kernel would merge two separate pieces.
        close_kernel_px=1,
        polygon_epsilon_ratio=0.035,
        circle_circularity_min=0.78,
        max_aspect_ratio=1.45,
        border_margin_px=2,
    )


def _render_trial_image(
    scene_path: Path,
    trial_path: Path,
    *,
    seed: int,
    jitter_mm: float,
    width: int,
    height: int,
) -> tuple[Any, ShapeSortingScene, ShapeVisionConfig, str]:
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError("MuJoCo integration needs the optional mujoco package") from exc
    try:
        import cv2  # noqa: F401 - dependency check for this path
    except ImportError as exc:
        raise RuntimeError("MuJoCo vision integration needs opencv-python-headless") from exc

    _, initial_template, _ = load_trial(trial_path)
    mujoco, model, body_names = _compose_model(
        scene_path,
        initial_template,
        seed=seed,
        jitter_limit_mm=jitter_mm,
        roboted_wrist_camera=False,
        overhead_camera=True,
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(100):
        mujoco.mj_step(model, data)
    truth_scene = capture_task_scene(mujoco, model, data, initial_template, body_names)

    # Hide the robot and the external floor without changing the task geometry.
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if not geom_name.startswith("semantimill_"):
            model.geom_group[geom_id] = 4
    camera_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "semantimill_overhead_test_camera")
    )
    if camera_id < 0:
        raise RuntimeError("composed scene is missing the overhead test camera")
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[:] = 0
    scene_option.geomgroup[0] = 1
    scene_option.geomgroup[2] = 1
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=camera_id, scene_option=scene_option)
        image_rgb = renderer.render().copy()
    camera_profile = _known_camera_profile(truth_scene, width, height)
    return image_rgb, truth_scene, camera_profile, mujoco.__version__


def run_vision_guided_trial(
    scene_path: Path,
    trial_path: Path,
    *,
    seed: int = 0,
    jitter_mm: float = 1.0,
    width: int = 640,
    height: int = 480,
    image_output: Path | None = None,
    show_viewer: bool = False,
) -> dict[str, Any]:
    """Use a rendered image for the controller's XY target, then score in MuJoCo."""

    import cv2
    task, _, _ = load_trial(trial_path)
    image_rgb, truth_scene, vision_profile, mujoco_version = _render_trial_image(
        scene_path,
        trial_path,
        seed=seed,
        jitter_mm=jitter_mm,
        width=width,
        height=height,
    )
    if image_output is not None:
        image_output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(image_output), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"could not save rendered image to {image_output}")

    observation = KnownShapeDetector(vision_profile).detect(image_rgb)
    target = resolve_unique_target(task, observation)
    truth_target = next(
        item
        for item in truth_scene.objects
        if item.shape is task.target_shape and item.color is task.target_color
    )
    position_error_mm = math.hypot(
        target.board_center_mm[0] - truth_target.position.x,
        target.board_center_mm[1] - truth_target.position.y,
    )
    report, _, _ = run_trial(
        scene_path,
        trial_path,
        seed=seed,
        jitter_mm=jitter_mm,
        roboted_wrist_camera=False,
        target_board_mm=target.board_center_mm,
        show_viewer=show_viewer,
    )
    report.update(
        {
            "mode": "mujoco_rendered_vision_guided_contact_simulation",
            "evidence": (
                "MuJoCo-rendered RGB was segmented and classified by the same OpenCV "
                "pipeline used by the V2 image path; estimated target XY and configured "
                "shape geometry drove the simulated contact controller; MuJoCo state "
                "provided simulated contact dynamics and final scoring"
            ),
            "controller_inputs": {
                "requested_identity": "instruction_shape_color_matched_to_unique_detection",
                "target_xy": "rendered_camera_detection",
                "target_height": "configured_shape_geometry",
                "object_set_and_contact_dynamics": "MuJoCo_scene",
                "final_score": "MuJoCo_scene_state",
            },
            "mujoco_version": mujoco_version,
            "render_camera": {
                "name": "fixed top-down synthetic camera",
                "resolution_px": [width, height],
                "fovy_deg": OVERHEAD_CAMERA_FOVY_DEG,
                "physical_camera_calibrated": False,
            },
            "perception": {
                "inventory_complete": observation.inventory_complete,
                "detected_objects": len(observation.detections),
                "issues": [issue.reason for issue in observation.issues],
                "target_id": target.object_id,
                "target_shape": target.shape.value,
                "target_color": target.color.value,
                "confidence": round(target.confidence, 4),
                "estimated_board_mm": [round(value, 3) for value in target.board_center_mm],
                "simulator_truth_board_mm": [truth_target.position.x, truth_target.position.y],
                "position_error_mm": round(position_error_mm, 3),
                "controller_target_source": "rendered_camera_detection",
                "image_path": str(image_output) if image_output is not None else None,
            },
        }
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Render an SO-101 shape scene, detect the target from camera pixels, "
            "feed the detected XY into the scripted contact controller, and score "
            "the final simulator state. Simulation only."
        )
    )
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    parser.add_argument("--trial", type=Path, action="append", required=True, help="task JSON; may be supplied six times")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jitter-mm", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--image-dir", type=Path, help="optional directory for rendered RGB PNGs")
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="show the camera-guided simulated pick-and-place in MuJoCo at real-time pace",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.jitter_mm) or not 0 <= args.jitter_mm <= 10:
        parser.error("--jitter-mm must be finite and between 0 and 10")
    if args.width < 160 or args.height < 120:
        parser.error("render dimensions must be at least 160 by 120")
    results = []
    try:
        for trial_path in args.trial:
            image_path = None
            if args.image_dir is not None:
                image_path = args.image_dir / f"{trial_path.stem}-seed-{args.seed}.png"
            results.append(
                run_vision_guided_trial(
                    args.scene,
                    trial_path,
                    seed=args.seed,
                    jitter_mm=args.jitter_mm,
                    width=args.width,
                    height=args.height,
                    image_output=image_path,
                    show_viewer=args.viewer,
                )
            )
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError, StopIteration) as exc:
        parser.error(str(exc))

    successes = sum(item["score"]["status"] == "success" for item in results)
    print(
        json.dumps(
            {
                "mode": "mujoco_rendered_vision_guided_contact_simulation",
                "trials": len(results),
                "successes": successes,
                "evidence": "simulation only; not a physical camera or real-arm result",
                "position_error_mm_max": max(
                    (item["perception"]["position_error_mm"] for item in results),
                    default=0.0,
                ),
                "results": results,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if successes == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
