"""Build a dry-run shape pick-and-place plan from one RGB image."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .grasp_planning import plan_shape_pick_place
from .shape_sorting import parse_shape_sorting_instruction
from .v2_profile import load_v2_profile
from .vision_shapes import KnownShapeDetector, resolve_unique_target


def _read_rgb(path: Path):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Camera perception needs the optional vision dependencies. Install "
            "them with `python -m pip install -r requirements-vision.txt`."
        ) from exc
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"could not decode image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def plan_from_image(image_rgb, instruction: str, profile, *, task_id: str = "v2-image-task"):
    if profile.image_size_px is not None:
        size = (int(image_rgb.shape[1]), int(image_rgb.shape[0]))
        if size != profile.image_size_px:
            raise ValueError(f"image size {size} does not match calibrated profile {profile.image_size_px}")
    task = parse_shape_sorting_instruction(
        task_id,
        instruction,
        preservation_tolerance_mm=0.0,
    )
    observation = KnownShapeDetector(profile.vision).detect(image_rgb)
    target = resolve_unique_target(task, observation)
    plan = plan_shape_pick_place(task, target, profile.manipulation)
    return observation, plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Identify the requested known shape from one saved RGB image and "
            "print a workspace-checked dry-run plan. This command never opens "
            "a camera or connects to a robot."
        )
    )
    parser.add_argument("image", type=Path, help="saved image from a calibrated static camera")
    parser.add_argument("--profile", type=Path, required=True, help="local camera/kit/robot calibration JSON")
    parser.add_argument("--instruction", required=True, help="bounded instruction, e.g. Move the teal triangle to the triangle pocket")
    parser.add_argument("--task-id", default="v2-image-task")
    parser.add_argument("--output", type=Path, help="optional UTF-8 JSON plan file")
    args = parser.parse_args(argv)

    try:
        profile = load_v2_profile(args.profile)
        observation, plan = plan_from_image(
            _read_rgb(args.image),
            args.instruction,
            profile,
            task_id=args.task_id,
        )
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "rejected", "reason": str(exc)}, indent=2), file=sys.stderr)
        return 2

    result = {
        "schema_version": 1,
        "status": "dry_run_only",
        "evidence": "image input and calibrated profile; no camera or robot I/O",
        "profile_name": profile.profile_name,
        "scene": {
            "image_size_px": [observation.image_width_px, observation.image_height_px],
            "inventory_complete": observation.inventory_complete,
            "detections": [
                {
                    "object_id": item.object_id,
                    "shape": item.shape.value,
                    "color": item.color.value,
                    "board_center_mm": list(item.board_center_mm),
                    "orientation_deg": item.orientation_deg,
                    "confidence": round(item.confidence, 4),
                }
                for item in observation.detections
            ],
            "issues": [asdict(issue) for issue in observation.issues],
        },
        "plan": {
            "task_id": plan.task_id,
            "instruction": plan.instruction,
            "target_object_id": plan.target_object_id,
            "target_shape": plan.target_shape.value,
            "target_color": plan.target_color,
            "detection_confidence": round(plan.detection_confidence, 4),
            "source_board_mm": list(plan.source_board_mm),
            "destination_board_mm": list(plan.destination_board_mm),
            "waypoints": [
                {
                    "stage": waypoint.stage.value,
                    "contact_center_robot_mm": list(waypoint.contact_center_robot_mm),
                    "jaw_yaw_robot_deg": round(waypoint.jaw_yaw_robot_deg, 3),
                    "gripper": waypoint.gripper.value,
                }
                for waypoint in plan.waypoints
            ],
            "execution_status": plan.execution_status,
        },
    }
    serialized = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        try:
            args.output.write_text(serialized + "\n", encoding="utf-8")
        except OSError as exc:
            print(json.dumps({"status": "rejected", "reason": f"could not save plan: {exc}"}, indent=2), file=sys.stderr)
            return 2
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
