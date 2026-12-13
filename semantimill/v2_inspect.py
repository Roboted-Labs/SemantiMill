"""Inspect a saved frame with detector labels and fail-closed diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .v2_profile import load_v2_profile
from .vision_shapes import KnownShapeDetector, ShapeObservation, ShapeVisionConfig


def _read_rgb(path: Path):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "Saved-image inspection needs the optional vision extra. "
            "Install it with `python -m pip install -r requirements-vision.txt`."
        ) from exc
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"could not decode image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def inspection_report(observation: ShapeObservation) -> dict:
    """Serialize image detections and issues without creating a motion plan."""

    return {
        "status": "inventory_detected" if observation.inventory_complete else "scene_rejected",
        "image_size_px": [observation.image_width_px, observation.image_height_px],
        "inventory_complete": observation.inventory_complete,
        "detections": [
            {
                "object_id": item.object_id,
                "shape": item.shape.value,
                "color": item.color.value,
                "image_center_px": [round(item.image_center_px[0], 2), round(item.image_center_px[1], 2)],
                "board_center_mm": [round(item.board_center_mm[0], 3), round(item.board_center_mm[1], 3)],
                "confidence": round(item.confidence, 4),
            }
            for item in observation.detections
        ],
        "issues": [
            {
                "reason": issue.reason,
                "image_center_px": (
                    [round(issue.image_center_px[0], 2), round(issue.image_center_px[1], 2)]
                    if issue.image_center_px is not None
                    else None
                ),
                "color": issue.color.value if issue.color is not None else None,
            }
            for issue in observation.issues
        ],
        "camera_or_robot_io": False,
        "motion_plan_created": False,
    }


def annotate_image(image_rgb, observation: ShapeObservation):
    """Draw detections and reject reasons on an RGB copy of the supplied frame."""

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("saved-image inspection needs opencv-python-headless") from exc
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("image_rgb must be an H×W×3 NumPy image")
    if image_rgb.dtype != np.uint8 or image_rgb.shape[:2] != (
        observation.image_height_px,
        observation.image_width_px,
    ):
        raise ValueError("image must be uint8 RGB and match the observation dimensions")

    annotated = image_rgb.copy()
    palette = {
        "teal": (0, 235, 220),
        "orange": (255, 160, 20),
        "issue": (255, 70, 70),
        "good": (80, 240, 100),
    }
    for item in observation.detections:
        center = tuple(round(value) for value in item.image_center_px)
        color = palette[item.color.value]
        cv2.circle(annotated, center, 8, color, 2, cv2.LINE_AA)
        cv2.line(annotated, (center[0] - 12, center[1]), (center[0] + 12, center[1]), color, 1)
        cv2.line(annotated, (center[0], center[1] - 12), (center[0], center[1] + 12), color, 1)
        label = f"{item.color.value} {item.shape.value} {item.confidence:.2f}"
        label_y = center[1] - 12 if center[1] > 28 else center[1] + 25
        cv2.putText(annotated, label, (max(2, center[0] + 10), label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, label, (max(2, center[0] + 10), label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    height, width = annotated.shape[:2]
    banner = "FULL INVENTORY DETECTED" if observation.inventory_complete else "SCENE REJECTED - REVIEW ISSUES"
    banner_color = palette["good"] if observation.inventory_complete else palette["issue"]
    cv2.rectangle(annotated, (0, 0), (width, 25), (0, 0, 0), thickness=-1)
    cv2.putText(annotated, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, banner_color, 1, cv2.LINE_AA)

    issue_lines = []
    for issue in observation.issues[:6]:
        if issue.image_center_px is not None:
            center = tuple(round(value) for value in issue.image_center_px)
            cv2.line(annotated, (center[0] - 7, center[1] - 7), (center[0] + 7, center[1] + 7), palette["issue"], 2, cv2.LINE_AA)
            cv2.line(annotated, (center[0] - 7, center[1] + 7), (center[0] + 7, center[1] - 7), palette["issue"], 2, cv2.LINE_AA)
        issue_lines.extend(textwrap.wrap(issue.reason, width=76) or [issue.reason])
    if issue_lines:
        line_height = 15
        panel_height = min(height, line_height * len(issue_lines) + 8)
        top = max(25, height - panel_height)
        cv2.rectangle(annotated, (0, top), (width, height), (0, 0, 0), thickness=-1)
        for index, line in enumerate(issue_lines):
            y = top + 16 + index * line_height
            if y > height - 2:
                break
            cv2.putText(annotated, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, palette["issue"], 1, cv2.LINE_AA)
    return annotated


def inspect_frame(image_rgb, config: ShapeVisionConfig):
    observation = KnownShapeDetector(config).detect(image_rgb)
    annotated = annotate_image(image_rgb, observation)
    return observation, annotated, inspection_report(observation)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Annotate a saved RGB frame with V2 shape detections and issues. "
            "This inspection creates no motion plan and opens no camera or robot."
        )
    )
    parser.add_argument("image", type=Path, help="saved RGB camera frame")
    parser.add_argument("--profile", type=Path, required=True, help="local V2 camera/kit/robot profile")
    parser.add_argument("--overlay", type=Path, required=True, help="destination path for the annotated frame")
    args = parser.parse_args(argv)

    try:
        profile = load_v2_profile(args.profile)
        image_rgb = _read_rgb(args.image)
        if profile.image_size_px is not None:
            image_size = (int(image_rgb.shape[1]), int(image_rgb.shape[0]))
            if image_size != profile.image_size_px:
                raise ValueError(f"image size {image_size} does not match profile {profile.image_size_px}")
        observation, annotated, report = inspect_frame(image_rgb, profile.vision)
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        import cv2

        if not cv2.imwrite(str(args.overlay), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)):
            raise OSError(f"could not write annotated image: {args.overlay}")
        report["overlay_path"] = str(args.overlay)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}, indent=2), file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
