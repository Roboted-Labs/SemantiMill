"""Fit a saved-image camera-to-board homography into a local V2 profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .v2_plan import _read_rgb
from .v2_profile import load_v2_profile
from .vision_shapes import fit_planar_homography


def _landmark_data(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read landmark file: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("landmark file must contain a JSON object")
    return value


def calibrate_profile(
    profile_path: Path,
    landmarks_path: Path,
    output_path: Path,
    *,
    image_size_px: tuple[int, int],
    plane_z_mm: float,
    max_reprojection_error_mm: float,
) -> float:
    """Write a calibrated copy; never overwrite the input profile or image."""

    source = profile_path.resolve()
    output = output_path.resolve()
    landmarks_file = landmarks_path.resolve()
    if output in {source, landmarks_file}:
        raise ValueError("output path must differ from the input profile and landmarks")
    if (
        len(image_size_px) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in image_size_px)
    ):
        raise ValueError("image_size_px must contain two positive integers")

    # Validate the entire starting profile before preserving its user settings.
    load_v2_profile(profile_path)
    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    landmarks = _landmark_data(landmarks_path)
    image_points = landmarks.get("image_points_px")
    board_points = landmarks.get("board_points_mm")
    if not isinstance(image_points, list) or not isinstance(board_points, list):
        raise ValueError("landmark file needs image_points_px and board_points_mm arrays")
    for point in image_points:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in point)
        ):
            raise ValueError("each image landmark must be [pixel_x, pixel_y]")
        if not (0 <= point[0] < image_size_px[0] and 0 <= point[1] < image_size_px[1]):
            raise ValueError("image landmark falls outside the supplied image dimensions")

    calibration = fit_planar_homography(
        image_points,
        board_points,
        plane_z_mm=plane_z_mm,
        max_reprojection_error_mm=max_reprojection_error_mm,
    )
    payload["camera"]["image_size_px"] = list(image_size_px)
    payload["camera"]["object_plane"] = {
        "plane_z_mm": calibration.plane_z_mm,
        "max_reprojection_error_mm": calibration.max_reprojection_error_mm,
        "image_to_board_homography": [list(row) for row in calibration.matrix],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    load_v2_profile(output)
    return calibration.max_reprojection_error_mm


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a planar camera-to-board transform from a saved image and "
            "measured landmark correspondences. No camera or robot I/O occurs."
        )
    )
    parser.add_argument("--profile", type=Path, required=True, help="starting local V2 profile JSON")
    parser.add_argument("--image", type=Path, required=True, help="saved RGB image at the observation pose")
    parser.add_argument("--landmarks", type=Path, required=True, help="JSON arrays of image and board points")
    parser.add_argument("--output", type=Path, required=True, help="path for the calibrated profile copy")
    parser.add_argument("--plane-z-mm", type=float, required=True, help="measured height of the landmark plane")
    parser.add_argument("--max-error-mm", type=float, default=2.0, help="maximum allowed landmark reprojection error")
    args = parser.parse_args(argv)

    try:
        image_rgb = _read_rgb(args.image)
        height, width = image_rgb.shape[:2]
        error = calibrate_profile(
            args.profile,
            args.landmarks,
            args.output,
            image_size_px=(width, height),
            plane_z_mm=args.plane_z_mm,
            max_reprojection_error_mm=args.max_error_mm,
        )
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(
        json.dumps(
            {
                "status": "calibrated_profile_written",
                "output": str(args.output),
                "image_size_px": [width, height],
                "plane_z_mm": args.plane_z_mm,
                "max_landmark_error_mm": round(error, 4),
                "camera_or_robot_io": False,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
