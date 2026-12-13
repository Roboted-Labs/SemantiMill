"""Generate a synthetic RGB frame and profile aligned to the sparse MuJoCo task.

All values are illustrative and are intended only for an offline software
experiment. Nothing in this script reads the RobotEd repository or hardware.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/synthetic-v2-mujoco"),
        help="directory for generated synthetic image and profile",
    )
    args = parser.parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        parser.error(f"install requirements-vision.txt to generate the synthetic frame: {exc}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    profile_path = Path(__file__).with_name("v2_profile.synthetic.json")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile["profile_name"] = "synthetic-sparse-mujoco-demo-only"
    profile["evidence_note"] = (
        "Temporary illustrative calibration aligned to the generic sparse MuJoCo fixture. "
        "Not RobotEd hardware, camera, board, or arm calibration."
    )
    profile["camera"]["object_plane"]["image_to_board_homography"] = [
        [0.5, 0.0, -160.0],
        [0.0, -0.5, 120.0],
        [0.0, 0.0, 1.0],
    ]
    profile["robot"]["board_to_robot_mm"] = [
        [1.0, 0.0, 0.0, 290.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 8.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    profile["robot"]["workspace_mm"] = {
        "min": [150.0, -150.0, 0.0],
        "max": [450.0, 150.0, 200.0],
    }
    profile["kit_geometry"]["pocket_floor_offsets_mm"] = {
        "circle": 0.0,
        "square": 0.0,
        "triangle": 0.0,
    }
    profile["kit_geometry"]["grasp_yaw_offset_deg"] = {
        "circle": 0.0,
        "square": 0.0,
        "triangle": 26.671,
    }
    profile["kit_geometry"]["target_yaw_deg"]["triangle"] = -90.0
    profile["motion"] = {
        "pregrasp_clearance_mm": 60.0,
        "lift_clearance_mm": 110.0,
        "transport_clearance_mm": 110.0,
    }
    (args.output_dir / "profile.json").write_text(
        json.dumps(profile, indent=2) + "\n",
        encoding="utf-8",
    )

    image = np.full((480, 640, 3), (42, 44, 45), dtype=np.uint8)
    colors = {"teal": (0, 150, 160), "orange": (245, 90, 30)}
    centers = (
        ("circle", "teal", 240, 308),
        ("circle", "orange", 310, 308),
        ("square", "orange", 310, 240),
        ("square", "teal", 310, 172),
        ("triangle", "teal", 160, 240),
        ("triangle", "orange", 240, 172),
    )
    for shape, color, x, y in centers:
        rgb = colors[color]
        if shape == "circle":
            cv2.circle(image, (x, y), 12, rgb, thickness=-1)
        elif shape == "square":
            cv2.rectangle(image, (x - 12, y - 12), (x + 12, y + 12), rgb, thickness=-1)
        else:
            vertices = np.asarray(
                [[x - 14, y + 8], [x + 14, y + 8], [x, y - 16]],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(image, vertices, rgb)
    image_path = args.output_dir / "scene.png"
    if not cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        parser.error(f"could not write synthetic image: {image_path}")
    print(f"Wrote synthetic image: {image_path}")
    print(f"Wrote synthetic profile: {args.output_dir / 'profile.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
