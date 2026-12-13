"""Write a six-object RGB test frame for the V2 software-only example."""

from __future__ import annotations

import argparse
from pathlib import Path


def make_synthetic_rgb(cv2, np):
    """Return the six-shape illustrative software-check frame as RGB."""

    image = np.full((480, 640, 3), (42, 44, 45), dtype=np.uint8)
    centers = {
        ("circle", "teal"): (180, 135),
        ("circle", "orange"): (300, 135),
        ("square", "teal"): (180, 250),
        ("square", "orange"): (300, 250),
        ("triangle", "teal"): (180, 365),
        ("triangle", "orange"): (300, 365),
    }
    colors = {"teal": (0, 150, 160), "orange": (245, 90, 30)}
    for (shape, color), (x, y) in centers.items():
        rgb = colors[color]
        if shape == "circle":
            cv2.circle(image, (x, y), 24, rgb, thickness=-1)
        elif shape == "square":
            cv2.rectangle(image, (x - 24, y - 24), (x + 24, y + 24), rgb, thickness=-1)
        else:
            points = np.asarray(
                [[x - 27, y + 16], [x + 27, y + 16], [x, y - 31]],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(image, points, rgb)
    return image, centers


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/v2-synthetic-scene.png"),
        help="output path (generated images are not tracked by Git)",
    )
    args = parser.parse_args()
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        parser.error("install requirements-vision.txt to generate this image")

    image, _ = make_synthetic_rgb(cv2, np)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        parser.error(f"could not write image: {args.output}")
    print(f"Wrote synthetic test image: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
