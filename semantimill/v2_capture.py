"""Capture one frame from an explicitly selected UVC camera; no robot I/O."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


def _camera_device(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def capture_snapshot(
    device: int | str,
    output: Path,
    *,
    width: int | None = None,
    height: int | None = None,
    warmup_frames: int = 8,
    timeout_seconds: float = 5.0,
    cv2_module: Any | None = None,
) -> dict[str, Any]:
    """Save one frame from the chosen camera and always release its device handle."""

    if cv2_module is None:
        try:
            import cv2 as cv2_module
        except ImportError as exc:
            raise RuntimeError(
                "Camera capture needs the optional vision dependency. Install "
                "it with `python -m pip install -r requirements-vision.txt`."
            ) from exc
    if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int) or warmup_frames < 0:
        raise ValueError("warmup_frames must be a non-negative integer")
    if not 0.1 <= timeout_seconds <= 30.0:
        raise ValueError("timeout_seconds must be between 0.1 and 30")
    for name, value in (("width", width), ("height", height)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError(f"{name} must be a positive integer when supplied")

    capture = cv2_module.VideoCapture(device)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"could not open explicitly selected camera {device!r}")
    try:
        if width is not None:
            capture.set(cv2_module.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            capture.set(cv2_module.CAP_PROP_FRAME_HEIGHT, height)

        deadline = time.monotonic() + timeout_seconds
        frame = None
        successful_reads = 0
        while time.monotonic() < deadline:
            ok, candidate = capture.read()
            shape = getattr(candidate, "shape", ())
            if (
                ok
                and candidate is not None
                and len(shape) == 3
                and shape[2] == 3
                and str(getattr(candidate, "dtype", "")) == "uint8"
            ):
                successful_reads += 1
                frame = candidate
                if successful_reads > warmup_frames:
                    break
            else:
                time.sleep(0.02)
        if frame is None or successful_reads <= warmup_frames:
            raise RuntimeError(
                f"camera {device!r} produced no usable frame within {timeout_seconds:.1f} seconds"
            )

        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2_module.imwrite(str(output), frame):
            raise OSError(f"could not write captured image: {output}")
        image_height, image_width = frame.shape[:2]
        return {
            "status": "frame_saved",
            "device": str(device),
            "image_path": str(output),
            "image_size_px": [int(image_width), int(image_height)],
            "warmup_frames_discarded": warmup_frames,
            "camera_io": "explicit_selected_device_only",
            "robot_io": False,
        }
    finally:
        capture.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Capture one image from an explicitly selected camera device. "
            "No camera is auto-selected and no robot is accessed."
        )
    )
    parser.add_argument("--device", required=True, help="explicit UVC device index (for example 0) or device path")
    parser.add_argument("--output", type=Path, required=True, help="destination PNG or JPEG path")
    parser.add_argument("--width", type=int, help="requested frame width in pixels")
    parser.add_argument("--height", type=int, help="requested frame height in pixels")
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    args = parser.parse_args(argv)

    try:
        report = capture_snapshot(
            _camera_device(args.device),
            args.output,
            width=args.width,
            height=args.height,
            warmup_frames=args.warmup_frames,
            timeout_seconds=args.timeout_seconds,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
