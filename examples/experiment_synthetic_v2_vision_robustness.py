"""Repeatable synthetic-only sensitivity check for the V2 color/shape detector."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from make_synthetic_v2_image import make_synthetic_rgb

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

from semantimill.v2_profile import load_v2_profile
from semantimill.vision_shapes import KnownShapeDetector


def _variants(cv2, np, image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    for scale in (0.65, 0.8, 1.0, 1.2, 1.4):
        adjusted = hsv.copy()
        adjusted[:, :, 2] = np.clip(adjusted[:, :, 2].astype(np.float32) * scale, 0, 255).astype(np.uint8)
        yield f"value_scale_{scale:g}", cv2.cvtColor(adjusted, cv2.COLOR_HSV2RGB)
    for scale in (0.5, 0.75, 1.0):
        adjusted = hsv.copy()
        adjusted[:, :, 1] = np.clip(adjusted[:, :, 1].astype(np.float32) * scale, 0, 255).astype(np.uint8)
        yield f"saturation_scale_{scale:g}", cv2.cvtColor(adjusted, cv2.COLOR_HSV2RGB)
    for shift in (-8, -4, 4, 8):
        adjusted = hsv.copy()
        adjusted[:, :, 0] = (adjusted[:, :, 0].astype(np.int16) + shift) % 180
        yield f"hue_shift_{shift:+d}", cv2.cvtColor(adjusted, cv2.COLOR_HSV2RGB)
    for sigma in (1.0, 2.0, 3.0):
        yield f"gaussian_blur_sigma_{sigma:g}", cv2.GaussianBlur(image, (0, 0), sigma)
    for sigma in (3, 8, 15):
        rng = np.random.default_rng(42)
        noise = rng.normal(0, sigma, image.shape).astype(np.float32)
        yield f"gaussian_noise_sigma_{sigma}", np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def run_sweep() -> dict:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("install requirements-vision.txt to run this synthetic check") from exc

    profile_path = REPOSITORY_ROOT / "examples" / "v2_profile.synthetic.json"
    profile = load_v2_profile(profile_path)
    image, pixel_centers = make_synthetic_rgb(cv2, np)
    detector = KnownShapeDetector(profile.vision)
    expected = {(shape, color) for shape, color in pixel_centers}
    results = []
    for name, variant in _variants(cv2, np, image):
        observation = detector.detect(variant)
        found = {(item.shape.value, item.color.value) for item in observation.detections}
        errors_mm = []
        for item in observation.detections:
            pixel = pixel_centers.get((item.shape.value, item.color.value))
            if pixel is not None:
                expected_xy = profile.vision.object_plane.image_to_board(*pixel)
                dx = item.board_center_mm[0] - expected_xy[0]
                dy = item.board_center_mm[1] - expected_xy[1]
                errors_mm.append((dx * dx + dy * dy) ** 0.5)
        results.append(
            {
                "scenario": name,
                "detections": len(observation.detections),
                "inventory_complete": observation.inventory_complete,
                "identity_set_complete": found == expected,
                "max_center_error_mm": round(max(errors_mm), 4) if errors_mm else None,
                "issues": [issue.reason for issue in observation.issues],
            }
        )
    accepted = sum(
        result["inventory_complete"] and result["identity_set_complete"]
        for result in results
    )
    return {
        "status": "synthetic_sensitivity_experiment",
        "evidence_scope": "single clean illustrative raster with deterministic pixel-domain transforms; not camera or physical-kit validation",
        "profile": str(profile_path),
        "scenario_count": len(results),
        "complete_scenarios": accepted,
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_sweep(), indent=2, sort_keys=True))
