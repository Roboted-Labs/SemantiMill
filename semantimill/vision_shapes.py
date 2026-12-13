"""Conservative vision for the known circle/square/triangle training set.

OpenCV and NumPy are optional and are imported only when an image is processed.
This module accepts RGB image arrays; it never opens a camera or a robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, degrees, hypot, isfinite, pi
from typing import Iterable

from .shape_sorting import Shape, ShapeColor, ShapeSortingTask


def _vision_dependencies():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Camera perception needs the optional vision dependencies. Install "
            "them with `python -m pip install -r requirements-vision.txt`."
        ) from exc
    return cv2, np


@dataclass(frozen=True, slots=True)
class HSVBand:
    """One inclusive OpenCV HSV interval (H: 0..179, S/V: 0..255)."""

    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    def __post_init__(self) -> None:
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("HSV bounds must each have three channels")
        limits = (179, 255, 255)
        for low, high, limit in zip(self.lower, self.upper, limits, strict=True):
            if isinstance(low, bool) or isinstance(high, bool):
                raise ValueError("HSV bounds must be integer channel values")
            if not isinstance(low, int) or not isinstance(high, int):
                raise ValueError("HSV bounds must be integer channel values")
            if not 0 <= low <= high <= limit:
                raise ValueError("HSV lower bounds must not exceed channel limits")


@dataclass(frozen=True, slots=True)
class ColorThreshold:
    color: ShapeColor
    bands: tuple[HSVBand, ...]

    def __post_init__(self) -> None:
        bands = tuple(self.bands)
        if not isinstance(self.color, ShapeColor):
            raise ValueError("color must be a ShapeColor")
        if not bands or any(not isinstance(band, HSVBand) for band in bands):
            raise ValueError("each color needs at least one HSV band")
        object.__setattr__(self, "bands", bands)


@dataclass(frozen=True, slots=True)
class PlanarHomography:
    """Map image pixels to board-frame millimetres on one calibrated height plane."""

    matrix: tuple[tuple[float, float, float], ...]
    plane_z_mm: float
    max_reprojection_error_mm: float

    def __post_init__(self) -> None:
        matrix = tuple(tuple(float(value) for value in row) for row in self.matrix)
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise ValueError("homography matrix must be 3 by 3")
        if not all(isfinite(value) for row in matrix for value in row):
            raise ValueError("homography matrix must contain finite values")
        if abs(_determinant_3x3(matrix)) < 1e-12:
            raise ValueError("homography matrix must be invertible")
        if not isfinite(self.plane_z_mm):
            raise ValueError("plane_z_mm must be finite")
        if not isfinite(self.max_reprojection_error_mm) or self.max_reprojection_error_mm < 0:
            raise ValueError("max_reprojection_error_mm must be finite and non-negative")
        object.__setattr__(self, "matrix", matrix)

    def image_to_board(self, pixel_x: float, pixel_y: float) -> tuple[float, float]:
        if not isfinite(pixel_x) or not isfinite(pixel_y):
            raise ValueError("image coordinates must be finite")
        h = self.matrix
        denominator = h[2][0] * pixel_x + h[2][1] * pixel_y + h[2][2]
        if abs(denominator) < 1e-12:
            raise ValueError("pixel maps to a point at infinity in this calibration")
        x = (h[0][0] * pixel_x + h[0][1] * pixel_y + h[0][2]) / denominator
        y = (h[1][0] * pixel_x + h[1][1] * pixel_y + h[1][2]) / denominator
        if not isfinite(x) or not isfinite(y):
            raise ValueError("calibrated board position is not finite")
        return x, y


def _determinant_3x3(matrix: tuple[tuple[float, ...], ...]) -> float:
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def fit_planar_homography(
    image_points_px: Iterable[tuple[float, float]],
    board_points_mm: Iterable[tuple[float, float]],
    *,
    plane_z_mm: float,
    max_reprojection_error_mm: float = 2.0,
) -> PlanarHomography:
    """Fit and validate an image-to-board planar transform from measured landmarks.

    Supply at least four non-collinear point correspondences. For piece-center
    localization, use landmarks at the same height as the visible top surfaces;
    a board-surface homography can have parallax error for raised objects.
    """

    cv2, np = _vision_dependencies()
    pixels = tuple(tuple(float(v) for v in point) for point in image_points_px)
    board = tuple(tuple(float(v) for v in point) for point in board_points_mm)
    if len(pixels) != len(board) or len(pixels) < 4:
        raise ValueError("homography calibration needs at least four paired points")
    if any(len(point) != 2 for point in pixels + board):
        raise ValueError("calibration points must be 2D")
    if not all(isfinite(v) for point in pixels + board for v in point):
        raise ValueError("calibration points must be finite")
    if max_reprojection_error_mm <= 0 or not isfinite(max_reprojection_error_mm):
        raise ValueError("max_reprojection_error_mm must be finite and positive")

    source = np.asarray(pixels, dtype=np.float64)
    destination = np.asarray(board, dtype=np.float64)
    matrix, inlier_mask = cv2.findHomography(source, destination, method=0)
    if matrix is None or inlier_mask is None:
        raise ValueError("could not fit a homography; check landmark geometry")
    if int(np.count_nonzero(inlier_mask)) < 4:
        raise ValueError("homography has fewer than four inlier landmarks")
    mapped = cv2.perspectiveTransform(source.reshape(1, -1, 2), matrix).reshape(-1, 2)
    errors = np.linalg.norm(mapped - destination, axis=1)
    max_error = float(np.max(errors))
    if not isfinite(max_error) or max_error > max_reprojection_error_mm:
        raise ValueError(
            f"homography reprojection error {max_error:.3f} mm exceeds "
            f"{max_reprojection_error_mm:.3f} mm"
        )
    normalized = matrix / matrix[2, 2] if abs(float(matrix[2, 2])) > 1e-12 else matrix
    return PlanarHomography(
        matrix=tuple(tuple(float(v) for v in row) for row in normalized),
        plane_z_mm=float(plane_z_mm),
        max_reprojection_error_mm=max_error,
    )


@dataclass(frozen=True, slots=True)
class InventoryEntry:
    shape: Shape
    color: ShapeColor
    count: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.shape, Shape) or not isinstance(self.color, ShapeColor):
            raise ValueError("inventory entries require known shape and color labels")
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count < 0:
            raise ValueError("inventory count must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class ShapeVisionConfig:
    color_thresholds: tuple[ColorThreshold, ...]
    object_plane: PlanarHomography
    expected_inventory: tuple[InventoryEntry, ...]
    min_component_area_px: int = 150
    min_confidence: float = 0.65
    open_kernel_px: int = 3
    close_kernel_px: int = 5
    polygon_epsilon_ratio: float = 0.035
    circle_circularity_min: float = 0.82
    max_aspect_ratio: float = 1.4
    border_margin_px: int = 2

    def __post_init__(self) -> None:
        thresholds = tuple(self.color_thresholds)
        inventory = tuple(self.expected_inventory)
        if {item.color for item in thresholds} != set(ShapeColor):
            raise ValueError("provide exactly one HSV threshold profile per supported color")
        if len(thresholds) != len(ShapeColor):
            raise ValueError("color threshold profiles must not be duplicated")
        keys = [(item.shape, item.color) for item in inventory]
        if len(keys) != len(set(keys)) or not inventory:
            raise ValueError("inventory shape/color pairs must be unique and non-empty")
        if (
            isinstance(self.min_component_area_px, bool)
            or not isinstance(self.min_component_area_px, int)
            or self.min_component_area_px < 1
        ):
            raise ValueError("min_component_area_px must be a positive integer")
        for name, value in (
            ("min_confidence", self.min_confidence),
            ("polygon_epsilon_ratio", self.polygon_epsilon_ratio),
            ("circle_circularity_min", self.circle_circularity_min),
        ):
            if not isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be between zero and one")
        if isinstance(self.max_aspect_ratio, bool) or not isfinite(self.max_aspect_ratio) or self.max_aspect_ratio < 1:
            raise ValueError("max_aspect_ratio must be at least one")
        for name, value in (("open_kernel_px", self.open_kernel_px), ("close_kernel_px", self.close_kernel_px)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer")
        if (
            isinstance(self.border_margin_px, bool)
            or not isinstance(self.border_margin_px, int)
            or self.border_margin_px < 0
        ):
            raise ValueError("border_margin_px must be a non-negative integer")
        object.__setattr__(self, "color_thresholds", thresholds)
        object.__setattr__(self, "expected_inventory", inventory)


@dataclass(frozen=True, slots=True)
class DetectedObject:
    object_id: str
    shape: Shape
    color: ShapeColor
    image_center_px: tuple[float, float]
    board_center_mm: tuple[float, float]
    orientation_deg: float | None
    confidence: float
    area_px: float
    width_mm: float
    depth_mm: float


@dataclass(frozen=True, slots=True)
class VisionIssue:
    reason: str
    image_center_px: tuple[float, float] | None = None
    color: ShapeColor | None = None


@dataclass(frozen=True, slots=True)
class ShapeObservation:
    image_width_px: int
    image_height_px: int
    detections: tuple[DetectedObject, ...]
    issues: tuple[VisionIssue, ...]
    inventory_complete: bool


def _polygon_angles(points) -> tuple[float, ...]:
    angles = []
    count = len(points)
    for index in range(count):
        previous = points[(index - 1) % count].astype(float)
        current = points[index].astype(float)
        following = points[(index + 1) % count].astype(float)
        first = previous - current
        second = following - current
        denominator = float((first @ first) ** 0.5 * (second @ second) ** 0.5)
        if denominator <= 1e-9:
            return ()
        cosine = max(-1.0, min(1.0, float(first @ second) / denominator))
        angles.append(degrees(acos(cosine)))
    return tuple(angles)


def _classify_contour(cv2, contour, config: ShapeVisionConfig):
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if area <= 0 or perimeter <= 0:
        return None
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else 0.0
    circularity = 4.0 * pi * area / (perimeter * perimeter)
    polygon = cv2.approxPolyDP(
        contour, config.polygon_epsilon_ratio * perimeter, True
    ).reshape(-1, 2)
    rotated = cv2.minAreaRect(contour)
    box_width, box_height = (float(v) for v in rotated[1])
    short_side = min(box_width, box_height)
    long_side = max(box_width, box_height)
    aspect = long_side / max(short_side, 1e-9)
    if len(polygon) < 3 or not cv2.isContourConvex(hull) or solidity < 0.88:
        return None

    shape: Shape | None = None
    geometry_confidence = 0.0
    orientation: float | None = None
    if (
        circularity >= config.circle_circularity_min
        and aspect <= config.max_aspect_ratio
        and len(polygon) >= 6
    ):
        shape = Shape.CIRCLE
        geometry_confidence = min(1.0, 0.72 + 0.28 * (circularity - config.circle_circularity_min) / max(1e-6, 1 - config.circle_circularity_min))
    elif len(polygon) == 3:
        side_lengths = []
        for index, point in enumerate(polygon):
            other = polygon[(index + 1) % 3]
            side_lengths.append(hypot(float(point[0] - other[0]), float(point[1] - other[1])))
        side_ratio = max(side_lengths) / max(min(side_lengths), 1e-9)
        angles = _polygon_angles(polygon)
        angle_error = max((abs(value - 60.0) for value in angles), default=180.0)
        if side_ratio <= 1.8 and angle_error <= 38.0:
            shape = Shape.TRIANGLE
            geometry_confidence = max(0.0, 1.0 - 0.30 * (side_ratio - 1.0) - angle_error / 180.0)
            edges = [
                (float(polygon[(i + 1) % 3][0] - polygon[i][0]), float(polygon[(i + 1) % 3][1] - polygon[i][1]))
                for i in range(3)
            ]
            longest = max(edges, key=lambda edge: edge[0] * edge[0] + edge[1] * edge[1])
            orientation = degrees(atan2(longest[1], longest[0])) % 180.0
    elif len(polygon) == 4 and aspect <= config.max_aspect_ratio:
        angles = _polygon_angles(polygon)
        angle_error = max((abs(value - 90.0) for value in angles), default=180.0)
        edges = [
            hypot(
                float(polygon[(i + 1) % 4][0] - polygon[i][0]),
                float(polygon[(i + 1) % 4][1] - polygon[i][1]),
            )
            for i in range(4)
        ]
        edge_ratio = max(edges) / max(min(edges), 1e-9)
        if angle_error <= 38.0 and edge_ratio <= 1.6:
            shape = Shape.SQUARE
            geometry_confidence = max(0.0, 1.0 - angle_error / 180.0 - 0.18 * (edge_ratio - 1.0))
            longest = max(
                (
                    (float(polygon[(i + 1) % 4][0] - polygon[i][0]), float(polygon[(i + 1) % 4][1] - polygon[i][1]))
                    for i in range(4)
                ),
                key=lambda edge: edge[0] * edge[0] + edge[1] * edge[1],
            )
            orientation = degrees(atan2(longest[1], longest[0])) % 180.0

    if shape is None:
        return None
    rotated_box = cv2.boxPoints(rotated).reshape(-1, 2)
    edge = rotated_box[1] - rotated_box[0]
    orientation = orientation if orientation is not None else degrees(atan2(float(edge[1]), float(edge[0]))) % 180.0
    return shape, geometry_confidence, solidity, circularity, polygon, orientation


def _contour_iou(cv2, first, second, width: int, height: int) -> float:
    left = cv2.boundingRect(first)
    right = cv2.boundingRect(second)
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[0] + left[2], right[0] + right[2])
    y2 = min(left[1] + left[3], right[1] + right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0
    union = left[2] * left[3] + right[2] * right[3] - intersection
    return intersection / union if union else 0.0


class KnownShapeDetector:
    """Segment configured colors and identify the known three-shape inventory."""

    def __init__(self, config: ShapeVisionConfig):
        if not isinstance(config, ShapeVisionConfig):
            raise ValueError("config must be ShapeVisionConfig")
        self.config = config

    def detect(self, image_rgb) -> ShapeObservation:
        cv2, np = _vision_dependencies()
        if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("image_rgb must be an H×W×3 NumPy image")
        if image_rgb.dtype != np.uint8 or image_rgb.shape[0] < 2 or image_rgb.shape[1] < 2:
            raise ValueError("image_rgb must be a non-empty uint8 image")
        height, width = image_rgb.shape[:2]
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        kernel_open = np.ones((self.config.open_kernel_px, self.config.open_kernel_px), np.uint8)
        kernel_close = np.ones((self.config.close_kernel_px, self.config.close_kernel_px), np.uint8)
        masks = {}
        threshold_by_color = {item.color: item for item in self.config.color_thresholds}
        for color, profile in threshold_by_color.items():
            mask = np.zeros((height, width), dtype=np.uint8)
            for band in profile.bands:
                mask = cv2.bitwise_or(
                    mask,
                    cv2.inRange(hsv, np.asarray(band.lower, dtype=np.uint8), np.asarray(band.upper, dtype=np.uint8)),
                )
            if self.config.open_kernel_px > 1:
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
            if self.config.close_kernel_px > 1:
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
            masks[color] = mask

        overlap = cv2.bitwise_and(masks[ShapeColor.TEAL], masks[ShapeColor.ORANGE])
        overlap_count = int(cv2.countNonZero(overlap))
        raw_candidates = []
        issues: list[VisionIssue] = []
        for color, mask in masks.items():
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < self.config.min_component_area_px:
                    continue
                moments = cv2.moments(contour)
                if abs(float(moments["m00"])) < 1e-9:
                    issues.append(VisionIssue("colored region has no stable centroid", color=color))
                    continue
                center_x = float(moments["m10"] / moments["m00"])
                center_y = float(moments["m01"] / moments["m00"])
                x, y, box_w, box_h = cv2.boundingRect(contour)
                margin = self.config.border_margin_px
                if x <= margin or y <= margin or x + box_w >= width - margin or y + box_h >= height - margin:
                    issues.append(VisionIssue("colored object touches the image boundary", (center_x, center_y), color))
                    continue
                classified = _classify_contour(cv2, contour, self.config)
                if classified is None:
                    issues.append(VisionIssue("colored region is not a confident known shape", (center_x, center_y), color))
                    continue
                shape, geometry_score, solidity, _, polygon, _ = classified
                saturation = float(np.mean(hsv[y : y + box_h, x : x + box_w, 1][mask[y : y + box_h, x : x + box_w] > 0])) / 255.0
                confidence = max(0.0, min(1.0, geometry_score * (0.75 + 0.25 * saturation) * min(1.0, solidity / 0.96)))
                if confidence < self.config.min_confidence:
                    issues.append(VisionIssue(f"shape/color confidence {confidence:.3f} is below threshold", (center_x, center_y), color))
                    continue
                try:
                    board_center = self.config.object_plane.image_to_board(center_x, center_y)
                    mapped_box = [
                        self.config.object_plane.image_to_board(float(px), float(py))
                        for px, py in cv2.boxPoints(cv2.minAreaRect(contour))
                    ]
                    if shape is Shape.CIRCLE:
                        orientation = None
                    else:
                        mapped_polygon = [
                            self.config.object_plane.image_to_board(float(point[0]), float(point[1]))
                            for point in polygon
                        ]
                        edges = [
                            (
                                mapped_polygon[(i + 1) % len(mapped_polygon)][0] - mapped_polygon[i][0],
                                mapped_polygon[(i + 1) % len(mapped_polygon)][1] - mapped_polygon[i][1],
                            )
                            for i in range(len(mapped_polygon))
                        ]
                        longest = max(edges, key=lambda edge: edge[0] * edge[0] + edge[1] * edge[1])
                        orientation = degrees(atan2(longest[1], longest[0])) % 180.0
                except ValueError as exc:
                    issues.append(VisionIssue(f"calibration mapping failed: {exc}", (center_x, center_y), color))
                    continue
                board_xs = [point[0] for point in mapped_box]
                board_ys = [point[1] for point in mapped_box]
                raw_candidates.append({
                    "shape": shape,
                    "color": color,
                    "pixel": (center_x, center_y),
                    "board": board_center,
                    "orientation": orientation,
                    "confidence": confidence,
                    "area": area,
                    "width_mm": max(board_xs) - min(board_xs),
                    "depth_mm": max(board_ys) - min(board_ys),
                    "contour": contour,
                })

        if overlap_count >= self.config.min_component_area_px:
            issues.append(VisionIssue("teal and orange color masks overlap; recalibrate color bounds"))
        for index, first in enumerate(raw_candidates):
            for second in raw_candidates[index + 1 :]:
                if first["color"] is second["color"]:
                    continue
                if _contour_iou(cv2, first["contour"], second["contour"], width, height) > 0.35:
                    issues.append(VisionIssue("color labels overlap on the same image region", first["pixel"]))

        counts = {(entry.shape, entry.color): 0 for entry in self.config.expected_inventory}
        for candidate in raw_candidates:
            key = (candidate["shape"], candidate["color"])
            counts[key] = counts.get(key, 0) + 1
        expected = {(entry.shape, entry.color): entry.count for entry in self.config.expected_inventory}
        for key in sorted(set(counts) | set(expected), key=lambda item: (item[1].value, item[0].value)):
            actual_count = counts.get(key, 0)
            expected_count = expected.get(key, 0)
            if actual_count != expected_count:
                issues.append(
                    VisionIssue(
                        f"inventory mismatch for {key[1].value} {key[0].value}: "
                        f"expected {expected_count}, detected {actual_count}",
                        color=key[1],
                    )
                )

        candidate_ids = {}
        detections = []
        for candidate in sorted(raw_candidates, key=lambda item: (item["color"].value, item["shape"].value, item["pixel"][1], item["pixel"][0])):
            key = (candidate["shape"], candidate["color"])
            candidate_ids[key] = candidate_ids.get(key, 0) + 1
            suffix = f"_{candidate_ids[key]}" if counts.get(key, 0) > 1 else ""
            detections.append(
                DetectedObject(
                    object_id=f"{candidate['color'].value}_{candidate['shape'].value}{suffix}",
                    shape=candidate["shape"],
                    color=candidate["color"],
                    image_center_px=candidate["pixel"],
                    board_center_mm=candidate["board"],
                    orientation_deg=candidate["orientation"],
                    confidence=candidate["confidence"],
                    area_px=candidate["area"],
                    width_mm=candidate["width_mm"],
                    depth_mm=candidate["depth_mm"],
                )
            )
        return ShapeObservation(width, height, tuple(detections), tuple(issues), not issues)


def resolve_unique_target(
    task: ShapeSortingTask, observation: ShapeObservation
) -> DetectedObject:
    """Return the requested object only when the complete known scene is unambiguous."""

    if not isinstance(task, ShapeSortingTask) or not isinstance(observation, ShapeObservation):
        raise ValueError("target resolution requires a parsed task and shape observation")
    if not observation.inventory_complete or observation.issues:
        reasons = "; ".join(issue.reason for issue in observation.issues[:4])
        raise ValueError(f"scene is incomplete or ambiguous; no grasp is allowed ({reasons})")
    matches = tuple(
        detection
        for detection in observation.detections
        if detection.shape is task.target_shape and detection.color is task.target_color
    )
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one {task.target_color.value} {task.target_shape.value}; "
            f"detected {len(matches)}"
        )
    return matches[0]
