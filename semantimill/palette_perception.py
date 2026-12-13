"""Palette perception for the cup task: no learned model, no downloads.

This is the documented fallback detector until an open-vocabulary detector has
passed licence review. It works on one calibrated top-down RGB image:

1. The table is the white reference. Pixels inside the calibrated table region
   are white-balanced and exposure-normalised against the table's median colour.
2. Objects are connected regions of saturated colour. Each region's colour,
   shape, footprint and grasp axis are measured with the mask functions in
   :mod:`semantimill.grounding`. Regions that are confidently a known
   non-task colour (the distractors) are reported separately and are not
   referent candidates; regions of unknown colour stay in, so they can block a
   match.
3. Cups are found as rim circles with a gradient-direction Hough transform on
   the neutral (unsaturated) part of the image, which tolerates shadows and
   partly occluded rims.

The rim height is not measured from one image. Cup positions and openings are
computed at an assumed rim height; :data:`PaletteConfig.assumed_rim_height_mm`
records the assumption and its error is measured by the evaluation harness.

Requires NumPy. Nothing here opens a camera or touches hardware.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import atan2, cos, degrees, hypot, pi, radians, sin
from typing import Any, Sequence

from .camera_model import PinholeCamera
from .grounding import (
    Detection,
    ShapeEstimate,
    ShapeThresholds,
    min_area_rect,
    shape_of,
    table_pose,
)
from .language_task import Colour

Band = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


@dataclass(frozen=True, slots=True)
class PaletteColour:
    name: str
    hue_ranges: tuple[tuple[int, int], ...]

    def is_task_colour(self) -> bool:
        return self.name in {item.value for item in Colour}


DEFAULT_PALETTE = (
    PaletteColour("red", ((0, 5), (170, 179))),
    PaletteColour("orange", ((7, 17),)),
    PaletteColour("yellow", ((20, 34),)),
    PaletteColour("teal", ((78, 99),)),
    PaletteColour("blue", ((104, 126),)),
)


@dataclass(frozen=True, slots=True)
class PaletteConfig:
    palette: tuple[PaletteColour, ...] = DEFAULT_PALETTE
    table_roi_mm: tuple[float, float, float, float] = (130.0, -190.0, 420.0, 190.0)
    table_reference_level: float = 0.5
    min_saturation: int = 90
    min_value: int = 30
    min_object_area_px: int = 150
    max_object_area_px: int = 20000
    colour_min_score: float = 0.6
    colour_min_margin: float = 0.2
    object_top_height_mm: float = 12.0
    # Pieces 15-25 mm across span only 35-60 pixels, so pixelisation rounds
    # triangle corners and the triangle fit settles near 0.5 while the other
    # models score zero. A lower bar with a wider margin keeps that evidence.
    shape_thresholds: ShapeThresholds = field(default_factory=lambda: ShapeThresholds(min_confidence=0.45, min_margin=0.3))
    cup_scale: int = 2
    neutral_max_saturation: int = 70
    edge_threshold: float = 0.15
    log_edge_offset: float = 0.02
    rim_contrast: float = 0.03
    max_darker_rim_fraction: float = 0.35
    black_cup_max_interior: float = 0.10
    shadow_max_level: float = 0.3
    cup_outer_radius_mm: tuple[float, float] = (24.0, 66.0)
    cup_rim_height_range_mm: tuple[float, float] = (40.0, 120.0)
    assumed_rim_height_mm: float = 77.5
    assumed_wall_mm: float = 3.5
    min_rim_coverage: float = 0.55
    rim_band_px: float = 1.5
    max_cups: int = 4


@dataclass(frozen=True, slots=True)
class PerceivedObject:
    detection: Detection
    colour_name: str | None
    colour_score: float
    shape: ShapeEstimate
    pixel_centroid: tuple[float, float]
    area_px: int
    table_xy_mm: tuple[float, float]
    grasp_axis_deg: float
    grasp_width_mm: float
    long_side_mm: float
    enclosing_diameter_mm: float


@dataclass(frozen=True, slots=True)
class PerceivedCup:
    detection: Detection
    rim_centre_px: tuple[float, float]
    rim_radius_px: float
    coverage: float
    table_xy_mm: tuple[float, float]
    outer_diameter_mm: float
    opening_diameter_mm: float
    assumed_rim_height_mm: float


@dataclass(frozen=True, slots=True)
class PerceptionResult:
    objects: tuple[PerceivedObject, ...]
    distractors: tuple[PerceivedObject, ...]
    cups: tuple[PerceivedCup, ...]
    table_reference_rgb: tuple[float, float, float]

    def detections(self) -> tuple[Detection, ...]:
        """Detections to ground against: task-colour or unknown-colour objects, and cups."""

        return tuple(item.detection for item in self.objects) + tuple(item.detection for item in self.cups)

    def object_by_id(self, detection_id: str) -> PerceivedObject | None:
        return next((item for item in self.objects if item.detection.detection_id == detection_id), None)

    def cup_by_id(self, detection_id: str) -> PerceivedCup | None:
        return next((item for item in self.cups if item.detection.detection_id == detection_id), None)


# Image helpers --------------------------------------------------------------


def _roi_mask(camera: PinholeCamera, roi_mm, shape) -> Any:
    import numpy as np

    height, width = shape
    matrix = np.array(camera.plane_homography(0.0).matrix)
    ys, xs = np.mgrid[0:height, 0:width]
    denominator = matrix[2, 0] * xs + matrix[2, 1] * ys + matrix[2, 2]
    table_x = (matrix[0, 0] * xs + matrix[0, 1] * ys + matrix[0, 2]) / denominator
    table_y = (matrix[1, 0] * xs + matrix[1, 1] * ys + matrix[1, 2]) / denominator
    x_low, y_low, x_high, y_high = roi_mm
    return (table_x >= x_low) & (table_x <= x_high) & (table_y >= y_low) & (table_y <= y_high) & (denominator > 0)


def hsv_opencv(rgb01: Any) -> Any:
    """Vectorised RGB (0..1 floats) to HSV in OpenCV ranges, as uint8."""

    import numpy as np

    red, green, blue = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    value = rgb01.max(axis=-1)
    minimum = rgb01.min(axis=-1)
    chroma = value - minimum
    safe = np.where(chroma > 1e-9, chroma, 1.0)
    hue = np.zeros_like(value)
    is_red = (value == red) & (chroma > 1e-9)
    is_green = (value == green) & (chroma > 1e-9) & ~is_red
    is_blue = (chroma > 1e-9) & ~is_red & ~is_green
    hue = np.where(is_red, ((green - blue) / safe) % 6.0, hue)
    hue = np.where(is_green, (blue - red) / safe + 2.0, hue)
    hue = np.where(is_blue, (red - green) / safe + 4.0, hue)
    hue_cv = np.round(hue * 30.0).astype(np.int32) % 180
    saturation = np.where(value > 1e-9, chroma / np.where(value > 1e-9, value, 1.0), 0.0)
    return np.stack(
        [hue_cv, np.round(saturation * 255.0).astype(np.int32), np.round(np.clip(value, 0, 1) * 255.0).astype(np.int32)],
        axis=-1,
    ).astype(np.uint8)


def balanced_hsv(rgb01: Any, reference: Any, level: float) -> tuple[Any, Any]:
    """White-balance against ``reference`` and convert to HSV without clipping hue.

    Clipping channels one by one shifts the hue of bright colours (a bright
    orange turns yellow), so pixels pushed past 1.0 are scaled down as a whole.
    Returns the HSV image and the clipped balanced RGB.
    """

    import numpy as np

    balanced = rgb01 / reference * level
    peak = np.maximum(balanced.max(axis=-1, keepdims=True), 1.0)
    return hsv_opencv(balanced / peak), np.clip(balanced, 0.0, 1.0)


def _shift_and(mask: Any, radius: int, op: str) -> Any:
    import numpy as np

    result = mask.copy()
    padded = np.pad(mask, radius, mode="constant", constant_values=(op == "erode"))
    height, width = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            window = padded[radius + dy:radius + dy + height, radius + dx:radius + dx + width]
            result = (result & window) if op == "erode" else (result | window)
    return result


def open_mask(mask: Any, radius: int = 1) -> Any:
    return _shift_and(_shift_and(mask, radius, "erode"), radius, "dilate")


def dilate_mask(mask: Any, radius: int) -> Any:
    return _shift_and(mask, radius, "dilate")


def label_components(mask: Any) -> tuple[Any, int]:
    """4-connected component labels (0 = background) and the label count."""

    import numpy as np

    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    flat_mask = mask.reshape(-1)
    flat_labels = labels.reshape(-1)
    count = 0
    for start in np.flatnonzero(flat_mask):
        if flat_labels[start]:
            continue
        count += 1
        flat_labels[start] = count
        queue = deque([int(start)])
        while queue:
            index = queue.popleft()
            y, x = divmod(index, width)
            for neighbour, ok in (
                (index - 1, x > 0),
                (index + 1, x < width - 1),
                (index - width, y > 0),
                (index + width, y < height - 1),
            ):
                if ok and flat_mask[neighbour] and not flat_labels[neighbour]:
                    flat_labels[neighbour] = count
                    queue.append(neighbour)
    return labels, count


def _box_blur(image: Any, radius: int) -> Any:
    import numpy as np

    size = 2 * radius + 1
    padded = np.pad(image, radius, mode="edge")
    cumulative = padded.cumsum(axis=0).cumsum(axis=1)
    cumulative = np.pad(cumulative, ((1, 0), (1, 0)))
    total = (
        cumulative[size:, size:] - cumulative[:-size, size:] - cumulative[size:, :-size] + cumulative[:-size, :-size]
    )
    return total / (size * size)


# Objects -------------------------------------------------------------------


def _colour_scores(hsv_pixels: Any, palette: Sequence[PaletteColour]) -> list[tuple[str, float]]:
    import numpy as np

    hue = hsv_pixels[:, 0].astype(np.int32)
    scores = []
    for colour in palette:
        inside = np.zeros(hue.shape, dtype=bool)
        for low, high in colour.hue_ranges:
            inside |= (hue >= low) & (hue <= high)
        scores.append((colour.name, float(inside.mean()) if hue.size else 0.0))
    return scores


def top_face_mask(crop_mask: Any, offset: tuple[int, int], camera: PinholeCamera, top_height_mm: float) -> tuple[Any, tuple[int, int]]:
    """Remove the visible side faces of a prism from its silhouette.

    Seen off-axis, a prism's silhouette is its top face swept along the
    image displacement ``d`` from top to base. For a convex top face, the
    pixels ``p`` with both ``p`` and ``p + d`` in the silhouette are exactly
    the top face. Returns the top-face mask and its offset in the image.
    """

    import numpy as np

    ys, xs = np.nonzero(crop_mask)
    u = float(xs.mean()) + offset[0]
    v = float(ys.mean()) + offset[1]
    x_mm, y_mm = camera.intersect_plane(u, v, top_height_mm)
    base_u, base_v = camera.project((x_mm, y_mm, 0.0))
    dx, dy = int(round(base_u - u)), int(round(base_v - v))
    if dx == 0 and dy == 0:
        return crop_mask, offset
    pad = max(abs(dx), abs(dy))
    padded = np.pad(crop_mask, pad)
    shifted = np.zeros_like(padded)
    height, width = padded.shape
    src_y = slice(max(0, dy), height + min(0, dy))
    dst_y = slice(max(0, -dy), height + min(0, -dy))
    src_x = slice(max(0, dx), width + min(0, dx))
    dst_x = slice(max(0, -dx), width + min(0, -dx))
    shifted[dst_y, dst_x] = padded[src_y, src_x]
    top = padded & shifted
    if top.sum() < 0.4 * crop_mask.sum():
        return crop_mask, offset
    tys, txs = np.nonzero(top)
    y0, y1, x0, x1 = tys.min(), tys.max(), txs.min(), txs.max()
    return top[y0:y1 + 1, x0:x1 + 1], (int(offset[0] - pad + x0), int(offset[1] - pad + y0))


def _object_from_mask(
    index: int,
    silhouette: Any,
    silhouette_offset: tuple[int, int],
    hsv_pixels: Any,
    camera: PinholeCamera,
    config: PaletteConfig,
) -> PerceivedObject:
    import numpy as np

    crop_mask, offset = top_face_mask(silhouette, silhouette_offset, camera, config.object_top_height_mm)
    scores = _colour_scores(hsv_pixels, config.palette)
    ranked = sorted(scores, key=lambda pair: pair[1], reverse=True)
    best_name, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    colour_name = best_name if best_score >= config.colour_min_score and best_score - runner_up >= config.colour_min_margin else None
    shape = shape_of(crop_mask, config.shape_thresholds)
    ys, xs = np.nonzero(crop_mask)
    centroid = (float(xs.mean()) + offset[0], float(ys.mean()) + offset[1])
    homography = camera.plane_homography(config.object_top_height_mm)
    pose = table_pose(centroid, homography, config.object_top_height_mm)
    rect = min_area_rect(crop_mask)
    to_table = lambda u, v: homography.image_to_board(u + offset[0], v + offset[1])  # noqa: E731
    cx, cy = rect.center_px
    angle = radians(rect.angle_deg)
    half_w, half_h = rect.width_px / 2.0, rect.height_px / 2.0
    axis_w = (cos(angle), sin(angle))
    axis_h = (-sin(angle), cos(angle))
    centre_t = to_table(cx, cy)
    end_w = to_table(cx + axis_w[0] * half_w, cy + axis_w[1] * half_w)
    end_h = to_table(cx + axis_h[0] * half_h, cy + axis_h[1] * half_h)
    side_w = 2.0 * hypot(end_w[0] - centre_t[0], end_w[1] - centre_t[1])
    side_h = 2.0 * hypot(end_h[0] - centre_t[0], end_h[1] - centre_t[1])
    if side_w <= side_h:
        short_end, grasp_width, long_side = end_w, side_w, side_h
    else:
        short_end, grasp_width, long_side = end_h, side_h, side_w
    grasp_axis = degrees(atan2(short_end[1] - centre_t[1], short_end[0] - centre_t[0])) % 180.0
    boundary = np.argwhere(crop_mask)
    corners = []
    for y, x in boundary[:: max(1, len(boundary) // 400)]:
        corners.append(to_table(float(x), float(y)))
    radius = max(hypot(x - pose.x_mm, y - pose.y_mm) for x, y in corners) if corners else 0.0
    colour = Colour(colour_name) if colour_name in {item.value for item in Colour} else None
    x0, y0 = offset
    detection = Detection(
        detection_id=f"obj{index}",
        label="object",
        bbox_px=(float(xs.min() + x0), float(ys.min() + y0), float(xs.max() + x0), float(ys.max() + y0)),
        colour=colour,
        shape=shape.shape,
        table_xy_mm=(pose.x_mm, pose.y_mm),
        diameter_mm=max(2.0 * radius, 1e-3),
    )
    return PerceivedObject(
        detection=detection,
        colour_name=colour_name,
        colour_score=best_score,
        shape=shape,
        pixel_centroid=centroid,
        area_px=int(xs.size),
        table_xy_mm=(pose.x_mm, pose.y_mm),
        grasp_axis_deg=grasp_axis,
        grasp_width_mm=grasp_width,
        long_side_mm=long_side,
        enclosing_diameter_mm=2.0 * radius,
    )


# Cups ----------------------------------------------------------------------


def _downsample(image: Any, scale: int) -> Any:
    height, width = image.shape[:2]
    height -= height % scale
    width -= width % scale
    trimmed = image[:height, :width]
    shape = (height // scale, scale, width // scale, scale) + trimmed.shape[2:]
    return trimmed.reshape(shape).mean(axis=(1, 3))


def _rim_circles(
    grey: Any,
    valid: Any,
    camera: PinholeCamera,
    config: PaletteConfig,
) -> list[tuple[float, float, float, float]]:
    """Return ``(u, v, radius, coverage)`` rim circles in full-resolution pixels."""

    import numpy as np

    scale = config.cup_scale
    # Log intensity makes the rim edge of a black cup against its own dark wall
    # as strong as a white rim against the table.
    small = np.log(_downsample(grey, scale) + config.log_edge_offset)
    small_valid = _downsample(valid.astype(float), scale) > 0.99
    smooth = _box_blur(small, 1)
    gx = np.zeros_like(smooth)
    gy = np.zeros_like(smooth)
    gx[1:-1, 1:-1] = (
        (smooth[:-2, 2:] + 2 * smooth[1:-1, 2:] + smooth[2:, 2:])
        - (smooth[:-2, :-2] + 2 * smooth[1:-1, :-2] + smooth[2:, :-2])
    ) / 8.0
    gy[1:-1, 1:-1] = (
        (smooth[2:, :-2] + 2 * smooth[2:, 1:-1] + smooth[2:, 2:])
        - (smooth[:-2, :-2] + 2 * smooth[:-2, 1:-1] + smooth[:-2, 2:])
    ) / 8.0
    magnitude = np.hypot(gx, gy)
    edges = (magnitude > config.edge_threshold) & small_valid
    ys, xs = np.nonzero(edges)
    if xs.size == 0:
        return []
    nx = gx[ys, xs] / magnitude[ys, xs]
    ny = gy[ys, xs] / magnitude[ys, xs]

    focal = (camera.fx + camera.fy) / 2.0 / scale
    height_low, height_high = config.cup_rim_height_range_mm
    depth_far = camera.position_mm[2] - height_low
    depth_near = camera.position_mm[2] - height_high
    r_min = max(4, int(focal * config.cup_outer_radius_mm[0] / depth_far))
    r_max = int(focal * config.cup_outer_radius_mm[1] / depth_near) + 1
    height, width = small.shape
    accumulator = np.zeros(height * width, dtype=np.float64)
    for radius in range(r_min, r_max + 1):
        for sign in (-1.0, 1.0):
            cx = np.round(xs + sign * radius * nx).astype(np.int64)
            cy = np.round(ys + sign * radius * ny).astype(np.int64)
            keep = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
            accumulator += np.bincount(cy[keep] * width + cx[keep], minlength=height * width) / radius
    accumulator = _box_blur(accumulator.reshape(height, width), 2)

    circles: list[tuple[float, float, float, float]] = []
    suppressed = np.zeros_like(accumulator, dtype=bool)
    order = np.argsort(accumulator, axis=None)[::-1]
    edge_angles = None
    for flat in order[: 4000]:
        cy0, cx0 = divmod(int(flat), width)
        if suppressed[cy0, cx0] or accumulator[cy0, cx0] <= 0:
            continue
        if len(circles) >= config.max_cups * 3:
            break
        dx = xs - cx0
        dy = ys - cy0
        distance = np.hypot(dx, dy)
        near = (distance >= r_min - 2) & (distance <= r_max + 2)
        if not near.any():
            suppressed[max(0, cy0 - 3):cy0 + 4, max(0, cx0 - 3):cx0 + 4] = True
            continue
        radial = np.abs((dx[near] * nx[near] + dy[near] * ny[near]) / np.maximum(distance[near], 1e-9))
        aligned_distance = distance[near][radial > 0.85]
        aligned_angle = np.arctan2(dy[near][radial > 0.85], dx[near][radial > 0.85])
        best = None
        for radius in range(r_min, r_max + 1):
            band = np.abs(aligned_distance - radius) <= config.rim_band_px
            if not band.any():
                continue
            bins = np.unique(((aligned_angle[band] + pi) / (2 * pi) * 72).astype(int) % 72)
            coverage = bins.size / 72.0
            if best is None or coverage > best[1] + 1e-9 or (abs(coverage - best[1]) < 1e-9 and radius > best[0]):
                best = (radius, coverage)
        suppress_radius = max(3, int((best[0] if best else r_min) * 0.6))
        suppressed[max(0, cy0 - suppress_radius):cy0 + suppress_radius + 1, max(0, cx0 - suppress_radius):cx0 + suppress_radius + 1] = True
        if best is None or best[1] < config.min_rim_coverage:
            continue
        # Prefer the outer rim edge when the inner one scored as well.
        radius, coverage = best
        for outer in range(radius + 1, min(r_max, radius + 8) + 1):
            band = np.abs(aligned_distance - outer) <= config.rim_band_px
            if not band.any():
                continue
            bins = np.unique(((aligned_angle[band] + pi) / (2 * pi) * 72).astype(int) % 72)
            if bins.size / 72.0 >= config.min_rim_coverage:
                radius, coverage = outer, max(coverage, bins.size / 72.0)
        circles.append(((cx0 + 0.5) * scale - 0.5, (cy0 + 0.5) * scale - 0.5, radius * scale, coverage))
    del edge_angles

    accepted: list[tuple[float, float, float, float]] = []
    for circle in sorted(circles, key=lambda item: (-item[3], -item[2])):
        if not _looks_like_rim(grey, circle, config):
            continue
        if any(_is_shadow_of(grey, circle, other, config) for other in circles if other is not circle):
            continue
        if all(hypot(circle[0] - other[0], circle[1] - other[1]) > 0.8 * max(circle[2], other[2]) for other in accepted):
            accepted.append(circle)
        if len(accepted) >= config.max_cups:
            break
    return accepted


def _looks_like_rim(grey: Any, circle, config: PaletteConfig) -> bool:
    """Reject the circular end of a cup's shadow.

    A shadow cap is darker than its surroundings all round, at table
    brightness times the ambient share. A rim faces the light, so a white or
    grey rim is not darker than what lies outside it; a black rim is, but the
    inside of a black cup is much darker than a shadow on the table.
    """

    import numpy as np

    u, v, radius, _ = circle
    height, width = grey.shape
    inside_radius = radius - max(2.0, 0.04 * radius)
    outside_radius = radius + max(3.0, 0.05 * radius)
    inside, outside = [], []
    for k in range(72):
        angle = 2 * pi * k / 72
        yi, xi = int(round(v + inside_radius * sin(angle))), int(round(u + inside_radius * cos(angle)))
        yo, xo = int(round(v + outside_radius * sin(angle))), int(round(u + outside_radius * cos(angle)))
        if 0 <= yi < height and 0 <= xi < width and 0 <= yo < height and 0 <= xo < width:
            inside.append(grey[yi, xi])
            outside.append(grey[yo, xo])
    if not inside:
        return False
    inside_values, outside_values = np.array(inside), np.array(outside)
    darker = float(np.mean(inside_values < outside_values - config.rim_contrast))
    if darker <= config.max_darker_rim_fraction:
        return True
    return _interior_mean(grey, circle) < config.black_cup_max_interior


def _interior_mean(grey: Any, circle) -> float:
    import numpy as np

    u, v, radius, _ = circle
    height, width = grey.shape
    y0, y1 = max(0, int(v - radius)), min(height, int(v + radius) + 1)
    x0, x1 = max(0, int(u - radius)), min(width, int(u + radius) + 1)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    disc = (xs - u) ** 2 + (ys - v) ** 2 <= (0.75 * radius) ** 2
    return float(grey[ys[disc], xs[disc]].mean()) if disc.any() else 1.0


def _is_shadow_of(grey: Any, circle, caster, config: PaletteConfig) -> bool:
    """Whether a dark circle is the end of the shadow cast by a larger rim circle.

    A cup's shadow lies on the table, so its circular end looks smaller than
    the rim, which is nearer the camera, and it is joined to the cup by a dark
    band (or overlaps it when the light is high).
    """

    u, v, radius, _ = circle
    cu, cv, caster_radius, _ = caster
    if caster_radius <= radius * 1.03:
        return False
    level = _interior_mean(grey, circle)
    if level >= config.shadow_max_level:
        return False
    # The inside of a black cup is darker than any shadow on the table, but a
    # black cup's own shadow is still lighter than the inside of that cup.
    if level < config.black_cup_max_interior and level <= 1.3 * _interior_mean(grey, caster):
        return False
    distance = hypot(cu - u, cv - v)
    if distance >= (radius + caster_radius) * 1.6:
        return False
    height, width = grey.shape
    for step in range(1, 20):
        t = step / 20
        x, y = u + (cu - u) * t, v + (cv - v) * t
        if hypot(x - u, y - v) <= radius or hypot(x - cu, y - cv) <= caster_radius:
            continue
        yi, xi = int(round(y)), int(round(x))
        if 0 <= yi < height and 0 <= xi < width and grey[yi, xi] >= config.shadow_max_level:
            return False
    return True


def _cup_from_circle(index: int, circle, camera: PinholeCamera, config: PaletteConfig) -> PerceivedCup:
    u, v, radius_px, coverage = circle
    height = config.assumed_rim_height_mm
    centre = camera.intersect_plane(u, v, height)
    radii = []
    for k in range(8):
        angle = 2 * pi * k / 8
        x, y = camera.intersect_plane(u + radius_px * cos(angle), v + radius_px * sin(angle), height)
        radii.append(hypot(x - centre[0], y - centre[1]))
    outer = 2.0 * sum(radii) / len(radii)
    opening = max(outer - 2.0 * config.assumed_wall_mm, 1e-3)
    detection = Detection(
        detection_id=f"cup{index}",
        label="cup",
        bbox_px=(u - radius_px, v - radius_px, u + radius_px, v + radius_px),
        colour=None,
        shape=None,
        table_xy_mm=centre,
        diameter_mm=opening,
    )
    return PerceivedCup(
        detection=detection,
        rim_centre_px=(u, v),
        rim_radius_px=radius_px,
        coverage=coverage,
        table_xy_mm=centre,
        outer_diameter_mm=outer,
        opening_diameter_mm=opening,
        assumed_rim_height_mm=height,
    )


# Entry point ---------------------------------------------------------------


def perceive(rgb: Any, camera: PinholeCamera, config: PaletteConfig | None = None) -> PerceptionResult:
    """Detect objects and cups in one calibrated top-down RGB image (H x W x 3, uint8)."""

    import numpy as np

    config = config if config is not None else PaletteConfig()
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("rgb must be an H x W x 3 image")
    if image.shape[1] != camera.width or image.shape[0] != camera.height:
        raise ValueError("image size does not match the camera calibration")
    roi = _roi_mask(camera, config.table_roi_mm, image.shape[:2])
    if roi.sum() < 1000:
        raise ValueError("the calibrated table region is not in view")
    floats = image.astype(np.float64) / 255.0
    reference = np.median(floats[roi], axis=0)
    if np.any(reference < 0.02):
        raise ValueError("table reference is too dark to white-balance")
    hsv, normalised = balanced_hsv(floats, reference, config.table_reference_level)

    saturated = (hsv[..., 1] >= config.min_saturation) & (hsv[..., 2] >= config.min_value) & roi
    saturated = open_mask(saturated, 1)
    labels, count = label_components(saturated)
    found: list[tuple[tuple[float, float], Any, tuple[int, int], Any]] = []
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        if not config.min_object_area_px <= xs.size <= config.max_object_area_px:
            continue
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        crop = labels[y0:y1 + 1, x0:x1 + 1] == label
        found.append(((float(xs.mean()), float(ys.mean())), crop, (int(x0), int(y0)), hsv[ys, xs]))
    found.sort(key=lambda item: (round(item[0][1]), item[0][0]))
    objects: list[PerceivedObject] = []
    distractors: list[PerceivedObject] = []
    for index, (_, crop, offset, pixels) in enumerate(found):
        item = _object_from_mask(index, crop, offset, pixels, camera, config)
        palette = {colour.name: colour for colour in config.palette}
        if item.colour_name is not None and not palette[item.colour_name].is_task_colour():
            distractors.append(item)
        else:
            objects.append(item)

    neutral = roi & ~dilate_mask(saturated, 4) & (hsv[..., 1] <= config.neutral_max_saturation)
    grey = normalised.mean(axis=-1)
    circles = _rim_circles(grey, neutral, camera, config)
    circles.sort(key=lambda item: (round(item[1]), item[0]))
    cups = tuple(_cup_from_circle(index, circle, camera, config) for index, circle in enumerate(circles))
    return PerceptionResult(
        objects=tuple(objects),
        distractors=tuple(distractors),
        cups=cups,
        table_reference_rgb=tuple(float(value) for value in reference),
    )


@dataclass(frozen=True, slots=True)
class ColourBlob:
    pixel_centroid: tuple[float, float]
    area_px: int
    distance_px: float


def locate_colour_blob(
    rgb: Any,
    colour_name: str,
    expected_px: tuple[float, float],
    *,
    config: PaletteConfig | None = None,
    search_radius_px: float = 120.0,
    min_area_px: int = 60,
    min_value: int | None = None,
) -> ColourBlob | None:
    """Find the region of one palette colour nearest to where it is expected.

    Used for look-then-move corrections from a camera without a table
    calibration, such as the wrist camera: the image is white-balanced against
    the median of its reasonably bright, not strongly coloured pixels, which
    are mostly table even when the light is tinted. ``min_value`` overrides
    the configured brightness floor, for a camera whose own arm can shade
    the target.
    """

    import numpy as np

    config = config if config is not None else PaletteConfig()
    palette = {colour.name: colour for colour in config.palette}
    if colour_name not in palette:
        raise ValueError(f"colour {colour_name!r} is not in the palette")
    floats = np.asarray(rgb).astype(np.float64) / 255.0
    raw = hsv_opencv(floats)
    neutral = (raw[..., 1] <= 140) & (raw[..., 2] >= 40)
    if neutral.sum() < 500:
        return None
    reference = np.maximum(np.median(floats[neutral], axis=0), 0.02)
    hsv, _ = balanced_hsv(floats, reference, config.table_reference_level)
    hue = hsv[..., 0].astype(np.int32)
    in_band = np.zeros(hue.shape, dtype=bool)
    for low, high in palette[colour_name].hue_ranges:
        in_band |= (hue >= low) & (hue <= high)
    floor = config.min_value if min_value is None else min_value
    mask = open_mask(in_band & (hsv[..., 1] >= config.min_saturation) & (hsv[..., 2] >= floor), 1)
    labels, count = label_components(mask)
    best: ColourBlob | None = None
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        if xs.size < min_area_px:
            continue
        centroid = (float(xs.mean()), float(ys.mean()))
        distance = hypot(centroid[0] - expected_px[0], centroid[1] - expected_px[1])
        if distance <= search_radius_px and (best is None or distance < best.distance_px):
            best = ColourBlob(centroid, int(xs.size), distance)
    return best
