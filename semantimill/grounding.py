"""Mask-based grounding and table-plane pose for the language task.

Pure functions on binary masks and per-pixel colour arrays. Nothing here opens
a camera, loads a model or touches a robot, and only the standard library is
used.

Conventions:

- A mask is a row-major 2-D sequence (nested lists or a NumPy array); a pixel
  belongs to the mask when its value is truthy.
- HSV arrays use OpenCV ranges: H 0..179, S and V 0..255, indexed ``hsv[y][x]``.
- Pixel coordinates refer to pixel centres, x to the right and y downwards.
  Angles are measured from +x towards +y (clockwise on screen).
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field
from enum import Enum
from math import atan2, degrees, hypot, isfinite, pi, sqrt
from numbers import Real
from typing import Any, Iterable, Sequence

from .language_task import Colour, Container, TaskSpec
from .shape_sorting import Shape
from .vision_shapes import HSVBand, PlanarHomography

Point = tuple[float, float]


def _mask_pixels(mask: Any) -> tuple[list[tuple[int, int]], int, int]:
    rows = [list(row) for row in mask]
    if not rows or not rows[0]:
        raise ValueError("mask must be a non-empty 2-D array")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("mask rows must all have the same length")
    pixels = [(x, y) for y, row in enumerate(rows) for x, value in enumerate(row) if value]
    if not pixels:
        raise ValueError("mask contains no pixels")
    return pixels, width, len(rows)


def mask_centroid(mask: Any) -> Point:
    """Mean pixel-centre position of the mask."""

    pixels, _, _ = _mask_pixels(mask)
    count = len(pixels)
    return sum(x for x, _ in pixels) / count, sum(y for _, y in pixels) / count


def mask_bbox(mask: Any) -> tuple[int, int, int, int]:
    """Inclusive pixel bounds ``(x_min, y_min, x_max, y_max)``."""

    pixels, _, _ = _mask_pixels(mask)
    xs = [x for x, _ in pixels]
    ys = [y for _, y in pixels]
    return min(xs), min(ys), max(xs), max(ys)


# Colour -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ColourBin:
    """One configured colour bin: a colour label and its HSV bands."""

    colour: Colour
    bands: tuple[HSVBand, ...]

    def __post_init__(self) -> None:
        bands = tuple(self.bands)
        if not isinstance(self.colour, Colour):
            raise ValueError("colour must be a Colour")
        if not bands or any(not isinstance(band, HSVBand) for band in bands):
            raise ValueError("each colour bin needs at least one HSVBand")
        object.__setattr__(self, "bands", bands)

    def contains(self, hue: int, saturation: int, value: int) -> bool:
        return any(
            band.lower[0] <= hue <= band.upper[0]
            and band.lower[1] <= saturation <= band.upper[1]
            and band.lower[2] <= value <= band.upper[2]
            for band in self.bands
        )


@dataclass(frozen=True, slots=True)
class ColourEstimate:
    """Best colour bin for a mask. ``colour`` is None when the evidence is weak."""

    colour: Colour | None
    score: float
    scores: tuple[tuple[Colour, float], ...]

    @property
    def label(self) -> str:
        return self.colour.value if self.colour is not None else "unknown"


def hsv_from_rgb(rgb: Any) -> list[list[tuple[int, int, int]]]:
    """Convert a row-major RGB array (0..255 per channel) to OpenCV-range HSV."""

    result = []
    for row in rgb:
        converted = []
        for pixel in row:
            red, green, blue = (float(channel) / 255.0 for channel in pixel)
            hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
            converted.append((round(hue * 180.0) % 180, round(saturation * 255.0), round(value * 255.0)))
        result.append(converted)
    return result


def _fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return float(value)


def colour_of(
    mask: Any,
    hsv: Any,
    bins: Iterable[ColourBin],
    *,
    min_score: float = 0.6,
    min_margin: float = 0.2,
) -> ColourEstimate:
    """Score every configured bin by the fraction of masked pixels it contains.

    The best bin is returned only when its score reaches ``min_score`` and
    beats the runner-up by ``min_margin``; otherwise the colour is unknown.
    """

    bins = tuple(bins)
    if not bins or any(not isinstance(item, ColourBin) for item in bins):
        raise ValueError("bins must be a non-empty sequence of ColourBin")
    if len({item.colour for item in bins}) != len(bins):
        raise ValueError("each colour may have only one bin")
    min_score = _fraction(min_score, "min_score")
    min_margin = _fraction(min_margin, "min_margin")
    pixels, width, height = _mask_pixels(mask)
    hsv_rows = [list(row) for row in hsv]
    if len(hsv_rows) != height or any(len(row) != width for row in hsv_rows):
        raise ValueError("hsv must have the same height and width as the mask")

    counts = [0] * len(bins)
    for x, y in pixels:
        hue, saturation, value = (int(channel) for channel in hsv_rows[y][x])
        for index, item in enumerate(bins):
            if item.contains(hue, saturation, value):
                counts[index] += 1
    scores = tuple((item.colour, count / len(pixels)) for item, count in zip(bins, counts))
    ranked = sorted(scores, key=lambda pair: pair[1], reverse=True)
    best_colour, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score < min_score or best_score - runner_up < min_margin:
        return ColourEstimate(None, best_score, scores)
    return ColourEstimate(best_colour, best_score, scores)


# Geometry -----------------------------------------------------------------


def _cross(origin: Point, first: Point, second: Point) -> float:
    return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (
        second[0] - origin[0]
    )


def _convex_hull(points: Iterable[Point]) -> list[Point]:
    unique = sorted(set(points))
    if len(unique) <= 2:
        return unique
    lower: list[Point] = []
    for point in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[Point] = []
    for point in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _pixel_hull(pixels: Sequence[tuple[int, int]]) -> list[Point]:
    """Convex hull of the pixel squares (corners at centre +/- 0.5)."""

    extremes: dict[int, list[int]] = {}
    for x, y in pixels:
        bounds = extremes.setdefault(y, [x, x])
        bounds[0] = min(bounds[0], x)
        bounds[1] = max(bounds[1], x)
    corners = []
    for y, (x_min, x_max) in extremes.items():
        corners.extend(
            (
                (x_min - 0.5, y - 0.5),
                (x_min - 0.5, y + 0.5),
                (x_max + 0.5, y - 0.5),
                (x_max + 0.5, y + 0.5),
            )
        )
    return _convex_hull(corners)


def _polygon_area(polygon: Sequence[Point]) -> float:
    total = 0.0
    for index, (x0, y0) in enumerate(polygon):
        x1, y1 = polygon[(index + 1) % len(polygon)]
        total += x0 * y1 - x1 * y0
    return abs(total) / 2.0


def _polygon_perimeter(polygon: Sequence[Point]) -> float:
    return sum(
        hypot(polygon[(index + 1) % len(polygon)][0] - x, polygon[(index + 1) % len(polygon)][1] - y)
        for index, (x, y) in enumerate(polygon)
    )


def _segment_distance(point: Point, start: Point, end: Point) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return hypot(point[0] - start[0], point[1] - start[1])
    t = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared))
    return hypot(point[0] - start[0] - t * dx, point[1] - start[1] - t * dy)


def _simplify_chain(chain: Sequence[Point], epsilon: float) -> list[Point]:
    if len(chain) <= 2:
        return list(chain)
    distances = [_segment_distance(point, chain[0], chain[-1]) for point in chain[1:-1]]
    farthest = max(range(len(distances)), key=distances.__getitem__)
    if distances[farthest] <= epsilon:
        return [chain[0], chain[-1]]
    split = farthest + 1
    return _simplify_chain(chain[: split + 1], epsilon)[:-1] + _simplify_chain(chain[split:], epsilon)


def _simplify_closed(polygon: Sequence[Point], epsilon: float) -> list[Point]:
    """Douglas-Peucker on a closed polygon, split at two far-apart vertices."""

    count = len(polygon)
    if count <= 3:
        return list(polygon)
    centre_x = sum(x for x, _ in polygon) / count
    centre_y = sum(y for _, y in polygon) / count
    first = max(range(count), key=lambda i: (polygon[i][0] - centre_x) ** 2 + (polygon[i][1] - centre_y) ** 2)
    second = max(
        range(count),
        key=lambda i: (polygon[i][0] - polygon[first][0]) ** 2 + (polygon[i][1] - polygon[first][1]) ** 2,
    )
    ordered = list(polygon[first:]) + list(polygon[:first])
    split = (second - first) % count
    left = _simplify_chain(ordered[: split + 1], epsilon)
    right = _simplify_chain(ordered[split:] + [ordered[0]], epsilon)
    return left[:-1] + right[:-1]


def _triangle_area(a: Point, b: Point, c: Point) -> float:
    return abs(_cross(a, b, c)) / 2.0


def _max_inscribed_triangle_area(polygon: Sequence[Point]) -> float:
    """Largest triangle with vertices on a convex polygon, O(n^2)."""

    count = len(polygon)
    best = 0.0
    for i in range(count - 2):
        k = i + 2
        for j in range(i + 1, count - 1):
            k = max(k, j + 1)
            while k + 1 < count and _triangle_area(polygon[i], polygon[j], polygon[k + 1]) >= _triangle_area(
                polygon[i], polygon[j], polygon[k]
            ):
                k += 1
            best = max(best, _triangle_area(polygon[i], polygon[j], polygon[k]))
    return best


@dataclass(frozen=True, slots=True)
class RotatedRect:
    """Minimum-area rectangle. ``width_px`` runs along ``angle_deg``, in [0, 90)."""

    center_px: Point
    width_px: float
    height_px: float
    angle_deg: float


def _min_area_rect(hull: Sequence[Point]) -> RotatedRect:
    best: tuple[float, float, float, float, Point] | None = None
    for index, start in enumerate(hull):
        end = hull[(index + 1) % len(hull)]
        length = hypot(end[0] - start[0], end[1] - start[1])
        if length == 0:
            continue
        ux, uy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
        along = [x * ux + y * uy for x, y in hull]
        across = [-x * uy + y * ux for x, y in hull]
        width = max(along) - min(along)
        height = max(across) - min(across)
        area = width * height
        angle = degrees(atan2(uy, ux)) % 180.0
        if angle >= 90.0:
            angle -= 90.0
            width, height = height, width
        if angle >= 90.0 - 1e-9:
            angle = 0.0
        mid_along = (max(along) + min(along)) / 2.0
        mid_across = (max(across) + min(across)) / 2.0
        centre = (mid_along * ux - mid_across * uy, mid_along * uy + mid_across * ux)
        key = (area, angle)
        if best is None or key < best[:2]:
            best = (area, angle, width, height, centre)
    if best is None:
        raise ValueError("mask has no extent")
    _, angle, width, height, centre = best
    return RotatedRect(centre, width, height, angle)


def min_area_rect(mask: Any) -> RotatedRect:
    """Minimum-area rectangle around the mask's pixel squares."""

    pixels, _, _ = _mask_pixels(mask)
    return _min_area_rect(_pixel_hull(pixels))


def orientation_deg(mask: Any) -> float:
    """Minimum-area-rectangle edge angle in degrees, normalised to [0, 90).

    The rectangle is symmetric under a 90 degree turn, so the angle is
    reported modulo 90. Use :func:`min_area_rect` to tell the long side from
    the short side. The value is meaningless for discs.
    """

    return min_area_rect(mask).angle_deg


# Shape --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShapeThresholds:
    min_area_px: int = 50
    min_solidity: float = 0.8
    polygon_epsilon_ratio: float = 0.035
    circle_residual_tolerance: float = 0.08
    square_fill_tolerance: float = 0.15
    triangle_fill_tolerance: float = 0.3
    max_square_aspect: float = 1.4
    wrong_vertex_count_factor: float = 0.5
    min_confidence: float = 0.6
    min_margin: float = 0.15

    def __post_init__(self) -> None:
        if isinstance(self.min_area_px, bool) or not isinstance(self.min_area_px, int) or self.min_area_px < 1:
            raise ValueError("min_area_px must be a positive integer")
        for name in ("min_solidity", "wrong_vertex_count_factor", "min_confidence", "min_margin"):
            _fraction(getattr(self, name), name)
        for name in (
            "polygon_epsilon_ratio",
            "circle_residual_tolerance",
            "square_fill_tolerance",
            "triangle_fill_tolerance",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isfinite(self.max_square_aspect) or self.max_square_aspect <= 1:
            raise ValueError("max_square_aspect must be greater than one")


@dataclass(frozen=True, slots=True)
class ShapeEstimate:
    """Shape evidence for one mask. ``shape`` is None when the evidence is weak."""

    shape: Shape | None
    confidence: float
    scores: tuple[tuple[Shape, float], ...]
    vertex_count: int
    circularity: float
    solidity: float
    aspect_ratio: float
    reason: str | None = None

    @property
    def label(self) -> str:
        return self.shape.value if self.shape is not None else "unknown"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def shape_of(mask: Any, thresholds: ShapeThresholds | None = None) -> ShapeEstimate:
    """Classify a mask as circle, square or triangle, or report it unknown.

    Evidence: polygon vertex count after Douglas-Peucker simplification,
    circularity of the convex hull, and one fit residual per shape model
    (radial spread for the circle, minimum-rectangle fill and aspect for the
    square, largest-inscribed-triangle fill for the triangle). A model whose
    vertex count disagrees is down-weighted. The best score is the
    confidence; below ``min_confidence``, or within ``min_margin`` of the
    runner-up, the shape is unknown.
    """

    limits = thresholds if thresholds is not None else ShapeThresholds()
    if not isinstance(limits, ShapeThresholds):
        raise ValueError("thresholds must be ShapeThresholds")
    pixels, _, _ = _mask_pixels(mask)
    solidity = len(pixels) / _polygon_area(_pixel_hull(pixels))
    # Shape models are fitted to the hull of pixel centres: the pixel-square
    # hull adds a half-pixel border that rounds sharp corners.
    hull = _convex_hull((float(x), float(y)) for x, y in pixels)
    if len(hull) < 3 or _polygon_area(hull) <= 0:
        return ShapeEstimate(None, 0.0, (), len(hull), 0.0, solidity, float("inf"), "mask is degenerate")
    hull_area = _polygon_area(hull)
    perimeter = _polygon_perimeter(hull)
    circularity = 4.0 * pi * hull_area / (perimeter * perimeter)
    polygon = _simplify_closed(hull, limits.polygon_epsilon_ratio * perimeter)
    vertex_count = len(polygon)
    rect = _min_area_rect(hull)
    aspect = max(rect.width_px, rect.height_px) / max(min(rect.width_px, rect.height_px), 1e-9)

    def unknown(reason: str, confidence: float = 0.0, scores=()) -> ShapeEstimate:
        return ShapeEstimate(None, confidence, scores, vertex_count, circularity, solidity, aspect, reason)

    if len(pixels) < limits.min_area_px:
        return unknown(f"mask area {len(pixels)} px is below {limits.min_area_px} px")
    if solidity < limits.min_solidity:
        return unknown(f"solidity {solidity:.3f} is below {limits.min_solidity:.3f}")

    centre_x = sum(x for x, _ in pixels) / len(pixels)
    centre_y = sum(y for _, y in pixels) / len(pixels)
    radii = [hypot(x - centre_x, y - centre_y) for x, y in hull]
    mean_radius = sum(radii) / len(radii)
    radial_residual = sqrt(sum((r - mean_radius) ** 2 for r in radii) / len(radii)) / mean_radius
    rect_fill = hull_area / max(rect.width_px * rect.height_px, 1e-9)
    triangle_fill = _max_inscribed_triangle_area(hull) / hull_area
    penalty = limits.wrong_vertex_count_factor

    circle = _clamp01(1.0 - radial_residual / limits.circle_residual_tolerance)
    circle *= 1.0 if vertex_count >= 5 else penalty
    square = _clamp01(1.0 - (1.0 - rect_fill) / limits.square_fill_tolerance)
    square *= _clamp01(1.0 - (aspect - 1.0) / (limits.max_square_aspect - 1.0))
    square *= 1.0 if vertex_count == 4 else penalty
    triangle = _clamp01(1.0 - (1.0 - triangle_fill) / limits.triangle_fill_tolerance)
    triangle *= 1.0 if vertex_count == 3 else penalty

    scores = ((Shape.CIRCLE, circle), (Shape.SQUARE, square), (Shape.TRIANGLE, triangle))
    ranked = sorted(scores, key=lambda pair: pair[1], reverse=True)
    best_shape, best = ranked[0]
    if best < limits.min_confidence:
        return unknown(f"best shape score {best:.3f} is below {limits.min_confidence:.3f}", best, scores)
    if best - ranked[1][1] < limits.min_margin:
        return unknown(f"shape scores {best:.3f} and {ranked[1][1]:.3f} are too close", best, scores)
    return ShapeEstimate(best_shape, best, scores, vertex_count, circularity, solidity, aspect)


# Matching -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Detection:
    """One detector output with attributes measured on its mask.

    ``colour`` or ``shape`` is None when the mask check could not decide.
    ``table_xy_mm`` is the table-frame centre. ``diameter_mm`` is the
    enclosing-circle diameter of an object's footprint, or the inner opening
    diameter of a container. Both are None when not measured.
    """

    detection_id: str
    label: str
    bbox_px: tuple[float, float, float, float]
    colour: Colour | None
    shape: Shape | None
    mask: Any = field(default=None, repr=False, compare=False)
    table_xy_mm: tuple[float, float] | None = None
    diameter_mm: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.detection_id, str) or not self.detection_id.strip():
            raise ValueError("detection_id must be a non-empty string")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("label must be a non-empty string")
        bbox = tuple(self.bbox_px)
        if len(bbox) != 4 or any(
            isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) for value in bbox
        ):
            raise ValueError("bbox_px must contain four finite numbers")
        if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
            raise ValueError("bbox_px must be (x_min, y_min, x_max, y_max)")
        if self.colour is not None and not isinstance(self.colour, Colour):
            raise ValueError("colour must be a Colour or None")
        if self.shape is not None and not isinstance(self.shape, Shape):
            raise ValueError("shape must be a Shape or None")
        if self.table_xy_mm is not None:
            position = tuple(self.table_xy_mm)
            if len(position) != 2 or any(
                isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) for value in position
            ):
                raise ValueError("table_xy_mm must be two finite numbers or None")
            object.__setattr__(self, "table_xy_mm", position)
        if self.diameter_mm is not None and (
            isinstance(self.diameter_mm, bool)
            or not isinstance(self.diameter_mm, Real)
            or not isfinite(self.diameter_mm)
            or self.diameter_mm <= 0
        ):
            raise ValueError("diameter_mm must be finite and positive or None")
        object.__setattr__(self, "bbox_px", bbox)

    @property
    def normalized_label(self) -> str:
        return " ".join(self.label.casefold().split())


def detection_from_mask(
    detection_id: str,
    label: str,
    mask: Any,
    hsv: Any,
    bins: Iterable[ColourBin],
    *,
    shape_thresholds: ShapeThresholds | None = None,
) -> Detection:
    """Build a :class:`Detection` by running the colour and shape checks on its mask."""

    return Detection(
        detection_id=detection_id,
        label=label,
        bbox_px=mask_bbox(mask),
        colour=colour_of(mask, hsv, bins).colour,
        shape=shape_of(mask, shape_thresholds).shape,
        mask=mask,
    )


class GroundingRefusalReason(str, Enum):
    NO_MATCH = "no_match"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED_ATTRIBUTE = "unresolved_attribute"


class GroundingRefused(ValueError):
    """Raised when grounding cannot name exactly one detection."""

    def __init__(
        self,
        role: str,
        reason: GroundingRefusalReason,
        candidate_ids: tuple[str, ...],
        message: str,
    ):
        super().__init__(message)
        self.role = role
        self.reason = reason
        self.candidate_ids = candidate_ids


_CONTAINER_LABELS = frozenset(item.value for item in Container)


def _partition(
    pool: Sequence[Detection], requirements: Sequence[tuple[str, Any, Any]]
) -> tuple[list[Detection], list[Detection]]:
    """Split candidates into definite matches and ones an unknown attribute leaves open."""

    definite: list[Detection] = []
    possible: list[Detection] = []
    for detection in pool:
        unknown = False
        contradicted = False
        for _, expected, getter in requirements:
            observed = getter(detection)
            if observed is None:
                unknown = True
            elif observed != expected:
                contradicted = True
        if contradicted:
            continue
        (possible if unknown else definite).append(detection)
    return definite, possible


def _match_unique(
    role: str,
    description: str,
    pool: Sequence[Detection],
    requirements: Sequence[tuple[str, Any, Any]],
    *,
    allow_several: bool = False,
) -> list[Detection]:
    definite, possible = _partition(pool, requirements)
    ids = tuple(item.detection_id for item in definite + possible)
    if len(definite) > 1 and not allow_several:
        raise GroundingRefused(
            role,
            GroundingRefusalReason.AMBIGUOUS,
            ids,
            f"{len(definite)} detections match the {role} '{description}': {', '.join(ids)}",
        )
    if possible:
        unresolved = ", ".join(item.detection_id for item in possible)
        raise GroundingRefused(
            role,
            GroundingRefusalReason.UNRESOLVED_ATTRIBUTE,
            ids,
            f"cannot rule out {unresolved} as the {role} '{description}' because an attribute is unknown",
        )
    if not definite:
        raise GroundingRefused(
            role, GroundingRefusalReason.NO_MATCH, (), f"no detection matches the {role} '{description}'"
        )
    return definite


def _check_inputs(spec: Any, detections: Iterable[Detection]) -> tuple[Detection, ...]:
    if not isinstance(spec, TaskSpec):
        raise ValueError("spec must be a TaskSpec")
    detections = tuple(detections)
    if any(not isinstance(item, Detection) for item in detections):
        raise ValueError("detections must contain Detection values")
    ids = [item.detection_id for item in detections]
    if len(ids) != len(set(ids)):
        raise ValueError("detection ids must be unique")
    return detections


def match_referent(spec: TaskSpec, detections: Iterable[Detection]) -> Detection:
    """Return the single detection that matches the referent, or refuse.

    Detections labelled as a container are not referent candidates. A
    detection whose required colour or shape is unknown blocks the match,
    because it might be the referent.
    """

    detections = _check_inputs(spec, detections)
    referent = spec.referent
    requirements = []
    if referent.colour is not None:
        requirements.append(("colour", referent.colour, lambda item: item.colour))
    if referent.shape is not None:
        requirements.append(("shape", referent.shape, lambda item: item.shape))
    if referent.category is not None:
        category = " ".join(referent.category.casefold().split())
        requirements.append(("category", category, lambda item: item.normalized_label))
    description = " ".join(
        value
        for value in (
            referent.colour.value if referent.colour else None,
            referent.shape.value if referent.shape else None,
            referent.category,
        )
        if value
    )
    pool = [item for item in detections if item.normalized_label not in _CONTAINER_LABELS]
    return _match_unique("referent", description, pool, requirements)[0]


DEFAULT_CLEARANCE_TIE_MM = 5.0
DEFAULT_DISTANCE_TIE_MM = 10.0
# How far measured differences between two cups, in clearance and in distance
# to the referent, may be from the true ones. Choices that depend on a
# difference this close to a tie margin are ties.
DEFAULT_CLEARANCE_UNCERTAINTY_MM = 3.5
DEFAULT_DISTANCE_UNCERTAINTY_MM = 5.0


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def choose_destination(
    referent_diameter_mm: float,
    referent_xy_mm: Point,
    containers: Iterable[tuple[str, float, Point]],
    *,
    clearance_tie_mm: float = DEFAULT_CLEARANCE_TIE_MM,
    distance_tie_mm: float = DEFAULT_DISTANCE_TIE_MM,
    clearance_uncertainty_mm: float = DEFAULT_CLEARANCE_UNCERTAINTY_MM,
    distance_uncertainty_mm: float = DEFAULT_DISTANCE_UNCERTAINTY_MM,
) -> str:
    """Pick one container by a fixed rule, or refuse.

    ``containers`` holds ``(container_id, opening_diameter_mm, (x_mm, y_mm))``.
    Containers the referent does not fit through are dropped. Among the rest,
    the one with the most clearance (opening minus referent diameter) wins.
    Containers within ``clearance_tie_mm`` of the best clearance count as
    equally roomy; among those the nearest to the referent wins. If the two
    nearest are within ``distance_tie_mm`` of each other, the choice is refused.

    The uncertainties are how far measured differences in clearance and in
    distance may be from the true ones. The choice is refused unless it is the
    same with the clearance margin narrowed and widened by its uncertainty,
    and the distance margin is widened by its uncertainty. The same rule
    labels simulator truth, so a choice this close to a margin is a tie there
    too. With both zero the rule is applied to the values as given.
    """

    referent_diameter_mm = _positive(referent_diameter_mm, "referent_diameter_mm")
    clearance_tie_mm = _positive(clearance_tie_mm, "clearance_tie_mm")
    distance_tie_mm = _positive(distance_tie_mm, "distance_tie_mm")
    clearance_uncertainty_mm = _positive(clearance_uncertainty_mm, "clearance_uncertainty_mm")
    distance_uncertainty_mm = _positive(distance_uncertainty_mm, "distance_uncertainty_mm")
    ref_x, ref_y = (float(value) for value in referent_xy_mm)
    candidates = []
    for container_id, opening_mm, (x_mm, y_mm) in containers:
        clearance = _positive(opening_mm, "opening_diameter_mm") - referent_diameter_mm
        candidates.append((container_id, clearance, hypot(float(x_mm) - ref_x, float(y_mm) - ref_y)))
    if not candidates:
        raise GroundingRefused("destination", GroundingRefusalReason.NO_MATCH, (), "no container to choose from")
    fitting = [item for item in candidates if item[1] > 0]
    if not fitting:
        ids = tuple(item[0] for item in candidates)
        raise GroundingRefused(
            "destination",
            GroundingRefusalReason.NO_MATCH,
            ids,
            f"the referent ({referent_diameter_mm:.1f} mm) does not fit into {', '.join(ids)}",
        )
    best_clearance = max(item[1] for item in fitting)
    distance_margin = distance_tie_mm + distance_uncertainty_mm
    choices = set()
    for clearance_margin in sorted({max(clearance_tie_mm - clearance_uncertainty_mm, 0.0), clearance_tie_mm + clearance_uncertainty_mm}):
        roomy = sorted(
            (item for item in fitting if best_clearance - item[1] <= clearance_margin),
            key=lambda item: (item[2], item[0]),
        )
        if len(roomy) > 1 and roomy[1][2] - roomy[0][2] <= distance_margin:
            ids = tuple(item[0] for item in roomy)
            raise GroundingRefused(
                "destination",
                GroundingRefusalReason.AMBIGUOUS,
                ids,
                f"containers {', '.join(ids)} give similar clearance and are at similar distances from the referent",
            )
        choices.add(roomy[0][0])
    if len(choices) > 1:
        ids = tuple(sorted(choices))
        raise GroundingRefused(
            "destination",
            GroundingRefusalReason.AMBIGUOUS,
            ids,
            f"choosing between {', '.join(ids)} depends on a clearance difference within the measurement uncertainty",
        )
    return choices.pop()


def match_destination(
    spec: TaskSpec,
    detections: Iterable[Detection],
    referent: Detection | None = None,
    *,
    clearance_tie_mm: float = DEFAULT_CLEARANCE_TIE_MM,
    distance_tie_mm: float = DEFAULT_DISTANCE_TIE_MM,
    clearance_uncertainty_mm: float = DEFAULT_CLEARANCE_UNCERTAINTY_MM,
    distance_uncertainty_mm: float = DEFAULT_DISTANCE_UNCERTAINTY_MM,
) -> Detection:
    """Return the destination detection, or refuse.

    With one matching container it is returned, unless the referent's measured
    diameter shows it does not fit. With several, :func:`choose_destination`
    decides, with the given measurement uncertainties; this needs the matched
    ``referent`` and measured diameters and table positions for the referent
    and every candidate container.
    """

    detections = _check_inputs(spec, detections)
    if referent is not None and not isinstance(referent, Detection):
        raise ValueError("referent must be a Detection or None")
    destination = spec.destination
    requirements = []
    if destination.colour is not None:
        requirements.append(("colour", destination.colour, lambda item: item.colour))
    description = " ".join(
        value for value in (destination.colour.value if destination.colour else None, destination.category.value) if value
    )
    pool = [item for item in detections if item.normalized_label == destination.category.value]
    matches = _match_unique("destination", description, pool, requirements, allow_several=True)
    ids = tuple(item.detection_id for item in matches)
    if len(matches) == 1:
        container = matches[0]
        if (
            referent is not None
            and referent.diameter_mm is not None
            and container.diameter_mm is not None
            and referent.diameter_mm >= container.diameter_mm
        ):
            raise GroundingRefused(
                "destination",
                GroundingRefusalReason.NO_MATCH,
                ids,
                f"the referent ({referent.diameter_mm:.1f} mm) does not fit into {container.detection_id}",
            )
        return container
    if referent is None:
        raise GroundingRefused(
            "destination",
            GroundingRefusalReason.AMBIGUOUS,
            ids,
            f"{len(matches)} detections match the destination '{description}'; "
            "pass the matched referent so one can be chosen",
        )
    missing = [
        item.detection_id
        for item in (referent, *matches)
        if item.diameter_mm is None or item.table_xy_mm is None
    ]
    if missing:
        raise GroundingRefused(
            "destination",
            GroundingRefusalReason.UNRESOLVED_ATTRIBUTE,
            ids,
            f"cannot choose between {', '.join(ids)}: no measured size or position for {', '.join(missing)}",
        )
    chosen = choose_destination(
        referent.diameter_mm,
        referent.table_xy_mm,
        ((item.detection_id, item.diameter_mm, item.table_xy_mm) for item in matches),
        clearance_tie_mm=clearance_tie_mm,
        distance_tie_mm=distance_tie_mm,
        clearance_uncertainty_mm=clearance_uncertainty_mm,
        distance_uncertainty_mm=distance_uncertainty_mm,
    )
    return next(item for item in matches if item.detection_id == chosen)


# Pose ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TablePose:
    """Position in the homography's table frame, in millimetres."""

    x_mm: float
    y_mm: float
    z_mm: float


def table_pose(
    centroid_px: Point,
    homography: PlanarHomography,
    object_top_height_mm: float,
    *,
    height_tolerance_mm: float = 0.5,
) -> TablePose:
    """Map a pixel centroid to table-frame millimetres at the object-top height.

    A planar homography is only valid for the plane it was calibrated on, so
    the homography's ``plane_z_mm`` must equal the object-top height within
    ``height_tolerance_mm``. Otherwise the call is refused rather than
    returning a position with uncorrected parallax.
    """

    if not isinstance(homography, PlanarHomography):
        raise ValueError("homography must be a PlanarHomography")
    if (
        isinstance(object_top_height_mm, bool)
        or not isinstance(object_top_height_mm, Real)
        or not isfinite(object_top_height_mm)
    ):
        raise ValueError("object_top_height_mm must be a finite number")
    if not isfinite(height_tolerance_mm) or height_tolerance_mm < 0:
        raise ValueError("height_tolerance_mm must be finite and non-negative")
    if abs(object_top_height_mm - homography.plane_z_mm) > height_tolerance_mm:
        raise ValueError(
            f"homography is calibrated for z = {homography.plane_z_mm:.2f} mm, not the object-top "
            f"height {object_top_height_mm:.2f} mm; calibrate a homography at that height"
        )
    point = tuple(centroid_px)
    if len(point) != 2:
        raise ValueError("centroid_px must be an (x, y) pair")
    x_mm, y_mm = homography.image_to_board(float(point[0]), float(point[1]))
    return TablePose(x_mm, y_mm, float(object_top_height_mm))


def _invert_3x3(matrix: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    (a, b, c), (d, e, f), (g, h, i) = matrix
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(determinant) < 1e-12:
        raise ValueError("homography matrix is not invertible")
    return (
        ((e * i - f * h) / determinant, (c * h - b * i) / determinant, (b * f - c * e) / determinant),
        ((f * g - d * i) / determinant, (a * i - c * g) / determinant, (c * d - a * f) / determinant),
        ((d * h - e * g) / determinant, (b * g - a * h) / determinant, (a * e - b * d) / determinant),
    )


def table_to_pixel(point_mm: Point, homography: PlanarHomography) -> Point:
    """Inverse of the homography: table-frame millimetres to a pixel position."""

    if not isinstance(homography, PlanarHomography):
        raise ValueError("homography must be a PlanarHomography")
    x, y = (float(value) for value in point_mm)
    if not isfinite(x) or not isfinite(y):
        raise ValueError("table coordinates must be finite")
    inverse = _invert_3x3(homography.matrix)
    denominator = inverse[2][0] * x + inverse[2][1] * y + inverse[2][2]
    if abs(denominator) < 1e-12:
        raise ValueError("table point maps to infinity in this calibration")
    return (
        (inverse[0][0] * x + inverse[0][1] * y + inverse[0][2]) / denominator,
        (inverse[1][0] * x + inverse[1][1] * y + inverse[1][2]) / denominator,
    )
