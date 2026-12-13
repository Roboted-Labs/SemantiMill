"""Pinhole camera model in table-frame millimetres.

Standard library only. The camera frame follows the MuJoCo convention: x points
to the image right, y to the image top, and the camera looks along -z. Pixel
coordinates refer to pixel centres (x right, y down), as in
:mod:`semantimill.grounding`.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, radians, sin, sqrt
from typing import Sequence

from .vision_shapes import PlanarHomography

Vec3 = tuple[float, float, float]


def _vec3(value: Sequence[float], name: str) -> Vec3:
    items = tuple(float(item) for item in value)
    if len(items) != 3 or not all(isfinite(item) for item in items):
        raise ValueError(f"{name} must contain three finite numbers")
    return items  # type: ignore[return-value]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _normalise(a: Sequence[float]) -> Vec3:
    norm = sqrt(_dot(a, a))
    if norm < 1e-12:
        raise ValueError("cannot normalise a zero vector")
    return (a[0] / norm, a[1] / norm, a[2] / norm)


def rotation_xyz_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[Vec3, Vec3, Vec3]:
    """Rows of ``Rx(roll) @ Ry(pitch) @ Rz(yaw)``."""

    a, b, c = radians(roll_deg), radians(pitch_deg), radians(yaw_deg)
    ca, sa, cb, sb, cc, sc = cos(a), sin(a), cos(b), sin(b), cos(c), sin(c)
    rx = ((1.0, 0.0, 0.0), (0.0, ca, -sa), (0.0, sa, ca))
    ry = ((cb, 0.0, sb), (0.0, 1.0, 0.0), (-sb, 0.0, cb))
    rz = ((cc, -sc, 0.0), (sc, cc, 0.0), (0.0, 0.0, 1.0))
    return _matmul(_matmul(rx, ry), rz)


def _matmul(left, right) -> tuple[Vec3, Vec3, Vec3]:
    return tuple(
        tuple(sum(left[i][k] * right[k][j] for k in range(3)) for j in range(3)) for i in range(3)
    )  # type: ignore[return-value]


def _invert_3x3(matrix) -> tuple[Vec3, Vec3, Vec3]:
    (a, b, c), (d, e, f), (g, h, i) = matrix
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(determinant) < 1e-18:
        raise ValueError("matrix is not invertible")
    return (
        ((e * i - f * h) / determinant, (c * h - b * i) / determinant, (b * f - c * e) / determinant),
        ((f * g - d * i) / determinant, (a * i - c * g) / determinant, (c * d - a * f) / determinant),
        ((d * h - e * g) / determinant, (b * g - a * h) / determinant, (a * e - b * d) / determinant),
    )


@dataclass(frozen=True, slots=True)
class PinholeCamera:
    """Intrinsics in pixels and a camera pose in table-frame millimetres.

    ``axes`` holds the camera x, y and z axes expressed in the table frame
    (the columns of the camera-to-table rotation).
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    position_mm: Vec3
    axes: tuple[Vec3, Vec3, Vec3]

    def __post_init__(self) -> None:
        for name in ("width", "height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("fx", "fy", "cx", "cy"):
            value = float(getattr(self, name))
            if not isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("focal lengths must be positive")
        object.__setattr__(self, "position_mm", _vec3(self.position_mm, "position_mm"))
        axes = tuple(_vec3(axis, "camera axis") for axis in self.axes)
        if len(axes) != 3:
            raise ValueError("axes must hold three vectors")
        for i in range(3):
            for j in range(3):
                if abs(_dot(axes[i], axes[j]) - (1.0 if i == j else 0.0)) > 1e-6:
                    raise ValueError("camera axes must be orthonormal")
        if _dot(_cross(axes[0], axes[1]), axes[2]) < 0:
            raise ValueError("camera axes must be right-handed")
        object.__setattr__(self, "axes", axes)

    def to_camera(self, point_mm: Sequence[float]) -> Vec3:
        offset = tuple(float(point_mm[i]) - self.position_mm[i] for i in range(3))
        return (_dot(self.axes[0], offset), _dot(self.axes[1], offset), _dot(self.axes[2], offset))

    def project(self, point_mm: Sequence[float]) -> tuple[float, float]:
        x, y, z = self.to_camera(point_mm)
        depth = -z
        if depth <= 1e-9:
            raise ValueError("point is behind the camera")
        return self.cx + self.fx * x / depth, self.cy - self.fy * y / depth

    def depth_of(self, point_mm: Sequence[float]) -> float:
        return -self.to_camera(point_mm)[2]

    def ray(self, u: float, v: float) -> Vec3:
        """Unit viewing direction, in the table frame, through pixel ``(u, v)``."""

        x = (float(u) - self.cx) / self.fx
        y = -(float(v) - self.cy) / self.fy
        direction = tuple(self.axes[0][i] * x + self.axes[1][i] * y - self.axes[2][i] for i in range(3))
        return _normalise(direction)

    def intersect_plane(self, u: float, v: float, z_mm: float) -> tuple[float, float]:
        """Table-frame ``(x, y)`` where the ray through ``(u, v)`` meets ``z = z_mm``."""

        direction = self.ray(u, v)
        if abs(direction[2]) < 1e-9:
            raise ValueError("ray is parallel to the plane")
        t = (float(z_mm) - self.position_mm[2]) / direction[2]
        if t <= 0:
            raise ValueError("plane is behind the camera")
        return self.position_mm[0] + t * direction[0], self.position_mm[1] + t * direction[1]

    def vanishing_point(self, direction: Sequence[float]) -> tuple[float, float]:
        d = _normalise(direction)
        x, y, z = _dot(self.axes[0], d), _dot(self.axes[1], d), _dot(self.axes[2], d)
        if -z <= 1e-9:
            raise ValueError("direction does not point into the image")
        return self.cx + self.fx * x / -z, self.cy - self.fy * y / -z

    def plane_homography(self, z_mm: float) -> PlanarHomography:
        """Exact image-to-table homography for the horizontal plane ``z = z_mm``."""

        origin = (-self.position_mm[0], -self.position_mm[1], float(z_mm) - self.position_mm[2])
        a0, a1, a2 = self.axes
        row_w = (-a2[0], -a2[1], -_dot(a2, origin))
        row_x = (a0[0], a0[1], _dot(a0, origin))
        row_y = (a1[0], a1[1], _dot(a1, origin))
        forward = (
            tuple(self.fx * row_x[i] + self.cx * row_w[i] for i in range(3)),
            tuple(-self.fy * row_y[i] + self.cy * row_w[i] for i in range(3)),
            row_w,
        )
        inverse = _invert_3x3(forward)
        scale = inverse[2][2] if abs(inverse[2][2]) > 1e-12 else 1.0
        matrix = tuple(tuple(value / scale for value in row) for row in inverse)
        return PlanarHomography(matrix=matrix, plane_z_mm=float(z_mm), max_reprojection_error_mm=0.0)

    def with_offsets(
        self,
        *,
        position_offset_mm: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_offset_deg: Sequence[float] = (0.0, 0.0, 0.0),
        focal_length_scale: Sequence[float] = (1.0, 1.0),
        principal_point_offset_px: Sequence[float] = (0.0, 0.0),
        position_in_camera_frame: bool = False,
    ) -> "PinholeCamera":
        """Apply pose and intrinsic offsets.

        The rotation offset turns the camera about its own x, y and z axes.
        The position offset is in the table frame unless
        ``position_in_camera_frame`` is set.
        """

        offset = _vec3(position_offset_mm, "position_offset_mm")
        if position_in_camera_frame:
            offset = tuple(sum(self.axes[k][i] * offset[k] for k in range(3)) for i in range(3))
        local = rotation_xyz_deg(*_vec3(rotation_offset_deg, "rotation_offset_deg"))
        columns = tuple(
            tuple(sum(self.axes[k][i] * local[k][j] for k in range(3)) for i in range(3)) for j in range(3)
        )
        scale_x, scale_y = (float(value) for value in focal_length_scale)
        shift_x, shift_y = (float(value) for value in principal_point_offset_px)
        return PinholeCamera(
            width=self.width,
            height=self.height,
            fx=self.fx * scale_x,
            fy=self.fy * scale_y,
            cx=self.cx + shift_x,
            cy=self.cy + shift_y,
            position_mm=tuple(self.position_mm[i] + offset[i] for i in range(3)),
            axes=tuple(_normalise(column) for column in columns),
        )

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "position_mm": list(self.position_mm),
            "camera_to_table_rotation": [[self.axes[j][i] for j in range(3)] for i in range(3)],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PinholeCamera":
        rotation = data["camera_to_table_rotation"]
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            position_mm=tuple(data["position_mm"]),
            axes=tuple(tuple(float(rotation[i][j]) for i in range(3)) for j in range(3)),
        )


def look_down_camera(
    *,
    width: int,
    height: int,
    vertical_fov_deg: float,
    position_mm: Sequence[float],
) -> PinholeCamera:
    """Camera looking straight down, image right along table +x, image top along +y."""

    from math import tan

    if not isfinite(vertical_fov_deg) or not 0 < vertical_fov_deg < 180:
        raise ValueError("vertical_fov_deg must be between 0 and 180")
    focal = (height / 2.0) / tan(radians(vertical_fov_deg) / 2.0)
    return PinholeCamera(
        width=width,
        height=height,
        fx=focal,
        fy=focal,
        cx=width / 2.0 - 0.5,
        cy=height / 2.0 - 0.5,
        position_mm=_vec3(position_mm, "position_mm"),
        axes=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
