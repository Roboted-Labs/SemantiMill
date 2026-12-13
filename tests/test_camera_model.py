"""Pinhole camera model: projection, back-projection and offsets."""

from __future__ import annotations

import math
import unittest

from semantimill.camera_model import PinholeCamera, look_down_camera, rotation_xyz_deg


def tilted_camera() -> PinholeCamera:
    """A camera 400 mm above the table, pitched 30 degrees towards +x."""

    pitch = math.radians(30.0)
    axes = (
        (math.cos(pitch), 0.0, math.sin(pitch)),
        (0.0, 1.0, 0.0),
        (-math.sin(pitch), 0.0, math.cos(pitch)),
    )
    return PinholeCamera(width=640, height=480, fx=600.0, fy=610.0, cx=319.5, cy=239.5, position_mm=(50.0, 10.0, 400.0), axes=axes)


class PinholeCameraTests(unittest.TestCase):
    def test_look_down_camera_projects_the_point_below_it_to_the_image_centre(self) -> None:
        camera = look_down_camera(width=640, height=480, vertical_fov_deg=60.0, position_mm=(100.0, -20.0, 500.0))
        u, v = camera.project((100.0, -20.0, 0.0))
        self.assertAlmostEqual(u, 319.5)
        self.assertAlmostEqual(v, 239.5)
        right, _ = camera.project((110.0, -20.0, 0.0))
        _, up = camera.project((100.0, -10.0, 0.0))
        self.assertGreater(right, u)
        self.assertLess(up, v)

    def test_back_projection_onto_a_plane_inverts_projection(self) -> None:
        camera = tilted_camera()
        for point in ((200.0, 40.0, 0.0), (310.0, -75.0, 12.0), (150.0, 120.0, 30.0)):
            with self.subTest(point=point):
                u, v = camera.project(point)
                x, y = camera.intersect_plane(u, v, point[2])
                self.assertAlmostEqual(x, point[0], places=6)
                self.assertAlmostEqual(y, point[1], places=6)

    def test_plane_homography_matches_back_projection(self) -> None:
        camera = tilted_camera()
        homography = camera.plane_homography(6.0)
        for u, v in ((100.0, 80.0), (320.0, 240.0), (600.0, 400.0)):
            with self.subTest(pixel=(u, v)):
                expected = camera.intersect_plane(u, v, 6.0)
                actual = homography.image_to_board(u, v)
                self.assertAlmostEqual(actual[0], expected[0], places=6)
                self.assertAlmostEqual(actual[1], expected[1], places=6)

    def test_points_behind_the_camera_are_rejected(self) -> None:
        camera = look_down_camera(width=64, height=48, vertical_fov_deg=60.0, position_mm=(0.0, 0.0, 100.0))
        with self.assertRaises(ValueError):
            camera.project((0.0, 0.0, 200.0))
        with self.assertRaises(ValueError):
            camera.intersect_plane(32.0, 24.0, 300.0)

    def test_zero_offsets_leave_the_camera_unchanged(self) -> None:
        camera = tilted_camera()
        same = camera.with_offsets()
        point = (240.0, -30.0, 5.0)
        for a, b in zip(camera.project(point), same.project(point)):
            self.assertAlmostEqual(a, b, places=9)

    def test_offsets_move_the_projection_in_the_expected_direction(self) -> None:
        camera = look_down_camera(width=640, height=480, vertical_fov_deg=60.0, position_mm=(0.0, 0.0, 500.0))
        u0, v0 = camera.project((0.0, 0.0, 0.0))
        shifted = camera.with_offsets(position_offset_mm=(10.0, 0.0, 0.0))
        self.assertLess(shifted.project((0.0, 0.0, 0.0))[0], u0)
        in_camera = camera.with_offsets(position_offset_mm=(10.0, 0.0, 0.0), position_in_camera_frame=True)
        self.assertAlmostEqual(in_camera.position_mm[0], 10.0)
        principal = camera.with_offsets(principal_point_offset_px=(2.0, -3.0))
        u, v = principal.project((0.0, 0.0, 0.0))
        self.assertAlmostEqual(u, u0 + 2.0)
        self.assertAlmostEqual(v, v0 - 3.0)
        scaled = camera.with_offsets(focal_length_scale=(1.01, 1.0))
        self.assertGreater(scaled.project((50.0, 0.0, 0.0))[0], camera.project((50.0, 0.0, 0.0))[0])

    def test_dictionary_round_trip(self) -> None:
        camera = tilted_camera().with_offsets(rotation_offset_deg=(0.2, -0.1, 0.3))
        again = PinholeCamera.from_dict(camera.to_dict())
        point = (220.0, 15.0, 8.0)
        for a, b in zip(camera.project(point), again.project(point)):
            self.assertAlmostEqual(a, b, places=9)

    def test_invalid_axes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PinholeCamera(width=10, height=10, fx=10.0, fy=10.0, cx=5.0, cy=5.0, position_mm=(0, 0, 1), axes=((1, 0, 0), (1, 0, 0), (0, 0, 1)))
        with self.assertRaises(ValueError):
            PinholeCamera(width=10, height=10, fx=10.0, fy=10.0, cx=5.0, cy=5.0, position_mm=(0, 0, 1), axes=((1, 0, 0), (0, 1, 0), (0, 0, -1)))

    def test_rotation_rows_are_orthonormal(self) -> None:
        rows = rotation_xyz_deg(12.0, -7.0, 33.0)
        for i in range(3):
            for j in range(3):
                dot = sum(rows[i][k] * rows[j][k] for k in range(3))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
