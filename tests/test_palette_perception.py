"""Palette perception on synthetic top-down images (needs NumPy)."""

from __future__ import annotations

import importlib.util
import math
import unittest

NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None


def table_image(camera, colour=(0.6, 0.6, 0.6)):
    import numpy as np

    image = np.empty((camera.height, camera.width, 3), dtype=np.float64)
    image[...] = colour
    return image


def table_coordinates(camera, z_mm: float):
    import numpy as np

    matrix = np.array(camera.plane_homography(z_mm).matrix)
    ys, xs = np.mgrid[0:camera.height, 0:camera.width]
    w = matrix[2, 0] * xs + matrix[2, 1] * ys + matrix[2, 2]
    return (matrix[0, 0] * xs + matrix[0, 1] * ys + matrix[0, 2]) / w, (matrix[1, 0] * xs + matrix[1, 1] * ys + matrix[1, 2]) / w


def paint_square(image, camera, centre, side_mm, colour, top_mm=12.0) -> None:
    x, y = table_coordinates(camera, top_mm)
    inside = (abs(x - centre[0]) <= side_mm / 2) & (abs(y - centre[1]) <= side_mm / 2)
    image[inside] = colour


def paint_cup(image, camera, centre, outer_radius_mm, wall_mm, rim_mm) -> None:
    import numpy as np

    x, y = table_coordinates(camera, rim_mm)
    radius = np.hypot(x - centre[0], y - centre[1])
    image[radius <= outer_radius_mm - wall_mm] = (0.3, 0.3, 0.3)
    image[(radius > outer_radius_mm - wall_mm) & (radius <= outer_radius_mm)] = (0.9, 0.9, 0.9)


def as_uint8(image):
    import numpy as np

    return np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


@unittest.skipUnless(NUMPY_AVAILABLE, "NumPy is needed for image tests")
class BalancedHsvTests(unittest.TestCase):
    def test_over_range_pixels_keep_their_hue(self) -> None:
        import numpy as np

        from semantimill.palette_perception import balanced_hsv, hsv_opencv

        orange = np.array([[[0.9, 0.45, 0.09]]])
        reference = np.array([0.4, 0.4, 0.4])
        hsv, clipped = balanced_hsv(orange, reference, 0.5)
        self.assertEqual(int(hsv[0, 0, 0]), int(hsv_opencv(orange)[0, 0, 0]))
        self.assertEqual(int(hsv[0, 0, 2]), 255)
        naive = hsv_opencv(np.clip(orange / reference * 0.5, 0.0, 1.0))
        self.assertGreater(int(naive[0, 0, 0]), int(hsv[0, 0, 0]))
        self.assertLessEqual(float(clipped.max()), 1.0)

    def test_white_balance_removes_a_tint(self) -> None:
        import numpy as np

        from semantimill.palette_perception import balanced_hsv

        tint = np.array([1.1, 1.0, 0.8])
        table = np.array([[[0.5, 0.5, 0.5]]]) * tint
        hsv, _ = balanced_hsv(table, table[0, 0], 0.5)
        self.assertEqual(int(hsv[0, 0, 1]), 0)
        self.assertEqual(int(hsv[0, 0, 2]), 128)


@unittest.skipUnless(NUMPY_AVAILABLE, "NumPy is needed for image tests")
class ColourBlobTests(unittest.TestCase):
    def setUp(self) -> None:
        import numpy as np

        self.image = np.full((200, 240, 3), 0.55)
        self.image[40:60, 40:60] = (0.1, 0.25, 0.7)
        self.image[140:165, 150:175] = (0.1, 0.25, 0.7)
        self.image[100:120, 100:120] = (0.85, 0.75, 0.1)

    def test_returns_the_matching_blob_nearest_the_expected_pixel(self) -> None:
        from semantimill.palette_perception import locate_colour_blob

        blob = locate_colour_blob(as_uint8(self.image), "blue", (150.0, 140.0))
        self.assertIsNotNone(blob)
        self.assertAlmostEqual(blob.pixel_centroid[0], 162.0, delta=0.6)
        self.assertAlmostEqual(blob.pixel_centroid[1], 152.0, delta=0.6)
        self.assertEqual(blob.area_px, 625)

    def test_works_under_a_warm_tint(self) -> None:
        from semantimill.palette_perception import locate_colour_blob

        tinted = self.image * (1.15, 1.0, 0.75)
        blob = locate_colour_blob(as_uint8(tinted), "blue", (50.0, 50.0))
        self.assertIsNotNone(blob)
        self.assertAlmostEqual(blob.pixel_centroid[0], 49.5, delta=0.6)

    def test_a_lower_brightness_floor_finds_a_shaded_blob(self) -> None:
        from semantimill.palette_perception import locate_colour_blob

        self.image[150:170, 30:50] = (0.0, 0.095, 0.085)
        self.assertIsNone(locate_colour_blob(as_uint8(self.image), "teal", (40.0, 160.0)))
        blob = locate_colour_blob(as_uint8(self.image), "teal", (40.0, 160.0), min_value=12)
        self.assertIsNotNone(blob)
        self.assertAlmostEqual(blob.pixel_centroid[0], 39.5, delta=0.6)
        self.assertEqual(blob.area_px, 400)

    def test_nothing_within_the_search_radius(self) -> None:
        from semantimill.palette_perception import locate_colour_blob

        self.assertIsNone(locate_colour_blob(as_uint8(self.image), "teal", (100.0, 100.0)))
        self.assertIsNone(locate_colour_blob(as_uint8(self.image), "blue", (230.0, 10.0), search_radius_px=40.0))
        with self.assertRaises(ValueError):
            locate_colour_blob(as_uint8(self.image), "purple", (0.0, 0.0))


@unittest.skipUnless(NUMPY_AVAILABLE, "NumPy is needed for image tests")
class PerceiveTests(unittest.TestCase):
    def setUp(self) -> None:
        from semantimill.camera_model import look_down_camera

        self.camera = look_down_camera(width=640, height=480, vertical_fov_deg=50.0, position_mm=(275.0, 0.0, 500.0))

    def test_objects_distractors_and_a_cup_on_a_synthetic_table(self) -> None:
        from semantimill.palette_perception import PaletteConfig, perceive

        config = PaletteConfig()
        image = table_image(self.camera)
        paint_square(image, self.camera, (220.0, 60.0), 30.0, (0.1, 0.25, 0.7))
        paint_square(image, self.camera, (330.0, 90.0), 30.0, (0.75, 0.1, 0.1))
        paint_cup(image, self.camera, (300.0, -90.0), 35.0, config.assumed_wall_mm, config.assumed_rim_height_mm)
        result = perceive(as_uint8(image), self.camera, config)

        self.assertEqual(len(result.objects), 1)
        blue = result.objects[0]
        self.assertEqual(blue.colour_name, "blue")
        self.assertEqual(blue.shape.shape.value, "square")
        self.assertLess(math.dist(blue.table_xy_mm, (220.0, 60.0)), 2.0)
        self.assertAlmostEqual(blue.grasp_width_mm, 30.0, delta=2.0)
        self.assertEqual([item.colour_name for item in result.distractors], ["red"])

        self.assertEqual(len(result.cups), 1)
        cup = result.cups[0]
        self.assertLess(math.dist(cup.table_xy_mm, (300.0, -90.0)), 3.0)
        self.assertAlmostEqual(cup.outer_diameter_mm, 70.0, delta=4.0)
        self.assertAlmostEqual(cup.opening_diameter_mm, cup.outer_diameter_mm - 2 * config.assumed_wall_mm, places=6)
        self.assertEqual({item.detection_id for item in result.detections()}, {blue.detection.detection_id, cup.detection.detection_id})

    def test_a_dark_shadow_disc_is_not_a_rim(self) -> None:
        import numpy as np

        from semantimill.palette_perception import PaletteConfig, _looks_like_rim

        config = PaletteConfig()
        grey = np.full((120, 120), 0.5)
        ys, xs = np.mgrid[0:120, 0:120]
        disc = (xs - 60) ** 2 + (ys - 60) ** 2 <= 30 ** 2
        grey[disc] = 0.2
        self.assertFalse(_looks_like_rim(grey, (60.0, 60.0, 30.0, 1.0), config))
        grey[disc] = 0.05
        self.assertTrue(_looks_like_rim(grey, (60.0, 60.0, 30.0, 1.0), config))
        ring = disc & ((xs - 60) ** 2 + (ys - 60) ** 2 > 26 ** 2)
        grey[disc] = 0.35
        grey[ring] = 0.9
        self.assertTrue(_looks_like_rim(grey, (60.0, 60.0, 30.0, 1.0), config))

    def test_the_end_of_a_cups_shadow_is_recognised(self) -> None:
        import numpy as np

        from semantimill.palette_perception import PaletteConfig, _is_shadow_of

        config = PaletteConfig()
        grey = np.full((160, 260), 0.6)
        ys, xs = np.mgrid[0:160, 0:260]
        caster = (80.0, 80.0, 40.0, 1.0)
        shadow = (170.0, 80.0, 34.0, 1.0)
        grey[(xs - 80) ** 2 + (ys - 80) ** 2 <= 40 ** 2] = 0.4
        grey[(xs - 170) ** 2 + (ys - 80) ** 2 <= 34 ** 2] = 0.2
        grey[(abs(ys - 80) <= 30) & (xs >= 80) & (xs <= 170)] = np.minimum(grey[(abs(ys - 80) <= 30) & (xs >= 80) & (xs <= 170)], 0.2)
        self.assertTrue(_is_shadow_of(grey, shadow, caster, config))
        self.assertFalse(_is_shadow_of(grey, caster, shadow, config))
        grey[(abs(ys - 80) <= 30) & (xs > 120) & (xs < 136)] = 0.6
        self.assertFalse(_is_shadow_of(grey, shadow, caster, config))

    def test_black_cup_beside_a_white_cup_is_not_taken_for_its_shadow(self) -> None:
        import numpy as np

        from semantimill.palette_perception import PaletteConfig, _is_shadow_of

        config = PaletteConfig()
        grey = np.full((160, 260), 0.6)
        ys, xs = np.mgrid[0:160, 0:260]
        white = (80.0, 80.0, 40.0, 1.0)
        black = (170.0, 80.0, 34.0, 1.0)
        grey[(xs - 80) ** 2 + (ys - 80) ** 2 <= 40 ** 2] = 0.5
        grey[(xs - 170) ** 2 + (ys - 80) ** 2 <= 34 ** 2] = 0.03
        grey[(abs(ys - 80) <= 30) & (xs > 118) & (xs < 138)] = 0.2
        self.assertFalse(_is_shadow_of(grey, black, white, config))


if __name__ == "__main__":
    unittest.main()
