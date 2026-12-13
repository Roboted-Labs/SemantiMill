import math
import unittest

from semantimill.grounding import (
    ColourBin,
    Detection,
    GroundingRefusalReason,
    GroundingRefused,
    ShapeThresholds,
    choose_destination,
    colour_of,
    detection_from_mask,
    hsv_from_rgb,
    mask_bbox,
    mask_centroid,
    match_destination,
    match_referent,
    min_area_rect,
    orientation_deg,
    shape_of,
    table_pose,
    table_to_pixel,
)
from semantimill.language_task import Colour, parse_task_instruction
from semantimill.shape_sorting import Shape
from semantimill.vision_shapes import HSVBand, PlanarHomography

SIZE = 100

BINS = (
    ColourBin(Colour.TEAL, (HSVBand((80, 80, 60), (100, 255, 255)),)),
    ColourBin(Colour.ORANGE, (HSVBand((5, 100, 80), (20, 255, 255)),)),
    ColourBin(Colour.BLUE, (HSVBand((105, 100, 60), (130, 255, 255)),)),
)
RGB = {
    "teal": (0, 150, 140),
    "orange": (240, 120, 20),
    "blue": (30, 60, 220),
    "red": (220, 20, 30),
    "grey": (128, 128, 128),
    "table": (200, 200, 200),
}


def polygon_mask(vertices, size=SIZE):
    def inside(px, py):
        sign = None
        for index, (x0, y0) in enumerate(vertices):
            x1, y1 = vertices[(index + 1) % len(vertices)]
            cross = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)
            if cross:
                if sign is None:
                    sign = cross > 0
                elif (cross > 0) != sign:
                    return False
        return True

    return [[inside(x, y) for x in range(size)] for y in range(size)]


def disc_mask(cx, cy, radius, size=SIZE):
    return [[(x - cx) ** 2 + (y - cy) ** 2 <= radius * radius for x in range(size)] for y in range(size)]


def rect_vertices(cx, cy, width, height, angle_deg):
    angle = math.radians(angle_deg)
    corners = ((-width / 2, -height / 2), (width / 2, -height / 2), (width / 2, height / 2), (-width / 2, height / 2))
    return [
        (cx + x * math.cos(angle) - y * math.sin(angle), cy + x * math.sin(angle) + y * math.cos(angle))
        for x, y in corners
    ]


def triangle_vertices(cx, cy, radius, angle_deg):
    start = math.radians(angle_deg)
    return [
        (cx + radius * math.cos(start + 2 * math.pi * k / 3), cy + radius * math.sin(start + 2 * math.pi * k / 3))
        for k in range(3)
    ]


def full_mask(size=SIZE):
    return [[True] * size for _ in range(size)]


def solid_hsv(colour, size=SIZE):
    return hsv_from_rgb([[RGB[colour]] * size for _ in range(size)])


def split_hsv(left, right, split_x, size=SIZE):
    return hsv_from_rgb([[RGB[left] if x < split_x else RGB[right] for x in range(size)] for _ in range(size)])


def detection(detection_id, label, colour=None, shape=None):
    return Detection(detection_id, label, (0, 0, 10, 10), colour, shape)


class ColourTests(unittest.TestCase):
    def test_uniform_colour_selects_its_bin(self):
        for name, colour in (("teal", Colour.TEAL), ("orange", Colour.ORANGE), ("blue", Colour.BLUE)):
            with self.subTest(colour=name):
                estimate = colour_of(full_mask(), solid_hsv(name), BINS)
                self.assertIs(estimate.colour, colour)
                self.assertEqual(estimate.score, 1.0)
                self.assertEqual(estimate.label, name)

    def test_majority_colour_with_clear_margin(self):
        estimate = colour_of(full_mask(), split_hsv("blue", "orange", 75), BINS)
        self.assertIs(estimate.colour, Colour.BLUE)
        self.assertAlmostEqual(estimate.score, 0.75)
        self.assertAlmostEqual(dict(estimate.scores)[Colour.ORANGE], 0.25)

    def test_unconfigured_colour_is_unknown(self):
        for name in ("red", "grey"):
            with self.subTest(colour=name):
                estimate = colour_of(full_mask(), solid_hsv(name), BINS)
                self.assertIsNone(estimate.colour)
                self.assertEqual(estimate.label, "unknown")
                self.assertEqual(estimate.score, 0.0)

    def test_split_colour_without_margin_is_unknown(self):
        estimate = colour_of(full_mask(), split_hsv("blue", "teal", 55), BINS)
        self.assertIsNone(estimate.colour)
        self.assertAlmostEqual(estimate.score, 0.55)

    def test_only_masked_pixels_are_scored(self):
        mask = [[x < 30 for x in range(SIZE)] for _ in range(SIZE)]
        estimate = colour_of(mask, split_hsv("teal", "orange", 30), BINS)
        self.assertIs(estimate.colour, Colour.TEAL)
        self.assertEqual(estimate.score, 1.0)

    def test_bins_are_configuration(self):
        widened = (ColourBin(Colour.BLUE, (HSVBand((0, 50, 50), (10, 255, 255)), HSVBand((170, 50, 50), (179, 255, 255)))),)
        self.assertIs(colour_of(full_mask(), solid_hsv("red"), widened).colour, Colour.BLUE)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            colour_of(full_mask(), solid_hsv("blue"), ())
        with self.assertRaises(ValueError):
            colour_of(full_mask(), solid_hsv("blue"), BINS + (BINS[0],))
        with self.assertRaises(ValueError):
            colour_of(full_mask(), solid_hsv("blue", size=SIZE - 1), BINS)
        with self.assertRaises(ValueError):
            colour_of([[False] * SIZE] * SIZE, solid_hsv("blue"), BINS)


class ShapeTests(unittest.TestCase):
    def test_discs_are_circles(self):
        for radius in (10, 20, 40):
            with self.subTest(radius=radius):
                estimate = shape_of(disc_mask(50, 50, radius))
                self.assertIs(estimate.shape, Shape.CIRCLE)
                self.assertGreaterEqual(estimate.confidence, 0.6)
                self.assertGreater(estimate.circularity, 0.95)

    def test_squares_at_several_angles(self):
        for angle in range(0, 90, 15):
            with self.subTest(angle=angle):
                estimate = shape_of(polygon_mask(rect_vertices(50, 50, 36, 36, angle)))
                self.assertIs(estimate.shape, Shape.SQUARE)
                self.assertEqual(estimate.vertex_count, 4)

    def test_triangles_at_several_angles(self):
        for angle in range(0, 120, 20):
            with self.subTest(angle=angle):
                estimate = shape_of(polygon_mask(triangle_vertices(50, 50, 24, angle)))
                self.assertIs(estimate.shape, Shape.TRIANGLE)
                self.assertEqual(estimate.vertex_count, 3)

    def test_weak_evidence_is_unknown(self):
        cases = {
            "elongated rectangle": polygon_mask(rect_vertices(50, 50, 60, 30, 20)),
            "ellipse": [[((x - 50) / 30) ** 2 + ((y - 50) / 20) ** 2 <= 1 for x in range(SIZE)] for y in range(SIZE)],
            "pentagon": polygon_mask(
                [(50 + 25 * math.cos(0.1 + 2 * math.pi * k / 5), 50 + 25 * math.sin(0.1 + 2 * math.pi * k / 5)) for k in range(5)]
            ),
            "L shape": [[(30 <= x < 70 and 30 <= y < 45) or (30 <= x < 45 and 30 <= y < 70) for x in range(SIZE)] for y in range(SIZE)],
            "two blobs": [[(x - 25) ** 2 + (y - 50) ** 2 <= 100 or (x - 75) ** 2 + (y - 50) ** 2 <= 100 for x in range(SIZE)] for y in range(SIZE)],
            "too small": disc_mask(50, 50, 3),
            "single row": [[y == 50 and 20 <= x < 90 for x in range(SIZE)] for y in range(SIZE)],
        }
        for name, mask in cases.items():
            with self.subTest(case=name):
                estimate = shape_of(mask)
                self.assertIsNone(estimate.shape)
                self.assertEqual(estimate.label, "unknown")
                self.assertTrue(estimate.reason)

    def test_confidence_threshold(self):
        mask = polygon_mask(triangle_vertices(50, 50, 24, 17))
        default = shape_of(mask)
        self.assertIs(default.shape, Shape.TRIANGLE)
        self.assertLess(default.confidence, 1.0)
        strict = shape_of(mask, ShapeThresholds(min_confidence=min(0.999, default.confidence + 0.01)))
        self.assertIsNone(strict.shape)
        self.assertAlmostEqual(strict.confidence, default.confidence)
        self.assertIn("below", strict.reason)
        relaxed = shape_of(mask, ShapeThresholds(min_confidence=max(0.0, default.confidence - 0.01)))
        self.assertIs(relaxed.shape, Shape.TRIANGLE)

    def test_threshold_validation(self):
        with self.assertRaises(ValueError):
            ShapeThresholds(min_confidence=1.5)
        with self.assertRaises(ValueError):
            ShapeThresholds(max_square_aspect=1.0)


class OrientationTests(unittest.TestCase):
    def test_axis_aligned_square(self):
        self.assertEqual(orientation_deg(polygon_mask(rect_vertices(50, 50, 30, 30, 0))), 0.0)

    def test_rotated_rectangles_are_reported_modulo_90(self):
        for angle, expected in ((10, 10), (30, 30), (60, 60), (120, 30), (160, 70)):
            with self.subTest(angle=angle):
                value = orientation_deg(polygon_mask(rect_vertices(50, 50, 50, 26, angle)))
                self.assertGreaterEqual(value, 0.0)
                self.assertLess(value, 90.0)
                self.assertAlmostEqual(value, expected, delta=2.0)

    def test_min_area_rect_reports_long_side(self):
        rect = min_area_rect(polygon_mask(rect_vertices(50, 50, 50, 26, 120)))
        self.assertAlmostEqual(rect.angle_deg, 30.0, delta=2.0)
        self.assertGreater(rect.height_px, rect.width_px)
        self.assertAlmostEqual(rect.height_px, 51.0, delta=2.0)
        self.assertAlmostEqual(rect.center_px[0], 50.0, delta=1.0)
        self.assertAlmostEqual(rect.center_px[1], 50.0, delta=1.0)

    def test_centroid_and_bbox(self):
        mask = [[20 <= x <= 29 and 40 <= y <= 49 for x in range(SIZE)] for y in range(SIZE)]
        self.assertEqual(mask_centroid(mask), (24.5, 44.5))
        self.assertEqual(mask_bbox(mask), (20, 40, 29, 49))


class MatchingTests(unittest.TestCase):
    spec = parse_task_instruction("Put the blue square into the cup")

    def assert_refused(self, function, detections, reason, ids):
        with self.assertRaises(GroundingRefused) as caught:
            function(self.spec, detections)
        self.assertIs(caught.exception.reason, reason)
        self.assertEqual(set(caught.exception.candidate_ids), set(ids))
        return caught.exception

    def test_unique_match(self):
        detections = [
            detection("a", "block", Colour.BLUE, Shape.SQUARE),
            detection("b", "block", Colour.BLUE, Shape.CIRCLE),
            detection("c", "block", Colour.TEAL, Shape.SQUARE),
            detection("cup", "cup"),
        ]
        self.assertEqual(match_referent(self.spec, detections).detection_id, "a")
        self.assertEqual(match_destination(self.spec, detections).detection_id, "cup")

    def test_zero_match_refusal(self):
        detections = [detection("b", "block", Colour.BLUE, Shape.CIRCLE), detection("cup", "cup")]
        error = self.assert_refused(match_referent, detections, GroundingRefusalReason.NO_MATCH, ())
        self.assertIn("blue square", str(error))
        self.assertEqual(error.role, "referent")

    def test_two_match_refusal(self):
        detections = [
            detection("a", "block", Colour.BLUE, Shape.SQUARE),
            detection("b", "square block", Colour.BLUE, Shape.SQUARE),
            detection("cup", "cup"),
        ]
        error = self.assert_refused(match_referent, detections, GroundingRefusalReason.AMBIGUOUS, ("a", "b"))
        self.assertIn("a, b", str(error))

    def test_unknown_colour_refusal(self):
        detections = [
            detection("a", "block", Colour.BLUE, Shape.SQUARE),
            detection("b", "block", None, Shape.SQUARE),
            detection("cup", "cup"),
        ]
        self.assert_refused(match_referent, detections, GroundingRefusalReason.UNRESOLVED_ATTRIBUTE, ("a", "b"))
        self.assert_refused(
            match_referent, detections[1:], GroundingRefusalReason.UNRESOLVED_ATTRIBUTE, ("b",)
        )

    def test_unknown_attribute_that_is_contradicted_does_not_block(self):
        detections = [
            detection("a", "block", Colour.BLUE, Shape.SQUARE),
            detection("b", "block", None, Shape.TRIANGLE),
            detection("c", "block", Colour.ORANGE, None),
            detection("cup", "cup"),
        ]
        self.assertEqual(match_referent(self.spec, detections).detection_id, "a")

    def test_colourless_referent_with_two_squares_is_ambiguous(self):
        spec = parse_task_instruction("Put the square into the cup")
        detections = [
            detection("a", "block", Colour.BLUE, Shape.SQUARE),
            detection("b", "block", Colour.TEAL, Shape.SQUARE),
        ]
        with self.assertRaises(GroundingRefused) as caught:
            match_referent(spec, detections)
        self.assertIs(caught.exception.reason, GroundingRefusalReason.AMBIGUOUS)

    def test_destination_refusals(self):
        objects = [detection("a", "block", Colour.BLUE, Shape.SQUARE)]
        self.assert_refused(match_destination, objects, GroundingRefusalReason.NO_MATCH, ())
        two_cups = objects + [detection("cup1", "cup"), detection("cup2", "Cup")]
        error = self.assert_refused(
            match_destination, two_cups, GroundingRefusalReason.AMBIGUOUS, ("cup1", "cup2")
        )
        self.assertEqual(error.role, "destination")
        pocket_spec = parse_task_instruction("Put the blue square into the pocket")
        with self.assertRaises(GroundingRefused):
            match_destination(pocket_spec, objects + [detection("cup1", "cup")])

    def test_two_cups_roomier_cup_wins_even_if_farther(self):
        block = Detection("a", "block", (0, 0, 1, 1), Colour.BLUE, Shape.SQUARE, table_xy_mm=(0.0, 0.0), diameter_mm=28.0)
        near_small = Detection("small", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(30.0, 0.0), diameter_mm=60.0)
        far_large = Detection("large", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(150.0, 0.0), diameter_mm=90.0)
        detections = [block, near_small, far_large]
        self.assertEqual(match_destination(self.spec, detections, block).detection_id, "large")

    def test_two_cups_with_similar_room_nearer_wins(self):
        block = Detection("a", "block", (0, 0, 1, 1), Colour.BLUE, Shape.SQUARE, table_xy_mm=(0.0, 0.0), diameter_mm=28.0)
        cups = [
            Detection("far", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(0.0, 120.0), diameter_mm=81.0),
            Detection("near", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(60.0, 0.0), diameter_mm=80.0),
        ]
        self.assertEqual(match_destination(self.spec, [block, *cups], block).detection_id, "near")

    def test_two_cups_tied_on_room_and_distance_are_refused(self):
        block = Detection("a", "block", (0, 0, 1, 1), Colour.BLUE, Shape.SQUARE, table_xy_mm=(0.0, 0.0), diameter_mm=28.0)
        cups = [
            Detection("left", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(0.0, 80.0), diameter_mm=80.0),
            Detection("right", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(0.0, -84.0), diameter_mm=82.0),
        ]
        with self.assertRaises(GroundingRefused) as caught:
            match_destination(self.spec, [block, *cups], block)
        self.assertIs(caught.exception.reason, GroundingRefusalReason.AMBIGUOUS)
        self.assertEqual(set(caught.exception.candidate_ids), {"left", "right"})

    def test_cups_the_referent_does_not_fit_are_excluded(self):
        block = Detection("a", "block", (0, 0, 1, 1), Colour.BLUE, Shape.SQUARE, table_xy_mm=(0.0, 0.0), diameter_mm=70.0)
        cups = [
            Detection("tight", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(40.0, 0.0), diameter_mm=65.0),
            Detection("ok", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(200.0, 0.0), diameter_mm=75.0),
        ]
        self.assertEqual(match_destination(self.spec, [block, *cups], block).detection_id, "ok")
        big = Detection("a", "block", (0, 0, 1, 1), Colour.BLUE, Shape.SQUARE, table_xy_mm=(0.0, 0.0), diameter_mm=90.0)
        with self.assertRaises(GroundingRefused) as caught:
            match_destination(self.spec, [big, *cups], big)
        self.assertIs(caught.exception.reason, GroundingRefusalReason.NO_MATCH)
        with self.assertRaises(GroundingRefused) as caught:
            match_destination(self.spec, [big, cups[0]], big)
        self.assertIs(caught.exception.reason, GroundingRefusalReason.NO_MATCH)

    def test_two_cups_without_measurements_are_refused(self):
        block = Detection("a", "block", (0, 0, 1, 1), Colour.BLUE, Shape.SQUARE, table_xy_mm=(0.0, 0.0), diameter_mm=28.0)
        cups = [
            Detection("measured", "cup", (0, 0, 1, 1), None, None, table_xy_mm=(60.0, 0.0), diameter_mm=80.0),
            Detection("unmeasured", "cup", (0, 0, 1, 1), None, None),
        ]
        with self.assertRaises(GroundingRefused) as caught:
            match_destination(self.spec, [block, *cups], block)
        self.assertIs(caught.exception.reason, GroundingRefusalReason.UNRESOLVED_ATTRIBUTE)
        self.assertIn("unmeasured", str(caught.exception))

    def test_cup_choice_within_measurement_uncertainty_is_refused(self):
        # Clearances differ by exactly the 5 mm margin: the rule picks the near
        # cup, but a measurement off by a little would pick the roomy one.
        exact = {"clearance_uncertainty_mm": 0.0, "distance_uncertainty_mm": 0.0}
        cups = [("near", 60.0, (60.0, 0.0)), ("roomy", 65.0, (180.0, 0.0))]
        self.assertEqual(choose_destination(20.0, (0.0, 0.0), cups, **exact), "near")
        with self.assertRaises(GroundingRefused) as caught:
            choose_destination(20.0, (0.0, 0.0), cups)
        self.assertIs(caught.exception.reason, GroundingRefusalReason.AMBIGUOUS)
        self.assertEqual(set(caught.exception.candidate_ids), {"near", "roomy"})
        clear = [("near", 60.0, (60.0, 0.0)), ("roomy", 75.0, (180.0, 0.0))]
        self.assertEqual(choose_destination(20.0, (0.0, 0.0), clear), "roomy")
        similar = [("a", 80.0, (60.0, 0.0)), ("b", 81.0, (73.0, 0.0))]
        self.assertEqual(choose_destination(20.0, (0.0, 0.0), similar, **exact), "a")
        with self.assertRaises(GroundingRefused):
            choose_destination(20.0, (0.0, 0.0), similar)
        with self.assertRaises(ValueError):
            choose_destination(20.0, (0.0, 0.0), similar, clearance_uncertainty_mm=-1.0)

    def test_choose_destination_validation(self):
        with self.assertRaises(ValueError):
            choose_destination(-1.0, (0.0, 0.0), [("cup", 80.0, (0.0, 0.0))])
        with self.assertRaises(GroundingRefused):
            choose_destination(20.0, (0.0, 0.0), [])
        self.assertEqual(choose_destination(20.0, (0.0, 0.0), [("cup", 80.0, (10.0, 0.0))]), "cup")

    def test_containers_are_not_referent_candidates(self):
        detections = [detection("cup", "cup", Colour.BLUE, Shape.SQUARE)]
        self.assert_refused(match_referent, detections, GroundingRefusalReason.NO_MATCH, ())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            match_referent("Put the blue square into the cup", [])
        with self.assertRaises(ValueError):
            match_referent(self.spec, [detection("a", "block"), detection("a", "block")])
        with self.assertRaises(ValueError):
            Detection("a", "block", (10, 0, 0, 10), None, None)
        with self.assertRaises(ValueError):
            Detection("a", "block", (0, 0, 1, 1), None, None, diameter_mm=0.0)
        with self.assertRaises(ValueError):
            Detection("a", "block", (0, 0, 1, 1), None, None, table_xy_mm=(1.0,))

    def test_synthetic_scene_end_to_end(self):
        masks = {
            "obj1": polygon_mask(rect_vertices(25, 25, 30, 30, 20)),
            "obj2": disc_mask(75, 25, 15),
            "obj3": polygon_mask(triangle_vertices(25, 75, 18, 10)),
            "cup": disc_mask(75, 75, 18),
        }
        colours = {"obj1": "blue", "obj2": "blue", "obj3": "orange", "cup": "grey"}
        rgb = [[RGB["table"]] * SIZE for _ in range(SIZE)]
        for name, mask in masks.items():
            for y in range(SIZE):
                for x in range(SIZE):
                    if mask[y][x]:
                        rgb[y][x] = RGB[colours[name]]
        hsv = hsv_from_rgb(rgb)
        detections = [
            detection_from_mask(name, "cup" if name == "cup" else "object", mask, hsv, BINS)
            for name, mask in masks.items()
        ]
        by_id = {item.detection_id: item for item in detections}
        self.assertEqual((by_id["obj1"].colour, by_id["obj1"].shape), (Colour.BLUE, Shape.SQUARE))
        self.assertEqual((by_id["obj2"].colour, by_id["obj2"].shape), (Colour.BLUE, Shape.CIRCLE))
        self.assertEqual((by_id["obj3"].colour, by_id["obj3"].shape), (Colour.ORANGE, Shape.TRIANGLE))
        self.assertIsNone(by_id["cup"].colour)
        spec = parse_task_instruction("Put the blue square into the cup")
        self.assertEqual(match_referent(spec, detections).detection_id, "obj1")
        self.assertEqual(match_destination(spec, detections).detection_id, "cup")
        with self.assertRaises(GroundingRefused):
            match_referent(parse_task_instruction("Put the teal square into the cup"), detections)


class PoseTests(unittest.TestCase):
    scale_offset = PlanarHomography(((0.5, 0.0, -20.0), (0.0, -0.5, 30.0), (0.0, 0.0, 1.0)), 12.0, 0.4)
    projective = PlanarHomography(
        ((0.48, 0.03, -21.5), (-0.02, -0.51, 31.0), (0.0004, -0.0003, 1.0)), 12.0, 0.4
    )

    def test_known_matrix_maps_pixel_to_millimetres(self):
        pose = table_pose((100.0, 40.0), self.scale_offset, 12.0)
        self.assertAlmostEqual(pose.x_mm, 30.0)
        self.assertAlmostEqual(pose.y_mm, 10.0)
        self.assertEqual(pose.z_mm, 12.0)

    def test_round_trip(self):
        for homography in (self.scale_offset, self.projective):
            for pixel in ((0.0, 0.0), (320.0, 240.0), (639.5, 12.25), (17.0, 470.0)):
                with self.subTest(matrix=homography.matrix, pixel=pixel):
                    pose = table_pose(pixel, homography, 12.0)
                    back = table_to_pixel((pose.x_mm, pose.y_mm), homography)
                    self.assertAlmostEqual(back[0], pixel[0], places=6)
                    self.assertAlmostEqual(back[1], pixel[1], places=6)

    def test_height_mismatch_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            table_pose((10.0, 10.0), self.scale_offset, 20.0)
        self.assertIn("calibrate", str(caught.exception))
        pose = table_pose((10.0, 10.0), self.scale_offset, 12.3)
        self.assertEqual(pose.z_mm, 12.3)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            table_pose((10.0, 10.0), self.scale_offset.matrix, 12.0)
        with self.assertRaises(ValueError):
            table_pose((float("nan"), 10.0), self.scale_offset, 12.0)
        with self.assertRaises(ValueError):
            table_pose((10.0, 10.0), self.scale_offset, float("inf"))


if __name__ == "__main__":
    unittest.main()
