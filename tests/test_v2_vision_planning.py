"""Synthetic pixel and geometry checks for V2's offline camera-to-plan path."""

from __future__ import annotations

import unittest
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import cv2
    import numpy as np
except ImportError:  # optional vision extra
    cv2 = None
    np = None

from semantimill.evaluation import Point2D
from semantimill.grasp_planning import (
    BoardToRobotTransform,
    GripperState,
    ShapeManipulationProfile,
    WaypointStage,
    WorkspaceBox,
    plan_shape_pick_place,
)
from semantimill.shape_sorting import Shape, ShapeColor, parse_shape_sorting_instruction
from semantimill.v2_capture import capture_snapshot
from semantimill.v2_calibrate import calibrate_profile
from semantimill.v2_profile import load_v2_profile
from semantimill.v2_inspect import inspect_frame
from semantimill.vision_shapes import (
    ColorThreshold,
    HSVBand,
    InventoryEntry,
    KnownShapeDetector,
    PlanarHomography,
    ShapeVisionConfig,
    fit_planar_homography,
    resolve_unique_target,
)


VISION_AVAILABLE = cv2 is not None and np is not None


def _inventory():
    return tuple(InventoryEntry(shape, color, 1) for color in ShapeColor for shape in Shape)


def _vision_config(*, expected_inventory=None, object_plane=None):
    if not VISION_AVAILABLE:
        raise RuntimeError("vision dependency is unavailable")
    colors = {
        ShapeColor.TEAL: (0, 150, 160),
        ShapeColor.ORANGE: (245, 90, 30),
    }
    thresholds = []
    for color, rgb in colors.items():
        hsv = cv2.cvtColor(np.asarray([[rgb]], dtype=np.uint8), cv2.COLOR_RGB2HSV)[0, 0]
        lower = tuple(max(0, int(hsv[0]) - 9) if i == 0 else (100 if i == 1 else 40) for i in range(3))
        upper = tuple(min(179, int(hsv[0]) + 9) if i == 0 else 255 for i in range(3))
        thresholds.append(ColorThreshold(color, (HSVBand(lower, upper),)))
    return ShapeVisionConfig(
        color_thresholds=tuple(thresholds),
        object_plane=object_plane or PlanarHomography(
            ((0.25, 0.0, -80.0), (0.0, -0.25, 60.0), (0.0, 0.0, 1.0)),
            plane_z_mm=20.0,
            max_reprojection_error_mm=0.0,
        ),
        expected_inventory=tuple(expected_inventory or _inventory()),
        min_component_area_px=100,
        min_confidence=0.5,
        open_kernel_px=3,
        close_kernel_px=5,
        polygon_epsilon_ratio=0.035,
        circle_circularity_min=0.78,
        max_aspect_ratio=1.45,
        border_margin_px=2,
    )


def _synthetic_image(*, omit: tuple[Shape, Shape] | None = None, duplicate=None):
    image = np.full((480, 640, 3), (42, 44, 45), dtype=np.uint8)
    positions = {
        (Shape.CIRCLE, ShapeColor.TEAL): (180, 135),
        (Shape.CIRCLE, ShapeColor.ORANGE): (300, 135),
        (Shape.SQUARE, ShapeColor.TEAL): (180, 250),
        (Shape.SQUARE, ShapeColor.ORANGE): (300, 250),
        (Shape.TRIANGLE, ShapeColor.TEAL): (180, 365),
        (Shape.TRIANGLE, ShapeColor.ORANGE): (300, 365),
    }
    if duplicate is not None:
        positions[(duplicate[0], duplicate[1], "duplicate")] = (420, 365)
    rgb = {
        ShapeColor.TEAL: (0, 150, 160),
        ShapeColor.ORANGE: (245, 90, 30),
    }
    for key, center in positions.items():
        shape, color = key[:2]
        if omit == (shape, color):
            continue
        x, y = center
        value = rgb[color]
        if shape is Shape.CIRCLE:
            cv2.circle(image, center, 24, value, thickness=-1)
        elif shape is Shape.SQUARE:
            cv2.rectangle(image, (x - 24, y - 24), (x + 24, y + 24), value, thickness=-1)
        else:
            vertices = np.asarray([[x - 27, y + 16], [x + 27, y + 16], [x, y - 31]], dtype=np.int32)
            cv2.fillConvexPoly(image, vertices, value)
    return image


def _planner_profile(*, workspace=None):
    transform = BoardToRobotTransform(
        (
            (1.0, 0.0, 0.0, 100.0),
            (0.0, 1.0, 0.0, -20.0),
            (0.0, 0.0, 1.0, 200.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    return ShapeManipulationProfile(
        board_to_robot=transform,
        workspace=workspace or WorkspaceBox((-300.0, -200.0, 0.0), (350.0, 200.0, 500.0)),
        target_centers_mm={
            Shape.CIRCLE: Point2D(35.0, -30.0),
            Shape.SQUARE: Point2D(65.0, 0.0),
            Shape.TRIANGLE: Point2D(35.0, 30.0),
        },
        object_heights_mm={shape: 20.0 for shape in Shape},
        grasp_center_heights_mm={shape: 10.0 for shape in Shape},
        pocket_floor_offsets_mm={shape: -1.0 for shape in Shape},
        target_yaw_deg={shape: 0.0 for shape in Shape},
        pregrasp_clearance_mm=40.0,
        lift_clearance_mm=30.0,
        transport_clearance_mm=50.0,
    )


class CameraCaptureTests(unittest.TestCase):
    def test_capture_uses_explicit_device_saves_frame_and_releases_camera(self) -> None:
        class Frame:
            shape = (480, 640, 3)
            dtype = "uint8"

        class Capture:
            def __init__(self):
                self.released = False
                self.properties = []

            def isOpened(self):
                return True

            def set(self, name, value):
                self.properties.append((name, value))
                return True

            def read(self):
                return True, Frame()

            def release(self):
                self.released = True

        class FakeCv2:
            CAP_PROP_FRAME_WIDTH = 3
            CAP_PROP_FRAME_HEIGHT = 4

            def __init__(self):
                self.device = None
                self.capture = Capture()
                self.saved_path = None

            def VideoCapture(self, device):
                self.device = device
                return self.capture

            def imwrite(self, path, frame):
                self.saved_path = path
                return True

        fake_cv2 = FakeCv2()
        with TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "camera-frame.png"
            result = capture_snapshot(
                2,
                output,
                width=640,
                height=480,
                warmup_frames=1,
                cv2_module=fake_cv2,
            )

        self.assertEqual(fake_cv2.device, 2)
        self.assertEqual(fake_cv2.saved_path, str(output))
        self.assertTrue(fake_cv2.capture.released)
        self.assertEqual(result["image_size_px"], [640, 480])
        self.assertFalse(result["robot_io"])


class ProfileLoadingTests(unittest.TestCase):
    def test_synthetic_profile_loads_and_rejects_fractional_hsv_channels(self) -> None:
        profile_path = Path(__file__).resolve().parents[1] / "examples" / "v2_profile.synthetic.json"
        profile = load_v2_profile(profile_path)
        self.assertEqual(profile.profile_name, "synthetic-demo-only")
        self.assertEqual(profile.image_size_px, (640, 480))
        self.assertEqual(profile.manipulation.grasp_yaw_offset_deg[Shape.TRIANGLE], 0.0)

        payload = json.loads(profile_path.read_text(encoding="utf-8"))
        payload["camera"]["color_thresholds"]["teal"][0]["lower"][0] = 65.5
        with TemporaryDirectory() as temp_dir:
            invalid_path = Path(temp_dir) / "invalid-profile.json"
            invalid_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "HSV lower must be an integer"):
                load_v2_profile(invalid_path)

    @unittest.skipUnless(VISION_AVAILABLE, "install requirements-vision.txt for image tests")
    def test_homography_calibration_writes_a_separate_valid_profile(self) -> None:
        root = Path(__file__).resolve().parents[1]
        source_profile = root / "examples" / "v2_profile.synthetic.json"
        image_points = [[100, 100], [500, 100], [500, 400], [100, 400], [300, 100], [300, 400]]
        board_points = [[-100, 60], [100, 60], [100, -60], [-100, -60], [0, 60], [0, -60]]
        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            profile_path = temp / "input-profile.json"
            landmarks_path = temp / "landmarks.json"
            output_path = temp / "calibrated-profile.json"
            profile_path.write_text(source_profile.read_text(encoding="utf-8"), encoding="utf-8")
            landmarks_path.write_text(
                json.dumps({"image_points_px": image_points, "board_points_mm": board_points}),
                encoding="utf-8",
            )

            error = calibrate_profile(
                profile_path,
                landmarks_path,
                output_path,
                image_size_px=(640, 480),
                plane_z_mm=20.0,
                max_reprojection_error_mm=0.1,
            )

            calibrated = load_v2_profile(output_path)
            self.assertEqual(calibrated.image_size_px, (640, 480))
            self.assertLess(error, 0.001)
            self.assertAlmostEqual(
                calibrated.vision.object_plane.image_to_board(100, 100)[0], -100.0, places=4
            )
            self.assertTrue(load_v2_profile(profile_path).profile_name == "synthetic-demo-only")

    def test_homography_calibration_refuses_to_overwrite_input_profile(self) -> None:
        root = Path(__file__).resolve().parents[1]
        profile_path = root / "examples" / "v2_profile.synthetic.json"
        with TemporaryDirectory() as temp_dir:
            landmarks_path = Path(temp_dir) / "landmarks.json"
            landmarks_path.write_text(
                json.dumps(
                    {
                        "image_points_px": [[100, 100], [500, 100], [500, 400], [100, 400]],
                        "board_points_mm": [[-100, 60], [100, 60], [100, -60], [-100, -60]],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "output path must differ"):
                calibrate_profile(
                    profile_path,
                    landmarks_path,
                    profile_path,
                    image_size_px=(640, 480),
                    plane_z_mm=20.0,
                    max_reprojection_error_mm=0.1,
                )


@unittest.skipUnless(VISION_AVAILABLE, "install requirements-vision.txt for image tests")
class VisionPipelineTests(unittest.TestCase):
    def test_saved_frame_inspection_annotates_complete_and_rejected_scenes(self) -> None:
        config = _vision_config()
        _, annotated, report = inspect_frame(_synthetic_image(), config)
        self.assertEqual(annotated.shape, (480, 640, 3))
        self.assertEqual(report["status"], "inventory_detected")
        self.assertTrue(report["inventory_complete"])
        self.assertEqual(len(report["detections"]), 6)
        self.assertFalse(report["camera_or_robot_io"])
        self.assertFalse(report["motion_plan_created"])

        _, rejected_overlay, rejected_report = inspect_frame(
            _synthetic_image(omit=(Shape.TRIANGLE, ShapeColor.ORANGE)), config
        )
        self.assertEqual(rejected_overlay.shape, (480, 640, 3))
        self.assertEqual(rejected_report["status"], "scene_rejected")
        self.assertFalse(rejected_report["inventory_complete"])
        self.assertTrue(rejected_report["issues"])

    def test_identifies_six_known_objects_and_maps_centers_to_board_mm(self) -> None:
        config = _vision_config()
        observed = KnownShapeDetector(config).detect(_synthetic_image())

        self.assertTrue(observed.inventory_complete, observed.issues)
        self.assertEqual(len(observed.detections), 6)
        self.assertEqual(
            {(item.shape, item.color) for item in observed.detections},
            {(shape, color) for color in ShapeColor for shape in Shape},
        )
        expected = {
            (Shape.CIRCLE, ShapeColor.TEAL): (-35.0, 26.25),
            (Shape.CIRCLE, ShapeColor.ORANGE): (-5.0, 26.25),
            (Shape.SQUARE, ShapeColor.TEAL): (-35.0, -2.5),
            (Shape.SQUARE, ShapeColor.ORANGE): (-5.0, -2.5),
            (Shape.TRIANGLE, ShapeColor.TEAL): (-35.0, -31.25),
            (Shape.TRIANGLE, ShapeColor.ORANGE): (-5.0, -31.25),
        }
        for detection in observed.detections:
            wanted = expected[(detection.shape, detection.color)]
            with self.subTest(object=detection.object_id):
                self.assertLess(np.linalg.norm(np.asarray(detection.board_center_mm) - wanted), 1.0)
                self.assertGreaterEqual(detection.confidence, config.min_confidence)

    def test_incomplete_inventory_fails_closed(self) -> None:
        observation = KnownShapeDetector(_vision_config()).detect(
            _synthetic_image(omit=(Shape.TRIANGLE, ShapeColor.ORANGE))
        )
        self.assertFalse(observation.inventory_complete)
        task = parse_shape_sorting_instruction(
            "task", "Move the teal triangle to the triangle pocket", preservation_tolerance_mm=0.0
        )
        with self.assertRaisesRegex(ValueError, "scene is incomplete or ambiguous"):
            resolve_unique_target(task, observation)

    def test_duplicate_target_is_rejected(self) -> None:
        observation = KnownShapeDetector(_vision_config()).detect(
            _synthetic_image(duplicate=(Shape.TRIANGLE, ShapeColor.TEAL))
        )
        self.assertFalse(observation.inventory_complete)
        task = parse_shape_sorting_instruction(
            "task", "Move the teal triangle to the triangle pocket", preservation_tolerance_mm=0.0
        )
        with self.assertRaisesRegex(ValueError, "scene is incomplete or ambiguous"):
            resolve_unique_target(task, observation)

    def test_calibration_fits_perspective_and_rejects_bad_correspondences(self) -> None:
        points_px = ((100, 100), (500, 100), (480, 400), (120, 400))
        points_mm = ((-100, 60), (100, 60), (100, -60), (-100, -60))
        calibration = fit_planar_homography(
            points_px, points_mm, plane_z_mm=20.0, max_reprojection_error_mm=0.01
        )
        mapped = calibration.image_to_board(*points_px[0])
        self.assertAlmostEqual(mapped[0], points_mm[0][0], places=4)
        self.assertAlmostEqual(mapped[1], points_mm[0][1], places=4)
        with self.assertRaisesRegex(ValueError, "at least four"):
            fit_planar_homography(points_px[:3], points_mm[:3], plane_z_mm=0.0)

    def test_target_selection_and_plan_produce_bounded_pick_place_waypoints(self) -> None:
        config = _vision_config()
        observation = KnownShapeDetector(config).detect(_synthetic_image())
        task = parse_shape_sorting_instruction(
            "task", "Move the orange square to the square pocket", preservation_tolerance_mm=0.0
        )
        target = resolve_unique_target(task, observation)
        plan = plan_shape_pick_place(task, target, _planner_profile())
        self.assertEqual(plan.target_object_id, "orange_square")
        self.assertEqual(len(plan.waypoints), 8)
        self.assertIs(plan.waypoints[0].stage, WaypointStage.PREGRASP)
        self.assertIs(plan.waypoints[0].gripper, GripperState.OPEN)
        self.assertIs(plan.waypoints[2].stage, WaypointStage.CLOSE)
        self.assertIs(plan.waypoints[2].gripper, GripperState.CLOSED)
        self.assertIs(plan.waypoints[-2].stage, WaypointStage.RELEASE)
        self.assertEqual(plan.execution_status, "dry_run_only")

    def test_plan_rejects_a_target_outside_measured_workspace(self) -> None:
        config = _vision_config()
        observation = KnownShapeDetector(config).detect(_synthetic_image())
        task = parse_shape_sorting_instruction(
            "task", "Move the teal triangle to the triangle pocket", preservation_tolerance_mm=0.0
        )
        target = resolve_unique_target(task, observation)
        restricted = WorkspaceBox((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "outside the measured robot workspace"):
            plan_shape_pick_place(task, target, _planner_profile(workspace=restricted))

    def test_symmetric_shape_yaw_uses_equivalent_low_rotation_grasp(self) -> None:
        observation = KnownShapeDetector(_vision_config()).detect(_synthetic_image())
        task = parse_shape_sorting_instruction(
            "task", "Move the teal triangle to the triangle pocket", preservation_tolerance_mm=0.0
        )
        target = resolve_unique_target(task, observation)
        rotated = replace(target, orientation_deg=120.4)
        plan = plan_shape_pick_place(task, rotated, _planner_profile())
        self.assertAlmostEqual(plan.waypoints[0].jaw_yaw_robot_deg, 0.4, places=6)
        self.assertLess(
            abs(plan.waypoints[1].jaw_yaw_robot_deg - plan.waypoints[4].jaw_yaw_robot_deg),
            1.0,
        )

    def test_profile_grasp_yaw_offset_selects_a_calibrated_triangle_grasp(self) -> None:
        observation = KnownShapeDetector(_vision_config()).detect(_synthetic_image())
        task = parse_shape_sorting_instruction(
            "task", "Move the teal triangle to the triangle pocket", preservation_tolerance_mm=0.0
        )
        target = resolve_unique_target(task, observation)
        target = replace(target, orientation_deg=1.329)
        profile = replace(
            _planner_profile(),
            grasp_yaw_offset_deg={
                Shape.CIRCLE: 0.0,
                Shape.SQUARE: 0.0,
                Shape.TRIANGLE: 26.671,
            },
        )

        plan = plan_shape_pick_place(task, target, profile)

        self.assertAlmostEqual(plan.waypoints[0].jaw_yaw_robot_deg, 28.0, places=6)


if __name__ == "__main__":
    unittest.main()
