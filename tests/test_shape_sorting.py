import unittest

from semantimill.evaluation import EvaluationStatus, Point2D, RectZone
from semantimill.shape_sorting import (
    CircleZone,
    Shape,
    ShapeColor,
    ShapeEvaluationReason,
    ShapeObjectPosition,
    ShapePocket,
    ShapeSortingScene,
    TriangleZone,
    evaluate_shape_sorting,
    parse_shape_sorting_instruction,
)


def make_task(instruction: str = "Move the teal triangle to the triangle pocket"):
    return parse_shape_sorting_instruction(
        "shape-task", instruction, preservation_tolerance_mm=1.0
    )


def make_scene(
    *,
    target_position: Point2D = Point2D(-80.0, 0.0),
    include_target: bool = True,
    extra_target: bool = False,
    distractor_position: Point2D = Point2D(80.0, 0.0),
    triangle_pocket: TriangleZone | None = None,
) -> ShapeSortingScene:
    objects = [
        ShapeObjectPosition(
            "teal_circle", Shape.CIRCLE, ShapeColor.TEAL, Point2D(60.0, 0.0)
        ),
        ShapeObjectPosition(
            "orange_square", Shape.SQUARE, ShapeColor.ORANGE, distractor_position
        ),
    ]
    if include_target:
        objects.insert(
            0,
            ShapeObjectPosition(
                "teal_triangle", Shape.TRIANGLE, ShapeColor.TEAL, target_position
            ),
        )
    if extra_target:
        objects.append(
            ShapeObjectPosition(
                "second_teal_triangle",
                Shape.TRIANGLE,
                ShapeColor.TEAL,
                Point2D(-60.0, 0.0),
            )
        )
    return ShapeSortingScene(
        objects=tuple(objects),
        pockets=(
            ShapePocket(
                Shape.CIRCLE,
                CircleZone("circle_pocket", Point2D(120.0, 0.0), 15.0),
            ),
            ShapePocket(
                Shape.SQUARE,
                RectZone("square_pocket", 140.0, -10.0, 160.0, 10.0),
            ),
            ShapePocket(
                Shape.TRIANGLE,
                triangle_pocket
                or TriangleZone(
                    "triangle_pocket",
                    (Point2D(-10.0, -10.0), Point2D(10.0, -10.0), Point2D(0.0, 10.0)),
                ),
            ),
        ),
    )


class ShapeInstructionTests(unittest.TestCase):
    def test_parses_supported_instruction_and_optional_preservation_clause(self) -> None:
        task = make_task("Please put the ORANGE square into the square pocket and keep the other pieces in place.")
        self.assertIs(task.target_shape, Shape.SQUARE)
        self.assertIs(task.target_color, ShapeColor.ORANGE)
        self.assertEqual(task.target_zone_id, "square_pocket")

    def test_rejects_cross_shape_destination(self) -> None:
        with self.assertRaisesRegex(ValueError, "matching shape pocket"):
            make_task("Move the teal triangle to the circle pocket")

    def test_rejects_unsupported_color_and_open_ended_instruction(self) -> None:
        for instruction in (
            "Move the red triangle to the triangle pocket",
            "Find the teal triangle and do something useful",
        ):
            with self.subTest(instruction=instruction), self.assertRaises(ValueError):
                make_task(instruction)


class ShapeEvaluationTests(unittest.TestCase):
    def test_target_in_matching_pocket_and_protected_objects_unchanged_is_success(self) -> None:
        initial = make_scene()
        final = make_scene(target_position=Point2D(0.0, 0.0))

        result = evaluate_shape_sorting(make_task(), initial, final)

        self.assertIs(result.status, EvaluationStatus.SUCCESS)
        self.assertEqual(result.reasons, (ShapeEvaluationReason.TASK_SATISFIED,))
        self.assertEqual(result.target_object_id, "teal_triangle")
        self.assertTrue(result.target_in_pocket)
        self.assertTrue(result.is_eligible_trial)

    def test_outside_target_and_displaced_distractor_are_scored_failure(self) -> None:
        initial = make_scene()
        final = make_scene(
            target_position=Point2D(15.0, 0.0),
            distractor_position=Point2D(82.0, 0.0),
        )

        result = evaluate_shape_sorting(make_task(), initial, final)

        self.assertIs(result.status, EvaluationStatus.FAILURE)
        self.assertEqual(
            set(result.reasons),
            {
                ShapeEvaluationReason.TARGET_OUTSIDE_POCKET,
                ShapeEvaluationReason.NON_TARGET_DISPLACED,
            },
        )
        self.assertEqual(result.non_target_displacements[0].object_id, "orange_square")
        self.assertEqual(result.non_target_displacements[0].distance_mm, 2.0)

    def test_missing_target_is_invalid_and_not_eligible(self) -> None:
        scene = make_scene(include_target=False)
        result = evaluate_shape_sorting(make_task(), scene, scene)
        self.assertIs(result.status, EvaluationStatus.INVALID)
        self.assertEqual(result.reasons, (ShapeEvaluationReason.TARGET_NOT_FOUND,))
        self.assertFalse(result.is_eligible_trial)

    def test_ambiguous_target_is_invalid(self) -> None:
        scene = make_scene(extra_target=True)
        result = evaluate_shape_sorting(make_task(), scene, scene)
        self.assertIs(result.status, EvaluationStatus.INVALID)
        self.assertEqual(result.reasons, (ShapeEvaluationReason.TARGET_AMBIGUOUS,))

    def test_missing_target_after_trial_is_invalid(self) -> None:
        initial = make_scene()
        final = make_scene(include_target=False)
        result = evaluate_shape_sorting(make_task(), initial, final)
        self.assertIs(result.status, EvaluationStatus.INVALID)
        self.assertEqual(
            result.reasons,
            (ShapeEvaluationReason.TARGET_MISSING_AFTER_TRIAL,),
        )

    def test_changed_pocket_geometry_is_invalid(self) -> None:
        initial = make_scene()
        final = make_scene(
            target_position=Point2D(0.0, 0.0),
            triangle_pocket=TriangleZone(
                "triangle_pocket",
                (Point2D(-11.0, -10.0), Point2D(10.0, -10.0), Point2D(0.0, 10.0)),
            ),
        )
        result = evaluate_shape_sorting(make_task(), initial, final)
        self.assertIs(result.status, EvaluationStatus.INVALID)
        self.assertEqual(result.reasons, (ShapeEvaluationReason.BOARD_GEOMETRY_CHANGED,))


if __name__ == "__main__":
    unittest.main()
