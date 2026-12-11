import unittest

from semantimill.evaluation import (
    EvaluationReason,
    EvaluationStatus,
    ObjectPosition,
    PlacementTask,
    Point2D,
    RectZone,
    SceneSnapshot,
    evaluate_placement,
)


def make_task(**overrides: str) -> PlacementTask:
    values = {
        "task_id": "task-1",
        "instruction": "Move the red cube into zone B.",
        "object_id": "red-cube",
        "target_zone_id": "zone-b",
    }
    values.update(overrides)
    return PlacementTask(**values)


def make_scene(
    position: Point2D = Point2D(0.5, 0.5),
    *,
    objects: tuple[ObjectPosition, ...] | None = None,
    zones: tuple[RectZone, ...] | None = None,
) -> SceneSnapshot:
    return SceneSnapshot(
        objects=(
            objects
            if objects is not None
            else (ObjectPosition("red-cube", position),)
        ),
        zones=(
            zones
            if zones is not None
            else (RectZone("zone-b", 0.0, 0.0, 1.0, 1.0),)
        ),
    )


class PlacementEvaluationTests(unittest.TestCase):
    def test_object_inside_zone_is_success(self) -> None:
        result = evaluate_placement(make_task(), make_scene())
        self.assertIs(result.status, EvaluationStatus.SUCCESS)
        self.assertIs(result.reason, EvaluationReason.OBJECT_IN_TARGET_ZONE)
        self.assertTrue(result.is_eligible_trial)

    def test_object_outside_zone_is_failure(self) -> None:
        result = evaluate_placement(make_task(), make_scene(Point2D(1.1, 0.5)))
        self.assertIs(result.status, EvaluationStatus.FAILURE)
        self.assertIs(result.reason, EvaluationReason.OBJECT_OUTSIDE_TARGET_ZONE)
        self.assertTrue(result.is_eligible_trial)

    def test_zone_edges_are_included(self) -> None:
        result = evaluate_placement(make_task(), make_scene(Point2D(0.0, 1.0)))
        self.assertIs(result.status, EvaluationStatus.SUCCESS)

    def test_missing_object_is_invalid_not_a_policy_failure(self) -> None:
        scene = make_scene(objects=(), zones=(RectZone("zone-b", 0, 0, 1, 1),))
        result = evaluate_placement(make_task(), scene)
        self.assertIs(result.status, EvaluationStatus.INVALID)
        self.assertIs(result.reason, EvaluationReason.OBJECT_MISSING)
        self.assertFalse(result.is_eligible_trial)

    def test_missing_target_zone_is_invalid(self) -> None:
        scene = make_scene(zones=())
        result = evaluate_placement(make_task(), scene)
        self.assertIs(result.status, EvaluationStatus.INVALID)
        self.assertIs(result.reason, EvaluationReason.TARGET_ZONE_MISSING)
        self.assertFalse(result.is_eligible_trial)

    def test_instruction_is_retained_but_not_interpreted(self) -> None:
        task = make_task(instruction="Do something semantically different.")
        result = evaluate_placement(task, make_scene())
        self.assertIs(result.status, EvaluationStatus.SUCCESS)

    def test_rejects_non_finite_coordinates(self) -> None:
        with self.assertRaises(ValueError):
            Point2D(float("nan"), 0.0)

    def test_rejects_coordinates_outside_float_range(self) -> None:
        with self.assertRaises(ValueError):
            Point2D(10**400, 0.0)

    def test_rejects_boolean_coordinates(self) -> None:
        with self.assertRaises(ValueError):
            Point2D(True, 0.0)

    def test_rejects_degenerate_zone(self) -> None:
        with self.assertRaises(ValueError):
            RectZone("zone-b", 0, 0, 0, 1)

    def test_rejects_duplicate_object_ids(self) -> None:
        point = Point2D(0.5, 0.5)
        with self.assertRaises(ValueError):
            SceneSnapshot(
                objects=(
                    ObjectPosition("red-cube", point),
                    ObjectPosition("red-cube", point),
                ),
                zones=(RectZone("zone-b", 0, 0, 1, 1),),
            )

    def test_rejects_duplicate_zone_ids(self) -> None:
        zone = RectZone("zone-b", 0, 0, 1, 1)
        with self.assertRaises(ValueError):
            SceneSnapshot(
                objects=(),
                zones=(zone, zone),
            )

    def test_rejects_untyped_scene_entries(self) -> None:
        with self.assertRaises(ValueError):
            SceneSnapshot(objects=("red-cube",), zones=())

    def test_task_requires_non_empty_identifiers(self) -> None:
        with self.assertRaises(ValueError):
            make_task(target_zone_id=" ")


if __name__ == "__main__":
    unittest.main()
