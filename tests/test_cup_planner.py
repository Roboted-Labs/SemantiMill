"""Geometry-derived pick-and-place planning for the cup task."""

from __future__ import annotations

import unittest

from semantimill.cup_planner import (
    GraspTarget,
    Obstacle,
    PlaceTarget,
    PlannerSettings,
    PlanningRefused,
    candidate_axes,
    plan_pick_place,
)
from semantimill.shape_sorting import Shape


def square(xy=(250.0, 0.0), axis=0.0) -> GraspTarget:
    return GraspTarget(xy_mm=xy, shape=Shape.SQUARE, grasp_axis_deg=axis, grasp_width_mm=20.0, enclosing_diameter_mm=28.3)


def angle_gap(a: float, b: float) -> float:
    return abs(((a - b + 90.0) % 180.0) - 90.0)


class CupPlannerTests(unittest.TestCase):
    def test_waypoints_go_up_over_the_cup_and_down_to_the_table(self) -> None:
        settings = PlannerSettings()
        plan = plan_pick_place(square(), PlaceTarget((280.0, -90.0), 68.0), settings=settings)
        stages = [waypoint.stage for waypoint in plan.waypoints]
        self.assertEqual(stages[0], "pregrasp")
        self.assertEqual(stages[-1], "release")
        self.assertEqual(stages.index("close"), max(i for i, stage in enumerate(stages) if stage == "descend") + 1)
        self.assertEqual(plan.waypoints[0].xyz_mm, (250.0, 0.0, settings.carry_height_mm))
        close = plan.waypoints[stages.index("close")]
        self.assertEqual(close.xyz_mm, (250.0, 0.0, settings.grasp_tip_height_mm))
        self.assertEqual(plan.waypoints[-1].xyz_mm, (280.0, -90.0, settings.carry_height_mm))
        for waypoint in plan.waypoints:
            if waypoint.stage in ("transport", "release"):
                self.assertEqual(waypoint.xyz_mm[2], settings.carry_height_mm)
            self.assertEqual(waypoint.gripper, "open" if waypoint.stage in ("pregrasp", "descend", "release") else "hold")
        self.assertEqual(
            settings.carry_height_mm,
            settings.max_cup_height_mm + settings.grasp_tip_height_mm + settings.rim_clearance_mm,
        )

    def test_jaw_gaps_come_from_the_measured_width(self) -> None:
        settings = PlannerSettings()
        plan = plan_pick_place(square(), PlaceTarget((280.0, -90.0), 68.0), settings=settings)
        self.assertEqual(plan.open_gap_mm, 20.0 + settings.open_clearance_mm)
        self.assertEqual(plan.hold_gap_mm, 20.0 - settings.squeeze_mm)

    def test_closing_direction_keeps_the_jaws_away_from_a_neighbour(self) -> None:
        # Open fingers on the 0-degree line reach x = 278 mm: 6 mm from this neighbour.
        neighbour = Obstacle((300.0, 0.0), 10.0)
        plan = plan_pick_place(square(axis=0.0), PlaceTarget((280.0, -120.0), 68.0), (neighbour,))
        self.assertAlmostEqual(angle_gap(plan.closing_axis_deg, 90.0), 0.0)
        self.assertEqual(plan.alternative_axes_deg, (0.0,))

    def test_alternatives_exclude_directions_without_enough_clearance(self) -> None:
        neighbour = Obstacle((300.0, 0.0), 10.0)
        settings = PlannerSettings(min_jaw_clearance_mm=10.0)
        plan = plan_pick_place(square(axis=0.0), PlaceTarget((280.0, -120.0), 68.0), (neighbour,), settings)
        self.assertEqual(plan.alternative_axes_deg, ())
        self.assertGreaterEqual(plan.jaw_clearance_mm, 10.0)

    def test_circle_alternatives_are_ordered_by_clearance(self) -> None:
        from semantimill.cup_planner import jaw_clearance

        target = GraspTarget((250.0, 0.0), Shape.CIRCLE, 0.0, 20.0, 20.0)
        obstacles = (Obstacle((250.0, 30.0), 8.0),)
        settings = PlannerSettings()
        plan = plan_pick_place(target, PlaceTarget((280.0, -120.0), 68.0), obstacles, settings)
        self.assertAlmostEqual(angle_gap(plan.closing_axis_deg, 0.0), 0.0)
        self.assertNotIn(plan.closing_axis_deg, plan.alternative_axes_deg)
        clearances = [
            jaw_clearance(target.xy_mm, axis, plan.open_gap_mm, obstacles, settings.finger_half_width_mm)
            for axis in (plan.closing_axis_deg, *plan.alternative_axes_deg)
        ]
        self.assertEqual(clearances, sorted(clearances, reverse=True))
        self.assertTrue(all(value >= settings.min_jaw_clearance_mm for value in clearances))
        self.assertLess(len(plan.alternative_axes_deg), 11)

    def test_symmetry_gives_the_candidate_directions(self) -> None:
        self.assertEqual(len(candidate_axes(Shape.CIRCLE, 0.0)), 12)
        self.assertEqual(candidate_axes(Shape.SQUARE, 100.0), [100.0, 10.0])
        self.assertEqual(candidate_axes(Shape.TRIANGLE, 30.0), [30.0, 90.0, 150.0])

    def test_unsafe_or_impossible_requests_are_refused(self) -> None:
        cup = PlaceTarget((280.0, -90.0), 68.0)
        with self.assertRaises(PlanningRefused):
            plan_pick_place(square(xy=(500.0, 0.0)), cup)
        with self.assertRaises(PlanningRefused):
            plan_pick_place(square(), PlaceTarget((280.0, -90.0), 25.0))
        with self.assertRaises(PlanningRefused):
            plan_pick_place(GraspTarget((250.0, 0.0), Shape.SQUARE, 0.0, 70.0, 99.0), PlaceTarget((280.0, -90.0), 120.0))
        crowded = (Obstacle((280.0, 0.0), 12.0), Obstacle((250.0, 30.0), 12.0), Obstacle((220.0, 0.0), 12.0), Obstacle((250.0, -30.0), 12.0))
        with self.assertRaises(PlanningRefused):
            plan_pick_place(square(), cup, crowded)

    def test_settings_must_be_finite(self) -> None:
        with self.assertRaises(ValueError):
            PlannerSettings(open_clearance_mm=float("nan"))


if __name__ == "__main__":
    unittest.main()
