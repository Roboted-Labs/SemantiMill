"""Evaluate one explicit shape-sorting trial JSON file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .evaluation import Point2D, RectZone
from .shape_sorting import (
    CircleZone,
    Shape,
    ShapeColor,
    ShapeObjectPosition,
    ShapePocket,
    ShapeSortingScene,
    ShapeSortingTask,
    TriangleZone,
    evaluate_shape_sorting,
    parse_shape_sorting_instruction,
)


def _scene_from_payload(payload: Any, *, name: str) -> ShapeSortingScene:
    if not isinstance(payload, dict):
        raise ValueError(f"{name} must be an object")
    raw_objects = payload.get("objects")
    raw_pockets = payload.get("pockets")
    if not isinstance(raw_objects, list) or not isinstance(raw_pockets, list):
        raise ValueError(f"{name}.objects and {name}.pockets must be arrays")

    objects = []
    for index, raw in enumerate(raw_objects):
        if not isinstance(raw, dict):
            raise ValueError(f"{name}.objects[{index}] must be an object")
        try:
            objects.append(
                ShapeObjectPosition(
                    object_id=raw["object_id"],
                    shape=Shape(raw["shape"].lower()),
                    color=ShapeColor(raw["color"].lower()),
                    position=Point2D(raw["x_mm"], raw["y_mm"]),
                )
            )
        except (KeyError, AttributeError, ValueError) as exc:
            raise ValueError(f"invalid {name}.objects[{index}]: {exc}") from exc

    pockets = []
    for index, raw in enumerate(raw_pockets):
        if not isinstance(raw, dict):
            raise ValueError(f"{name}.pockets[{index}] must be an object")
        try:
            shape = Shape(raw["shape"].lower())
            geometry = raw["geometry"]
            zone_id = raw.get("zone_id", f"{shape.value}_pocket")
            if geometry == "circle":
                zone = CircleZone(
                    zone_id=zone_id,
                    center=Point2D(raw["center_x_mm"], raw["center_y_mm"]),
                    radius_mm=raw["radius_mm"],
                )
            elif geometry == "rectangle":
                zone = RectZone(
                    zone_id=zone_id,
                    min_x=raw["min_x_mm"],
                    min_y=raw["min_y_mm"],
                    max_x=raw["max_x_mm"],
                    max_y=raw["max_y_mm"],
                )
            elif geometry == "triangle":
                vertices = raw["vertices_mm"]
                if not isinstance(vertices, list):
                    raise ValueError("vertices_mm must be an array")
                zone = TriangleZone(
                    zone_id=zone_id,
                    vertices=tuple(Point2D(point[0], point[1]) for point in vertices),
                )
            else:
                raise ValueError("geometry must be 'circle', 'rectangle', or 'triangle'")
            pockets.append(
                ShapePocket(
                    shape=shape,
                    zone=zone,
                )
            )
        except (KeyError, AttributeError, ValueError) as exc:
            raise ValueError(f"invalid {name}.pockets[{index}]: {exc}") from exc

    return ShapeSortingScene(objects=tuple(objects), pockets=tuple(pockets))


def load_trial(
    path: Path,
) -> tuple[ShapeSortingTask, ShapeSortingScene, ShapeSortingScene]:
    """Load a validated task and its explicit initial/final truth scenes."""

    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read trial JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("trial root must be a JSON object")
    if payload.get("coordinate_unit") != "mm":
        raise ValueError("coordinate_unit must be 'mm'")
    task_id = payload.get("task_id")
    instruction = payload.get("instruction")
    tolerance = payload.get("preservation_tolerance_mm")
    task = parse_shape_sorting_instruction(
        task_id,
        instruction,
        preservation_tolerance_mm=tolerance,
    )
    return (
        task,
        _scene_from_payload(payload.get("initial_scene"), name="initial_scene"),
        _scene_from_payload(payload.get("final_scene"), name="final_scene"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Score one shape-sorting trial from explicit initial and final "
            "ground-truth positions. No camera or robot is accessed."
        )
    )
    parser.add_argument("trial_json", type=Path, help="path to a trial JSON file")
    args = parser.parse_args(argv)

    try:
        task, initial_scene, final_scene = load_trial(args.trial_json)
        result = evaluate_shape_sorting(task, initial_scene, final_scene)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    output = {
        "task_id": result.task_id,
        "status": result.status.value,
        "eligible_trial": result.is_eligible_trial,
        "reasons": [reason.value for reason in result.reasons],
        "target_object_id": result.target_object_id,
        "target_zone_id": result.target_zone_id,
        "target_in_pocket": result.target_in_pocket,
        "preservation_tolerance_mm": result.preservation_tolerance_mm,
        "non_target_displacements": [
            {"object_id": item.object_id, "distance_mm": item.distance_mm}
            for item in result.non_target_displacements
        ],
        "evidence": "caller-supplied ground truth; no perception was performed",
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    if result.status.value == "invalid":
        return 2
    if result.status.value == "failure":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
