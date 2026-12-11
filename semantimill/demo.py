"""Run a synthetic, offline placement-scoring example."""

from .evaluation import (
    ObjectPosition,
    PlacementTask,
    Point2D,
    RectZone,
    SceneSnapshot,
    evaluate_placement,
)


def main() -> None:
    task = PlacementTask(
        task_id="synthetic-001",
        instruction="Move the red cube into zone B.",
        object_id="red-cube",
        target_zone_id="zone-b",
    )
    scene = SceneSnapshot(
        objects=(ObjectPosition("red-cube", Point2D(0.5, 0.4)),),
        zones=(RectZone("zone-b", 0.2, 0.1, 0.8, 0.7),),
    )
    result = evaluate_placement(task, scene)

    print("Synthetic example only; no camera, robot, or physical trial is involved.")
    print(f"status={result.status.value} reason={result.reason.value}")


if __name__ == "__main__":
    main()
