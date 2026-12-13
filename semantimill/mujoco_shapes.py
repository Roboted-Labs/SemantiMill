"""Optional SO-101 generic shape scene and evaluator state adapter.

The scene is generated procedurally from the offline task contract using
illustrative simulator dimensions. It does not reproduce a RobotEd board or
load product CAD. Physical tolerances and surface friction are not modeled or
measured. MuJoCo is optional.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

from .evaluation import Point2D
from .mujoco_model import (
    _ROBOTED_MOUNT_RELATIVE_PATH,
    _add_roboted_wrist_camera,
    _roboted_mount_binary_stl,
)
from .shape_evaluate import load_trial
from .shape_sorting import (
    CircleZone,
    RectZone,
    Shape,
    ShapeColor,
    ShapeObjectPosition,
    ShapePocket,
    ShapeSortingEvaluation,
    ShapeSortingScene,
    ShapeSortingTask,
    TriangleZone,
    evaluate_shape_sorting,
)


# The board center maps to this world-frame point. Dimensions are nominal design
# values; the board and object solids are procedurally composed approximations.
BOARD_ORIGIN_WORLD_M = (0.290, 0.0)
BOARD_BOTTOM_Z_M = 0.0
BOARD_X_MM = 200.0
BOARD_Y_MM = 140.0
BOARD_CORNER_RADIUS_MM = 5.0
BOARD_THICKNESS_M = 0.008
BOARD_TOP_Z_M = BOARD_BOTTOM_Z_M + BOARD_THICKNESS_M
OVERHEAD_CAMERA_Z_M = 0.550
OVERHEAD_CAMERA_FOVY_DEG = 42.0
START_FIELD_CENTER_MM = (0.0, 0.0)
START_FIELD_X_MM = 200.0
START_FIELD_Y_MM = 120.0
START_FIELD_CORNER_RADIUS_MM = 4.0
START_FIELD_DEPTH_MM = 0.5
CIRCLE_POCKET_CENTER_MM = (28.0, -33.0)
CIRCLE_POCKET_RADIUS_MM = 22.0
SQUARE_POCKET_CENTER_MM = (68.0, 0.0)
SQUARE_POCKET_SIZE_MM = 36.0
SQUARE_POCKET_CORNER_RADIUS_MM = 2.0
TRIANGLE_POCKET_CENTER_MM = (35.0, 27.0)
TRIANGLE_POCKET_SIDE_MM = 40.0
START_X_MM = (-55.0, -20.0)
START_Y_MM = (-34.0, 0.0, 34.0)
CIRCLE_DIAMETER_MM = 34.0
SQUARE_SIZE_MM = 28.0
TRIANGLE_SIDE_MM = 30.0
OBJECT_HEIGHT_M = 0.020
OBJECT_HALF_HEIGHT_M = OBJECT_HEIGHT_M / 2.0
OBJECT_JITTER_LIMIT_MM = 1.0
POCKET_LINE_WIDTH_M = 0.0012
POCKET_LINE_HALF_HEIGHT_M = 0.0002

_COLOR_RGBA = {
    ShapeColor.TEAL: [0.02, 0.63, 0.61, 1.0],
    ShapeColor.ORANGE: [1.0, 0.34, 0.035, 1.0],
}
_BODY_PREFIX = "semantimill_task_object"


def _object_body_names(scene: ShapeSortingScene) -> dict[str, str]:
    names: dict[str, str] = {}
    for index, item in enumerate(scene.objects):
        slug = re.sub(r"[^A-Za-z0-9_]+", "_", item.object_id).strip("_") or "object"
        names[item.object_id] = f"{_BODY_PREFIX}_{index}_{slug}"
    return names


def _task_to_world_xy(x_mm: float, y_mm: float) -> tuple[float, float]:
    return (
        BOARD_ORIGIN_WORLD_M[0] + x_mm * 0.001,
        BOARD_ORIGIN_WORLD_M[1] + y_mm * 0.001,
    )


def _world_to_task_xy(x_m: float, y_m: float) -> Point2D:
    return Point2D(
        (x_m - BOARD_ORIGIN_WORLD_M[0]) * 1000.0,
        (y_m - BOARD_ORIGIN_WORLD_M[1]) * 1000.0,
    )


def _triangle_vertices(center: tuple[float, float], side_mm: float) -> tuple[Point2D, ...]:
    height = side_mm * math.sqrt(3.0) / 2.0
    cx, cy = center
    return (
        Point2D(cx - side_mm / 2.0, cy - height / 3.0),
        Point2D(cx + side_mm / 2.0, cy - height / 3.0),
        Point2D(cx, cy + 2.0 * height / 3.0),
    )


def _randomized_positions(
    scene: ShapeSortingScene,
    *,
    seed: int,
    jitter_limit_mm: float,
) -> dict[str, tuple[float, float]]:
    rng = random.Random(seed)
    positions = {}
    for item in scene.objects:
        x_jitter = rng.uniform(-jitter_limit_mm, jitter_limit_mm)
        y_jitter = rng.uniform(-jitter_limit_mm, jitter_limit_mm)
        positions[item.object_id] = (
            item.position.x + x_jitter,
            item.position.y + y_jitter,
        )
    return positions


def _zone_vertices(zone: CircleZone | RectZone | TriangleZone) -> tuple[Point2D, ...]:
    if isinstance(zone, CircleZone):
        return tuple(
            Point2D(
                zone.center.x + zone.radius_mm * math.cos(2.0 * math.pi * i / 48),
                zone.center.y + zone.radius_mm * math.sin(2.0 * math.pi * i / 48),
            )
            for i in range(48)
        )
    if isinstance(zone, RectZone):
        return (
            Point2D(zone.min_x, zone.min_y),
            Point2D(zone.max_x, zone.min_y),
            Point2D(zone.max_x, zone.max_y),
            Point2D(zone.min_x, zone.max_y),
        )
    return zone.vertices


def _add_board_and_recesses(worldbody: Any, mujoco: Any) -> None:
    half_thickness = BOARD_THICKNESS_M / 2.0
    center_z = BOARD_BOTTOM_Z_M + half_thickness
    worldbody.add_geom(
        name="semantimill_board_collision_plate",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[BOARD_ORIGIN_WORLD_M[0], BOARD_ORIGIN_WORLD_M[1], center_z],
        size=[BOARD_X_MM / 2000.0, BOARD_Y_MM / 2000.0, half_thickness],
        rgba=[0.16, 0.19, 0.22, 1.0],
        friction=[1.0, 0.01, 0.001],
    )
    _add_start_field_outline(worldbody, mujoco)


def _add_outline(
    worldbody: Any,
    vertices: tuple[Point2D, ...],
    name: str,
    mujoco: Any,
    *,
    rgba: list[float],
) -> None:
    for index, start in enumerate(vertices):
        end = vertices[(index + 1) % len(vertices)]
        x1, y1 = _task_to_world_xy(start.x, start.y)
        x2, y2 = _task_to_world_xy(end.x, end.y)
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        worldbody.add_geom(
            name=f"{name}_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[(x1 + x2) / 2.0, (y1 + y2) / 2.0, BOARD_TOP_Z_M + POCKET_LINE_HALF_HEIGHT_M],
            euler=[0.0, 0.0, math.atan2(dy, dx)],
            size=[length / 2.0 + POCKET_LINE_WIDTH_M / 2.0, POCKET_LINE_WIDTH_M / 2.0, POCKET_LINE_HALF_HEIGHT_M],
            rgba=rgba,
            contype=0,
            conaffinity=0,
            group=2,
        )


def _add_start_field_outline(worldbody: Any, mujoco: Any) -> None:
    half_x = START_FIELD_X_MM / 2.0
    half_y = START_FIELD_Y_MM / 2.0
    cx, cy = START_FIELD_CENTER_MM
    vertices = (
        Point2D(cx - half_x, cy - half_y),
        Point2D(cx + half_x, cy - half_y),
        Point2D(cx + half_x, cy + half_y),
        Point2D(cx - half_x, cy + half_y),
    )
    _add_outline(
        worldbody,
        vertices,
        "semantimill_start_field_outline",
        mujoco,
        rgba=[0.36, 0.39, 0.41, 1.0],
    )


def _add_pocket_rims(worldbody: Any, scene: ShapeSortingScene, mujoco: Any) -> None:
    for pocket in scene.pockets:
        _add_outline(
            worldbody,
            _zone_vertices(pocket.zone),
            f"semantimill_pocket_rim_{pocket.zone.zone_id}",
            mujoco,
            rgba=[0.73, 0.74, 0.72, 1.0],
        )


def _triangle_stl() -> bytes:
    """Generate a convex 32 mm-side equilateral triangular prism."""

    half_side_m = TRIANGLE_SIDE_MM / 2000.0
    triangle_height_m = (TRIANGLE_SIDE_MM * math.sqrt(3.0) / 2.0) / 1000.0
    centroid_y_m = triangle_height_m / 3.0
    vertices = (
        (-half_side_m, -centroid_y_m, -OBJECT_HALF_HEIGHT_M),
        (half_side_m, -centroid_y_m, -OBJECT_HALF_HEIGHT_M),
        (0.0, 2.0 * centroid_y_m, -OBJECT_HALF_HEIGHT_M),
        (-half_side_m, -centroid_y_m, OBJECT_HALF_HEIGHT_M),
        (half_side_m, -centroid_y_m, OBJECT_HALF_HEIGHT_M),
        (0.0, 2.0 * centroid_y_m, OBJECT_HALF_HEIGHT_M),
    )
    raw_faces = (
        (0, 2, 1),  # lower triangular face
        (3, 4, 5),  # upper triangular face
        (0, 1, 4), (0, 4, 3),
        (1, 2, 5), (1, 5, 4),
        (2, 0, 3), (2, 3, 5),
    )
    center = (0.0, 0.0, 0.0)
    triangles = bytearray()
    for face in raw_faces:
        a, b, c = (vertices[index] for index in face)
        ab = tuple(b[i] - a[i] for i in range(3))
        ac = tuple(c[i] - a[i] for i in range(3))
        normal = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        norm = math.sqrt(sum(component * component for component in normal))
        normal = tuple(component / norm for component in normal)
        face_center = tuple((a[i] + b[i] + c[i]) / 3.0 for i in range(3))
        if sum(normal[i] * (face_center[i] - center[i]) for i in range(3)) < 0:
            b, c = c, b
            normal = tuple(-component for component in normal)
        triangles.extend(struct.pack("<12fH", *normal, *a, *b, *c, 0))
    header = b"SemantiMill synthetic triangular prism; dimensions in metres"
    return header[:80].ljust(80, b" ") + struct.pack("<I", len(raw_faces)) + triangles


def _add_task_geometry(
    spec: Any,
    mujoco: Any,
    scene: ShapeSortingScene,
    *,
    triangle_mesh_path: Path,
    seed: int,
    jitter_limit_mm: float,
) -> dict[str, str]:
    worldbody = spec.worldbody
    _add_board_and_recesses(worldbody, mujoco)
    _add_pocket_rims(worldbody, scene, mujoco)

    spec.add_mesh(
        name="semantimill_synthetic_triangle_mesh",
        file=str(triangle_mesh_path),
        scale=[1.0, 1.0, 1.0],
    )
    body_names = _object_body_names(scene)
    randomized = _randomized_positions(
        scene,
        seed=seed,
        jitter_limit_mm=jitter_limit_mm,
    )
    for item in scene.objects:
        x_mm, y_mm = randomized[item.object_id]
        world_x, world_y = _task_to_world_xy(x_mm, y_mm)
        body = worldbody.add_body(
            name=body_names[item.object_id],
            pos=[world_x, world_y, BOARD_TOP_Z_M + OBJECT_HALF_HEIGHT_M + 0.0002],
        )
        body.add_freejoint(name=f"{body_names[item.object_id]}_freejoint")
        color = _COLOR_RGBA[item.color]
        common = {
            "name": f"{body_names[item.object_id]}_collision_visual",
            "pos": [0.0, 0.0, 0.0],
            "rgba": color,
            "mass": 0.018,
            "friction": [1.0, 0.01, 0.001],
            "condim": 4,
        }
        if item.shape is Shape.CIRCLE:
            body.add_geom(
                **common,
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[CIRCLE_DIAMETER_MM / 2000.0, OBJECT_HALF_HEIGHT_M],
            )
        elif item.shape is Shape.SQUARE:
            body.add_geom(
                **common,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[SQUARE_SIZE_MM / 2000.0, SQUARE_SIZE_MM / 2000.0, OBJECT_HALF_HEIGHT_M],
            )
        elif item.shape is Shape.TRIANGLE:
            body.add_geom(
                **common,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="semantimill_synthetic_triangle_mesh",
                size=[1.0, 1.0, 1.0],
            )
        else:  # pragma: no cover - the core enum bounds this input
            raise ValueError(f"unsupported simulated shape: {item.shape}")
    return body_names


def _add_overhead_camera(spec: Any) -> None:
    """Add a fixed, top-down camera used only by the rendered-perception check."""

    spec.worldbody.add_camera(
        name="semantimill_overhead_test_camera",
        pos=[BOARD_ORIGIN_WORLD_M[0], BOARD_ORIGIN_WORLD_M[1], OVERHEAD_CAMERA_Z_M],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        fovy=OVERHEAD_CAMERA_FOVY_DEG,
    )


def _compose_model(
    scene_path: Path,
    task_scene: ShapeSortingScene,
    *,
    seed: int,
    jitter_limit_mm: float,
    roboted_wrist_camera: bool,
    overhead_camera: bool = False,
) -> tuple[Any, Any, dict[str, str]]:
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "MuJoCo is optional; invoke this module with a Python environment "
            "that has the mujoco package installed"
        ) from exc

    scene_path = scene_path.expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"MuJoCo scene not found: {scene_path}")
    spec = mujoco.MjSpec.from_file(str(scene_path))
    with tempfile.TemporaryDirectory(prefix="semantimill-shapes-") as temp_dir:
        temp_path = Path(temp_dir)
        triangle_mesh_path = temp_path / "synthetic_triangle.stl"
        triangle_mesh_path.write_bytes(_triangle_stl())
        if roboted_wrist_camera:
            source_mount = Path(__file__).resolve().parent / _ROBOTED_MOUNT_RELATIVE_PATH
            if not source_mount.is_file():
                raise FileNotFoundError(f"bundled wrist mount not found: {source_mount}")
            binary_mount_path = temp_path / "roboted_wrist_camera_mount.stl"
            binary_mount_path.write_bytes(_roboted_mount_binary_stl(source_mount))
            _add_roboted_wrist_camera(spec, binary_mount_path, mujoco)
        body_names = _add_task_geometry(
            spec,
            mujoco,
            task_scene,
            triangle_mesh_path=triangle_mesh_path,
            seed=seed,
            jitter_limit_mm=jitter_limit_mm,
        )
        if overhead_camera:
            _add_overhead_camera(spec)
        model = spec.compile()
    return mujoco, model, body_names


def capture_task_scene(
    mujoco: Any,
    model: Any,
    data: Any,
    template_scene: ShapeSortingScene,
    body_names: dict[str, str] | None = None,
) -> ShapeSortingScene:
    """Read named MuJoCo body centers into the core evaluator's mm frame.

    This returns evaluator ground truth. It must not be exposed as a policy
    observation unless a policy is explicitly intended to receive perfect state.
    """

    if body_names is None:
        body_names = _object_body_names(template_scene)
    objects = []
    for item in template_scene.objects:
        name = body_names.get(item.object_id)
        body_id = -1 if name is None else mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, name
        )
        if body_id < 0:
            raise ValueError(f"simulated object body not found for {item.object_id!r}")
        world_x, world_y = (float(value) for value in data.xpos[body_id][:2])
        objects.append(
            ShapeObjectPosition(
                object_id=item.object_id,
                shape=item.shape,
                color=item.color,
                position=_world_to_task_xy(world_x, world_y),
            )
        )
    return ShapeSortingScene(objects=tuple(objects), pockets=template_scene.pockets)


def score_simulated_scenes(
    task: ShapeSortingTask,
    initial_scene: ShapeSortingScene,
    final_scene: ShapeSortingScene,
) -> ShapeSortingEvaluation:
    """Use the same pure scorer for simulator-derived snapshots."""

    return evaluate_shape_sorting(task, initial_scene, final_scene)


def _scene_objects_report(scene: ShapeSortingScene) -> list[dict[str, Any]]:
    return [
        {
            "object_id": item.object_id,
            "shape": item.shape.value,
            "color": item.color.value,
            "x_mm": round(item.position.x, 6),
            "y_mm": round(item.position.y, 6),
        }
        for item in scene.objects
    ]


def main(argv: list[str] | None = None) -> int:
    default_trial = Path(__file__).resolve().parents[1] / "examples" / "shape_sorting_trial.json"
    parser = argparse.ArgumentParser(
        description=(
            "Compose a synthetic SO-101 shape-board scene and report simulator "
            "object state. No policy or physical robot is used."
        )
    )
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 MJCF scene.xml")
    parser.add_argument("--trial", type=Path, default=default_trial, help="task contract JSON")
    parser.add_argument("--seed", type=int, default=0, help="deterministic synthetic reset seed")
    parser.add_argument(
        "--jitter-mm",
        type=float,
        default=OBJECT_JITTER_LIMIT_MM,
        help="maximum seeded start-position jitter per axis (default: 1 mm)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="zero-control physics steps before final state capture (default: 0)",
    )
    parser.add_argument(
        "--roboted-wrist-camera",
        action="store_true",
        help="compose the integrated RobotEd-compatible wrist mount in memory",
    )
    parser.add_argument("--viewer", action="store_true", help="open the composed scene in a MuJoCo viewer")
    args = parser.parse_args(argv)

    if args.steps < 0 or args.steps > 1_000_000:
        parser.error("--steps must be between 0 and 1,000,000")
    if not math.isfinite(args.jitter_mm) or args.jitter_mm < 0 or args.jitter_mm > 10:
        parser.error("--jitter-mm must be finite and between 0 and 10")

    try:
        task, template_scene, _ = load_trial(args.trial.expanduser().resolve())
        mujoco, model, body_names = _compose_model(
            args.scene,
            template_scene,
            seed=args.seed,
            jitter_limit_mm=args.jitter_mm,
            roboted_wrist_camera=args.roboted_wrist_camera,
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        initial_scene = capture_task_scene(mujoco, model, data, template_scene, body_names)
        for _ in range(args.steps):
            mujoco.mj_step(model, data)
        final_scene = capture_task_scene(mujoco, model, data, template_scene, body_names)
        diagnostic_score = score_simulated_scenes(task, initial_scene, final_scene)
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    report = {
        "task_id": task.task_id,
        "evidence": "synthetic MuJoCo state; no perception, policy action, or physical trial",
        "policy_executed": False,
        "episode_eligible": False,
        "mujoco_version": mujoco.__version__,
        "scene": str(args.scene.expanduser().resolve()),
        "steps": args.steps,
        "simulated_seconds": float(data.time),
        "seed": args.seed,
        "maximum_start_jitter_mm_per_axis": args.jitter_mm,
        "board_profile": {
            "origin_world_m": [BOARD_ORIGIN_WORLD_M[0], BOARD_ORIGIN_WORLD_M[1], BOARD_TOP_Z_M],
            "board_dimensions_mm": [BOARD_X_MM, BOARD_Y_MM, BOARD_THICKNESS_M * 1000.0],
            "source_profile": "nominal RobotEd Shapes Training Kit concept dimensions; physical kit not validated",
            "scene_approximation": "procedural board and shape solids; no RobotEd CAD imported; pocket depths are not collision-modeled",
        },
        "initial_objects": _scene_objects_report(initial_scene),
        "final_objects": _scene_objects_report(final_scene),
        "stationary_diagnostic_score": {
            "status": diagnostic_score.status.value,
            "reasons": [reason.value for reason in diagnostic_score.reasons],
            "target_in_pocket": diagnostic_score.target_in_pocket,
            "note": "diagnostic only; this is not a policy trial and is excluded from results",
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.viewer:
        from mujoco import viewer

        viewer.launch(model, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
