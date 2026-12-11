"""Optional MJCF inspection and RobotEd wrist-camera scene composition.

MuJoCo is imported only when this module is invoked. The core package does not
depend on the simulator. The RobotEd option composes a scene in memory; it never
edits the caller's Menagerie files or accesses robot hardware.
"""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
from pathlib import Path
from typing import Any


_JOINT_TYPE_NAMES = {
    0: "free",
    1: "ball",
    2: "slide",
    3: "hinge",
}
_ROBOTED_MOUNT_RELATIVE_PATH = Path(
    "assets/third_party/the-robot-studio-so-arm100/"
    "Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl"
)
# Fitted to the 32 mm square camera seating face in the pinned SO-101 STL.
# These coordinates are in the source mesh's millimetre frame.
_CAMERA_FACE_CENTER_MM = [2.5, 71.88367358, -3.17981131]
_CAMERA_FACE_NORMAL = [0.0, -0.422618093, 0.906307866]
_CAMERA_QUATERNION_IN_MOUNT = [0.216439614, -0.976296007, 0.0, 0.0]
_CAMERA_MODULE_THICKNESS_M = 0.002
_CAMERA_LENS_HALF_LENGTH_M = 0.00475


def _roboted_mount_binary_stl(source_path: Path) -> bytes:
    """Convert the bundled upstream ASCII STL to a temporary binary STL.

    MuJoCo's STL mesh loader expects binary STL. This converts only the file
    representation at runtime; triangle coordinates and normals are preserved.
    """

    text = source_path.read_text(encoding="ascii")
    triangle_data = bytearray()
    normal: tuple[float, float, float] | None = None
    vertices: list[tuple[float, float, float]] = []
    triangle_count = 0

    for line in text.splitlines():
        fields = line.strip().split()
        if len(fields) == 5 and fields[:2] == ["facet", "normal"]:
            normal = tuple(float(value) for value in fields[2:5])
        elif len(fields) == 4 and fields[0] == "vertex":
            vertices.append(tuple(float(value) for value in fields[1:4]))
            if len(vertices) == 3:
                if normal is None:
                    raise ValueError("wrist-camera STL contains a facet without a normal")
                triangle_data.extend(
                    struct.pack("<12fH", *normal, *vertices[0], *vertices[1], *vertices[2], 0)
                )
                vertices.clear()
                normal = None
                triangle_count += 1

    if triangle_count == 0 or vertices:
        raise ValueError("wrist-camera STL is empty or malformed")
    if triangle_count > 200_000:
        raise ValueError("wrist-camera STL exceeds MuJoCo's supported face count")

    header = b"SemantiMill temporary ASCII-to-binary STL conversion; geometry unchanged"
    return header[:80].ljust(80, b" ") + struct.pack("<I", triangle_count) + triangle_data


def _quat_rotate(quaternion: list[float], vector: list[float]) -> list[float]:
    """Rotate a 3-vector by an MJCF-order quaternion (w, x, y, z)."""

    w, x, y, z = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    ]


def _quat_multiply(left: list[float], right: list[float]) -> list[float]:
    """Compose MJCF-order quaternions (w, x, y, z)."""

    w1, x1, y1, z1 = left
    w2, x2, y2, z2 = right
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _camera_pose_on_mount(geom: Any) -> tuple[list[float], list[float], list[float], list[float]]:
    """Place the board against the STL seating face and align its optics."""

    geom_pos = [float(value) for value in geom.pos]
    geom_quat = [float(value) for value in geom.quat]
    face_center_m = [value * 0.001 for value in _CAMERA_FACE_CENTER_MM]
    face_center_offset = _quat_rotate(geom_quat, face_center_m)
    face_center = [geom_pos[i] + face_center_offset[i] for i in range(3)]
    face_normal = _quat_rotate(geom_quat, _CAMERA_FACE_NORMAL)
    camera_quat = _quat_multiply(geom_quat, _CAMERA_QUATERNION_IN_MOUNT)

    half_module = _CAMERA_MODULE_THICKNESS_M / 2.0
    lens_center_offset = half_module + _CAMERA_LENS_HALF_LENGTH_M
    sensor_offset = half_module + 2.0 * _CAMERA_LENS_HALF_LENGTH_M
    module_center = [face_center[i] + face_normal[i] * half_module for i in range(3)]
    lens_center = [face_center[i] + face_normal[i] * lens_center_offset for i in range(3)]
    sensor_position = [face_center[i] + face_normal[i] * sensor_offset for i in range(3)]
    return module_center, lens_center, sensor_position, camera_quat


def _add_roboted_wrist_camera(spec: Any, binary_mount_path: Path, mujoco: Any) -> None:
    """Replace the stock fixed-jaw/wrist-roll mesh with RobotEd's mount."""

    try:
        old_camera_body = spec.body("camera_mount")
        gripper_body = spec.body("gripper")
    except (KeyError, ValueError) as exc:
        raise ValueError(
            "RobotEd camera replacement expects SO-101 bodies named "
            "'camera_mount' and 'gripper'"
        ) from exc

    # RobotEd's one-piece mount replaces the SO-101 wrist-roll/fixed-jaw part.
    # The upstream STL uses that part's coordinate frame, so retain its exact
    # parent-body transform and swap only the visual mesh asset.
    fixed_jaw_geoms = [
        geom
        for geom in gripper_body.geoms
        if geom.meshname == "wrist_roll_follower_so101_v1"
    ]
    if len(fixed_jaw_geoms) != 1:
        raise ValueError(
            "RobotEd camera replacement expects exactly one visual mesh named "
            "'wrist_roll_follower_so101_v1' on the 'gripper' body"
        )

    spec.add_mesh(
        name="roboted_integrated_wrist_camera_mount",
        file=str(binary_mount_path),
        scale=[0.001, 0.001, 0.001],
    )
    fixed_jaw_geom = fixed_jaw_geoms[0]
    fixed_jaw_geom.name = "roboted_integrated_wrist_camera_mount_visual"
    fixed_jaw_geom.meshname = "roboted_integrated_wrist_camera_mount"
    module_pos, lens_pos, camera_pos, camera_quat = _camera_pose_on_mount(fixed_jaw_geom)

    # The Menagerie camera is an add-on for its stock jaw. Remove it entirely;
    # its position is not the mount geometry and its 38 mm board is wrong.
    spec.delete(old_camera_body)

    # RobotEd sells the printed mount, not a specific UVC module. This board and
    # lens are visual placeholders; only the 32 x 32 mm footprint is specified.
    gripper_body.add_geom(
        name="roboted_uvc_32mm_module_placeholder",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.016, 0.016, 0.001],
        pos=module_pos,
        quat=camera_quat,
        rgba=[0.08, 0.08, 0.09, 1.0],
        contype=0,
        conaffinity=0,
    )
    gripper_body.add_geom(
        name="roboted_uvc_lens_placeholder",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.007, 0.00475],
        pos=lens_pos,
        quat=camera_quat,
        rgba=[0.015, 0.015, 0.02, 1.0],
        contype=0,
        conaffinity=0,
    )
    gripper_body.add_camera(
        name="roboted_wrist_cam_placeholder",
        pos=camera_pos,
        quat=camera_quat,
        fovy=61.0,
    )


def _load_model_and_data(
    scene_path: Path,
    *,
    steps: int = 0,
    roboted_wrist_camera: bool = False,
) -> tuple[Any, Any, Any]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    if steps > 1_000_000:
        raise ValueError("steps must not exceed 1,000,000")

    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "MuJoCo is optional; invoke this module with a Python environment "
            "that has the mujoco package installed"
        ) from exc

    scene_path = Path(scene_path).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"MJCF scene not found: {scene_path}")

    if not roboted_wrist_camera:
        model = mujoco.MjModel.from_xml_path(str(scene_path))
    else:
        source_mount = Path(__file__).resolve().parents[1] / _ROBOTED_MOUNT_RELATIVE_PATH
        if not source_mount.is_file():
            raise FileNotFoundError(f"bundled RobotEd-compatible mount not found: {source_mount}")
        spec = mujoco.MjSpec.from_file(str(scene_path))
        with tempfile.TemporaryDirectory(prefix="semantimill-mujoco-") as temp_dir:
            binary_mount = Path(temp_dir) / "roboted_wrist_camera_mount.stl"
            binary_mount.write_bytes(_roboted_mount_binary_stl(source_mount))
            _add_roboted_wrist_camera(spec, binary_mount, mujoco)
            model = spec.compile()

    data = mujoco.MjData(model)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return mujoco, model, data


def _report_scene(
    mujoco: Any,
    model: Any,
    data: Any,
    scene_path: Path,
    *,
    steps: int,
    roboted_wrist_camera: bool,
) -> dict[str, Any]:
    joints = []
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
        ) or f"joint_{joint_id}"
        joint_type = int(model.jnt_type[joint_id])
        limited = bool(model.jnt_limited[joint_id])
        joints.append(
            {
                "name": name,
                "type": _JOINT_TYPE_NAMES.get(joint_type, f"unknown_{joint_type}"),
                "limited": limited,
                "range_rad": (
                    [float(value) for value in model.jnt_range[joint_id]]
                    if limited
                    else None
                ),
            }
        )

    actuators = []
    for actuator_id in range(model.nu):
        name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id
        ) or f"actuator_{actuator_id}"
        actuator_joint_id = int(model.actuator_trnid[actuator_id, 0])
        joint_name = None
        if (
            int(model.actuator_trntype[actuator_id])
            == int(mujoco.mjtTrn.mjTRN_JOINT)
            and actuator_joint_id >= 0
        ):
            joint_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, actuator_joint_id
            )
        limited = bool(model.actuator_ctrllimited[actuator_id])
        actuators.append(
            {
                "name": name,
                "joint": joint_name,
                "control_limited": limited,
                "control_range": (
                    [float(value) for value in model.actuator_ctrlrange[actuator_id]]
                    if limited
                    else None
                ),
            }
        )

    projection_names = {
        int(mujoco.mjtProjection.mjPROJ_PERSPECTIVE): "perspective",
        int(mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC): "orthographic",
        int(mujoco.mjtProjection.mjPROJ_FISHEYE): "fisheye",
    }
    cameras = []
    for camera_id in range(model.ncam):
        name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_CAMERA, camera_id
        ) or f"camera_{camera_id}"
        body_id = int(model.cam_bodyid[camera_id])
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, body_id
        )
        projection = int(model.cam_projection[camera_id])
        cam_quaternion = [
            float(value) for value in model.cam_quat[camera_id]
        ]
        w, x, y, z = cam_quaternion
        cameras.append(
            {
                "name": name,
                "body": body_name,
                "local_position_m": [
                    float(value) for value in model.cam_pos[camera_id]
                ],
                "local_quaternion_wxyz": cam_quaternion,
                "local_view_direction": [
                    -2.0 * (x * z + w * y),
                    -2.0 * (y * z - w * x),
                    -(1.0 - 2.0 * (x * x + y * y)),
                ],
                "projection": projection_names.get(
                    projection, f"unknown_{projection}"
                ),
                "vertical_fov_degrees": (
                    float(model.cam_fovy[camera_id])
                    if projection
                    == int(mujoco.mjtProjection.mjPROJ_PERSPECTIVE)
                    else None
                ),
            }
        )

    report = {
        "scene": str(scene_path),
        "mujoco_version": mujoco.__version__,
        "scene_file_stem": scene_path.stem,
        "timestep_seconds": float(model.opt.timestep),
        "dimensions": {
            "joints": int(model.njnt),
            "qpos": int(model.nq),
            "qvel": int(model.nv),
            "actuators": int(model.nu),
            "bodies": int(model.nbody),
            "geometries": int(model.ngeom),
        },
        "joint_interface": joints,
        "actuator_interface": actuators,
        "cameras": cameras,
        "experiment": {
            "steps": steps,
            "simulated_seconds": float(data.time),
            "qpos": [float(value) for value in data.qpos],
            "qvel": [float(value) for value in data.qvel],
        },
    }
    if roboted_wrist_camera:
        report["wrist_camera_model"] = {
            "mount": "TheRobotStudio integrated 32 x 32 mm SO-101 wrist-camera replacement",
            "mount_replaces": "stock wrist_roll_follower_so101_v1 visual mesh on the gripper body",
            "stock_camera_assembly": "removed from the composed scene",
            "module": "32 x 32 mm visual placeholder; RobotEd does not include a camera module",
            "mount_contact": "32 mm board placeholder back face seated against the fitted STL camera face",
            "pose_and_optics": "orientation aligned to the mount face; sensor center and optics remain provisional",
            "mount_and_module_collision_geometry": "not modeled; stock gripper collision proxies remain approximate",
        }
    return report


def inspect_scene(
    scene_path: Path,
    *,
    steps: int = 0,
    roboted_wrist_camera: bool = False,
) -> dict[str, Any]:
    """Load an MJCF scene and report its joint, actuator, and camera interface."""

    mujoco, model, data = _load_model_and_data(
        scene_path,
        steps=steps,
        roboted_wrist_camera=roboted_wrist_camera,
    )
    return _report_scene(
        mujoco,
        model,
        data,
        Path(scene_path).expanduser().resolve(),
        steps=steps,
        roboted_wrist_camera=roboted_wrist_camera,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect an external MuJoCo MJCF scene. Optionally compose the "
            "RobotEd-compatible wrist mount in memory or open a separate viewer."
        )
    )
    parser.add_argument(
        "--scene",
        type=Path,
        required=True,
        help="path to a MuJoCo XML scene, for example a Menagerie scene.xml",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="number of zero-control physics steps to advance (default: 0; max: 1000000)",
    )
    parser.add_argument(
        "--roboted-wrist-camera",
        action="store_true",
        help="replace the stock wrist mesh with RobotEd's integrated mount and add a 32 mm module placeholder",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="open a separate MuJoCo viewer for the composed model",
    )
    args = parser.parse_args()

    try:
        mujoco, model, data = _load_model_and_data(
            args.scene,
            steps=args.steps,
            roboted_wrist_camera=args.roboted_wrist_camera,
        )
        report = _report_scene(
            mujoco,
            model,
            data,
            Path(args.scene).expanduser().resolve(),
            steps=args.steps,
            roboted_wrist_camera=args.roboted_wrist_camera,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(report, indent=2, sort_keys=True))
    if args.viewer:
        from mujoco import viewer

        viewer.launch(model, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
