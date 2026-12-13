"""MuJoCo renderer for randomised episode specifications (simulation only).

Builds one scene from a :class:`~semantimill.scene_spec.EpisodeSpec` on top of
the external SO-101 Menagerie model: a textured table, the task objects,
hollow cups, a key light with colour temperature, the overhead camera and the
wrist camera, each with the spec's jitter applied. It renders RGB and
segmentation images and writes the ground-truth record described in the scene
specification.

MuJoCo and NumPy are optional dependencies; nothing here touches hardware.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .camera_model import PinholeCamera, look_down_camera
from .mujoco_model import _ROBOTED_MOUNT_RELATIVE_PATH, _add_roboted_wrist_camera, _roboted_mount_binary_stl
from .png_io import write_png
from .scene_spec import (
    JOINT_NAMES,
    Catalogue,
    EpisodeSpec,
    Split,
    default_catalogue,
    sample_episode,
    seeds_in_split,
)
from .shape_sorting import Shape

RECORD_VERSION = "sim-ground-truth-1"

OVERHEAD_CAMERA_NAME = "semantimill_overhead_camera"
WRIST_CAMERA_NAME = "roboted_wrist_cam_placeholder"
OVERHEAD_RESOLUTION = (1280, 960)
OVERHEAD_FOVY_DEG = 42.0
OVERHEAD_POSITION_MM = (290.0, 0.0, 550.0)
WRIST_RESOLUTION = (640, 480)
WRIST_FOVY_DEG = 61.0

OBJECT_DENSITY_KG_M3 = 1000.0
CUP_FLOOR_MM = 3.0
CUP_WALL_SEGMENTS = 32
CUP_DENSITY_KG_M3 = 1000.0
SETTLE_SECONDS = 1.0
SETTLED_SPEED_M_S = 2e-3
# MuJoCo contacts soften with body mass, so gram-scale pieces slip out of the
# jaws in ways a rigid real piece would not. The no-slip friction solver
# removes that artefact; the grip torque can be capped as well (None keeps the
# model's servo limit).
GRIPPER_FORCE_LIMIT_NM: float | None = None
NOSLIP_ITERATIONS = 10
# At the model's 5 ms step and soft jaw contacts, a piece pinched at full servo
# torque sinks through the jaw's 2 mm collision boxes and stays wedged after
# release. A shorter step allows stiffer jaw contacts (the time constant must
# stay at least two steps).
SIM_TIMESTEP_S = 0.002
JAW_CONTACT_SOLREF = (0.004, 1.0)
JAW_CONTACT_SOLIMP = (0.95, 0.99, 0.0005, 0.5, 2.0)
JAW_BODIES = ("gripper", "moving_jaw_so101_v1")

# Arm pose used while the overhead image is taken: turned to the side and
# folded, outside the table workspace. Joint order follows JOINT_NAMES.
PARK_POSE_RAD = (1.75, -1.7, 1.55, 1.2, 0.0, 0.0)
# Arm pose for the wrist-camera survey image, chosen so that the camera looks
# down at the workspace.
SURVEY_POSE_RAD = (0.0, -0.9, 0.35, 1.25, 0.0, 0.25)

OBJECT_RGB = {
    "teal": (0.02, 0.60, 0.58),
    "orange": (1.0, 0.42, 0.04),
    "blue": (0.10, 0.24, 0.85),
    "red": (0.82, 0.06, 0.07),
    "yellow": (0.95, 0.82, 0.08),
}
CUP_RGB = {"white": (0.92, 0.92, 0.92), "grey": (0.66, 0.66, 0.66), "black": (0.07, 0.07, 0.07)}

# Eight neutral table finishes. Perception treats the table as the white
# reference, so they are kept free of hue.
TABLE_TEXTURES = (
    {"builtin": "flat", "rgb1": 0.46, "rgb2": 0.46, "mark": "random", "random": 0.02, "markrgb": 0.40},
    {"builtin": "flat", "rgb1": 0.34, "rgb2": 0.34, "mark": "random", "random": 0.03, "markrgb": 0.30},
    {"builtin": "checker", "rgb1": 0.42, "rgb2": 0.39, "mark": "none", "random": 0.0, "markrgb": 0.0},
    {"builtin": "flat", "rgb1": 0.52, "rgb2": 0.52, "mark": "random", "random": 0.05, "markrgb": 0.47},
    {"builtin": "checker", "rgb1": 0.30, "rgb2": 0.28, "mark": "none", "random": 0.0, "markrgb": 0.0},
    {"builtin": "flat", "rgb1": 0.40, "rgb2": 0.40, "mark": "random", "random": 0.08, "markrgb": 0.36},
    {"builtin": "flat", "rgb1": 0.55, "rgb2": 0.55, "mark": "none", "random": 0.0, "markrgb": 0.0},
    {"builtin": "checker", "rgb1": 0.50, "rgb2": 0.47, "mark": "random", "random": 0.02, "markrgb": 0.44},
)

INSTANCE_ID_ROBOT = 255
CUP_INSTANCE_BASE = 100


def colour_temperature_rgb(kelvin: float) -> tuple[float, float, float]:
    """Approximate black-body colour (Tanner Helland fit), scaled so the largest channel is 1."""

    t = max(1000.0, min(40000.0, float(kelvin))) / 100.0
    red = 255.0 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
    green = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
    if t >= 66:
        blue = 255.0
    elif t <= 19:
        blue = 0.0
    else:
        blue = 138.5177312231 * math.log(t - 10) - 305.0447927307
    channels = [max(0.0, min(255.0, value)) for value in (red, green, blue)]
    peak = max(channels)
    return tuple(value / peak for value in channels)  # type: ignore[return-value]


def exposure_gain(intensity: float, elevation_deg: float, ambient: float) -> float:
    """Simulated auto-exposure: keep a lit horizontal surface in a usable range.

    A residual dependence on intensity is kept so exposure is not perfect.
    """

    lit = intensity * math.sin(math.radians(elevation_deg)) + ambient
    return 0.8 / lit * (intensity / 0.9) ** 0.3


def nominal_overhead_camera() -> PinholeCamera:
    width, height = OVERHEAD_RESOLUTION
    return look_down_camera(width=width, height=height, vertical_fov_deg=OVERHEAD_FOVY_DEG, position_mm=OVERHEAD_POSITION_MM)


def resolved_overhead_camera(spec: EpisodeSpec) -> PinholeCamera:
    jitter = spec.overhead_camera
    return nominal_overhead_camera().with_offsets(
        position_offset_mm=jitter.position_offset_mm,
        rotation_offset_deg=jitter.rotation_offset_deg,
        focal_length_scale=jitter.focal_length_scale,
        principal_point_offset_px=jitter.principal_point_offset_px,
    )


def _prism_stl(side_m: float, height_m: float) -> bytes:
    """Equilateral triangular prism centred on its centroid, one vertex on +y."""

    half_side = side_m / 2.0
    tri_height = side_m * math.sqrt(3.0) / 2.0
    low_y = -tri_height / 3.0
    half_h = height_m / 2.0
    vertices = (
        (-half_side, low_y, -half_h), (half_side, low_y, -half_h), (0.0, 2.0 * tri_height / 3.0, -half_h),
        (-half_side, low_y, half_h), (half_side, low_y, half_h), (0.0, 2.0 * tri_height / 3.0, half_h),
    )
    faces = ((0, 2, 1), (3, 4, 5), (0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (2, 0, 3), (2, 3, 5))
    body = bytearray()
    for face in faces:
        a, b, c = (vertices[i] for i in face)
        ab = [b[i] - a[i] for i in range(3)]
        ac = [c[i] - a[i] for i in range(3)]
        normal = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]]
        norm = math.sqrt(sum(value * value for value in normal))
        normal = [value / norm for value in normal]
        centre = [(a[i] + b[i] + c[i]) / 3.0 for i in range(3)]
        if sum(normal[i] * centre[i] for i in range(3)) < 0:
            b, c = c, b
            normal = [-value for value in normal]
        body.extend(struct.pack("<12fH", *normal, *a, *b, *c, 0))
    return b"SemantiMill triangular prism".ljust(80, b" ") + struct.pack("<I", len(faces)) + body


def _yaw_quat(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) / 2.0
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _quat_from_axes(mujoco: Any, axes) -> list[float]:
    import numpy as np

    matrix = np.array([[axes[j][i] for j in range(3)] for i in range(3)], dtype=float).reshape(9)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, matrix)
    return [float(value) for value in quat]


@dataclass
class SimScene:
    """A compiled episode scene and the names needed to read it back."""

    spec: EpisodeSpec
    catalogue: Catalogue
    mujoco: Any
    model: Any
    data: Any
    overhead_camera: PinholeCamera
    object_bodies: dict[str, str] = field(default_factory=dict)
    cup_bodies: dict[str, str] = field(default_factory=dict)
    geom_instance: dict[int, int] = field(default_factory=dict)
    instance_names: dict[int, str] = field(default_factory=dict)

    def body_id(self, name: str) -> int:
        result = int(self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_BODY, name))
        if result < 0:
            raise ValueError(f"body {name!r} not found")
        return result

    def joint_qpos_address(self, name: str) -> int:
        joint = int(self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT, name))
        if joint < 0:
            raise ValueError(f"joint {name!r} not found")
        return int(self.model.jnt_qposadr[joint])

    def actuator_id(self, name: str) -> int:
        actuator = int(self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_ACTUATOR, name))
        if actuator < 0:
            raise ValueError(f"actuator {name!r} not found")
        return actuator


def _add_table(spec: Any, mujoco: Any, episode: EpisodeSpec) -> None:
    style = TABLE_TEXTURES[episode.table.texture_id % len(TABLE_TEXTURES)]
    tint = episode.table.tint_scale
    builtin = {"flat": mujoco.mjtBuiltin.mjBUILTIN_FLAT, "checker": mujoco.mjtBuiltin.mjBUILTIN_CHECKER}[style["builtin"]]
    mark = {"none": mujoco.mjtMark.mjMARK_NONE, "random": mujoco.mjtMark.mjMARK_RANDOM}[style["mark"]]
    level = lambda value: [min(1.0, value * tint)] * 3  # noqa: E731
    spec.add_texture(
        name="semantimill_table_texture",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=builtin,
        mark=mark,
        random=style["random"],
        rgb1=level(style["rgb1"]),
        rgb2=level(style["rgb2"]),
        markrgb=level(style["markrgb"]),
        width=512,
        height=512,
    )
    material = spec.add_material(name="semantimill_table_material", specular=0.05, shininess=0.1, reflectance=0.0)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "semantimill_table_texture"
    material.texuniform = True
    material.texrepeat = [40.0, 40.0]
    floor = spec.geom("floor")
    floor.material = "semantimill_table_material"


def _add_lighting(spec: Any, mujoco: Any, episode: EpisodeSpec) -> None:
    for light in list(spec.lights):
        spec.delete(light)
    lighting = episode.lighting
    tint = colour_temperature_rgb(lighting.colour_temperature_k)
    gain = exposure_gain(lighting.intensity, lighting.elevation_deg, lighting.ambient)
    azimuth = math.radians(lighting.azimuth_deg)
    elevation = math.radians(lighting.elevation_deg)
    toward_light = (math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation))
    spec.worldbody.add_light(
        name="semantimill_key_light",
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0.29 + toward_light[0], toward_light[1], toward_light[2]],
        dir=[-value for value in toward_light],
        diffuse=[gain * lighting.intensity * channel for channel in tint],
        ambient=[0.0, 0.0, 0.0],
        specular=[0.1, 0.1, 0.1],
        castshadow=True,
    )
    spec.visual.headlight.ambient = [gain * lighting.ambient * channel for channel in tint]
    spec.visual.headlight.diffuse = [0.0, 0.0, 0.0]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth = max(OVERHEAD_RESOLUTION[0], WRIST_RESOLUTION[0])
    spec.visual.global_.offheight = max(OVERHEAD_RESOLUTION[1], WRIST_RESOLUTION[1])


def _material(spec: Any, name: str, rgb, *, specular: float) -> str:
    spec.add_material(name=name, rgba=[*rgb, 1.0], specular=specular, shininess=0.2, reflectance=0.0)
    return name


def _add_objects(spec: Any, mujoco: Any, episode: EpisodeSpec, catalogue: Catalogue, temp_dir: Path, scene: SimScene) -> None:
    instances = {item.instance_id: item for item in catalogue.objects}
    for index, item in enumerate(episode.objects):
        instance = instances[item.instance_id]
        shade = instance.shade_scale
        rgb = [min(1.0, channel * shade) for channel in OBJECT_RGB[item.colour]]
        material = _material(spec, f"semantimill_{item.object_id}_material", rgb, specular=0.15)
        size_m = item.size_mm / 1000.0
        height_m = item.height_mm / 1000.0
        if item.shape is Shape.CIRCLE:
            volume = math.pi * (size_m / 2.0) ** 2 * height_m
        elif item.shape is Shape.SQUARE:
            volume = size_m * size_m * height_m
        else:
            volume = math.sqrt(3.0) / 4.0 * size_m * size_m * height_m
        mass = OBJECT_DENSITY_KG_M3 * volume * item.mass_scale
        name = f"semantimill_{item.object_id}"
        body = spec.worldbody.add_body(
            name=name,
            pos=[item.x_mm / 1000.0, item.y_mm / 1000.0, height_m / 2.0 + 0.0005],
            quat=_yaw_quat(item.yaw_deg),
        )
        body.add_freejoint(name=f"{name}_freejoint")
        common = {
            "name": f"{name}_geom",
            "material": material,
            "mass": mass,
            "friction": [item.friction, 0.01, 0.001],
            "condim": 4,
        }
        if item.shape is Shape.CIRCLE:
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[size_m / 2.0, height_m / 2.0, 0.0], **common)
        elif item.shape is Shape.SQUARE:
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[size_m / 2.0, size_m / 2.0, height_m / 2.0], **common)
        else:
            mesh_name = f"{name}_mesh"
            mesh_path = temp_dir / f"{mesh_name}.stl"
            mesh_path.write_bytes(_prism_stl(size_m, height_m))
            spec.add_mesh(name=mesh_name, file=str(mesh_path))
            geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, **common)
        scene.object_bodies[item.object_id] = name
        scene.instance_names[index + 1] = item.object_id
        geom.group = 0


def _add_cups(spec: Any, mujoco: Any, episode: EpisodeSpec, catalogue: Catalogue, scene: SimScene) -> None:
    instances = {item.instance_id: item for item in catalogue.cups}
    for index, item in enumerate(episode.cups):
        instance = instances[item.instance_id]
        material = _material(spec, f"semantimill_{item.cup_id}_material", CUP_RGB[instance.colour], specular=0.2)
        inner = instance.inner_diameter_mm / 2000.0
        wall = instance.wall_mm / 1000.0
        outer = inner + wall
        height = instance.height_mm / 1000.0
        floor = CUP_FLOOR_MM / 1000.0
        name = f"semantimill_{item.cup_id}"
        body = spec.worldbody.add_body(name=name, pos=[item.x_mm / 1000.0, item.y_mm / 1000.0, 0.0005])
        body.add_freejoint(name=f"{name}_freejoint")
        # Four turned boxes with their corners on the outer radius cover the
        # disc to within 6 % of its radius. A flat cylinder is avoided: its
        # contacts with falling pieces report penetrations of several
        # centimetres and throw the cup aside. The boxes are hidden (group 3)
        # because their coplanar tops render as a moire pattern; a disc that
        # takes no part in collisions is drawn instead.
        slab_half_width = outer * math.sin(math.pi / 8.0)
        slab_half_length = outer * math.cos(math.pi / 8.0)
        for slab in range(4):
            body.add_geom(
                name=f"{name}_floor_{slab}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[slab_half_length, slab_half_width, floor / 2.0],
                pos=[0.0, 0.0, floor / 2.0],
                quat=_yaw_quat(45.0 * slab),
                rgba=[0.0, 0.0, 0.0, 0.0],
                group=3,
                density=CUP_DENSITY_KG_M3 / 4.0,
            )
        body.add_geom(
            name=f"{name}_floor_visual",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[outer, floor / 2.0, 0.0],
            pos=[0.0, 0.0, floor / 2.0],
            material=material,
            contype=0,
            conaffinity=0,
            density=0.0,
        )
        half_length = outer * math.tan(math.pi / CUP_WALL_SEGMENTS)
        wall_half_height = (height - floor) / 2.0
        for segment in range(CUP_WALL_SEGMENTS):
            angle = 2.0 * math.pi * segment / CUP_WALL_SEGMENTS
            radius = inner + wall / 2.0
            body.add_geom(
                name=f"{name}_wall_{segment}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[wall / 2.0, half_length, wall_half_height],
                pos=[radius * math.cos(angle), radius * math.sin(angle), floor + wall_half_height],
                quat=_yaw_quat(math.degrees(angle)),
                material=material,
                density=CUP_DENSITY_KG_M3,
            )
        scene.cup_bodies[item.cup_id] = name
        scene.instance_names[CUP_INSTANCE_BASE + index + 1] = item.cup_id


def _add_overhead_camera(spec: Any, mujoco: Any, camera: PinholeCamera) -> None:
    node = spec.worldbody.add_camera(
        name=OVERHEAD_CAMERA_NAME,
        pos=[value / 1000.0 for value in camera.position_mm],
        quat=_quat_from_axes(mujoco, camera.axes),
    )
    _set_intrinsics(node, camera.width, camera.height, camera.fx, camera.fy, camera.cx, camera.cy)


def _set_intrinsics(node: Any, width: int, height: int, fx: float, fy: float, cx: float, cy: float) -> None:
    # MuJoCo measures the principal point as an offset from the image centre,
    # with the opposite sign to pixel coordinates.
    node.resolution = [width, height]
    node.sensor_size = [width * 3e-6, height * 3e-6]
    node.focal_pixel = [fx, fy]
    node.principal_pixel = [width / 2.0 - 0.5 - cx, height / 2.0 - 0.5 - cy]


def _jitter_wrist_camera(spec: Any, mujoco: Any, episode: EpisodeSpec) -> None:
    from .camera_model import rotation_xyz_deg

    node = spec.camera(WRIST_CAMERA_NAME)
    jitter = episode.wrist_camera
    base_quat = [float(value) for value in node.quat]
    rotation = rotation_xyz_deg(*jitter.rotation_offset_deg)
    import numpy as np

    base = np.zeros(9)
    mujoco.mju_quat2Mat(base, np.array(base_quat))
    base = base.reshape(3, 3)
    turned = base @ np.array(rotation)
    offset = base @ (np.array(jitter.position_offset_mm) / 1000.0)
    node.pos = [float(node.pos[i]) + float(offset[i]) for i in range(3)]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, turned.reshape(9))
    node.quat = [float(value) for value in quat]
    width, height = WRIST_RESOLUTION
    focal = (height / 2.0) / math.tan(math.radians(WRIST_FOVY_DEG) / 2.0)
    _set_intrinsics(
        node,
        width,
        height,
        focal * jitter.focal_length_scale[0],
        focal * jitter.focal_length_scale[1],
        width / 2.0 - 0.5 + jitter.principal_point_offset_px[0],
        height / 2.0 - 0.5 + jitter.principal_point_offset_px[1],
    )


def build_scene(episode: EpisodeSpec, scene_path: Path, *, catalogue: Catalogue | None = None) -> SimScene:
    """Compile the MuJoCo model for one episode and return it with the arm parked."""

    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError("the scene renderer needs the optional mujoco package") from exc
    catalogue = catalogue if catalogue is not None else default_catalogue()
    scene_path = Path(scene_path).expanduser().resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"MuJoCo scene not found: {scene_path}")
    spec = mujoco.MjSpec.from_file(str(scene_path))
    overhead = resolved_overhead_camera(episode)
    with tempfile.TemporaryDirectory(prefix="semantimill-episode-") as temp_name:
        temp_dir = Path(temp_name)
        source_mount = Path(__file__).resolve().parent / _ROBOTED_MOUNT_RELATIVE_PATH
        mount_path = temp_dir / "roboted_wrist_camera_mount.stl"
        mount_path.write_bytes(_roboted_mount_binary_stl(source_mount))
        _add_roboted_wrist_camera(spec, mount_path, mujoco)
        _jitter_wrist_camera(spec, mujoco, episode)
        _add_table(spec, mujoco, episode)
        _add_lighting(spec, mujoco, episode)
        scene = SimScene(episode, catalogue, mujoco, None, None, overhead)
        _add_objects(spec, mujoco, episode, catalogue, temp_dir, scene)
        _add_cups(spec, mujoco, episode, catalogue, scene)
        _add_overhead_camera(spec, mujoco, overhead)
        if GRIPPER_FORCE_LIMIT_NM is not None:
            spec.actuator("gripper").forcerange = [-GRIPPER_FORCE_LIMIT_NM, GRIPPER_FORCE_LIMIT_NM]
        spec.option.noslip_iterations = NOSLIP_ITERATIONS
        spec.option.timestep = SIM_TIMESTEP_S
        for geom in spec.geoms:
            if geom.priority >= 1 and geom.parent.name in JAW_BODIES:
                geom.solref = list(JAW_CONTACT_SOLREF)
                geom.solimp = list(JAW_CONTACT_SOLIMP)
        model = spec.compile()
    data = mujoco.MjData(model)
    scene.model = model
    scene.data = data
    for object_id, body in scene.object_bodies.items():
        index = next(key for key, value in scene.instance_names.items() if value == object_id)
        for geom in _body_geoms(model, scene.body_id(body)):
            scene.geom_instance[geom] = index
    for cup_id, body in scene.cup_bodies.items():
        index = next(key for key, value in scene.instance_names.items() if value == cup_id)
        for geom in _body_geoms(model, scene.body_id(body)):
            scene.geom_instance[geom] = index
    set_arm_pose(scene, PARK_POSE_RAD)
    return scene


def _body_geoms(model: Any, body_id: int) -> list[int]:
    start = int(model.body_geomadr[body_id])
    return list(range(start, start + int(model.body_geomnum[body_id])))


def set_arm_pose(scene: SimScene, pose_rad) -> None:
    """Place the arm at a joint pose and hold it there with the position actuators."""

    for name, value in zip(JOINT_NAMES, pose_rad, strict=True):
        scene.data.qpos[scene.joint_qpos_address(name)] = value
        scene.data.ctrl[scene.actuator_id(name)] = value
    scene.mujoco.mj_forward(scene.model, scene.data)


def settle(scene: SimScene, seconds: float = SETTLE_SECONDS) -> bool:
    """Step until the scene rests; return whether every task body came to rest."""

    import numpy as np

    steps = max(1, int(round(seconds / scene.model.opt.timestep)))
    for _ in range(steps):
        scene.mujoco.mj_step(scene.model, scene.data)
    speeds = []
    for body in (*scene.object_bodies.values(), *scene.cup_bodies.values()):
        velocity = np.zeros(6)
        scene.mujoco.mj_objectVelocity(
            scene.model, scene.data, scene.mujoco.mjtObj.mjOBJ_BODY, scene.body_id(body), velocity, 0
        )
        speeds.append(float(np.linalg.norm(velocity[3:])))
    return all(speed < SETTLED_SPEED_M_S for speed in speeds)


def body_pose_mm(scene: SimScene, body: str) -> dict[str, float]:
    """Table-frame pose of a body: position in mm and yaw, pitch, roll in degrees."""

    body_id = scene.body_id(body)
    x, y, z = (float(value) * 1000.0 for value in scene.data.xpos[body_id])
    matrix = scene.data.xmat[body_id].reshape(3, 3)
    yaw = math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(matrix[2, 0])))))
    roll = math.degrees(math.atan2(float(matrix[2, 1]), float(matrix[2, 2])))
    return {"x_mm": x, "y_mm": y, "z_mm": z, "yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll}


def camera_from_model(scene: SimScene, camera_name: str, data: Any = None) -> PinholeCamera:
    """The camera as rendered at the current state, as a :class:`PinholeCamera`.

    ``data`` may be another ``MjData`` of the same model whose kinematics have
    been computed, for example at the joint positions a controller believes in.
    """

    mujoco, model = scene.mujoco, scene.model
    data = scene.data if data is None else data
    camera = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
    if camera < 0:
        raise ValueError(f"camera {camera_name!r} not found")
    width, height = (int(value) for value in model.cam_resolution[camera])
    intrinsic = model.cam_intrinsic[camera]
    sensor = model.cam_sensorsize[camera]
    fx = float(intrinsic[0]) / float(sensor[0]) * width
    fy = float(intrinsic[1]) / float(sensor[1]) * height
    offset_x = float(intrinsic[2]) / float(sensor[0]) * width
    offset_y = float(intrinsic[3]) / float(sensor[1]) * height
    rotation = data.cam_xmat[camera].reshape(3, 3)
    return PinholeCamera(
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=width / 2.0 - 0.5 - offset_x,
        cy=height / 2.0 - 0.5 - offset_y,
        position_mm=tuple(float(value) * 1000.0 for value in data.cam_xpos[camera]),
        axes=tuple(tuple(float(rotation[i, j]) for i in range(3)) for j in range(3)),
    )


class SceneRenderer:
    """Offscreen RGB and segmentation renderer for one camera of a scene."""

    def __init__(self, scene: SimScene, camera_name: str) -> None:
        mujoco, model = scene.mujoco, scene.model
        camera = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
        if camera < 0:
            raise ValueError(f"camera {camera_name!r} not found")
        width, height = (int(value) for value in model.cam_resolution[camera])
        self.scene = scene
        self.camera_name = camera_name
        self.renderer = mujoco.Renderer(model, height=height, width=width)

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> "SceneRenderer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def rgb(self) -> Any:
        self.renderer.disable_segmentation_rendering()
        self.renderer.update_scene(self.scene.data, camera=self.camera_name)
        return self.renderer.render().copy()

    def instance_ids(self, only_geoms: set[int] | None = None) -> Any:
        """Per-pixel instance ids: objects 1.., cups 101.., robot 255, table 0."""

        import numpy as np

        mujoco, model = self.scene.mujoco, self.scene.model
        original_groups = None
        option = mujoco.MjvOption()
        if only_geoms is not None:
            original_groups = model.geom_group.copy()
            for geom in range(model.ngeom):
                if geom not in only_geoms:
                    model.geom_group[geom] = 5
            option.geomgroup[5] = 0
        try:
            self.renderer.enable_segmentation_rendering()
            self.renderer.update_scene(self.scene.data, camera=self.camera_name, scene_option=option)
            segmentation = self.renderer.render().copy()
        finally:
            self.renderer.disable_segmentation_rendering()
            if original_groups is not None:
                model.geom_group[:] = original_groups
        geom_ids = segmentation[..., 0]
        geom_type = segmentation[..., 1]
        result = np.zeros(geom_ids.shape, dtype=np.uint8)
        is_geom = (geom_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom_ids >= 0)
        lookup = np.zeros(model.ngeom, dtype=np.uint8)
        floor = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
        robot_bodies = _robot_body_ids(self.scene)
        for geom in range(model.ngeom):
            if geom in self.scene.geom_instance:
                lookup[geom] = self.scene.geom_instance[geom]
            elif geom != floor and int(model.geom_bodyid[geom]) in robot_bodies:
                lookup[geom] = INSTANCE_ID_ROBOT
        result[is_geom] = lookup[geom_ids[is_geom]]
        return result


def _robot_body_ids(scene: SimScene) -> set[int]:
    task_bodies = {scene.body_id(name) for name in (*scene.object_bodies.values(), *scene.cup_bodies.values())}
    return {body for body in range(1, scene.model.nbody) if body not in task_bodies}


def _mask_stats(instances: Any, index: int) -> dict[str, Any] | None:
    import numpy as np

    ys, xs = np.nonzero(instances == index)
    if xs.size == 0:
        return None
    return {
        "pixel_centroid": [float(xs.mean()), float(ys.mean())],
        "pixel_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "visible_pixels": int(xs.size),
    }


def _camera_labels(scene: SimScene, renderer: SceneRenderer, camera: PinholeCamera, instances: Any) -> dict[str, Any]:
    """Per-instance pixel fields for one camera."""

    labels: dict[str, Any] = {}
    for index, name in scene.instance_names.items():
        stats = _mask_stats(instances, index)
        geoms = {geom for geom, value in scene.geom_instance.items() if value == index}
        alone = renderer.instance_ids(geoms)
        unoccluded = int((alone == index).sum())
        entry: dict[str, Any] = {"visible_pixels": 0, "unoccluded_pixels": unoccluded, "visibility_fraction": 0.0}
        if stats is not None:
            entry.update(stats)
            entry["visibility_fraction"] = stats["visible_pixels"] / unoccluded if unoccluded else 0.0
        body = scene.object_bodies.get(name) or scene.cup_bodies[name]
        pose = body_pose_mm(scene, body)
        try:
            if name in scene.cup_bodies:
                cup = next(item for item in scene.spec.cups if item.cup_id == name)
                rim_z = pose["z_mm"] - 0.5 + cup.height_mm
                entry["projected_centre_px"] = list(camera.project((pose["x_mm"], pose["y_mm"], rim_z)))
                points = [
                    camera.project((
                        pose["x_mm"] + cup.inner_diameter_mm / 2.0 * math.cos(2 * math.pi * k / 36),
                        pose["y_mm"] + cup.inner_diameter_mm / 2.0 * math.sin(2 * math.pi * k / 36),
                        rim_z,
                    ))
                    for k in range(36)
                ]
                entry["rim_opening_px"] = [[round(u, 2), round(v, 2)] for u, v in points]
            else:
                entry["projected_centre_px"] = list(camera.project((pose["x_mm"], pose["y_mm"], pose["z_mm"])))
        except ValueError:
            entry["projected_centre_px"] = None
        labels[name] = entry
    return labels


def ground_truth(scene: SimScene, *, settled: bool, cameras: dict[str, dict[str, Any]], arm_pose: dict[str, Any]) -> dict[str, Any]:
    episode = scene.spec
    cup_instances = {item.instance_id: item for item in scene.catalogue.cups}
    objects = []
    for item in episode.objects:
        objects.append({
            "object_id": item.object_id,
            "instance_id": item.instance_id,
            "shape": item.shape.value,
            "colour": item.colour,
            "size_mm": item.size_mm,
            "height_mm": item.height_mm,
            "footprint_radius_mm": item.footprint_radius_mm,
            "pose": body_pose_mm(scene, scene.object_bodies[item.object_id]),
        })
    cups = []
    for item in episode.cups:
        instance = cup_instances[item.instance_id]
        pose = body_pose_mm(scene, scene.cup_bodies[item.cup_id])
        cups.append({
            "cup_id": item.cup_id,
            "instance_id": item.instance_id,
            "inner_diameter_mm": item.inner_diameter_mm,
            "wall_mm": instance.wall_mm,
            "colour": instance.colour,
            "rim_height_mm": round(pose["z_mm"] - 0.5 + item.height_mm, 4),
            "pose": pose,
        })
    import mujoco

    return {
        "record_version": RECORD_VERSION,
        "spec_version": episode.spec_version,
        "split_version": episode.split_version,
        "seed": episode.seed,
        "split": episode.split.value,
        "spec_digest": episode.digest(),
        "renderer": {"simulator": "mujoco", "version": mujoco.__version__, "code": "semantimill.sim_scene"},
        "cameras": cameras,
        "objects": objects,
        "cups": cups,
        "arm": arm_pose,
        "lighting": {
            **json.loads(json.dumps(episode.to_dict()["lighting"])),
            "rgb_tint": list(colour_temperature_rgb(episode.lighting.colour_temperature_k)),
            "exposure_gain": exposure_gain(episode.lighting.intensity, episode.lighting.elevation_deg, episode.lighting.ambient),
        },
        "table": {**episode.to_dict()["table"], "style": TABLE_TEXTURES[episode.table.texture_id % len(TABLE_TEXTURES)]},
        "instruction": episode.to_dict()["instruction"],
        "settle": {"seconds": SETTLE_SECONDS, "settled": settled},
    }


def _arm_record(scene: SimScene) -> dict[str, Any]:
    return {
        "joint_positions_rad": {name: float(scene.data.qpos[scene.joint_qpos_address(name)]) for name in JOINT_NAMES},
        **scene.spec.to_dict()["arm"],
    }


def render_episode(episode: EpisodeSpec, scene_path: Path, out_dir: Path, *, catalogue: Catalogue | None = None) -> dict[str, Any]:
    """Render both cameras for one episode and write images plus ground truth to ``out_dir``."""

    out_dir.mkdir(parents=True, exist_ok=True)
    scene = build_scene(episode, scene_path, catalogue=catalogue)
    settled = settle(scene)
    cameras: dict[str, dict[str, Any]] = {}
    with SceneRenderer(scene, OVERHEAD_CAMERA_NAME) as renderer:
        camera = camera_from_model(scene, OVERHEAD_CAMERA_NAME)
        rgb = renderer.rgb()
        instances = renderer.instance_ids()
        write_png(out_dir / "overhead.png", rgb)
        write_png(out_dir / "overhead_instances.png", instances)
        cameras["overhead"] = {
            **camera.to_dict(),
            "jitter": episode.to_dict()["overhead_camera"],
            "image": "overhead.png",
            "instances": "overhead_instances.png",
            "arm_joint_positions_rad": _arm_record(scene)["joint_positions_rad"],
            "labels": _camera_labels(scene, renderer, camera, instances),
        }
    park_qpos = scene.data.qpos.copy()
    set_arm_pose(scene, SURVEY_POSE_RAD)
    with SceneRenderer(scene, WRIST_CAMERA_NAME) as renderer:
        camera = camera_from_model(scene, WRIST_CAMERA_NAME)
        rgb = renderer.rgb()
        instances = renderer.instance_ids()
        write_png(out_dir / "wrist.png", rgb)
        write_png(out_dir / "wrist_instances.png", instances)
        cameras["wrist"] = {
            **camera.to_dict(),
            "jitter": episode.to_dict()["wrist_camera"],
            "image": "wrist.png",
            "instances": "wrist_instances.png",
            "arm_joint_positions_rad": _arm_record(scene)["joint_positions_rad"],
            "labels": _camera_labels(scene, renderer, camera, instances),
        }
    scene.data.qpos[:] = park_qpos
    scene.mujoco.mj_forward(scene.model, scene.data)
    record = ground_truth(scene, settled=settled, cameras=cameras, arm_pose=_arm_record(scene))
    (out_dir / "ground_truth.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / "episode_spec.json").write_text(episode.to_json() + "\n", encoding="utf-8")
    return record


def file_digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render randomised episodes in MuJoCo (simulation only).")
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", type=int, nargs="+", help="explicit seeds")
    group.add_argument("--split", choices=[item.value for item in Split], help="render the first seeds of a split")
    parser.add_argument("--count", type=int, default=5, help="number of seeds with --split")
    args = parser.parse_args(argv)
    seeds = args.seeds if args.seeds else seeds_in_split(Split(args.split), args.count)
    for seed in seeds:
        record = render_episode(sample_episode(seed), args.scene, args.out / f"seed_{seed:06d}")
        print(json.dumps({"seed": seed, "split": record["split"], "settled": record["settle"]["settled"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
