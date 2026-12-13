"""Seeded episode specifications and frozen data splits for randomised scenes.

This module only describes episodes; it does not render or simulate them, and
needs no MuJoCo. Every random value comes from ``random.Random.random()``,
the one method whose sequence Python guarantees across versions for a given
seed. Each scene component (layout, table, lighting, each camera, arm, instruction)
draws from its own seed-derived stream, so adding or changing one component's
variables does not shift the others.

Nominal sizes, the workspace and every range in :class:`SceneBounds` are
placeholders until the real kit, cups, camera and arm are measured.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from enum import Enum
from math import floor, hypot, isfinite, sqrt
from typing import Any, Iterable, Sequence

from .grounding import GroundingRefused, choose_destination
from .language_task import Colour
from .shape_sorting import Shape

SPEC_VERSION = "scene-spec-3"
# Random streams keep the scene-spec-2 key: version 3 changed only the
# two-cup tie rule, so scenes are unchanged and only expected outcomes differ.
_STREAM_KEY = "scene-spec-2"
SPLIT_VERSION = "split-2"
DEFAULT_SPLIT_SALT = "semantimill-scene-split-2"
DEFAULT_HELD_OUT_PAIRING_COUNT = 2

TASK_COLOURS = tuple(item.value for item in Colour)
DISTRACTOR_COLOURS = ("red", "yellow")
OBJECT_COLOURS = TASK_COLOURS + DISTRACTOR_COLOURS
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class Split(str, Enum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    HELD_OUT = "held_out"


DEFAULT_SPLIT_FRACTIONS = ((Split.DEVELOPMENT, 0.6), (Split.VALIDATION, 0.2), (Split.HELD_OUT, 0.2))


# Catalogue ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ObjectInstance:
    """One object model. ``size_mm`` is the circle diameter or polygon side."""

    instance_id: str
    shape: Shape
    colour: str
    size_mm: float
    height_mm: float
    shade_scale: float

    @property
    def stratum(self) -> tuple[str, str]:
        return self.shape.value, self.colour


@dataclass(frozen=True, slots=True)
class CupInstance:
    instance_id: str
    inner_diameter_mm: float
    height_mm: float
    wall_mm: float
    colour: str


@dataclass(frozen=True, slots=True)
class Catalogue:
    objects: tuple[ObjectInstance, ...]
    cups: tuple[CupInstance, ...]

    def __post_init__(self) -> None:
        objects = tuple(self.objects)
        cups = tuple(self.cups)
        ids = [item.instance_id for item in objects] + [item.instance_id for item in cups]
        if len(ids) != len(set(ids)):
            raise ValueError("catalogue instance ids must be unique")
        if not objects or not cups:
            raise ValueError("catalogue needs at least one object and one cup")
        object.__setattr__(self, "objects", objects)
        object.__setattr__(self, "cups", cups)


_OBJECT_VARIANTS = (
    # (size_mm, height_mm, shade_scale)
    (20.0, 12.0, 1.00),
    (18.0, 10.0, 0.90),
    (22.0, 14.0, 1.10),
    (24.0, 12.0, 0.95),
)
_CUPS = (
    # (inner_diameter_mm, height_mm, wall_mm, colour)
    (60.0, 60.0, 3.0, "white"),
    (70.0, 80.0, 3.0, "grey"),
    (80.0, 70.0, 3.0, "white"),
    (90.0, 100.0, 4.0, "black"),
    (75.0, 55.0, 3.0, "black"),
    (85.0, 90.0, 4.0, "grey"),
    (65.0, 75.0, 3.0, "white"),
    (95.0, 85.0, 4.0, "grey"),
    (68.0, 95.0, 3.0, "black"),
    (88.0, 60.0, 4.0, "white"),
)


def default_catalogue() -> Catalogue:
    """Placeholder catalogue: 3 shapes x 5 colours x 4 variants, and 10 cups."""

    objects = tuple(
        ObjectInstance(f"{colour}-{shape.value}-v{index}", shape, colour, size, height, shade)
        for shape in Shape
        for colour in OBJECT_COLOURS
        for index, (size, height, shade) in enumerate(_OBJECT_VARIANTS)
    )
    cups = tuple(
        CupInstance(f"cup-d{int(diameter)}-h{int(height)}", diameter, height, wall, colour)
        for diameter, height, wall, colour in _CUPS
    )
    return Catalogue(objects, cups)


# Splits -------------------------------------------------------------------


def _check_fractions(fractions: Sequence[tuple[Split, float]]) -> tuple[tuple[Split, float], ...]:
    fractions = tuple(fractions)
    if [split for split, _ in fractions] != list(Split):
        raise ValueError("fractions must list development, validation and held_out in that order")
    if any(not isfinite(value) or value <= 0 for _, value in fractions):
        raise ValueError("split fractions must be finite and positive")
    if abs(sum(value for _, value in fractions) - 1.0) > 1e-9:
        raise ValueError("split fractions must sum to one")
    return fractions


def _unit_hash(salt: str, namespace: str, key: str) -> float:
    digest = hashlib.sha256(f"{salt}|{namespace}|{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def assign_split(
    namespace: str,
    key: str,
    *,
    salt: str = DEFAULT_SPLIT_SALT,
    fractions: Sequence[tuple[Split, float]] = DEFAULT_SPLIT_FRACTIONS,
) -> Split:
    """Assign one key to a split from a salted SHA-256 hash.

    The result depends only on the salt, namespace, key and fractions, so it
    is stable across runs, machines and Python versions, and adding new keys
    never moves existing ones.
    """

    fractions = _check_fractions(fractions)
    value = _unit_hash(salt, namespace, key)
    cumulative = 0.0
    for split, fraction in fractions:
        cumulative += fraction
        if value < cumulative:
            return split
    return fractions[-1][0]


def split_of_seed(
    seed: int,
    *,
    salt: str = DEFAULT_SPLIT_SALT,
    fractions: Sequence[tuple[Split, float]] = DEFAULT_SPLIT_FRACTIONS,
) -> Split:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return assign_split("seed", str(seed), salt=salt, fractions=fractions)


def seeds_in_split(
    split: Split,
    count: int,
    *,
    start: int = 0,
    salt: str = DEFAULT_SPLIT_SALT,
    fractions: Sequence[tuple[Split, float]] = DEFAULT_SPLIT_FRACTIONS,
) -> tuple[int, ...]:
    """The first ``count`` seeds at or above ``start`` that belong to ``split``."""

    if not isinstance(split, Split):
        raise ValueError("split must be a Split")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    seeds = []
    seed = start
    while len(seeds) < count:
        if split_of_seed(seed, salt=salt, fractions=fractions) is split:
            seeds.append(seed)
        seed += 1
    return tuple(seeds)


def _allocate(count: int, fractions: Sequence[tuple[Split, float]]) -> dict[Split, int]:
    raw = [(split, count * fraction) for split, fraction in fractions]
    allocation = {split: floor(value) for split, value in raw}
    remainder = count - sum(allocation.values())
    by_remainder = sorted(raw, key=lambda pair: (-(pair[1] - floor(pair[1])), list(Split).index(pair[0])))
    for split, _ in by_remainder[:remainder]:
        allocation[split] += 1
    for split in Split:
        if allocation[split] == 0:
            donor = max(Split, key=lambda item: (allocation[item], -list(Split).index(item)))
            allocation[donor] -= 1
            allocation[split] += 1
    return allocation


def split_instances(
    namespace: str,
    items: Iterable[Any],
    *,
    key=lambda item: item.instance_id,
    stratum=lambda item: "all",
    salt: str = DEFAULT_SPLIT_SALT,
    fractions: Sequence[tuple[Split, float]] = DEFAULT_SPLIT_FRACTIONS,
) -> dict[Split, tuple[str, ...]]:
    """Divide instances into disjoint splits, stratum by stratum.

    Within each stratum, items are ordered by salted hash and cut by
    largest-remainder counts, with at least one item in every split. Each
    stratum therefore needs at least three items. The result does not depend
    on the input order.
    """

    fractions = _check_fractions(fractions)
    strata: dict[Any, list[str]] = {}
    for item in items:
        strata.setdefault(stratum(item), []).append(key(item))
    result: dict[Split, list[str]] = {split: [] for split in Split}
    for group, keys in sorted(strata.items(), key=lambda pair: str(pair[0])):
        if len(keys) != len(set(keys)):
            raise ValueError(f"duplicate keys in stratum {group!r}")
        if len(keys) < len(Split):
            raise ValueError(f"stratum {group!r} has {len(keys)} items; at least {len(Split)} are needed")
        ordered = sorted(keys, key=lambda value: (_unit_hash(salt, namespace, value), value))
        allocation = _allocate(len(ordered), fractions)
        position = 0
        for split in Split:
            result[split].extend(ordered[position : position + allocation[split]])
            position += allocation[split]
    return {split: tuple(sorted(values)) for split, values in result.items()}


@dataclass(frozen=True, slots=True)
class SplitManifest:
    """Frozen assignment of object instances, cups and seeds to splits.

    ``held_out_pairings`` lists (shape, colour) pairs whose instances all sit
    in the held-out split, so tuning never sees those combinations.
    """

    split_version: str
    salt: str
    fractions: tuple[tuple[Split, float], ...]
    held_out_pairings: tuple[tuple[str, str], ...]
    objects: dict[Split, tuple[str, ...]]
    cups: dict[Split, tuple[str, ...]]

    def split_of_seed(self, seed: int) -> Split:
        return split_of_seed(seed, salt=self.salt, fractions=self.fractions)

    def to_dict(self) -> dict:
        return {
            "split_version": self.split_version,
            "salt": self.salt,
            "fractions": {split.value: value for split, value in self.fractions},
            "seed_rule": "sha256(salt|seed|<seed>) bucketed by cumulative fractions",
            "held_out_pairings": [list(pair) for pair in self.held_out_pairings],
            "objects": {split.value: list(ids) for split, ids in self.objects.items()},
            "cups": {split.value: list(ids) for split, ids in self.cups.items()},
        }


def select_held_out_pairings(count: int, *, salt: str = DEFAULT_SPLIT_SALT) -> tuple[tuple[str, str], ...]:
    """Pick task (shape, colour) pairings to hold out, by salted hash.

    No two picks share a shape or a colour, so every task colour and every
    shape still appears in development with some other partner.
    """

    limit = min(len(Shape), len(TASK_COLOURS))
    if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= limit:
        raise ValueError(f"held-out pairing count must be an integer from 0 to {limit}")
    pairings = sorted(
        ((shape.value, colour) for shape in Shape for colour in TASK_COLOURS),
        key=lambda pair: (_unit_hash(salt, "pairing", f"{pair[0]}/{pair[1]}"), pair),
    )
    chosen: list[tuple[str, str]] = []
    for shape, colour in pairings:
        if len(chosen) == count:
            break
        if all(shape != other_shape and colour != other_colour for other_shape, other_colour in chosen):
            chosen.append((shape, colour))
    return tuple(sorted(chosen))


def build_split_manifest(
    catalogue: Catalogue,
    *,
    salt: str = DEFAULT_SPLIT_SALT,
    fractions: Sequence[tuple[Split, float]] = DEFAULT_SPLIT_FRACTIONS,
    held_out_pairing_count: int = DEFAULT_HELD_OUT_PAIRING_COUNT,
) -> SplitManifest:
    """Hold out whole pairings, then stratify the remaining objects by (shape, colour).

    Every other shape/colour combination therefore appears in every split, and
    the held-out pairings appear only in the held-out split.
    """

    fractions = _check_fractions(fractions)
    pairings = select_held_out_pairings(held_out_pairing_count, salt=salt)
    held_back = [item for item in catalogue.objects if item.stratum in pairings]
    remaining = [item for item in catalogue.objects if item.stratum not in pairings]
    objects = split_instances(
        "object", remaining, stratum=lambda item: item.stratum, salt=salt, fractions=fractions
    )
    objects[Split.HELD_OUT] = tuple(sorted(objects[Split.HELD_OUT] + tuple(item.instance_id for item in held_back)))
    return SplitManifest(
        split_version=SPLIT_VERSION,
        salt=salt,
        fractions=fractions,
        held_out_pairings=pairings,
        objects=objects,
        cups=split_instances("cup", catalogue.cups, salt=salt, fractions=fractions),
    )


# Bounds -------------------------------------------------------------------

Range = tuple[float, float]


@dataclass(frozen=True, slots=True)
class SceneBounds:
    """Documented sampling bounds. All values are placeholders until measured."""

    object_count: tuple[int, int] = (1, 6)
    cup_count: tuple[int, int] = (1, 2)
    size_scale: Range = (0.9, 1.1)
    mass_scale: Range = (0.8, 1.2)
    friction: Range = (0.5, 1.0)
    workspace_x_mm: Range = (180.0, 360.0)
    workspace_y_mm: Range = (-140.0, 140.0)
    yaw_deg: Range = (0.0, 360.0)
    min_clearance_mm: float = 8.0
    max_layout_attempts: int = 50
    max_item_attempts: int = 200
    table_texture_count: int = 8
    table_tint_scale: Range = (0.85, 1.15)
    light_azimuth_deg: Range = (0.0, 360.0)
    light_elevation_deg: Range = (30.0, 85.0)
    light_intensity: Range = (0.5, 1.3)
    ambient_intensity: Range = (0.1, 0.4)
    colour_temperature_k: Range = (3000.0, 6500.0)
    overhead_position_jitter_mm: float = 10.0
    overhead_rotation_jitter_deg: float = 3.0
    overhead_focal_length_scale: Range = (0.97, 1.03)
    overhead_principal_point_jitter_px: float = 8.0
    wrist_position_jitter_mm: float = 3.0
    wrist_rotation_jitter_deg: float = 3.0
    wrist_focal_length_scale: Range = (0.97, 1.03)
    wrist_principal_point_jitter_px: float = 8.0
    joint_offset_deg: float = 2.0
    backlash_deg: Range = (0.0, 1.0)
    gripper_hold_offset_rad: Range = (-0.03, 0.03)
    actuation_delay_ms: Range = (0.0, 60.0)
    absent_referent_probability: float = 0.1

    def __post_init__(self) -> None:
        for name in (
            "size_scale", "mass_scale", "friction", "workspace_x_mm", "workspace_y_mm", "yaw_deg",
            "table_tint_scale", "light_azimuth_deg", "light_elevation_deg", "light_intensity",
            "ambient_intensity", "colour_temperature_k", "overhead_focal_length_scale",
            "wrist_focal_length_scale", "backlash_deg", "gripper_hold_offset_rad", "actuation_delay_ms",
        ):
            low, high = getattr(self, name)
            if not (isfinite(low) and isfinite(high)) or low > high:
                raise ValueError(f"{name} must be a finite (low, high) range")
        for name in ("object_count", "cup_count"):
            low, high = getattr(self, name)
            if not (isinstance(low, int) and isinstance(high, int)) or not 1 <= low <= high:
                raise ValueError(f"{name} must be an integer range starting at one or more")
        for name in (
            "min_clearance_mm", "overhead_position_jitter_mm", "overhead_rotation_jitter_deg",
            "overhead_principal_point_jitter_px", "wrist_position_jitter_mm", "wrist_rotation_jitter_deg",
            "wrist_principal_point_jitter_px", "joint_offset_deg",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name in ("max_layout_attempts", "max_item_attempts", "table_texture_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.absent_referent_probability <= 1:
            raise ValueError("absent_referent_probability must be between zero and one")


# Episode ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ObjectPlacement:
    object_id: str
    instance_id: str
    shape: Shape
    colour: str
    size_scale: float
    size_mm: float
    height_mm: float
    footprint_radius_mm: float
    x_mm: float
    y_mm: float
    yaw_deg: float
    mass_scale: float
    friction: float


@dataclass(frozen=True, slots=True)
class CupPlacement:
    cup_id: str
    instance_id: str
    inner_diameter_mm: float
    height_mm: float
    footprint_radius_mm: float
    x_mm: float
    y_mm: float


@dataclass(frozen=True, slots=True)
class TableAppearance:
    texture_id: int
    tint_scale: float


@dataclass(frozen=True, slots=True)
class Lighting:
    azimuth_deg: float
    elevation_deg: float
    intensity: float
    ambient: float
    colour_temperature_k: float


@dataclass(frozen=True, slots=True)
class CameraJitter:
    """Offsets from a camera's nominal (still unmeasured) calibration.

    For the wrist camera the pose offset is relative to its mount on the
    gripper link; for the overhead camera it is relative to the table frame.
    """

    position_offset_mm: tuple[float, float, float]
    rotation_offset_deg: tuple[float, float, float]
    focal_length_scale: tuple[float, float]
    principal_point_offset_px: tuple[float, float]


@dataclass(frozen=True, slots=True)
class ArmJitter:
    joint_offset_deg: tuple[float, ...]
    backlash_deg: tuple[float, ...]
    gripper_hold_offset_rad: float
    actuation_delay_ms: float


@dataclass(frozen=True, slots=True)
class InstructionSample:
    """Instruction for the episode and the grounding outcome it should produce."""

    text: str
    referent_colour: str
    referent_shape: Shape
    referent_pairing_held_out: bool
    expected_referent: str
    referent_object_ids: tuple[str, ...]
    expected_destination: str
    destination_cup_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EpisodeSpec:
    spec_version: str
    split_version: str
    seed: int
    split: Split
    objects: tuple[ObjectPlacement, ...]
    cups: tuple[CupPlacement, ...]
    table: TableAppearance
    lighting: Lighting
    overhead_camera: CameraJitter
    wrist_camera: CameraJitter
    arm: ArmJitter
    instruction: InstructionSample

    def to_dict(self) -> dict:
        return _plain(asdict(self))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class _Stream:
    """Uniform draws from one component stream, using only ``random()``."""

    def __init__(self, seed: int, component: str):
        digest = hashlib.sha256(f"{_STREAM_KEY}|{seed}|{component}".encode("utf-8")).digest()
        self._rng = random.Random(int.from_bytes(digest[:8], "big"))

    def uniform(self, bounds: Range, digits: int = 4) -> float:
        low, high = bounds
        value = round(low + (high - low) * self._rng.random(), digits)
        return min(max(value, low), high)

    def symmetric(self, magnitude: float, digits: int = 4) -> float:
        return self.uniform((-magnitude, magnitude), digits)

    def integer(self, low: int, high: int) -> int:
        return low + min(int(self._rng.random() * (high - low + 1)), high - low)

    def choice(self, items: Sequence[Any]) -> Any:
        if not items:
            raise ValueError("cannot choose from an empty sequence")
        return items[self.integer(0, len(items) - 1)]

    def chance(self, probability: float) -> bool:
        return self._rng.random() < probability


def footprint_radius_mm(shape: Shape, size_mm: float) -> float:
    """Radius of the circle that encloses the object's footprint."""

    if shape is Shape.CIRCLE:
        return size_mm / 2.0
    if shape is Shape.SQUARE:
        return size_mm / sqrt(2.0)
    return size_mm / sqrt(3.0)


def _place(stream: _Stream, radius: float, placed: list[tuple[float, float, float]], bounds: SceneBounds):
    x_low, x_high = bounds.workspace_x_mm
    y_low, y_high = bounds.workspace_y_mm
    if x_high - x_low < 2 * radius or y_high - y_low < 2 * radius:
        return None
    for _ in range(bounds.max_item_attempts):
        x = stream.uniform((x_low + radius, x_high - radius), 2)
        y = stream.uniform((y_low + radius, y_high - radius), 2)
        if all(hypot(x - px, y - py) >= radius + pr + bounds.min_clearance_mm for px, py, pr in placed):
            return x, y
    return None


def _sample_layout(seed: int, catalogue: Catalogue, manifest: SplitManifest, split: Split, bounds: SceneBounds):
    stream = _Stream(seed, "layout")
    objects_by_id = {item.instance_id: item for item in catalogue.objects}
    cups_by_id = {item.instance_id: item for item in catalogue.cups}
    object_pool = [objects_by_id[item] for item in manifest.objects[split]]
    cup_pool = [cups_by_id[item] for item in manifest.cups[split]]
    for _ in range(bounds.max_layout_attempts):
        cup_count = stream.integer(*bounds.cup_count)
        object_count = stream.integer(*bounds.object_count)
        placed: list[tuple[float, float, float]] = []
        cups = []
        for index in range(cup_count):
            instance = stream.choice(cup_pool)
            radius = instance.inner_diameter_mm / 2.0 + instance.wall_mm
            position = _place(stream, radius, placed, bounds)
            if position is None:
                break
            placed.append((*position, radius))
            cups.append(
                CupPlacement(
                    f"cup{index}", instance.instance_id, instance.inner_diameter_mm,
                    instance.height_mm, radius, *position,
                )
            )
        else:
            objects = []
            for index in range(object_count):
                instance = stream.choice(object_pool)
                scale = stream.uniform(bounds.size_scale)
                size = round(instance.size_mm * scale, 4)
                radius = round(footprint_radius_mm(instance.shape, size), 4)
                position = _place(stream, radius, placed, bounds)
                if position is None:
                    break
                placed.append((*position, radius))
                objects.append(
                    ObjectPlacement(
                        object_id=f"obj{index}",
                        instance_id=instance.instance_id,
                        shape=instance.shape,
                        colour=instance.colour,
                        size_scale=scale,
                        size_mm=size,
                        height_mm=instance.height_mm,
                        footprint_radius_mm=radius,
                        x_mm=position[0],
                        y_mm=position[1],
                        yaw_deg=stream.uniform(bounds.yaw_deg, 2),
                        mass_scale=stream.uniform(bounds.mass_scale),
                        friction=stream.uniform(bounds.friction),
                    )
                )
            else:
                return tuple(objects), tuple(cups)
    raise RuntimeError(f"could not place a non-overlapping layout for seed {seed}; widen the workspace")


def _expected_destination(referents, cups) -> tuple[str, tuple[str, ...]]:
    """Destination outcome under the grounding rule, from simulator truth."""

    if len(cups) == 1:
        return "unique", (cups[0].cup_id,)
    if len(referents) != 1:
        return "not_applicable", tuple(item.cup_id for item in cups)
    referent = referents[0]
    try:
        chosen = choose_destination(
            2.0 * referent.footprint_radius_mm,
            (referent.x_mm, referent.y_mm),
            ((item.cup_id, item.inner_diameter_mm, (item.x_mm, item.y_mm)) for item in cups),
        )
    except GroundingRefused as refusal:
        return refusal.reason.value, refusal.candidate_ids
    return "unique", (chosen,)


def _sample_instruction(
    seed: int,
    split: Split,
    objects,
    cups,
    bounds: SceneBounds,
    held_out_pairings: Sequence[tuple[str, str]],
) -> InstructionSample:
    stream = _Stream(seed, "instruction")
    present = sorted({(item.colour, item.shape) for item in objects if item.colour in TASK_COLOURS},
                     key=lambda pair: (pair[0], pair[1].value))
    absent = [
        (colour, shape)
        for colour in TASK_COLOURS
        for shape in Shape
        if (colour, shape) not in present
        and (split is Split.HELD_OUT or (shape.value, colour) not in held_out_pairings)
    ]
    if present and not stream.chance(bounds.absent_referent_probability):
        colour, shape = stream.choice(present)
    else:
        colour, shape = stream.choice(absent if absent else present)
    referents = [item for item in objects if item.colour == colour and item.shape is shape]
    matches = tuple(item.object_id for item in referents)
    expected_referent = "no_match" if not matches else "unique" if len(matches) == 1 else "ambiguous"
    expected_destination, cup_ids = _expected_destination(referents, cups)
    return InstructionSample(
        text=f"Put the {colour} {shape.value} into the cup",
        referent_colour=colour,
        referent_shape=shape,
        referent_pairing_held_out=(shape.value, colour) in held_out_pairings,
        expected_referent=expected_referent,
        referent_object_ids=matches,
        expected_destination=expected_destination,
        destination_cup_ids=cup_ids,
    )


def sample_episode(
    seed: int,
    *,
    catalogue: Catalogue | None = None,
    manifest: SplitManifest | None = None,
    bounds: SceneBounds | None = None,
) -> EpisodeSpec:
    """Sample one episode specification. The same inputs always give the same spec.

    The seed's split decides which object and cup instances may appear, so a
    held-out seed only ever uses held-out instances.
    """

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    catalogue = catalogue if catalogue is not None else default_catalogue()
    manifest = manifest if manifest is not None else build_split_manifest(catalogue)
    bounds = bounds if bounds is not None else SceneBounds()
    split = manifest.split_of_seed(seed)
    objects, cups = _sample_layout(seed, catalogue, manifest, split, bounds)

    table_stream = _Stream(seed, "table")
    table = TableAppearance(
        texture_id=table_stream.integer(0, bounds.table_texture_count - 1),
        tint_scale=table_stream.uniform(bounds.table_tint_scale),
    )
    light_stream = _Stream(seed, "lighting")
    lighting = Lighting(
        azimuth_deg=light_stream.uniform(bounds.light_azimuth_deg, 2),
        elevation_deg=light_stream.uniform(bounds.light_elevation_deg, 2),
        intensity=light_stream.uniform(bounds.light_intensity),
        ambient=light_stream.uniform(bounds.ambient_intensity),
        colour_temperature_k=light_stream.uniform(bounds.colour_temperature_k, 1),
    )
    cameras = {}
    for name in ("overhead", "wrist"):
        stream = _Stream(seed, f"{name}_camera")
        cameras[name] = CameraJitter(
            position_offset_mm=tuple(
                stream.symmetric(getattr(bounds, f"{name}_position_jitter_mm")) for _ in range(3)
            ),
            rotation_offset_deg=tuple(
                stream.symmetric(getattr(bounds, f"{name}_rotation_jitter_deg")) for _ in range(3)
            ),
            focal_length_scale=tuple(
                stream.uniform(getattr(bounds, f"{name}_focal_length_scale")) for _ in range(2)
            ),
            principal_point_offset_px=tuple(
                stream.symmetric(getattr(bounds, f"{name}_principal_point_jitter_px")) for _ in range(2)
            ),
        )
    arm_stream = _Stream(seed, "arm")
    arm = ArmJitter(
        joint_offset_deg=tuple(arm_stream.symmetric(bounds.joint_offset_deg) for _ in JOINT_NAMES),
        backlash_deg=tuple(arm_stream.uniform(bounds.backlash_deg) for _ in JOINT_NAMES),
        gripper_hold_offset_rad=arm_stream.uniform(bounds.gripper_hold_offset_rad, 5),
        actuation_delay_ms=arm_stream.uniform(bounds.actuation_delay_ms, 2),
    )
    return EpisodeSpec(
        spec_version=SPEC_VERSION,
        split_version=manifest.split_version,
        seed=seed,
        split=split,
        objects=objects,
        cups=cups,
        table=table,
        lighting=lighting,
        overhead_camera=cameras["overhead"],
        wrist_camera=cameras["wrist"],
        arm=arm,
        instruction=_sample_instruction(seed, split, objects, cups, bounds, manifest.held_out_pairings),
    )
