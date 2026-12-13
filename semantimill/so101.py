"""Explicit, optional LeRobot SO-101 follower connection boundary.

Importing this module does not import LeRobot or access serial devices. The
only session exposed here reads joint observations. Physical motion is handled
by a separate, not-yet-implemented executor.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .doctor import discover_serial_ports


LEROBOT_VERSION = "0.7.0"
FOLLOWER_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def follower_calibration_path(arm_id: str, *, environ: Mapping[str, str] | None = None) -> Path:
    """Return the standard local LeRobot calibration path without reading it."""

    if re.fullmatch(r"[A-Za-z0-9_.-]+", arm_id) is None:
        raise ValueError("follower id may contain only letters, digits, dot, underscore, and hyphen")
    environment = os.environ if environ is None else environ
    configured_root = environment.get("HF_LEROBOT_HOME")
    if configured_root:
        root = Path(configured_root).expanduser() / "calibration"
    else:
        root = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
    return root / "robots" / "so_follower" / f"{arm_id}.json"


@dataclass(frozen=True, slots=True)
class SO101ConnectionSpec:
    """Per-PC port/id and per-action delta caps; never commit real values."""

    port: str
    follower_id: str
    max_relative_target: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.port, str) or not self.port.strip():
            raise ValueError("an explicit follower serial port is required")
        if not isinstance(self.follower_id, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", self.follower_id) is None:
            raise ValueError("follower id may contain only letters, digits, dot, underscore, and hyphen")
        if self.max_relative_target is not None:
            caps = dict(self.max_relative_target)
            if set(caps) != set(FOLLOWER_JOINTS):
                raise ValueError("max_relative_target must define all six SO-101 follower joints")
            for joint, value in caps.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"relative target cap for {joint} must be numeric")
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"relative target cap for {joint} must be finite and positive")
            object.__setattr__(self, "max_relative_target", caps)


@dataclass(frozen=True, slots=True)
class SO101Preflight:
    port: str
    follower_id: str
    port_visible: bool
    installed_lerobot_version: str | None
    calibration_path: str
    calibration_present: bool
    ready_for_explicit_connection: bool
    serial_io: bool = False
    motor_io: bool = False
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": "ready_for_explicit_connection" if self.ready_for_explicit_connection else "not_ready",
            "port": self.port,
            "port_visible": self.port_visible,
            "follower_id": self.follower_id,
            "installed_lerobot_version": self.installed_lerobot_version,
            "required_lerobot_version": LEROBOT_VERSION,
            "calibration_path": self.calibration_path,
            "calibration_present": self.calibration_present,
            "serial_io": self.serial_io,
            "motor_io": self.motor_io,
            "notes": list(self.notes),
        }


def inspect_follower_setup(
    spec: SO101ConnectionSpec,
    *,
    visible_ports: tuple[str, ...] | None = None,
    installed_lerobot_version: str | None = None,
    calibration_path: Path | None = None,
) -> SO101Preflight:
    """Check local readiness without opening, pinging, or configuring a port."""

    ports = discover_serial_ports() if visible_ports is None else visible_ports
    if installed_lerobot_version is None:
        try:
            installed_lerobot_version = importlib.metadata.version("lerobot")
        except importlib.metadata.PackageNotFoundError:
            installed_lerobot_version = None
    path = calibration_path or follower_calibration_path(spec.follower_id)
    notes = [
        "No port was opened and no motor was queried.",
        "LeRobot connect() configures motor modes/PID and torque parameters; explicit acknowledgement is required.",
        "LeRobot disconnect() disables torque by default; secure/support the arm before a physical session.",
    ]
    if installed_lerobot_version != LEROBOT_VERSION:
        notes.append(f"Install the pinned hardware extra for LeRobot {LEROBOT_VERSION} before connecting.")
    if spec.port not in ports:
        notes.append("The selected port is not in the read-only OS port list.")
    if not path.is_file():
        notes.append("The follower calibration file is not present for this local id.")
    return SO101Preflight(
        port=spec.port,
        follower_id=spec.follower_id,
        port_visible=spec.port in ports,
        installed_lerobot_version=installed_lerobot_version,
        calibration_path=str(path),
        calibration_present=path.is_file(),
        ready_for_explicit_connection=(
            spec.port in ports
            and installed_lerobot_version == LEROBOT_VERSION
            and path.is_file()
        ),
        notes=tuple(notes),
    )


def _default_follower_factory(spec: SO101ConnectionSpec):
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as exc:
        raise RuntimeError(
            "SO-101 support needs `python -m pip install -r requirements-hardware.txt`"
        ) from exc
    if spec.max_relative_target is None:
        raise ValueError("connection requires explicit per-joint max_relative_target values from local configuration")
    config = SO101FollowerConfig(
        port=spec.port,
        id=spec.follower_id,
        max_relative_target=dict(spec.max_relative_target),
        use_degrees=True,
        disable_torque_on_disconnect=True,
    )
    return SO101Follower(config)


def _validate_observation(observation: Mapping[str, Any]) -> dict[str, float]:
    expected = {f"{joint}.pos" for joint in FOLLOWER_JOINTS}
    if not isinstance(observation, Mapping) or not expected.issubset(observation):
        missing = sorted(expected - set(observation)) if isinstance(observation, Mapping) else sorted(expected)
        raise RuntimeError(f"LeRobot returned an incomplete SO-101 observation; missing {missing}")
    result = {}
    for key in expected:
        value = observation[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError(f"LeRobot returned a non-finite joint value for {key}")
        result[key.removesuffix(".pos")] = float(value)
    return result


class ReadOnlyFollowerSession:
    """Connected follower view that exposes observations but no motion method."""

    def __init__(self, robot: Any, initial_positions: Mapping[str, float]):
        self._robot = robot
        self._initial_positions = dict(initial_positions)
        self._closed = False

    @property
    def initial_positions(self) -> dict[str, float]:
        return dict(self._initial_positions)

    def read_positions(self) -> dict[str, float]:
        if self._closed:
            raise RuntimeError("follower session is closed")
        return _validate_observation(self._robot.get_observation())

    def close(self) -> None:
        if not self._closed:
            self._robot.disconnect()
            self._closed = True

    def __enter__(self) -> "ReadOnlyFollowerSession":
        if self._closed:
            raise RuntimeError("follower session is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def connect_follower_for_reading(
    spec: SO101ConnectionSpec,
    *,
    acknowledge_leRobot_configuration_writes: bool,
    acknowledge_torque_disable_on_disconnect: bool,
    visible_ports: tuple[str, ...] | None = None,
    installed_lerobot_version: str | None = None,
    calibration_path: Path | None = None,
    robot_factory: Callable[[SO101ConnectionSpec], Any] | None = None,
) -> ReadOnlyFollowerSession:
    """Explicitly connect and read state; never calibrates or sends a target.

    LeRobot's SOFollower.connect(calibrate=False) still calls configure(), which
    changes motor register settings. Disconnect also disables torque by default.
    Both effects must be acknowledged by the caller before a physical session.
    """

    if acknowledge_leRobot_configuration_writes is not True:
        raise PermissionError("connection can write motor configuration; explicit acknowledgement is required")
    if acknowledge_torque_disable_on_disconnect is not True:
        raise PermissionError("disconnect disables motor torque by default; explicit acknowledgement is required")
    preflight = inspect_follower_setup(
        spec,
        visible_ports=visible_ports,
        installed_lerobot_version=installed_lerobot_version,
        calibration_path=calibration_path,
    )
    if not preflight.ready_for_explicit_connection:
        raise RuntimeError("SO-101 preflight failed: " + "; ".join(preflight.notes))
    if spec.max_relative_target is None:
        raise ValueError("connection requires explicit per-joint relative target caps from local configuration")

    robot = (robot_factory or _default_follower_factory)(spec)
    try:
        robot.connect(calibrate=False)
        if not robot.is_connected:
            raise RuntimeError("LeRobot returned without a connected follower")
        positions = _validate_observation(robot.get_observation())
    except Exception:
        if getattr(robot, "is_connected", False):
            robot.disconnect()
        raise
    return ReadOnlyFollowerSession(robot, positions)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only SO-101 follower preflight. Lists host-visible ports and checks local LeRobot/calibration; "
            "never opens a port or queries a motor."
        )
    )
    parser.add_argument("--port", required=True, help="explicit follower port for this computer")
    parser.add_argument("--follower-id", required=True, help="local LeRobot calibration id")
    args = parser.parse_args(argv)
    try:
        spec = SO101ConnectionSpec(args.port, args.follower_id)
    except ValueError as exc:
        parser.error(str(exc))
    report = inspect_follower_setup(spec)
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return 0 if report.ready_for_explicit_connection else 1


if __name__ == "__main__":
    raise SystemExit(main())
