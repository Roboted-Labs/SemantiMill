"""Read-only host and LeRobot readiness diagnostics."""

from __future__ import annotations

import argparse
import glob
import importlib.metadata
import os
import platform
import re
import sys
from pathlib import Path


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _windows_serial_ports() -> list[str]:
    """Read the Windows serial-device map without opening any device."""

    try:
        import winreg
    except ImportError:
        return []

    ports: set[str] = set()
    registry_path = r"HARDWARE\DEVICEMAP\SERIALCOMM"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, registry_path) as key:
            index = 0
            while True:
                try:
                    _, value, _ = winreg.EnumValue(key, index)
                except OSError:
                    break
                if isinstance(value, str):
                    ports.add(value)
                index += 1
    except OSError:
        return []
    return sorted(ports, key=str.casefold)


def _unix_serial_ports() -> list[str]:
    """Enumerate likely serial-device paths without probing them."""

    try:
        from serial.tools import list_ports
    except ImportError:
        list_ports = None

    if list_ports is not None:
        return sorted({item.device for item in list_ports.comports()}, key=str.casefold)

    if sys.platform.startswith("linux"):
        patterns = (
            "/dev/serial/by-id/*",
            "/dev/ttyUSB*",
            "/dev/ttyACM*",
        )
    elif sys.platform == "darwin":
        patterns = ("/dev/cu.usb*", "/dev/tty.usb*")
    else:
        return []

    return sorted(
        {path for pattern in patterns for path in glob.glob(pattern)},
        key=str.casefold,
    )


def discover_serial_ports() -> tuple[str, ...]:
    """Return visible port candidates; this never opens or pings a port."""

    if sys.platform == "win32":
        return tuple(_windows_serial_ports())
    return tuple(_unix_serial_ports())


def _calibration_directory() -> Path:
    configured_root = os.environ.get("HF_LEROBOT_HOME")
    if configured_root:
        return Path(configured_root).expanduser() / "calibration"
    return Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"


def _calibration_file(role: str, arm_id: str) -> Path:
    root = _calibration_directory()
    if role == "leader":
        return root / "teleoperators" / "so_leader" / f"{arm_id}.json"
    return root / "robots" / "so_follower" / f"{arm_id}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Report local SemantiMill/LeRobot readiness. This command only reads "
            "host metadata, the serial-device list, and calibration-file presence."
        )
    )
    parser.add_argument("--leader-id", help="optional LeRobot leader calibration id to check")
    parser.add_argument("--follower-id", help="optional LeRobot follower calibration id to check")
    args = parser.parse_args(argv)
    for arm_id in (args.leader_id, args.follower_id):
        if arm_id is not None and re.fullmatch(r"[A-Za-z0-9_.-]+", arm_id) is None:
            parser.error("arm ids may contain only letters, digits, dot, underscore, and hyphen")

    python_supported = sys.version_info >= (3, 12)
    lerobot_version = _distribution_version("lerobot")
    feetech_version = _distribution_version("feetech-servo-sdk")
    ports = discover_serial_ports()

    print("SemantiMill read-only diagnostics")
    print(f"Python: {platform.python_version()} ({'supported' if python_supported else 'requires 3.12+'})")
    print(f"Operating system: {platform.system()} {platform.release()}")
    print("Core dependencies: standard library only")
    print(f"LeRobot: {lerobot_version or 'not installed (optional for offline use)'}")
    print(f"Feetech SDK: {feetech_version or 'not installed (optional for offline use)'}")
    print(f"Visible serial-port candidates: {', '.join(ports) if ports else 'none found'}")
    print("Serial ports opened or probed: no")

    calibration_checks = []
    for role, arm_id in (("leader", args.leader_id), ("follower", args.follower_id)):
        if arm_id:
            exists = _calibration_file(role, arm_id).is_file()
            calibration_checks.append(f"{role} {arm_id}: {'found' if exists else 'not found'}")
        else:
            calibration_checks.append(f"{role}: specify an id to check its local calibration")
    print(f"Calibration cache: {'; '.join(calibration_checks)}")
    print("Motor configuration, calibration, torque, and motion were not changed.")
    return 0 if python_supported else 1


if __name__ == "__main__":
    raise SystemExit(main())
