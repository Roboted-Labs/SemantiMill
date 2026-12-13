"""Watch one simulated cup-task episode in a MuJoCo window, or record it.

Simulation only: this runs :func:`semantimill.sim_episode.run_episode` and
shows the simulated arm. No serial port, camera or robot is opened.

Watch live (needs the optional mujoco package)::

    python -m semantimill.sim_watch --scene <scene.xml> --seed 8

Record frames instead of, or as well as, opening a window, then encode them
(encoding needs OpenCV)::

    python -m semantimill.sim_watch --scene <scene.xml> --seed 8 --record frames --no-viewer
    python -m semantimill.sim_watch --encode frames --out episode.mp4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

VIEW_LOOKAT_M = (0.25, 0.0, 0.06)
VIEW_DISTANCE_M = 0.6
VIEW_AZIMUTH_DEG = 125.0
VIEW_ELEVATION_DEG = -28.0
VIEWER_SYNC_HZ = 60.0
INSET_HZ = 5.0
INSET_SIZE = (320, 240)
RECORD_SIZE = (1280, 720)
RECORD_FPS = 30
HOLD_START_S = 1.5


class ViewerClosed(Exception):
    """The viewer window was closed while the episode was running."""


class _SteppingMujoco:
    """The mujoco module, with ``mj_step`` reporting each step to a callback."""

    def __init__(self, module: Any, on_step) -> None:
        self._module = module
        self._on_step = on_step

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def mj_step(self, model: Any, data: Any, *args: Any) -> None:
        self._module.mj_step(model, data, *args)
        self._on_step()


def _set_view(camera: Any) -> None:
    camera.lookat[:] = VIEW_LOOKAT_M
    camera.distance = VIEW_DISTANCE_M
    camera.azimuth = VIEW_AZIMUTH_DEG
    camera.elevation = VIEW_ELEVATION_DEG


class EpisodeWatcher:
    """Paces the simulation for a live viewer and optionally records frames."""

    def __init__(self, *, viewer: bool = True, speed: float = 1.0, record_dir: Path | None = None) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.viewer = viewer
        self.speed = speed
        self.record_dir = record_dir
        self.scene = None
        self.handle = None
        self.recorder = None
        self.inset_renderer = None
        self.inset = None
        self.frames = 0
        self.title = ""

    def attach(self, scene: Any) -> None:
        import mujoco

        self.scene = scene
        scene.mujoco = _SteppingMujoco(scene.mujoco, self._on_step)
        self.title = scene.spec.instruction.text
        from .sim_scene import WRIST_CAMERA_NAME

        self.inset_renderer = mujoco.Renderer(scene.model, INSET_SIZE[1], INSET_SIZE[0])
        self.inset_camera = WRIST_CAMERA_NAME
        if self.record_dir is not None:
            self.record_dir.mkdir(parents=True, exist_ok=True)
            self.recorder = mujoco.Renderer(scene.model, RECORD_SIZE[1], RECORD_SIZE[0])
            self.record_camera = mujoco.MjvCamera()
            _set_view(self.record_camera)
        if self.viewer:
            import mujoco.viewer

            self.handle = mujoco.viewer.launch_passive(scene.model, scene.data, show_left_ui=False, show_right_ui=False)
            _set_view(self.handle.cam)
            self._show_text("starting")
            self.handle.sync()
            time.sleep(HOLD_START_S)
        self.sim_start = float(scene.data.time)
        self.wall_start = time.perf_counter()
        self.last_sync = -1.0
        self.last_inset = -1.0
        self.next_frame = 0.0

    def _show_text(self, status: str) -> None:
        import mujoco

        self.handle.set_texts([
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "Instruction", self.title),
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                "Status\nSimulated time",
                f"{status}\n{float(self.scene.data.time):.1f} s",
            ),
        ])

    def _update_inset(self) -> None:
        self.inset_renderer.update_scene(self.scene.data, camera=self.inset_camera)
        self.inset = self.inset_renderer.render().copy()

    def _on_step(self) -> None:
        data = self.scene.data
        elapsed = float(data.time) - self.sim_start
        if elapsed - self.last_inset >= 1.0 / INSET_HZ:
            self.last_inset = elapsed
            self._update_inset()
        if self.recorder is not None and elapsed >= self.next_frame:
            self.next_frame += 1.0 / RECORD_FPS
            self._record_frame()
        if self.handle is None:
            return
        if elapsed - self.last_sync >= 1.0 / VIEWER_SYNC_HZ:
            self.last_sync = elapsed
            if not self.handle.is_running():
                raise ViewerClosed()
            self._show_text("running")
            self._show_inset()
            self.handle.sync()
            ahead = elapsed / self.speed - (time.perf_counter() - self.wall_start)
            if ahead > 0:
                time.sleep(ahead)

    def _show_inset(self) -> None:
        import mujoco

        if self.inset is None:
            return
        width, height = self.handle.viewport.width, self.handle.viewport.height
        rect = mujoco.MjrRect(width - INSET_SIZE[0] - 10, height - INSET_SIZE[1] - 10, INSET_SIZE[0], INSET_SIZE[1])
        self.handle.set_images((rect, self.inset))

    def _record_frame(self) -> None:
        from .png_io import write_png

        self.recorder.update_scene(self.scene.data, camera=self.record_camera)
        frame = self.recorder.render().copy()
        if self.inset is not None:
            frame[8:12 + INSET_SIZE[1], -12 - INSET_SIZE[0]:-8] = 255
            frame[10:10 + INSET_SIZE[1], -10 - INSET_SIZE[0]:-10] = self.inset
        write_png(self.record_dir / f"frame_{self.frames:05d}.png", frame)
        self.frames += 1

    def finish(self, outcome: str) -> None:
        if self.recorder is not None:
            for _ in range(RECORD_FPS * 3):
                self._record_frame()
        if self.handle is not None and self.handle.is_running():
            self._show_text(outcome)
            self.handle.sync()
            print("Close the viewer window to exit.")
            while self.handle.is_running():
                time.sleep(0.05)

    def close(self) -> None:
        for renderer in (self.inset_renderer, self.recorder):
            if renderer is not None:
                renderer.close()
        if self.handle is not None:
            self.handle.close()


def _caption(cv2: Any, frame: Any, lines: list[str], *, bottom: bool = False) -> None:
    scale, thickness, step = 0.8, 2, 34
    height = frame.shape[0]
    top = height - 20 - step * len(lines) if bottom else 10
    width = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] for line in lines)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, top), (30 + width, top + 14 + step * len(lines)), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    for index, line in enumerate(lines):
        cv2.putText(frame, line, (20, top + step * (index + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def encode_frames(frames_dirs: list[Path], out_path: Path, fps: int = RECORD_FPS) -> int:
    """Encode recorded episodes, one after another, into an MP4 file; return the frame count.

    When a recording has an ``episode.json``, its instruction is captioned
    throughout and its result over the final seconds.
    """

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("encoding needs OpenCV: python -m pip install -r requirements-vision.txt") from exc
    clips = []
    for folder in frames_dirs:
        frames = sorted(Path(folder).glob("frame_*.png"))
        if not frames:
            raise FileNotFoundError(f"no frame_*.png files in {folder}")
        info_path = Path(folder) / "episode.json"
        clips.append((frames, json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else None))
    height, width = cv2.imread(str(clips[0][0][0])).shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    count = 0
    try:
        for frames, info in clips:
            for index, path in enumerate(frames):
                frame = cv2.imread(str(path))
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height))
                if info is not None:
                    _caption(cv2, frame, [
                        f"Seed {info['seed']} ({info['split']}, {'camera perception' if info['mode'] == 'perception' else 'simulator truth'})",
                        f"\"{info['instruction']}\"",
                    ])
                    if index >= len(frames) - 2 * fps:
                        _caption(cv2, frame, [info["result"]], bottom=True)
                writer.write(frame)
                count += 1
    finally:
        writer.release()
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Watch or record one simulated cup-task episode (simulation only).")
    parser.add_argument("--scene", type=Path, help="external SO-101 Menagerie scene.xml")
    parser.add_argument("--seed", type=int, help="episode seed (development or validation seeds; held-out seeds are refused)")
    parser.add_argument("--mode", choices=("perception", "oracle"), default="perception")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed relative to real time")
    parser.add_argument("--record", type=Path, help="directory for recorded PNG frames")
    parser.add_argument("--no-viewer", action="store_true", help="do not open a window (use with --record)")
    parser.add_argument("--encode", type=Path, nargs="+", help="encode the recordings in these directories, in order, and exit")
    parser.add_argument("--out", type=Path, help="video file written by --encode")
    parser.add_argument("--fps", type=int, default=RECORD_FPS)
    args = parser.parse_args(argv)

    if args.encode is not None:
        if args.out is None:
            parser.error("--encode needs --out")
        count = encode_frames(args.encode, args.out, args.fps)
        print(f"wrote {args.out} ({count} frames)")
        return 0
    if args.scene is None or args.seed is None:
        parser.error("--scene and --seed are required")
    if args.no_viewer and args.record is None:
        parser.error("--no-viewer needs --record")
    from .scene_spec import Split, split_of_seed

    if split_of_seed(args.seed) is Split.HELD_OUT:
        print(f"seed {args.seed} is a held-out seed; choose a development or validation seed")
        return 2
    from .sim_episode import run_episode

    watcher = EpisodeWatcher(viewer=not args.no_viewer, speed=args.speed, record_dir=args.record)
    try:
        record = run_episode(args.seed, args.scene, mode=args.mode, observer=watcher.attach)
    except ViewerClosed:
        print("viewer closed before the episode finished")
        watcher.close()
        return 1
    summary = {
        key: record.get(key)
        for key in ("seed", "split", "instruction", "outcome", "failure_stage", "referent_result", "refusal")
        if record.get(key) is not None
    }
    print(json.dumps(summary, indent=2))
    try:
        watcher.finish(record["outcome"])
    finally:
        watcher.close()
    if args.record is not None:
        caption = {**summary, "mode": args.mode, "result": result_text(record)}
        (args.record / "episode.json").write_text(json.dumps(caption, indent=2) + "\n", encoding="utf-8")
        print(f"{watcher.frames} frames in {args.record}")
    return 0


def result_text(record: dict[str, Any]) -> str:
    """One line for a caption: what the system did and how it was scored."""

    outcome = record["outcome"]
    if "refusal" in record:
        return f"Refused ({outcome.replace('_', ' ')}): {record['refusal']['message']}"
    if outcome == "success":
        return "Success: the piece is in the chosen cup"
    stage = record.get("failure_stage")
    return outcome.replace("_", " ").capitalize() + (f" ({stage.replace('_', ' ')})" if stage else "")


if __name__ == "__main__":
    raise SystemExit(main())
