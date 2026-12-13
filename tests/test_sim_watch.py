import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from semantimill.scene_spec import Split, seeds_in_split
from semantimill.sim_watch import EpisodeWatcher, _SteppingMujoco, main


class SimWatchTests(unittest.TestCase):
    def test_stepping_proxy_forwards_and_reports_steps(self):
        calls = []

        class FakeModule:
            value = 7

            @staticmethod
            def mj_step(model, data):
                calls.append(("step", model, data))

        proxy = _SteppingMujoco(FakeModule, lambda: calls.append("observed"))
        self.assertEqual(proxy.value, 7)
        proxy.mj_step("m", "d")
        self.assertEqual(calls, [("step", "m", "d"), "observed"])

    def test_held_out_seeds_are_refused(self):
        seed = seeds_in_split(Split.HELD_OUT, 1)[0]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--scene", "scene.xml", "--seed", str(seed), "--no-viewer", "--record", "frames"])
        self.assertEqual(code, 2)
        self.assertIn("held-out", output.getvalue())

    def test_argument_checks(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--seed", "1"], ["--scene", "s.xml", "--seed", "1", "--no-viewer"], ["--encode", "frames"]):
                with self.assertRaises(SystemExit):
                    main(argv)
        with self.assertRaises(ValueError):
            EpisodeWatcher(speed=0.0)

    def test_encode_without_frames_fails(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV not installed")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                main(["--encode", folder, "--out", str(Path(folder) / "out.mp4")])


if __name__ == "__main__":
    unittest.main()
