"""Summary arithmetic of the simulated cup-task evaluation (standard library)."""

from __future__ import annotations

import contextlib
import io
import unittest

from semantimill.scene_spec import Split, sample_episode, seeds_in_split
from semantimill.sim_evaluate import main, perception_tally, proportion, summarise, wilson_interval


def record(seed: int, outcome: str, *, actionable: bool, referent: str, shape: str = "square", **extra) -> dict:
    row = {
        "seed": seed,
        "instruction": f"Put the blue {shape} into the cup",
        "expected_referent": "unique" if referent in ("correct", "wrong", "refused") else "ambiguous",
        "referent_result": referent,
        "actionable": actionable,
        "outcome": outcome,
        "cup_count": 1,
        "referent_pairing_held_out": False,
        "seconds": 1.0,
    }
    row.update(extra)
    return row


class WilsonIntervalTests(unittest.TestCase):
    def test_known_values(self) -> None:
        low, high = wilson_interval(46, 63)
        self.assertAlmostEqual(low, 0.6097, places=4)
        self.assertAlmostEqual(high, 0.8242, places=4)
        low, high = wilson_interval(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.2775, places=4)
        low, high = wilson_interval(10, 10)
        self.assertAlmostEqual(low, 0.7225, places=4)
        self.assertAlmostEqual(high, 1.0, places=12)

    def test_empty_and_invalid_counts(self) -> None:
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))
        self.assertIsNone(proportion(0, 0)["rate"])
        with self.assertRaises(ValueError):
            wilson_interval(3, 2)
        with self.assertRaises(ValueError):
            wilson_interval(-1, 2)


class SummaryTests(unittest.TestCase):
    def test_counts_split_identification_execution_and_refusal(self) -> None:
        rows = [
            record(1, "success", actionable=True, referent="correct", score={}),
            record(2, "execution_failure", actionable=True, referent="correct", shape="triangle", score={}, failure_stage="grasp_missed"),
            record(3, "false_refusal", actionable=True, referent="refused"),
            record(4, "wrong_object", actionable=True, referent="wrong"),
            record(5, "correct_refusal", actionable=False, referent="correct_refusal"),
            record(6, "acted_when_should_refuse", actionable=False, referent="should_have_refused"),
        ]
        summary = summarise(rows, split="development", mode="oracle")
        identification = summary["referent_identification"]
        self.assertEqual(identification["episodes"], 4)
        self.assertEqual((identification["correct"]["count"], identification["wrong"]["count"], identification["refused"]["count"]), (2, 1, 1))
        self.assertEqual(summary["ambiguous_referent"]["refused"]["count"], 1)
        self.assertEqual(summary["ambiguous_referent"]["refused"]["of"], 2)
        actionable = summary["actionable"]
        self.assertEqual((actionable["success"]["count"], actionable["success"]["of"]), (1, 4))
        self.assertEqual((actionable["success_when_executed"]["count"], actionable["success_when_executed"]["of"]), (1, 2))
        self.assertEqual(actionable["failure_stages"], {"grasp_missed": 1})
        self.assertEqual(actionable["by_referent_shape"]["triangle"]["of"], 1)
        self.assertEqual(summary["non_actionable"]["correct_refusal"]["count"], 1)
        self.assertEqual(summary["non_actionable"]["acted_when_should_refuse"], 1)
        self.assertEqual(summary["acted_on_wrong_target"], 1)
        self.assertEqual(summary["seconds"], 6.0)

    def test_development_numbers_are_never_gate_results(self) -> None:
        rows = [record(seed, "success", actionable=True, referent="correct", score={}) for seed in range(1, 6)]
        for split in ("development", "validation", "held_out"):
            with self.subTest(split=split):
                gates = summarise(rows, split=split)["gates"]
                self.assertTrue(gates["G2"]["meets_threshold"])
                self.assertFalse(gates["G3"]["enough_episodes"])
                self.assertFalse(gates["G2"]["is_gate_result"])
                self.assertEqual(gates["G3"]["note"].startswith("not a gate result"), split != "held_out")

    def test_perception_tally_against_scene_truth(self) -> None:
        seed = seeds_in_split(Split.DEVELOPMENT, 1)[0]
        spec = sample_episode(seed)
        task_objects = [obj for obj in spec.objects if obj.colour not in ("red", "yellow")]
        detections = [
            {"truth": obj.object_id, "colour": obj.colour, "shape": obj.shape.value if index else None}
            for index, obj in enumerate(task_objects)
        ]
        detections.append({"truth": None, "colour": "blue", "shape": "circle"})
        cups = [{"truth": cup.cup_id} for cup in spec.cups] + [{"truth": None}]
        tally = perception_tally({"seed": seed, "detections": detections, "cup_detections": cups})
        self.assertEqual(tally["cups_found"], len(spec.cups))
        self.assertEqual(tally["cup_false_detections"], 1)
        self.assertEqual(tally["task_objects_found"], len(task_objects))
        self.assertEqual(tally["colour_correct"], len(task_objects))
        self.assertEqual(tally["shape_unknown"], 1)
        self.assertEqual(tally["shape_correct"], len(task_objects) - 1)
        self.assertEqual(tally["false_object_detections"], 1)


class CommandLineTests(unittest.TestCase):
    def test_held_out_seeds_are_refused_without_the_flag(self) -> None:
        seed = seeds_in_split(Split.HELD_OUT, 1)[0]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = main(["--scene", "unused.xml", "--seeds", str(seed)])
        self.assertEqual(status, 2)
        self.assertIn("--allow-held-out", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
