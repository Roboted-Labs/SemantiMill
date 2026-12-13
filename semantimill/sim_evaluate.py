"""Evaluate the simulated cup task over the seeds of one split.

Simulation only: each episode runs :func:`semantimill.sim_episode.run_episode`
on the MuJoCo SO-101 model. Nothing here opens a serial port, a camera or a
robot.

The run writes one JSON line per episode and a summary with

- referent identification on episodes whose instruction names exactly one
  object (correct, wrong and refused counted separately; the G2 measure),
- pick-and-place success on actionable episodes (the G3 measure), and correct
  refusal on the rest,
- outcome and failure-stage counts, breakdowns, and perception tallies
  against simulator truth.

Rates carry 95 % Wilson intervals. Numbers from development or validation
seeds are not gate results: a gate is evaluated once, on held-out seeds,
after its protocol has been frozen. Held-out seeds therefore need
``--allow-held-out``.

The summary arithmetic is standard library; running episodes needs the
``simulation`` extra and an external SO-101 Menagerie ``scene.xml``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from math import sqrt
from pathlib import Path
from typing import Any, Iterable

from .scene_spec import Split, sample_episode, seeds_in_split, split_of_seed

WILSON_Z_95 = 1.959963984540054
DISTRACTOR_COLOURS = ("red", "yellow")
GATES = {
    "G2": {
        "measure": "correct referent identification on episodes that name exactly one object",
        "threshold": 0.95,
        "min_episodes": None,
    },
    "G3": {
        "measure": "pick-and-place success on actionable episodes",
        "threshold": 0.90,
        "min_episodes": 200,
    },
}


def wilson_interval(successes: int, trials: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""

    if trials < 0 or not 0 <= successes <= max(trials, 0):
        raise ValueError("need 0 <= successes <= trials")
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2.0 * trials)) / denominator
    half = z * sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def proportion(successes: int, trials: int) -> dict[str, Any]:
    low, high = wilson_interval(successes, trials)
    return {
        "count": successes,
        "of": trials,
        "rate": round(successes / trials, 4) if trials else None,
        "wilson95": [round(low, 4), round(high, 4)],
    }


def perception_tally(record: dict[str, Any]) -> dict[str, int]:
    """Compare one episode's detections with the scene's ground truth."""

    spec = sample_episode(int(record["seed"]))
    truth_cups = {cup.cup_id for cup in spec.cups}
    found_cups = [item.get("truth") for item in record.get("cup_detections", [])]
    task_objects = [obj for obj in spec.objects if obj.colour not in DISTRACTOR_COLOURS]
    matched = {item["truth"]: item for item in record.get("detections", []) if item.get("truth")}
    tally = Counter(
        cups=len(truth_cups),
        cups_found=len(truth_cups & set(found_cups)),
        cup_false_detections=sum(1 for item in found_cups if item is None),
        task_objects=len(task_objects),
        false_object_detections=sum(1 for item in record.get("detections", []) if not item.get("truth")),
    )
    for obj in task_objects:
        item = matched.get(obj.object_id)
        if item is None:
            tally["task_objects_missed"] += 1
            continue
        tally["task_objects_found"] += 1
        tally["colour_correct"] += item.get("colour") == obj.colour
        if item.get("shape") is None:
            tally["shape_unknown"] += 1
        elif item["shape"] == obj.shape.value:
            tally["shape_correct"] += 1
        else:
            tally["shape_wrong"] += 1
    return dict(tally)


def _referent_shape(record: dict[str, Any]) -> str:
    words = record.get("instruction", "").lower().split()
    for shape in ("circle", "square", "triangle"):
        if shape in words:
            return shape
    return "other"


def summarise(records: Iterable[dict[str, Any]], *, split: str | None = None, mode: str | None = None) -> dict[str, Any]:
    rows = list(records)
    outcomes = Counter(row.get("outcome") for row in rows)
    unique = [row for row in rows if row.get("expected_referent") == "unique"]
    ambiguous = [row for row in rows if row.get("expected_referent") != "unique"]
    referent = Counter(row.get("referent_result") for row in unique)
    actionable = [row for row in rows if row.get("actionable")]
    non_actionable = [row for row in rows if not row.get("actionable")]
    successes = sum(1 for row in actionable if row.get("outcome") == "success")
    executed = [row for row in actionable if "score" in row]
    correct_refusals = sum(1 for row in non_actionable if row.get("outcome") == "correct_refusal")

    def by(key) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in actionable:
            groups.setdefault(str(key(row)), []).append(row)
        return {
            name: proportion(sum(1 for row in group if row.get("outcome") == "success"), len(group))
            for name, group in sorted(groups.items())
        }

    summary: dict[str, Any] = {
        "split": split,
        "mode": mode,
        "episodes": len(rows),
        "seeds": [rows[0]["seed"], rows[-1]["seed"]] if rows else [],
        "outcomes": dict(sorted(outcomes.items(), key=lambda item: str(item[0]))),
        "referent_identification": {
            "episodes": len(unique),
            "correct": proportion(referent.get("correct", 0), len(unique)),
            "wrong": proportion(referent.get("wrong", 0), len(unique)),
            "refused": proportion(referent.get("refused", 0), len(unique)),
        },
        "ambiguous_referent": {
            "episodes": len(ambiguous),
            "refused": proportion(referent_refusals(ambiguous), len(ambiguous)),
        },
        "actionable": {
            "episodes": len(actionable),
            "success": proportion(successes, len(actionable)),
            "success_when_executed": proportion(sum(1 for row in executed if row.get("outcome") == "success"), len(executed)),
            "failure_stages": dict(Counter(row["failure_stage"] for row in actionable if row.get("failure_stage"))),
            "by_referent_shape": by(_referent_shape),
            "by_cup_count": by(lambda row: row.get("cup_count")),
            "by_held_out_pairing": by(lambda row: bool(row.get("referent_pairing_held_out"))),
        },
        "non_actionable": {
            "episodes": len(non_actionable),
            "correct_refusal": proportion(correct_refusals, len(non_actionable)),
            "acted_when_should_refuse": outcomes.get("acted_when_should_refuse", 0),
        },
        "acted_on_wrong_target": outcomes.get("wrong_object", 0) + outcomes.get("wrong_cup", 0),
        "seconds": round(sum(row.get("seconds", 0.0) for row in rows), 1),
    }
    tallies = [row["perception_tally"] for row in rows if row.get("perception_tally")]
    if tallies:
        total = Counter()
        for tally in tallies:
            total.update(tally)
        summary["perception"] = {
            "cups_found": proportion(total["cups_found"], total["cups"]),
            "cup_false_detections": total["cup_false_detections"],
            "task_objects_found": proportion(total["task_objects_found"], total["task_objects"]),
            "colour_correct": proportion(total["colour_correct"], total["task_objects_found"]),
            "shape_correct": proportion(total["shape_correct"], total["task_objects_found"]),
            "shape_unknown": total["shape_unknown"],
            "shape_wrong": total["shape_wrong"],
            "false_object_detections": total["false_object_detections"],
        }
    g2 = summary["referent_identification"]["correct"]
    g3 = summary["actionable"]["success"]
    summary["gates"] = {
        name: {
            **definition,
            "result": result,
            "meets_threshold": result["rate"] is not None and result["rate"] >= definition["threshold"],
            "enough_episodes": definition["min_episodes"] is None or result["of"] >= definition["min_episodes"],
            "is_gate_result": False,
            "note": (
                "held-out seeds; a gate result only if the protocol was frozen before this run"
                if split == Split.HELD_OUT.value
                else "not a gate result: gates are evaluated on held-out seeds after freezing"
            ),
        }
        for name, definition, result in (("G2", GATES["G2"], g2), ("G3", GATES["G3"], g3))
    }
    return summary


def referent_refusals(rows: list[dict[str, Any]]) -> int:
    return sum(1 for row in rows if row.get("referent_result") == "correct_refusal")


def _print_progress(row: dict[str, Any], stream) -> None:
    parts = [
        f"seed {row['seed']}",
        str(row.get("outcome")),
        str(row.get("failure_stage") or ""),
        f"{row.get('seconds', 0.0):.1f}s",
    ]
    print("  ".join(part for part in parts if part), file=stream, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the simulated cup task over a split (simulation only).")
    parser.add_argument("--scene", type=Path, required=True, help="external SO-101 Menagerie scene.xml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", choices=[item.value for item in Split], help="evaluate the first seeds of a split")
    group.add_argument("--seeds", type=int, nargs="+", help="explicit seeds")
    parser.add_argument("--count", type=int, default=50, help="number of seeds with --split")
    parser.add_argument("--start", type=int, default=0, help="skip this many seeds of the split")
    parser.add_argument("--mode", choices=("perception", "oracle"), default="perception")
    parser.add_argument("--identify-only", action="store_true", help="stop after grounding; do not run the arm")
    parser.add_argument("--no-arm-jitter", action="store_true", help="drop joint offsets, backlash and delay")
    parser.add_argument("--no-wrist-servo", action="store_true", help="grasp open-loop from the overhead estimate")
    parser.add_argument("--out", type=Path, help="directory for episodes.jsonl and summary.json")
    parser.add_argument("--allow-held-out", action="store_true", help="permit held-out seeds (freeze the gates first)")
    parser.add_argument("--quiet", action="store_true", help="no per-episode progress lines")
    args = parser.parse_args(argv)

    if args.split:
        if args.count < 1 or args.start < 0:
            parser.error("--count must be positive and --start non-negative")
        seeds = seeds_in_split(Split(args.split), args.count + args.start)[args.start:]
    else:
        seeds = list(args.seeds)
    held_out = [seed for seed in seeds if split_of_seed(seed) is Split.HELD_OUT]
    if held_out and not args.allow_held_out:
        print(
            f"refusing to run {len(held_out)} held-out seed(s) without --allow-held-out; "
            "freeze the gate protocol in the experiment registry first",
            file=sys.stderr,
        )
        return 2

    from .sim_episode import run_episode

    episodes_file = None
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        episodes_file = (args.out / "episodes.jsonl").open("w", encoding="utf-8")
    records = []
    try:
        for seed in seeds:
            started = time.perf_counter()
            record = run_episode(
                seed,
                args.scene,
                mode=args.mode,
                execute=not args.identify_only,
                arm_jitter=not args.no_arm_jitter,
                wrist_servo=not args.no_wrist_servo,
            )
            record["seconds"] = round(time.perf_counter() - started, 2)
            if args.mode == "perception":
                record["perception_tally"] = perception_tally(record)
            records.append(record)
            if episodes_file is not None:
                episodes_file.write(json.dumps(record) + "\n")
                episodes_file.flush()
            if not args.quiet:
                _print_progress(record, sys.stderr)
    finally:
        if episodes_file is not None:
            episodes_file.close()

    split_name = args.split if args.split else (split_of_seed(seeds[0]).value if len({split_of_seed(s) for s in seeds}) == 1 else "mixed")
    summary = summarise(records, split=split_name, mode=args.mode)
    summary["settings"] = {
        "identify_only": args.identify_only,
        "arm_jitter": not args.no_arm_jitter,
        "wrist_servo": not args.no_wrist_servo,
        "start": args.start if args.split else None,
    }
    text = json.dumps(summary, indent=2)
    if args.out is not None:
        (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
