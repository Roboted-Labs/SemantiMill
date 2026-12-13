import itertools
import json
import os
import random
import subprocess
import sys
import unittest
from dataclasses import replace
from math import hypot
from pathlib import Path

from semantimill.language_task import parse_task_instruction
from semantimill.scene_spec import (
    DEFAULT_SPLIT_FRACTIONS,
    DISTRACTOR_COLOURS,
    JOINT_NAMES,
    OBJECT_COLOURS,
    SPEC_VERSION,
    TASK_COLOURS,
    Catalogue,
    SceneBounds,
    Split,
    assign_split,
    build_split_manifest,
    default_catalogue,
    footprint_radius_mm,
    sample_episode,
    seeds_in_split,
    select_held_out_pairings,
    split_instances,
    split_of_seed,
)
from semantimill.shape_sorting import Shape

REPO_ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = default_catalogue()
MANIFEST = build_split_manifest(CATALOGUE)
BOUNDS = SceneBounds()
SEEDS = range(600)
EPISODES = [sample_episode(seed, catalogue=CATALOGUE, manifest=MANIFEST) for seed in SEEDS]

# Regression pins for scene-spec-3 / split-2. A change here means the sampler
# changed: bump SPEC_VERSION or SPLIT_VERSION and record the new values.
GOLDEN_DIGESTS = {
    1: "e5ca4ae2e065273f80d55a02bd285ae380229aef63df051e4b8cf1036815bf12",
    4: "457a67c1b9c2314c1e7f49235c65334b9490395055c4fa9a2c82bfb7a3423673",
    0: "0f08d5ada46c9fca945d405fdd5f6d2650d42b65ecf2ce61d50561ad5cdc9cb0",
}


def within(value, bounds):
    return bounds[0] <= value <= bounds[1]


class SplitTests(unittest.TestCase):
    def test_instance_splits_are_disjoint_and_complete(self):
        for name, assigned, catalogue_ids in (
            ("objects", MANIFEST.objects, {item.instance_id for item in CATALOGUE.objects}),
            ("cups", MANIFEST.cups, {item.instance_id for item in CATALOGUE.cups}),
        ):
            with self.subTest(kind=name):
                sets = [set(assigned[split]) for split in Split]
                for first, second in itertools.combinations(sets, 2):
                    self.assertFalse(first & second)
                self.assertEqual(set().union(*sets), catalogue_ids)
                self.assertTrue(all(sets))

    def test_every_other_combination_is_in_every_split(self):
        by_id = {item.instance_id: item for item in CATALOGUE.objects}
        everything = {(shape.value, colour) for shape in Shape for colour in OBJECT_COLOURS}
        held_out = set(MANIFEST.held_out_pairings)
        for split in Split:
            with self.subTest(split=split):
                expected = everything if split is Split.HELD_OUT else everything - held_out
                self.assertEqual({by_id[item].stratum for item in MANIFEST.objects[split]}, expected)

    def test_held_out_pairings(self):
        pairings = MANIFEST.held_out_pairings
        self.assertEqual(len(pairings), 2)
        self.assertEqual(len({shape for shape, _ in pairings}), 2)
        self.assertEqual(len({colour for _, colour in pairings}), 2)
        self.assertTrue(all(colour in TASK_COLOURS for _, colour in pairings))
        by_id = {item.instance_id: item for item in CATALOGUE.objects}
        held_ids = {item.instance_id for item in CATALOGUE.objects if item.stratum in pairings}
        self.assertTrue(held_ids <= set(MANIFEST.objects[Split.HELD_OUT]))
        development = {by_id[item].stratum for item in MANIFEST.objects[Split.DEVELOPMENT]}
        self.assertEqual({shape for shape, _ in development}, {shape.value for shape in Shape})
        self.assertTrue(set(TASK_COLOURS) <= {colour for _, colour in development})
        self.assertEqual(select_held_out_pairings(2), pairings)
        self.assertEqual(build_split_manifest(CATALOGUE, held_out_pairing_count=0).held_out_pairings, ())
        self.assertEqual(len(select_held_out_pairings(3)), 3)
        with self.assertRaises(ValueError):
            select_held_out_pairings(4)

    def test_splits_are_stable_and_order_independent(self):
        shuffled = list(CATALOGUE.objects)
        random.Random(5).shuffle(shuffled)
        rebuilt = build_split_manifest(Catalogue(tuple(shuffled), tuple(reversed(CATALOGUE.cups))))
        self.assertEqual(rebuilt.to_dict(), MANIFEST.to_dict())
        self.assertEqual(build_split_manifest(default_catalogue()).to_dict(), MANIFEST.to_dict())

    def test_salt_changes_assignment(self):
        other = build_split_manifest(CATALOGUE, salt="another-salt")
        self.assertNotEqual(other.objects, MANIFEST.objects)

    def test_seed_split_is_deterministic_and_proportional(self):
        assignments = [split_of_seed(seed) for seed in range(20000)]
        self.assertEqual(assignments, [split_of_seed(seed) for seed in range(20000)])
        for split, fraction in DEFAULT_SPLIT_FRACTIONS:
            share = assignments.count(split) / len(assignments)
            self.assertAlmostEqual(share, fraction, delta=0.02)

    def test_seeds_in_split(self):
        for split in Split:
            seeds = seeds_in_split(split, 25, start=100)
            self.assertEqual(len(seeds), 25)
            self.assertEqual(len(set(seeds)), 25)
            self.assertTrue(all(seed >= 100 and split_of_seed(seed) is split for seed in seeds))
        self.assertFalse(set(seeds_in_split(Split.DEVELOPMENT, 50)) & set(seeds_in_split(Split.HELD_OUT, 50)))

    def test_assign_split_is_hash_based(self):
        self.assertIs(assign_split("seed", "0"), split_of_seed(0))
        self.assertIs(assign_split("x", "key"), assign_split("x", "key"))

    def test_split_instances_validation(self):
        with self.assertRaises(ValueError):
            split_instances("cup", CATALOGUE.cups[:2])
        with self.assertRaises(ValueError):
            split_instances("cup", CATALOGUE.cups, fractions=((Split.DEVELOPMENT, 0.5), (Split.VALIDATION, 0.5)))
        with self.assertRaises(ValueError):
            split_instances(
                "cup",
                CATALOGUE.cups,
                fractions=((Split.DEVELOPMENT, 0.7), (Split.VALIDATION, 0.2), (Split.HELD_OUT, 0.2)),
            )
        with self.assertRaises(ValueError):
            split_of_seed(-1)

    def test_small_stratum_gets_one_item_per_split(self):
        result = split_instances("cup", CATALOGUE.cups[:3])
        self.assertTrue(all(len(result[split]) == 1 for split in Split))

    def test_manifest_is_json_serialisable(self):
        payload = json.loads(json.dumps(MANIFEST.to_dict()))
        self.assertEqual(set(payload["objects"]), {split.value for split in Split})


class SamplerBoundsTests(unittest.TestCase):
    def test_counts_within_bounds_and_all_values_used(self):
        object_counts = {len(spec.objects) for spec in EPISODES}
        cup_counts = {len(spec.cups) for spec in EPISODES}
        self.assertEqual(object_counts, set(range(BOUNDS.object_count[0], BOUNDS.object_count[1] + 1)))
        self.assertEqual(cup_counts, set(range(BOUNDS.cup_count[0], BOUNDS.cup_count[1] + 1)))
        colours = {item.colour for spec in EPISODES for item in spec.objects}
        self.assertEqual(colours, set(OBJECT_COLOURS))
        self.assertIn("blue", colours)
        self.assertEqual({item.shape for spec in EPISODES for item in spec.objects}, set(Shape))

    def test_object_values_within_bounds(self):
        catalogue = {item.instance_id: item for item in CATALOGUE.objects}
        for spec in EPISODES:
            for item in spec.objects:
                instance = catalogue[item.instance_id]
                self.assertTrue(within(item.size_scale, BOUNDS.size_scale))
                self.assertAlmostEqual(item.size_mm, instance.size_mm * item.size_scale, places=3)
                self.assertTrue(within(item.mass_scale, BOUNDS.mass_scale))
                self.assertTrue(within(item.friction, BOUNDS.friction))
                self.assertTrue(within(item.yaw_deg, BOUNDS.yaw_deg))
                self.assertEqual((item.shape, item.colour), (instance.shape, instance.colour))
                self.assertAlmostEqual(item.footprint_radius_mm, footprint_radius_mm(item.shape, item.size_mm), places=3)

    def test_footprints_inside_workspace_and_separated(self):
        for spec in EPISODES:
            footprints = [(item.x_mm, item.y_mm, item.footprint_radius_mm) for item in spec.cups + spec.objects]
            for x, y, radius in footprints:
                self.assertGreaterEqual(x - radius, BOUNDS.workspace_x_mm[0] - 1e-9)
                self.assertLessEqual(x + radius, BOUNDS.workspace_x_mm[1] + 1e-9)
                self.assertGreaterEqual(y - radius, BOUNDS.workspace_y_mm[0] - 1e-9)
                self.assertLessEqual(y + radius, BOUNDS.workspace_y_mm[1] + 1e-9)
            for (x0, y0, r0), (x1, y1, r1) in itertools.combinations(footprints, 2):
                self.assertGreaterEqual(hypot(x1 - x0, y1 - y0), r0 + r1 + BOUNDS.min_clearance_mm - 1e-9)

    def test_scene_values_within_bounds(self):
        for spec in EPISODES:
            self.assertTrue(0 <= spec.table.texture_id < BOUNDS.table_texture_count)
            self.assertTrue(within(spec.table.tint_scale, BOUNDS.table_tint_scale))
            self.assertTrue(within(spec.lighting.azimuth_deg, BOUNDS.light_azimuth_deg))
            self.assertTrue(within(spec.lighting.elevation_deg, BOUNDS.light_elevation_deg))
            self.assertTrue(within(spec.lighting.intensity, BOUNDS.light_intensity))
            self.assertTrue(within(spec.lighting.ambient, BOUNDS.ambient_intensity))
            self.assertTrue(within(spec.lighting.colour_temperature_k, BOUNDS.colour_temperature_k))
            for name, camera in (("overhead", spec.overhead_camera), ("wrist", spec.wrist_camera)):
                limit = lambda field: getattr(BOUNDS, f"{name}_{field}")
                self.assertTrue(all(abs(v) <= limit("position_jitter_mm") for v in camera.position_offset_mm))
                self.assertTrue(all(abs(v) <= limit("rotation_jitter_deg") for v in camera.rotation_offset_deg))
                self.assertTrue(all(within(v, limit("focal_length_scale")) for v in camera.focal_length_scale))
                self.assertTrue(
                    all(abs(v) <= limit("principal_point_jitter_px") for v in camera.principal_point_offset_px)
                )
            self.assertNotEqual(spec.overhead_camera, spec.wrist_camera)
            arm = spec.arm
            self.assertEqual(len(arm.joint_offset_deg), len(JOINT_NAMES))
            self.assertTrue(all(abs(v) <= BOUNDS.joint_offset_deg for v in arm.joint_offset_deg))
            self.assertTrue(all(within(v, BOUNDS.backlash_deg) for v in arm.backlash_deg))
            self.assertTrue(within(arm.gripper_hold_offset_rad, BOUNDS.gripper_hold_offset_rad))
            self.assertTrue(within(arm.actuation_delay_ms, BOUNDS.actuation_delay_ms))

    def test_episodes_only_use_instances_from_their_split(self):
        for spec in EPISODES:
            self.assertIs(spec.split, MANIFEST.split_of_seed(spec.seed))
            self.assertTrue({item.instance_id for item in spec.objects} <= set(MANIFEST.objects[spec.split]))
            self.assertTrue({item.instance_id for item in spec.cups} <= set(MANIFEST.cups[spec.split]))
        self.assertEqual({spec.split for spec in EPISODES}, set(Split))

    def test_custom_bounds_are_respected(self):
        bounds = replace(BOUNDS, object_count=(2, 2), cup_count=(1, 1), size_scale=(1.0, 1.0), actuation_delay_ms=(5.0, 5.0))
        for seed in range(50):
            spec = sample_episode(seed, catalogue=CATALOGUE, manifest=MANIFEST, bounds=bounds)
            self.assertEqual((len(spec.objects), len(spec.cups)), (2, 1))
            self.assertTrue(all(item.size_scale == 1.0 for item in spec.objects))
            self.assertEqual(spec.arm.actuation_delay_ms, 5.0)

    def test_unplaceable_layout_raises(self):
        tiny = replace(BOUNDS, workspace_x_mm=(0.0, 50.0), workspace_y_mm=(0.0, 50.0), max_layout_attempts=3)
        with self.assertRaises(RuntimeError):
            sample_episode(0, catalogue=CATALOGUE, manifest=MANIFEST, bounds=tiny)

    def test_invalid_inputs(self):
        for seed in (-1, 1.5, True, "0"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                sample_episode(seed)
        with self.assertRaises(ValueError):
            SceneBounds(size_scale=(1.1, 0.9))
        with self.assertRaises(ValueError):
            SceneBounds(object_count=(0, 6))


class InstructionTests(unittest.TestCase):
    def test_instructions_parse_and_expectations_match_the_scene(self):
        outcomes = set()
        for spec in EPISODES:
            sample = spec.instruction
            task = parse_task_instruction(sample.text)
            self.assertEqual(task.referent.colour.value, sample.referent_colour)
            self.assertIs(task.referent.shape, sample.referent_shape)
            self.assertIn(sample.referent_colour, TASK_COLOURS)
            matches = tuple(
                item.object_id
                for item in spec.objects
                if item.colour == sample.referent_colour and item.shape is sample.referent_shape
            )
            self.assertEqual(sample.referent_object_ids, matches)
            expected = "no_match" if not matches else "unique" if len(matches) == 1 else "ambiguous"
            self.assertEqual(sample.expected_referent, expected)
            outcomes.add(sample.expected_referent)
        self.assertEqual(outcomes, {"unique", "ambiguous", "no_match"})

    def test_expected_destination_follows_the_cup_rule(self):
        outcomes = set()
        for spec in EPISODES:
            sample = spec.instruction
            outcomes.add(sample.expected_destination)
            if len(spec.cups) == 1:
                self.assertEqual((sample.expected_destination, sample.destination_cup_ids), ("unique", (spec.cups[0].cup_id,)))
                continue
            if sample.expected_referent != "unique":
                self.assertEqual(sample.expected_destination, "not_applicable")
                continue
            referent = next(item for item in spec.objects if item.object_id == sample.referent_object_ids[0])
            room = {cup.cup_id: cup.inner_diameter_mm - 2 * referent.footprint_radius_mm for cup in spec.cups}
            distance = {cup.cup_id: hypot(cup.x_mm - referent.x_mm, cup.y_mm - referent.y_mm) for cup in spec.cups}
            first, second = (cup.cup_id for cup in spec.cups)
            # Clearance tie margin 5 mm and distance tie margin 10 mm, each with
            # its measurement uncertainty (3.5 mm and 5 mm).
            room_gap = abs(room[first] - room[second])
            distance_tie = abs(distance[first] - distance[second]) <= 15.0
            roomier = first if room[first] > room[second] else second
            nearer = first if distance[first] < distance[second] else second
            if room_gap <= 1.5:
                expected = ("ambiguous",) if distance_tie else ("unique", nearer)
            elif room_gap <= 8.5:
                expected = ("unique", roomier) if not distance_tie and roomier == nearer else ("ambiguous",)
            else:
                expected = ("unique", roomier)
            self.assertEqual(sample.expected_destination, expected[0], spec.seed)
            if expected[0] == "unique":
                self.assertEqual(sample.destination_cup_ids, (expected[1],))
        self.assertEqual(outcomes, {"unique", "ambiguous", "not_applicable"})

    def test_held_out_pairings_are_only_requested_in_held_out_episodes(self):
        held_out = set(MANIFEST.held_out_pairings)
        flagged = 0
        for spec in EPISODES:
            sample = spec.instruction
            pairing = (sample.referent_shape.value, sample.referent_colour)
            self.assertEqual(sample.referent_pairing_held_out, pairing in held_out)
            if sample.referent_pairing_held_out:
                flagged += 1
                self.assertIs(spec.split, Split.HELD_OUT)
        self.assertGreater(flagged, 0)

    def test_distractor_colours_are_never_referents(self):
        self.assertFalse({spec.instruction.referent_colour for spec in EPISODES} & set(DISTRACTOR_COLOURS))


class DeterminismTests(unittest.TestCase):
    def test_same_seed_same_spec(self):
        for seed in (0, 1, 7, 11, 599, 123456789):
            first = sample_episode(seed)
            second = sample_episode(seed)
            self.assertEqual(first, second)
            self.assertEqual(first.to_json(), second.to_json())

    def test_different_seeds_differ(self):
        self.assertEqual(len({spec.digest() for spec in EPISODES}), len(EPISODES))

    def test_golden_digests(self):
        for seed, digest in GOLDEN_DIGESTS.items():
            with self.subTest(seed=seed):
                self.assertEqual(sample_episode(seed).digest(), digest)

    def test_components_use_independent_streams(self):
        changed = replace(BOUNDS, light_intensity=(0.1, 0.2), actuation_delay_ms=(100.0, 200.0))
        for seed in range(30):
            base = EPISODES[seed]
            other = sample_episode(seed, catalogue=CATALOGUE, manifest=MANIFEST, bounds=changed)
            self.assertEqual(other.objects, base.objects)
            self.assertEqual(other.cups, base.cups)
            self.assertEqual(other.overhead_camera, base.overhead_camera)
            self.assertEqual(other.wrist_camera, base.wrist_camera)
            self.assertNotEqual(other.lighting, base.lighting)

    def test_record_is_json_with_version_and_seed(self):
        payload = json.loads(EPISODES[3].to_json())
        self.assertEqual(payload["spec_version"], SPEC_VERSION)
        self.assertEqual(payload["seed"], 3)
        self.assertIn(payload["split"], {split.value for split in Split})

    def test_fresh_interpreter_with_other_hash_seed_matches(self):
        code = (
            "from semantimill.scene_spec import sample_episode;"
            "print(','.join(sample_episode(s).digest() for s in (0, 7, 11, 42)))"
        )
        expected = ",".join(sample_episode(seed).digest() for seed in (0, 7, 11, 42))
        for hash_seed in ("0", "12345"):
            with self.subTest(hash_seed=hash_seed):
                env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(REPO_ROOT)}
                output = subprocess.run(
                    [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env, cwd=REPO_ROOT
                ).stdout.strip()
                self.assertEqual(output, expected)


if __name__ == "__main__":
    unittest.main()
