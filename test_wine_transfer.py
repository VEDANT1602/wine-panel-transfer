import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from wine_transfer import DATA, FOLDS, ROOT, SOURCE_SHA256, load_records
from wine_transfer import paired_gap, partition, prepare_profiles, run


def profile(value):
    return (float(value),) * 11


class SplitTests(unittest.TestCase):
    def test_grouping_keeps_one_score_and_excludes_cross_style_matches(self):
        a, b, c = map(profile, range(3))
        sample = {"red": [(a, 4), (a, 6), (b, 5)], "white": [(b, 5), (c, 8)]}
        grouped, counts, shared = prepare_profiles(sample)
        self.assertEqual(grouped, {"red": {a: 5}, "white": {c: 8}})
        self.assertEqual(counts["red"]["profiles_with_conflicting_scores"], 1)
        self.assertEqual(shared, 1)

    def test_folds_cover_each_profile_once_and_ignore_input_order(self):
        profiles = [profile(x) for x in range(32)]
        groups = partition(profiles)
        self.assertEqual(groups, partition(reversed(profiles)))
        self.assertEqual(len(groups), FOLDS)
        self.assertCountEqual([key for group in groups for key in group], profiles)
        self.assertLessEqual(max(map(len, groups)) - min(map(len, groups)), 1)

    def test_interval_uses_paired_errors_with_transfer_minus_within_sign(self):
        self.assertEqual(paired_gap([1, 3, 2], [2, 4, 3]), {
            "transfer_minus_within_mae": 1.0,
            "paired_profile_bootstrap_95pct": [1.0, 1.0],
        })

    def test_checksum_rejects_changed_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.zip"
            path.write_bytes(b"replacement archive")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_records(path)


class BenchmarkTests(unittest.TestCase):
    def test_official_data_and_population(self):
        self.assertEqual(hashlib.sha256(DATA.read_bytes()).hexdigest(), SOURCE_SHA256)
        records = load_records(DATA)
        self.assertEqual({style: len(rows) for style, rows in records.items()},
                         {"red": 1599, "white": 4898})
        grouped, _, shared = prepare_profiles(records)
        self.assertEqual(shared, 2)
        self.assertTrue(grouped["red"].keys().isdisjoint(grouped["white"]))
        self.assertEqual(len(grouped["red"]), 1357)
        self.assertEqual(len(grouped["white"]), 3959)

    def test_checked_in_report_reproduces(self):
        expected = json.loads((ROOT / "results" / "transfer.json").read_text("utf-8"))
        actual = run()
        self.assertEqual(actual["training_profiles_per_style_by_fold"],
                         expected["training_profiles_per_style_by_fold"])
        for style, target in actual["target_style"].items():
            reference = expected["target_style"][style]
            self.assertEqual(target["test_profiles"], reference["test_profiles"])
            for model, error in target["mae_by_training_style_and_method"].items():
                self.assertAlmostEqual(error, reference["mae_by_training_style_and_method"][model], places=5)
            self.assertAlmostEqual(target["transfer_minus_within_mae"],
                                   reference["transfer_minus_within_mae"], places=5)
            for actual_bound, expected_bound in zip(target["paired_profile_bootstrap_95pct"],
                                                     reference["paired_profile_bootstrap_95pct"]):
                self.assertAlmostEqual(actual_bound, expected_bound, places=5)


if __name__ == "__main__":
    unittest.main()
