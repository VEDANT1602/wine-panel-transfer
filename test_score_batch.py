import csv
import io
import unittest

from score_batch import predict_batch, read_assays
from wine_transfer import FEATURES, ROOT


def csv_input(header, *values):
    buffer = io.StringIO()
    csv.writer(buffer).writerows([header, *values])
    buffer.seek(0)
    return buffer


class BatchTests(unittest.TestCase):
    def test_reader_reorders_by_name(self):
        values = list(range(1, 12))
        self.assertEqual(read_assays(csv_input(list(reversed(FEATURES)), list(reversed(values)))),
                         [values])

    def test_missing_extra_and_duplicate_headers_rejected(self):
        for header in (FEATURES[:-1], (*FEATURES, "quality"), (*FEATURES[:-1], "pH")):
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, "eleven feature"):
                read_assays(csv_input(header))

    def test_reject_nonfinite_negative_missing_and_extra_values(self):
        for values in (["NaN"] * 11, ["inf"] * 11, [-1] * 11, [""] * 11, [1] * 10,
                       [1] * 12, [1] * 8 + [15, 1, 1]):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, "Line 2"):
                read_assays(csv_input(FEATURES, values))
        with self.assertRaisesRegex(ValueError, "at least one assay"):
            read_assays(csv_input(FEATURES))

    def test_unlabeled_example_scores_on_red_and_reports_extreme_sugar(self):
        with (ROOT / "examples" / "white-assays.csv").open() as stream:
            batch = read_assays(stream)
        result = predict_batch("red", "ridge", batch)
        self.assertEqual(result["training_profiles"], 1357)
        self.assertEqual([item["batch_row"] for item in result["scores"]], [1, 2, 3, 4])
        check = result["unlabeled_chemistry_check"]
        self.assertGreater(check["by_feature"]["residual sugar"]["rows_outside_reference_range"], 0)


if __name__ == "__main__":
    unittest.main()
