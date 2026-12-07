"""Score a CSV of unlabeled wine assays and check their chemistry against training."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from wine_transfer import DATA, FEATURES, METHODS, STYLES
from wine_transfer import chemistry_shift, fit_model, load_records, prepare_profiles


def read_assays(stream):
    reader = csv.DictReader(stream)
    names = reader.fieldnames or []
    if len(names) != len(FEATURES) or set(names) != set(FEATURES):
        raise ValueError("Expected each of the eleven feature names once. See examples/white-assays.csv.")
    rows = []
    for row in reader:
        if None in row:
            raise ValueError(f"Line {reader.line_num}: too many values.")
        values = []
        for name in FEATURES:
            try:
                value = float(row[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Line {reader.line_num}: missing or nonnumeric {name}.") from exc
            if not math.isfinite(value) or value < 0 or (name == "pH" and value > 14):
                raise ValueError(f"Line {reader.line_num}: invalid {name} measurement.")
            values.append(value)
        rows.append(values)
    if not rows:
        raise ValueError("Expected at least one assay.")
    return rows


def predict_batch(source, method, batch):
    profiles, _, _ = prepare_profiles(load_records(DATA))
    training = profiles[source]
    features = sorted(training)
    scores = [training[key] for key in features]
    model = fit_model(method, features, scores, seed=81)
    predicted = model.predict(batch)
    return {
        "training_style": source,
        "method": method,
        "training_profiles": len(features),
        "scores": [
            {"batch_row": index, "estimated_panel_score": round(float(value), 4)}
            for index, value in enumerate(predicted, 1)
        ],
        "unlabeled_chemistry_check": chemistry_shift(features, batch),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with all eleven chemistry columns and no label.")
    parser.add_argument("--source", required=True, choices=STYLES, help="Wine style for training.")
    parser.add_argument("--method", choices=METHODS, default="forest")
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8-sig", newline="") as source:
            batch = read_assays(source)
        json.dump(predict_batch(args.source, args.method, batch), sys.stdout, indent=2, allow_nan=False)
        sys.stdout.write("\n")
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, f"Unable to score batch: {exc}\n")


if __name__ == "__main__":
    main()
