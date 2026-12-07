"""Evaluate a tasting-score model on a different wine style."""

import argparse
import csv
import hashlib
import io
import json
import statistics
import struct
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "uci-wine-quality.zip"
SOURCE_SHA256 = "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"
STYLES = ("red", "white")
FEATURES = (
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
)
FOLDS = 5


def load_records(path):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != SOURCE_SHA256:
        raise ValueError("Dataset checksum differs from the UCI archive shipped with this study.")
    records = {}
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        for style in STYLES:
            with archive.open(f"winequality-{style}.csv") as source:
                rows = csv.reader(io.TextIOWrapper(source, encoding="ascii"), delimiter=";")
                if next(rows) != [*FEATURES, "quality"]:
                    raise ValueError(f"Unexpected {style} wine header.")
                records[style] = [(tuple(map(float, row[:-1])), int(row[-1])) for row in rows]
    return records


def prepare_profiles(records):
    grouped = {}
    counts = {}
    for style in STYLES:
        labels = defaultdict(list)
        for key, score in records[style]:
            labels[key].append(score)
        grouped[style] = {key: statistics.median(scores) for key, scores in labels.items()}
        counts[style] = {
            "source_rows": len(records[style]),
            "unique_chemistry_profiles": len(labels),
            "profiles_with_conflicting_scores": sum(len(set(scores)) > 1 for scores in labels.values()),
        }
    shared = grouped["red"].keys() & grouped["white"].keys()
    for style in STYLES:
        for key in shared:
            del grouped[style][key]
        counts[style]["eligible_profiles"] = len(grouped[style])
    return grouped, counts, len(shared)


def digest(profile, salt):
    return hashlib.sha256(salt.encode("ascii") + struct.pack("!11d", *profile)).digest()


def partition(profiles):
    ordered = sorted(profiles, key=lambda profile: digest(profile, "folds"))
    return [ordered[index::FOLDS] for index in range(FOLDS)]


def summarize(errors):
    return {name: round(float(np.mean(values)), 6) for name, values in errors.items()}


def paired_gap(within, transfer, seed=417):
    """Percentile interval on held-out profiles, conditional on the fitted models."""
    differences = np.asarray(transfer) - np.asarray(within)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(20):
        sampled = rng.choice(differences, size=(100, len(differences)), replace=True)
        means.extend(sampled.mean(axis=1))
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {
        "transfer_minus_within_mae": round(float(differences.mean()), 6),
        "paired_profile_bootstrap_95pct": [round(float(lower), 6), round(float(upper), 6)],
    }


def run(path=DATA):
    profiles, counts, shared = prepare_profiles(load_records(path))
    folds = {style: partition(profiles[style]) for style in STYLES}
    budgets = []
    errors = {target: {} for target in STYLES}
    for fold in range(FOLDS):
        train = {
            style: [item for index, part in enumerate(folds[style]) if index != fold for item in part]
            for style in STYLES
        }
        budget = min(map(len, train.values()))
        budgets.append(budget)
        for source in STYLES:
            ordered = sorted(train[source], key=lambda profile: digest(profile, f"train-{fold}"))
            selected = ordered[:budget]
            scores = [profiles[source][profile] for profile in selected]
            median = float(np.median(scores))
            forest = RandomForestRegressor(n_estimators=96, min_samples_leaf=4,
                                           random_state=81 + fold, n_jobs=1)
            forest.fit(selected, scores)
            for target in STYLES:
                held_out = folds[target][fold]
                observed = np.array([profiles[target][key] for key in held_out])
                for method, prediction in (("forest", forest.predict(held_out)), ("median", median)):
                    name = f"{source}_{method}"
                    errors[target].setdefault(name, []).extend(np.abs(prediction - observed))
    results = {}
    for target in STYLES:
        other = next(style for style in STYLES if style != target)
        results[target] = {
            "test_profiles": len(profiles[target]),
            "mae_by_training_style_and_method": summarize(errors[target]),
            **paired_gap(errors[target][f"{target}_forest"], errors[target][f"{other}_forest"]),
        }
    return {
        "data_sha256": SOURCE_SHA256,
        "profiles": counts,
        "shared_profiles_excluded_from_both_styles": shared,
        "training_profiles_per_style_by_fold": budgets,
        "folds": FOLDS,
        "target_style": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the JSON report here (default: stdout).")
    args = parser.parse_args()
    output = json.dumps(run(), indent=2) + "\n"
    if args.output is None:
        sys.stdout.write(output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(output.encode("utf-8"))


if __name__ == "__main__":
    main()
