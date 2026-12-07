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
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
METHODS = ("median", "ridge", "forest", "boost")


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


def fit_model(method, features, scores, seed):
    if method == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    elif method == "forest":
        model = RandomForestRegressor(n_estimators=96, min_samples_leaf=4,
                                      random_state=seed, n_jobs=1)
    elif method == "boost":
        model = GradientBoostingRegressor(n_estimators=80, max_depth=2,
                                          learning_rate=0.05, random_state=seed)
    elif method == "median":
        model = DummyRegressor(strategy="median")
    else:
        raise ValueError(f"Unknown method {method!r}")
    return model.fit(features, scores)


def score_predictions(actual, predicted):
    residuals = np.asarray(predicted) - actual
    rank_r = None
    if np.ptp(predicted) > 0 and np.ptp(actual) > 0:
        rank_r = round(float(spearmanr(actual, predicted).statistic), 6)
    return {
        "mae": round(float(np.mean(np.abs(residuals))), 6),
        "signed_error": round(float(np.mean(residuals)), 6),
        "spearman": rank_r,
    }


def chemistry_shift(reference, batch):
    """Compare two unlabeled groups using marginal feature ranges."""
    source = np.asarray(reference, dtype=float)
    sample = np.asarray(batch, dtype=float)
    low, p05, q1, middle, q3, p95, high = np.percentile(
        source, [0, 5, 25, 50, 75, 95, 100], axis=0
    )
    outside = (sample < low) | (sample > high)
    outside_center = (sample < p05) | (sample > p95)
    sample_medians = np.median(sample, axis=0)
    by_feature = {}
    for i, name in enumerate(FEATURES):
        iqr = q3[i] - q1[i]
        by_feature[name] = {
            "reference_min": float(low[i]),
            "reference_max": float(high[i]),
            "reference_median": float(middle[i]),
            "batch_median": float(sample_medians[i]),
            "median_difference_in_reference_iqrs": (
                round(float((sample_medians[i] - middle[i]) / iqr), 4) if iqr > 0 else None
            ),
            "rows_outside_reference_range": int(outside[:, i].sum()),
            "rows_outside_reference_middle_90pct": int(outside_center[:, i].sum()),
        }
    return {
        "reference_profiles": len(reference),
        "batch_profiles": len(batch),
        "profiles_outside_any_reference_range": int(outside.any(axis=1).sum()),
        "by_feature": by_feature,
    }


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
    predictions = {target: defaultdict(list) for target in STYLES}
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
            for method in METHODS:
                model = fit_model(method, selected, scores, seed=81 + fold)
                for target in STYLES:
                    predictions[target][f"{source}_{method}"].extend(model.predict(folds[target][fold]))
    results = {}
    for target in STYLES:
        other = next(style for style in STYLES if style != target)
        actual = np.array([profiles[target][key] for part in folds[target] for key in part])
        metrics = {name: score_predictions(actual, pred) for name, pred in predictions[target].items()}
        within = np.abs(actual - predictions[target][f"{target}_forest"])
        transfer = np.abs(actual - predictions[target][f"{other}_forest"])
        results[target] = {
            "test_profiles": len(profiles[target]),
            "mae_by_training_style_and_method": {name: values["mae"] for name, values in metrics.items()},
            "metrics": metrics,
            **paired_gap(within, transfer),
            "chemistry_against_other_style": chemistry_shift(list(profiles[other]), list(profiles[target])),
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
