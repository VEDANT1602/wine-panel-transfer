# Can a red-wine model score white wines?

A red-trained ridge regression predicted white-wine tasting scores with a mean absolute error of 0.607 points. Guessing the median scored 0.633. A random forest that beat ridge on reds lost that advantage on whites: its error rose to 0.640. Which model to reuse depends on which wine comes through the door.

![Mean absolute error by training and test style. Ridge is the only red-trained model that beats the median on white wines. All three white-trained models miss the median on reds.](results/style-transfer.png)

[Transfer results](#a-model-can-rank-wines-and-still-miss-the-score) · [Run the benchmark](#run-the-benchmark-or-score-a-batch) · [Authorship and tools used](#authorship-and-tools-used)

## A model can rank wines and still miss the score

The hardest case was white-trained ridge on reds. It ordered them reasonably well (Spearman correlation 0.536) but scored them 0.818 points too low on average. I'd consider that a different failure from getting the order wrong. For a tasting shortlist I'd look at rank. To quote a score on the panel's 0–10 scale, I'd want scored examples from the target style first.

Each cell below is mean absolute error in panel points, averaged once per held-out chemistry profile. The two median baselines learned the same constant across these folds.

| Training → test style | Training median | Ridge | Random forest | Gradient boosting |
| --- | ---: | ---: | ---: | ---: |
| Red → red | 0.672 | 0.513 | 0.497 | 0.508 |
| White → red | 0.672 | 0.914 | 0.783 | 0.738 |
| White → white | 0.633 | 0.580 | 0.563 | 0.575 |
| Red → white | 0.633 | 0.607 | 0.640 | 0.643 |

There is a shift the lab could spot before any tasting scores came back. Median residual sugar was 2.2 g/L in reds and 4.7 g/L in whites. In 1,279 of 3,959 white profiles, at least one measurement fell outside the observed red range. That helps decide what to monitor. It doesn't identify what caused any individual prediction error. [Measurements, signed errors and ranks](results/transfer.json)

## What went into the comparison

The Portuguese Vinho Verde archive has 1,599 red and 4,898 white records. Its score is the median of at least three expert ratings. Exact matches on all eleven measurements were counted once per style. None disagreed on the score within a style. Two profiles occurred in both files and were excluded from both, leaving 1,357 red and 3,959 white. There are no bottle, winery or taster IDs for a stricter split. [UCI data record](https://doi.org/10.24432/C56S3T)

Each profile appears in one of five test folds. I kept the original hash-based fold assignment so the first forest result can be reproduced after adding models. Each fold gives both styles an equal training budget of 1,085 or 1,086 unique profiles. Ridge's scaler sees only its training fold. The forest has 96 trees and a minimum leaf size of four. Boosting uses 80 depth-two trees. These settings are fixed. The JSON also includes paired bootstrap intervals for the forest's transfer penalty, conditional on the fitted forests. A new panel or vintage needs its own check.

## Run the benchmark or score a batch

Use Python 3.11 in a virtual environment. Everything after dependency installation runs on a local CPU.

~~~sh
python -m pip install -r requirements.lock
python wine_transfer.py --output results/transfer.json
python score_batch.py examples/white-assays.csv --source red --method ridge
python -m unittest -v
~~~

The batch command fits the chosen model on all eligible profiles of its source style, then prints JSON. Supply a comma-separated CSV with the eleven named columns in the example. Extra columns, duplicate headers and invalid measurements fail validation. Each output row has an estimated panel score. The batch summary counts how often a measurement falls beyond the training minimum or maximum and beyond the middle 90%. Those counts need no tasting labels. The example contains white data rows 1, 2, 3 and 188 from UCI with their labels removed. The first wine has 20.7 g/L residual sugar, above the red training maximum of 15.5.

To redraw the figure, install `matplotlib==3.7.3` and run `python plot_results.py`.

## Sources

Cortez, Cerdeira, Almeida, Matos and Reis released the Wine Quality dataset in 2009. The archive in `data/` is unmodified and distributed under CC BY 4.0. The loader checks its SHA-256 digest against the recorded source before reading the CSVs. [UCI download](https://archive.ics.uci.edu/static/public/186/wine%2Bquality.zip) · [Data license](https://creativecommons.org/licenses/by/4.0/) · [Original study](https://doi.org/10.1016/j.dss.2009.05.016)

The topic came from shsarv's wine-quality project. [Reference project](https://github.com/shsarv/Machine-Learning-Projects/tree/main/Wine%20Quality%20prediction)

## Authorship and tools used

Vedant Thaker is the sole author of this wine-panel transfer study. He directed and reviewed the work. He used generative AI tools to help write and run the benchmark and its tests, and to draft and revise the documentation.
