# Can a red-wine model score white wines?

When I train on red Vinho Verde, the model misses the tasting panel's red-wine score by about half a point on average. Give that same model a white wine and its error rises to 0.640 points. On those white wines, simply predicting the median score from the red training set does slightly better (0.633). The reverse trip is harder still.

I wanted to know how much a model learns about wine chemistry that carries across styles. The UCI records are useful for this question because the red and white files share the same eleven lab measurements and scoring scale. Each reference score is the median of at least three expert ratings. The model sees acidity, density, alcohol and the other measurements. It gets no tasting notes. [Dataset and variable definitions](https://doi.org/10.24432/C56S3T)

## The comparison I would use before reusing the model

For each held-out wine, I ask two forests for a score. One learned from wines of the same style. The other saw only the opposite style. Both forests got the same number of training profiles. Errors are in panel-score points on a 0–10 scale. Lower is better.

| Held-out style | Test profiles | Same-style forest | Other-style forest | Other-style training median | Extra error from switching styles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Red | 1,357 | 0.497 | 0.783 | 0.672 | +0.286 |
| White | 3,959 | 0.563 | 0.640 | 0.633 | +0.077 |

The white-trained model on red wines is the result that would change my decision. A forest trained on white wines adds 0.111 points of error over the median from that same training set when both are tested on reds. I would collect scored examples from the target style before using either model there. The gap on white wines between the transferred forest and the median is just 0.007 points.

## Which bottles count twice?

The archive has 1,599 red and 4,898 white records. Some rows repeat all eleven measurements. A row-level split could put the same chemistry vector on both sides. I counted each distinct profile once within its style. All the repeated profiles within a style had identical labels. Two profiles also appeared in both styles, so I excluded them from both. These are matches on recorded measurements. The source has no bottle IDs to establish whether two rows describe the same physical bottle.

I assigned each style's profiles to five balanced folds by hashing their chemistry and taking every fifth profile in hash order. In each round, both models train on 1,085 or 1,086 profiles. A second deterministic hash selects the white training subset without looking at test labels. Each forest has 96 trees, with at least four training profiles per leaf. The baseline predicts the training-set median, which minimizes absolute error among constant predictions. Each eligible profile contributes one held-out prediction from each training style.

Across 2,000 paired bootstrap draws of test profiles, the 95% interval for the extra error from transferring the forest was +0.257 to +0.315 on red and +0.065 to +0.089 on white. These intervals describe the test profiles with the fitted models held fixed. Different training samples or a new tasting panel could give different results. Both styles came from Portuguese Vinho Verde. Winery, vintage and individual taster identifiers are unavailable, so this experiment cannot isolate those effects. [Full-precision results](results/transfer.json)

## Run it on a CPU

From the repository root with Python 3.11, install the pinned dependencies in a virtual environment. The dataset is included, so both commands after installation run offline.

```sh
python -m pip install -r requirements.lock
python wine_transfer.py --output results/transfer.json
python -m unittest -v
```

Omit `--output` to print the report to the terminal. The test suite reruns the full experiment and checks the saved results, the split rules and the data checksum.

## Sources

The wine-quality project in shsarv's collection was the starting point for the topic. I kept the tasting-score question and changed the experiment to test transfer between styles. [Reference project](https://github.com/shsarv/Machine-Learning-Projects/tree/main/Wine%20Quality%20prediction)

Paulo Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis released the Wine Quality dataset in 2009. The unmodified UCI ZIP is included under CC BY 4.0. The script verifies SHA-256 `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4` before reading either CSV. [UCI download](https://archive.ics.uci.edu/static/public/186/wine%2Bquality.zip) · [Data license](https://creativecommons.org/licenses/by/4.0/) · [Original study](https://doi.org/10.1016/j.dss.2009.05.016)
