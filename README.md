# ds_utils

Small, self-contained Python utilities for data science and numerical analysis that I wrote and collected during my MSc studies: curve fitting with splines, rational interpolation, bagging classifiers, nested cross-validation, and word-vector and language-model basics.

> **Status.** Study and reference code. The modules are independent of each other, there is no test suite, and some docstrings still carry to-do notes. No datasets or trained models are included. Not intended for production use.

## Why I wrote it

Every course in my MSc asked for the algorithms to be written from scratch, and some of them,
nested cross-validation for example, were only discussed in class. I wrote my own versions and
shaped their inputs and outputs the way I found most suitable, so that I can plug them straight
into my own projects and way of thinking. That is why this is not a generic library and does not
try to compete with the public ones: it is the set of tools I built to understand the methods and
then reuse.

## What is inside

| Package | Contents |
|---|---|
| `num_analysis` | **Curve fitting.** `interpolate_curve` (cubic spline through every point) and `smooth_curve` (B-spline approximation of N-dimensional parametric curves, by direct least squares or by the iterative LSPIA algorithm, Deng & Lin 2014). **Interpolation.** Lagrange, Floater–Hormann and the AAA algorithm, Chebyshev points, the Lebesgue function and a barycentric rational class. |
| `learning_algos` | `BaggingTrees` and `BaggingSVC`: bootstrap-aggregation classifiers with tunable parameters (number of trees, depth, split criterion and others), and a margin perceptron. |
| `tuning` | `nested_single`: nested cross-validation (outer and inner folds) over a grid of hyperparameters, returning the inner and outer result tables. |
| `linguistic` | `semantic_vector`: word co-occurrence matrices, PPMI and TF-IDF weighting, cosine similarity and semantic distance, plus text pre-processing (punctuation, stop words, lemmatisation, stemming). `bigram_language_model`: a bigram language model, tokenisation with a frequency threshold, and next-word probabilities. |

`src/num_analysis/polynomial_approximation.py` is the earlier, one-dimensional LSPIA script that `smooth_curve` generalises. It is not part of the package's public interface.

## Example: fitting a curve with LSPIA

![LSPIA fit of a letter outline, first iteration, error 177](src/num_analysis/lspia_0.png)
![LSPIA fit of a letter outline, final iteration, error 0.0017](src/num_analysis/lspia_6.png)

The iterative fit of a letter outline (red: data points, green: B-spline), from the first iteration to the last.

```python
import numpy as np
from num_analysis import smooth_curve

t = np.linspace(0, 2 * np.pi, 200)
noisy_circle = np.c_[np.cos(t), np.sin(t)] + np.random.normal(0, 0.02, (200, 2))

smoothed = smooth_curve(noisy_circle, percentage=0.25)          # direct least squares
smoothed, errors = smooth_curve(noisy_circle, percentage=0.25,  # iterative LSPIA
                                use_lspia=True, return_errors=True)
```

`percentage` is the fraction of the number of points used as B-spline control points: 0.25 gives a very smooth curve, 0.75 is close to interpolation. The first and last points are kept exactly.

## Install

From a clone of this repository:

```
pip install .                    # numerical packages
pip install ".[linguistic]"      # also installs nltk and gensim for the linguistic package
```

The distribution is named `data_st`, but the packages are imported under their own names: `num_analysis`, `learning_algos`, `tuning` and `linguistic`. The `linguistic` examples (`src/linguistic/examples.py`) also need NLTK data and a corpus in the bracketed Stanford Sentiment Treebank format, which is not distributed here.

## Third-party code and licence

The barycentric rational interpolation in `polynomial_interpolant.py` is adapted from [baryrat](https://github.com/c-f-h/baryrat) (BSD 2-Clause); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The rest is released under the MIT licence: see [LICENSE](LICENSE).
