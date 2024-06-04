# Federated spam filtering

## Goal of this repo

This repository aims to benchmark simple improvements of the spam filtering deployed on PixelFed.

We implemented the Naive Bayes model from scratch in `homemade_benchmark.py`.

The file `homemade_benchmark.py` is the main benchmark script. The file `sklearn_benchmark.py`  performs a simple benchmark using the Scikit Learn models. This second script is useful to confirm that our homemade implementation behaves like the more general Scikit Learn implementation.

## Potential improvements identified

We identified the following potential improvements:

- [Feature engineering] Word stemming to reduce redundancy in the vocabulary.
- [Feature engineering] Word hashing to reduce the model dimensions.
- [Feature engineering] N-grams: instead of tokenizing the words individually, we create groups of n adjacent words.
- [New functionality] Outliar detection (i.e., notify moderators to manually tag messages with unknown words) => Improve the training set in a targeted manner.
- [Enhanced training] Federated learning (with varying privacy settings: None, Hashing, Secure aggregation, Differentially private)

