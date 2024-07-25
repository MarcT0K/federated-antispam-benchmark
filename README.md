# Federated spam filtering

## Goal of this repo

This repository provides a minimal framework to test potential improvements to the spam filtering deployed on Pixelfed. In particular, we already use it to benchmark a federated extension of this system. This framework is also appropriate to test spam filtering models other than Naive Bayes, for example.


We also wrote a proposal file to summarize our improvement ideas for Pixelfed: [here](proposal.md)


## Codebase structure

All the source files are written in Python and are in the folder `\src`. For now, we haven't packaged the code, but it would be a natural next step if this benchmark framework draws some attention.

- `datasets.py`: provides extraction procedures for some real-world datasets.
- `models.py`: implements spam filtering models from scratch (currently only Naive Bayes).
- `aggregation.py`: implements aggregation procedures used in Federated Learning.
- `benchmark.py`: implements simple benchmarks

## Installation

To set up a test envrionment, you need to install the packages listed in `requirements.txt` (i.e., `pip3 install -r requirements.txt`) and download the real-world datasets (i.e., `bash download_datasets.sh`).

