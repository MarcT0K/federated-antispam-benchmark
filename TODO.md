# Datasets

- [Done] Add SMS spam dataset
- [Done] Add Enron spam dataset: http://nlp.cs.aueb.gr/software_and_datasets/Enron-Spam/index.html
- [Done] Add multilingual dataset
- [Done] Add Twitter dataset
- [Done] Add MLMA dataset: https://huggingface.co/datasets/nedjmaou/MLMA_hate_speech
  
# Implementation

- [Done] Word stemming
- [Done] Hashing trick
- [Done] Multilingual hashing trick
- [Done] Multinomial NB
- [Done] Refactor and rename handmade models
- [Done] Parallelize
- [Done] Federated model
- [Done] Logging
- [Done] Comment

# Basic benchmark

- [Done] NB on raw words vs. NB + stemming
- [Done] NB + stemming vs. NB + stemming + hashing
- [Done] Generates plots
- NB + stemming + hashing vs. NB + stemming + multilingual hashing
- NB on sliding window
- NB with hashing vs. NB with signed hashing

# Advanced benchmark

- [Done] SMS spam dataset (uniform splitting of the dataset)
- Enron spam dataset (splitting based on mailboxes)
- Multilingual (uniform splitting, different proportions between clients)
- Personalized learning

# Optimized inference

  