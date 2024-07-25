# Federated spam filtering for the Fediverse

This document presents a "Federated" spam filtering system for the Fediverse.

## Starting point

This work builds upon the "Autospam" system deployed on Pixelfed to train spam filters. These spam filters uses historical (yet efficient) AI models: Naive Bayes. Autospam trains its AI model on the training data of the instance. Thus, each instance has a locally trained model.

While this local training already offers interesting results, we believe a federated approach could further improve this system and opens the way to other AI-assisted tasks (e.g., hate speech moderation).

## Federated Learning extension

### Overview
![Federated Learning scheme](figures/federated_learning.png)


### Performance gain
![Benchmark of the Federated spam filtering](figures/fed_acc_gain.png)

## Privacy enhancement

### Hashing

### Secure shuffling

![Federated Learning scheme with shuffling](figures/federated_learning_with_shuffling.png)

### Differential privacy

## Potential features
### Basic features
- Stemming
- Outliar detection

### Advanced features
- Multi-lingual support
- N-grams

## Conclusion and perspectives

- Extension to content moderation in general