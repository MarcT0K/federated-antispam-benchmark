from models import NaiveBayes


def simple_aggregation(*models) -> NaiveBayes:
    """Performs a simple aggregation of multiple Naive Bayes model.

    This corresponds to the standard aggregation used in Federated Learning literature.
    """
    all_keys = set()
    nb_samples = [0, 0]
    for model in models:
        if not isinstance(model, NaiveBayes):
            raise ValueError("Invalid model")
        if model.word_counts is None or model.nb_samples is None:
            raise ValueError("Model not trained")

        all_keys = all_keys.union(model.word_counts.keys())
        nb_samples[0] += model.nb_samples[0]
        nb_samples[1] += model.nb_samples[1]

    word_counts = {}
    for word in all_keys:
        word_tuple = [0, 0]
        for model in models:
            if word in model.word_counts:
                word_tuple[0] += model.word_counts[word][0]
                word_tuple[1] += model.word_counts[word][1]
        word_counts[word] = word_tuple

    agg_model: NaiveBayes = type(models[0])(models[0].lang)
    agg_model.set_params(nb_samples, word_counts)
    return agg_model
