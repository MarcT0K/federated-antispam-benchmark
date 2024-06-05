from homemade_models import NaiveBayesWithStemming, NaiveBayesRaw, NaiveBayesWithHashing
from datasets import (
    extract_sms_spam,
    extract_enron_spam,
    extract_twitter_spam,
)
from aggregation import simple_aggregation

extraction_dict = {
    "enron": extract_enron_spam,
    "sms": extract_sms_spam,
    "twitter": extract_twitter_spam,
}


def basic_centralized_benchmark(dataset="sms spam"):
    print(f"Centralized benchmark on {dataset}")
    if dataset not in extraction_dict:
        raise ValueError("Invalid dataset choice")
    data = extraction_dict[dataset]()
    data = data.sample(frac=1, random_state=1337)

    n_train = int(0.7 * data.shape[0])

    for model in [NaiveBayesRaw, NaiveBayesWithStemming, NaiveBayesWithHashing]:
        nb = model("english")
        nb.fit(data["Message"][:n_train], data["Label"][:n_train])

        pred = nb.predict(data["Message"][n_train:])
        good_pred = pred == data["Label"][n_train:]
        print(f"Accuracy [{model}] (%):", good_pred.mean() * 100)


def basic_federated_benchmark(dataset="sms spam", nb_models=20):
    print(f"Federated benchmark on {dataset}")
    if dataset not in extraction_dict:
        raise ValueError("Invalid dataset choice")
    data = extraction_dict[dataset]()
    data = data.sample(frac=1, random_state=1337)

    n_train_tot = int(0.8 * data.shape[0])
    test_data = data[n_train_tot:]
    n_train = n_train_tot // (nb_models)

    models = []

    for i in range(nb_models):
        nb = NaiveBayesWithStemming("english")
        train_data = data[n_train * i : n_train * (i + 1)]
        nb.fit(train_data["Message"], train_data["Label"])

        pred = nb.predict(test_data["Message"])
        good_pred = pred == test_data["Label"]
        print(f"Accuracy [Local model {i}] (%):", good_pred.mean() * 100)
        models.append(nb)

    global_nb = simple_aggregation(*models)
    pred = global_nb.predict(test_data["Message"])
    good_pred = pred == test_data["Label"]
    print("Accuracy [Global model] (%):", good_pred.mean() * 100)


if __name__ == "__main__":
    for dataset in extraction_dict.keys():
        basic_centralized_benchmark(dataset)
        basic_federated_benchmark(dataset)
