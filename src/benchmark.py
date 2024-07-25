# pylint: disable=W1203,C0116

import logging
import os

import pandas as pd
import matplotlib.pyplot as plt

from models import NaiveBayesWithStemming, NaiveBayesRaw, NaiveBayesWithHashing
from datasets import (
    extract_sms_spam,
    extract_enron_spam,
    extract_twitter_spam,
)
from aggregation import simple_aggregation

extraction_dict = {
    "SMS": extract_sms_spam,
    "Enron": extract_enron_spam,
    "Twitter": extract_twitter_spam,
}

logger = logging.getLogger("Benchmark")


def setup_logger():
    s_handler = logging.StreamHandler()
    logger.addHandler(s_handler)
    logger.setLevel(logging.DEBUG)


def basic_centralized_benchmark(dataset_name="SMS"):
    """Compares the variants of the Naive Bayes model based on various spam datasets.

    The goal is to identify the most accurate Naive Bayes variant.
    This benchmark tests the models in a "centralized" setup (i.e., no Federated Learning).
    """
    logger.info(f"Centralized benchmark on {dataset_name}")
    if dataset_name not in extraction_dict:
        raise ValueError("Invalid dataset choice")
    data = extraction_dict[dataset_name]()
    data = data.sample(frac=1, random_state=1337)

    n_train = int(0.7 * data.shape[0])

    res = {}

    for model in [NaiveBayesRaw, NaiveBayesWithStemming, NaiveBayesWithHashing]:
        nb = model("english")
        nb.fit(data["Message"][:n_train], data["Label"][:n_train])

        pred = nb.predict(data["Message"][n_train:])
        good_pred = pred == data["Label"][n_train:]

        acc = good_pred.mean() * 100

        logger.info(f"Accuracy [{nb}] (%): {acc}")
        res[str(nb)] = acc
    logger.info("")

    return res


def basic_federated_benchmark(dataset_name="SMS", n_models=50):
    """Benchmark the accuracy gain provided by Federated Learning.

    For non-federated setup, we train 50 models on smaller datasets and compare the average accuracy to a "federated" model collaboratively trained using these 50 "local" models.

    All models use the same Naive Bayes variant: Naive Bayes with stemming.
    """
    logger.info(
        f"Federated benchmark on {dataset_name} (i.e., Naive Bayes with stemming)"
    )
    if dataset_name not in extraction_dict:
        raise ValueError("Invalid dataset choice")
    data = extraction_dict[dataset_name]()
    data = data.sample(frac=1, random_state=1337)

    n_train_tot = int(0.8 * data.shape[0])
    test_data = data[n_train_tot:]
    n_train = n_train_tot // (n_models)

    models = []

    avg_local_acc = 0.0
    for i in range(n_models):
        nb = NaiveBayesWithStemming("english")
        train_data = data[n_train * i : n_train * (i + 1)]
        nb.fit(train_data["Message"], train_data["Label"])

        pred = nb.predict(test_data["Message"])
        good_pred = pred == test_data["Label"]

        acc_local = good_pred.mean() * 100
        avg_local_acc += acc_local
        logger.info(f"Accuracy [Local model {i}] (%): {acc_local}")
        models.append(nb)
    avg_local_acc /= n_models

    global_nb = simple_aggregation(*models)
    pred = global_nb.predict(test_data["Message"])
    good_pred = pred == test_data["Label"]
    global_acc = good_pred.mean() * 100
    logger.info(f"Accuracy [Global model] (%): {global_acc}\n")
    return {
        "Dataset": dataset_name,
        "Non-federated": avg_local_acc,
        "Federated": global_acc,
    }


def plot_federated_results(list_res, fig_dir="../figures", filename="fed_acc_gain.png"):
    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.labelsize": 20,
            "axes.grid": True,
            "grid.linestyle": "dashed",
            "grid.alpha": 0.7,
        }
    )

    df = pd.DataFrame(list_res)
    ax = df.plot(
        x="Dataset",
        y=["Non-federated", "Federated"],
        kind="bar",
        rot=0,
    )
    ax.set(ylabel=r"Accuracy (%)")
    ax.set_ylim(bottom=60, top=100)

    if not os.path.exists(fig_dir):
        os.makedirs(fig_dir)

    plt.tight_layout()
    plt.savefig(fig_dir + "/" + filename)


if __name__ == "__main__":
    setup_logger()
    fed_res = []
    for dataset in extraction_dict:
        basic_centralized_benchmark(dataset)

        fed_res.append(basic_federated_benchmark(dataset))
    plot_federated_results(fed_res)
