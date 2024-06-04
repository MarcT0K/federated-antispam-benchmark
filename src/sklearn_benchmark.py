from sklearn_models import NaiveBayesWithStemming, NaiveBayesRaw, NaiveBayesWithHashing
from datasets import extract_sms_spam


def basic_benchmark_on_sms_spam():
    sms = extract_sms_spam()
    sms = sms.sample(frac=1, random_state=1337)
    n_train = int(0.7 * sms.shape[0])

    for model in [NaiveBayesRaw, NaiveBayesWithStemming, NaiveBayesWithHashing]:
        nb = model("english")
        nb.fit(sms["Message"][:n_train], sms["Label"][:n_train])

        pred = nb.predict(sms["Message"][n_train:])
        good_pred = pred == sms["Label"][n_train:]
        print(f"Accuracy [{model}] (%):", good_pred.mean() * 100)


if __name__ == "__main__":
    basic_benchmark_on_sms_spam()
