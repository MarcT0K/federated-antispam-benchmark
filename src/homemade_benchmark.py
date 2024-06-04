from homemade_models import NaiveBayesWithStemming, NaiveBayesRaw, NaiveBayesWithHashing
from datasets import extract_sms_spam, extract_enron_spam


def basic_benchmark_on_sms_spam():
    print("BENCHMARK ON SMS SPAM")
    sms = extract_sms_spam()
    n_train = int(0.7 * sms.shape[0])

    for model in [NaiveBayesRaw, NaiveBayesWithStemming, NaiveBayesWithHashing]:
        nb = model("english")
        nb.fit(sms["Message"][:n_train], sms["Label"][:n_train])

        pred = nb.predict(sms["Message"][n_train:])
        good_pred = pred == sms["Label"][n_train:]
        print(f"\nAccuracy [{model}] (%):", good_pred.mean() * 100)

    print("BENCHMARK ON ENRON")
    mails = extract_enron_spam()
    n_train = int(0.7 * mails.shape[0])

    for model in [NaiveBayesRaw, NaiveBayesWithStemming, NaiveBayesWithHashing]:
        nb = model("english")
        nb.fit(mails["Message"][:n_train], mails["Label"][:n_train])

        pred = nb.predict(mails["Message"][n_train:])
        good_pred = pred == mails["Label"][n_train:]
        print(f"\nAccuracy [{model}] (%):", good_pred.mean() * 100)


if __name__ == "__main__":
    basic_benchmark_on_sms_spam()
