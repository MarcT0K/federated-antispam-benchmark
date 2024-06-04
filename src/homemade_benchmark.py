from homemade_models import NaiveBayesWithStemming, NaiveBayesRaw, NaiveBayesWithHashing
from datasets import extract_sms_spam, extract_enron_spam


def basic_benchmark_on_sms_spam():
    sms = extract_sms_spam()
    n_train = int(0.7 * sms.shape[0])

    for model in [NaiveBayesRaw, NaiveBayesWithStemming, NaiveBayesWithHashing]:
        nb = model("english")
        nb.fit(sms["Message"][:n_train], sms["Label"][:n_train])

        good_pred = 0
        tot = 0
        for i in range(n_train, sms.shape[0]):
            pred = nb.predict(sms["Message"][i])
            good_pred += int(pred == sms["Label"][i])
            tot += 1
        print(f"Accuracy [{model}] (%):", good_pred / tot)

    print("BENCHMARK ON ENRON")
    mails = extract_enron_spam()
    n_train = int(0.7 * mails.shape[0])

    for model in [NaiveBayesRaw, NaiveBayesWithStemming, NaiveBayesWithHashing]:
        nb = model("english")
        nb.fit(mails["Message"][:n_train], mails["Label"][:n_train])

        good_pred = 0
        tot = 0
        for i in range(n_train, mails.shape[0]):
            pred = nb.predict(mails["Message"][i])
            good_pred += int(pred == mails["Label"][i])
            tot += 1
        print(f"Accuracy [{model}] (%):", good_pred / tot)


if __name__ == "__main__":
    basic_benchmark_on_sms_spam()
