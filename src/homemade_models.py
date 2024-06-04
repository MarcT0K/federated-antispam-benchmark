# TODO: DEBUG THESE MODELS

import hashlib
import math
import string
from abc import abstractmethod
from typing import Dict, Optional, List

import nltk

nltk.download("stopwords")
nltk.download("punkt")
from nltk.stem.snowball import SnowballStemmer
from nltk.corpus import stopwords

from datasets import extract_sms_spam


def hash_string(string):
    return hashlib.md5(string.encode()).hexdigest()


def strip_text(text):
    table = str.maketrans(dict.fromkeys(string.punctuation))
    return text.translate(table).lower()


class NaiveBayes:
    # Reference: https://link.springer.com/chapter/10.1007/978-3-540-30549-1_43

    log_prior_0: float = 0.0
    nb_samples_0: int = 0
    log_posterior_0: Optional[Dict[str, float]] = None
    word_counts_0: Optional[Dict[str, int]] = None
    log_default_prob_0: float = 0.0

    log_prior_1: float = 0.0
    nb_samples_1: int = 0
    log_posterior_1: Optional[Dict[str, float]] = None
    word_counts_1: Optional[Dict[str, int]] = None
    log_default_prob_1: float = 0.0

    nb_nnz_features: int = 0  # Number non-zero features in total

    def __init__(self, lang="english"):
        self.lang = lang

    def _update_log_prob(self):
        assert self.word_counts_0 is not None and self.word_counts_1 is not None
        assert self.nb_samples_0 and self.nb_samples_1

        self.nb_nnz_features = len(
            set(self.word_counts_0.keys()).union(self.word_counts_1.keys())
        )

        self.log_prior_0 = math.log(self.nb_samples_0) - math.log(
            self.nb_samples_0 + self.nb_samples_1
        )
        self.log_prior_1 = math.log(self.nb_samples_1) - math.log(
            self.nb_samples_0 + self.nb_samples_1
        )

        self.log_posterior_0 = {}
        total_words_0 = sum(self.word_counts_0.values())
        for word, count in self.word_counts_0.items():
            self.log_posterior_0[word] = math.log(1 + count) - math.log(
                total_words_0 + self.nb_nnz_features
            )
            # Remark: we apply a Laplace smoothing on the probabilities to cover unknown words.
        self.log_default_prob_0 = -math.log(total_words_0 + self.nb_nnz_features)

        self.log_posterior_1 = {}
        total_words_1 = sum(self.word_counts_1.values())
        for word, count in self.word_counts_1.items():
            self.log_posterior_1[word] = math.log(1 + count) - math.log(
                total_words_1 + self.nb_nnz_features
            )
            # Remark: we apply a Laplace smoothing on the probabilities to cover unknown words.
        self.log_default_prob_1 = -math.log(total_words_1 + self.nb_nnz_features)

    def fit(self, X: List[str], y: List[int]):
        if len(X) != len(y):
            raise ValueError("X and y have different length.")

        self.word_counts_0 = {}
        self.word_counts_1 = {}
        self.nb_samples_1 = 0
        self.nb_samples_0 = 0

        for message, label in zip(X, y):
            sp_vect = self.preprocess(message)
            if label == 1:
                self.nb_samples_1 += 1
                for word, count in sp_vect.items():
                    self.word_counts_1[word] = (self.word_counts_1.get(word, 0)) + count
            elif label == 0:
                self.nb_samples_0 += 1
                for word, count in sp_vect.items():
                    self.word_counts_0[word] = (self.word_counts_0.get(word, 0)) + count
            else:
                raise ValueError("Invalid label: " + str(label))

        self._update_log_prob()

    @abstractmethod
    def preprocess(self, message):
        raise NotImplementedError

    def predict(self, message):
        if self.log_posterior_0 is None or self.log_posterior_1 is None:
            raise ValueError("Model must be trained first")

        sp_vect = self.preprocess(message)

        log_prob_0 = self.log_prior_0
        log_prob_1 = self.log_prior_1

        for word, count in sp_vect.items():
            # REMARK: to obtain the exact same results as Scikit Learn,
            # We must include the following line (to ignore words unknown at training time)
            if word in self.log_posterior_0 or word in self.log_posterior_1:
                log_prob_0 += (
                    self.log_posterior_0.get(word, self.log_default_prob_0) * count
                )
                log_prob_1 += (
                    self.log_posterior_1.get(word, self.log_default_prob_1) * count
                )

        return int(log_prob_1 > log_prob_0)


class NaiveBayesRaw(NaiveBayes):
    def preprocess(self, message):
        message = strip_text(message)
        sp_vect = {}
        words = message.split()
        for word in words:
            if word not in stopwords.words(self.lang):
                # Remark: we do not remove punctuation
                sp_vect[word] = sp_vect.get(word, 0) + 1

        return sp_vect


class NaiveBayesWithStemming(NaiveBayes):
    def __init__(self, lang):
        super().__init__(lang)
        self.stemmer = SnowballStemmer(lang)

    def preprocess(self, message):
        message = strip_text(message)
        sp_vect = {}
        words = message.split()
        for word in words:
            if word not in stopwords.words(self.lang):
                stemmed_word = self.stemmer.stem(word)
                sp_vect[stemmed_word] = sp_vect.get(stemmed_word, 0) + 1

        return sp_vect


class NaiveBayesWithHashing(NaiveBayesWithStemming):
    def preprocess(self, message):
        message = strip_text(message)
        sp_vect = {}
        words = message.split()
        for word in words:
            if word not in stopwords.words(self.lang):
                stemmed_word = self.stemmer.stem(word)
                hashed = hash_string(stemmed_word)
                # Remark: We keep the punctation
                sp_vect[hashed] = sp_vect.get(hashed, 0) + 1

        return sp_vect


class MultilingualNaiveBayes(NaiveBayes):
    def __init__(self, langs):
        if not isinstance(langs, list):
            raise TypeError

        super().__init__()
        self.stemmers = {lang: SnowballStemmer(lang) for lang in langs}

    def preprocess(self, message):
        if len(message) != 2:
            raise ValueError("Invalid message format for multilingual messages")
        content, lang = message

        content = strip_text(content)
        sp_vect = {}
        words = nltk.word_tokenize(content)
        for word in words:
            if word not in stopwords.words(lang):
                stemmed_word = self.stemmers[lang].stem(word)
                hashed = hash_string(stemmed_word)
                # Remark: We keep the punctation
                sp_vect[hashed] = sp_vect.get(hashed, 0) + 1

                hashed_with_lang = hash_string(stemmed_word + lang)
                sp_vect[hashed_with_lang] = sp_vect.get(hashed_with_lang, 0) + 1

        return sp_vect


def basic_benchmark():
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


if __name__ == "__main__":
    basic_benchmark()
