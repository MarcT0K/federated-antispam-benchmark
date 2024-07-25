import hashlib
import math
import string
from abc import abstractmethod
from typing import Dict, Optional, List

import nltk

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.stem.snowball import SnowballStemmer
from nltk.corpus import stopwords

from pandarallel import pandarallel


def hash_string(string):
    return hashlib.md5(string.encode()).hexdigest()


def strip_text(text):
    table = str.maketrans(dict.fromkeys(string.punctuation))
    return text.translate(table).lower()


class NaiveBayes:
    """NaiveBayes implementation for **binary classification**

    Reference: https://link.springer.com/chapter/10.1007/978-3-540-30549-1_43
    """

    log_prior: Optional[List[float]] = None
    nb_samples: Optional[List[int]] = None
    log_posterior: Optional[Dict[str, List[float]]] = None
    word_counts: Optional[Dict[str, List[int]]] = None
    log_default_prob: Optional[List[float]] = None

    def __init__(self, lang="english"):
        self.lang = lang
        pandarallel.initialize(progress_bar=False, verbose=1)

    def _update_log_prob(self):
        assert self.word_counts is not None
        assert self.nb_samples is not None

        nb_nnz_features = len(self.word_counts.keys())

        self.log_prior = [0.0, 0.0]

        self.log_prior[0] = math.log(self.nb_samples[0]) - math.log(
            self.nb_samples[0] + self.nb_samples[1]
        )
        self.log_prior[1] = math.log(self.nb_samples[1]) - math.log(
            self.nb_samples[0] + self.nb_samples[1]
        )

        self.log_posterior = {}
        total_words = [0, 0]
        for count_0, count_1 in self.word_counts.values():
            total_words[0] += count_0
            total_words[1] += count_1

        self.log_default_prob = [0.0, 0.0]
        self.log_default_prob[0] = -math.log(total_words[0] + nb_nnz_features)
        self.log_default_prob[1] = -math.log(total_words[1] + nb_nnz_features)

        for word, (count_0, count_1) in self.word_counts.items():
            posterior_0 = math.log(1 + count_0) - math.log(
                total_words[0] + nb_nnz_features
            )

            posterior_1 = math.log(1 + count_1) - math.log(
                total_words[1] + nb_nnz_features
            )
            self.log_posterior[word] = [posterior_0, posterior_1]
            # Remark: we apply a Laplace smoothing on the probabilities to cover unknown words.

    def fit(self, X, y):
        """Trains the Naive Bayes model based on the train data X,y.

        All inputs must be pandas dataframes, and y stores binary values.
        """

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y have different length.")

        self.word_counts = {}
        self.nb_samples = [0, 0]

        vectorized = X.parallel_apply(self._preprocess_text)

        for ind, label in y.items():
            sp_vect = vectorized[ind]

            self.nb_samples[label] += 1

            for word, count in sp_vect.items():
                if label not in [0, 1]:
                    raise ValueError("Invalid label: " + str(label))
                if word not in self.word_counts:
                    self.word_counts[word] = [0, 0]
                self.word_counts[word][label] += count

        self._update_log_prob()

    def set_params(self, nb_samples, word_counts):
        self.nb_samples = nb_samples
        self.word_counts = word_counts
        self._update_log_prob()

    @abstractmethod
    def _preprocess_text(self, message):
        raise NotImplementedError

    @abstractmethod
    def __str__(self) -> str:
        raise NotImplementedError

    def _predict_single(self, message):
        if self.log_posterior is None or self.log_prior is None:
            raise ValueError("Model must be trained first")

        sp_vect = self._preprocess_text(message)

        log_prob_0 = self.log_prior[0]
        log_prob_1 = self.log_prior[1]

        for word, count in sp_vect.items():
            # REMARK: to obtain the exact same results as Scikit Learn,
            # We must include the following line (to ignore words unknown at training time)
            if word in self.log_posterior:
                log_prob_0 += self.log_posterior[word][0] * count
                log_prob_1 += self.log_posterior[word][1] * count

        return int(log_prob_1 > log_prob_0)

    def predict(self, x):
        """Predict"""
        return x.parallel_apply(self._predict_single)


class NaiveBayesRaw(NaiveBayes):
    def _preprocess_text(self, message):
        message = strip_text(message)
        sp_vect = {}
        words = message.split()
        for word in words:
            if word not in stopwords.words(self.lang):
                # Remark: we do not remove punctuation
                sp_vect[word] = sp_vect.get(word, 0) + 1

        return sp_vect

    def __str__(self) -> str:
        return "Vanilla Naive Bayes"


class NaiveBayesWithStemming(NaiveBayes):
    """Naive Bayes coupled with a word stemmer to avoid redundancies."""

    def __init__(self, lang):
        super().__init__(lang)
        self.stemmer = SnowballStemmer(lang)

    def _preprocess_text(self, message):
        message = strip_text(message)
        sp_vect = {}
        words = message.split()
        for word in words:
            if word not in stopwords.words(self.lang):
                stemmed_word = self.stemmer.stem(word)
                sp_vect[stemmed_word] = sp_vect.get(stemmed_word, 0) + 1

        return sp_vect

    def __str__(self) -> str:
        return "Naive Bayes with word stemming"


class NaiveBayesWithHashing(NaiveBayesWithStemming):
    """Naive Bayes model coupled with a "hashing trick".

    Reference: https://www.cs.cornell.edu/~kilian/papers/ceas2009-paper-11.pdf
    """

    def _preprocess_text(self, message):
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

    def __str__(self) -> str:
        return "Naive Bayes with word stemming and hashing"


class MultilingualNaiveBayes(NaiveBayes):
    """Extends the Naive Bayes with "hashing" trick to personalize the model based on the content language.

    When introduced, the hashing trick could enable "model personalization" based on the moderator ID. We can extend it trivially to language personalization.

    Reference: https://www.cs.cornell.edu/~kilian/papers/ceas2009-paper-11.pdf
    """

    def __init__(self, langs):
        if not isinstance(langs, list):
            raise TypeError

        super().__init__()
        self.stemmers = {lang: SnowballStemmer(lang) for lang in langs}

    def _preprocess_text(self, message):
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

    def __str__(self) -> str:
        return "Naive Bayes with multilingual support based on stemming and hashing"
