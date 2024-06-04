import hashlib
import string
from abc import abstractmethod

import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.stem.snowball import SnowballStemmer
from nltk.corpus import stopwords


def hash_string(text):
    return hashlib.md5(text.encode()).hexdigest()


def strip_text(text):
    table = str.maketrans(dict.fromkeys(string.punctuation))
    return text.translate(table).lower()


class NaiveBayes:
    def __init__(self, lang="english"):
        self.model = MultinomialNB()
        self.vectorizer = CountVectorizer()
        self.lang = lang

    @abstractmethod
    def _preprocess_text(self, text):
        raise NotImplementedError

    def fit(self, X, y):
        messages_preproc = X.apply(self._preprocess_text)
        X_arr = self.vectorizer.fit_transform(messages_preproc)
        self.model.fit(X_arr, y.values)

    def predict(self, x):
        messages_preproc = x.apply(self._preprocess_text)
        x_arr = self.vectorizer.transform(messages_preproc)
        return self.model.predict(x_arr)


class NaiveBayesRaw(NaiveBayes):
    def _preprocess_text(self, text):
        text = strip_text(text)
        words = nltk.word_tokenize(
            text,
            language=self.lang,
        )
        final_text = ""
        for word in words:
            if word not in stopwords.words(self.lang):
                final_text += word + " "
        return final_text


class NaiveBayesWithStemming(NaiveBayes):
    def __init__(self, lang):
        super().__init__(lang)
        self.stemmer = SnowballStemmer(lang)

    def _preprocess_text(self, text):
        text = strip_text(text)
        words = nltk.word_tokenize(text, language=self.lang)
        final_text = ""
        for word in words:
            if word not in stopwords.words(self.lang):
                stemmed_word = self.stemmer.stem(word)
                final_text += stemmed_word + " "
        return final_text


class NaiveBayesWithHashing(NaiveBayesWithStemming):
    def _preprocess_text(self, text):
        text = strip_text(text)
        words = nltk.word_tokenize(text, language=self.lang)
        final_text = ""
        for word in words:
            if word not in stopwords.words(self.lang):
                stemmed_word = self.stemmer.stem(word)
                hashed = hash_string(stemmed_word)
                final_text += hashed + " "
        return final_text


class MultilingualNaiveBayes(NaiveBayes):
    def __init__(self, langs):
        if not isinstance(langs, list):
            raise TypeError

        super().__init__()
        self.stemmers = {lang: SnowballStemmer(lang) for lang in langs}

    def _preprocess_text(self, text):
        text = strip_text(text)
        words = nltk.word_tokenize(text["Message"])
        lang = text["Language"]
        final_text = ""
        for word in words:
            if word not in stopwords.words(lang):
                stemmed_word = self.stemmers[lang].stem(word)
                final_text += (
                    hash_string(stemmed_word)
                    + " "
                    + hash_string(stemmed_word + "||" + lang)
                    + " "
                )
        return final_text
