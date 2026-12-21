"""BM25 Okapi с поправкой для слов, встречающихся более чем в половине статей."""

from collections import Counter
from math import log

import numpy as np


class BM25Okapi:
    def __init__(self, corpus, k1=1.5, b=0.75, epsilon=0.25):
        documents = [Counter(tokens) for tokens in corpus]
        self.corpus_size = len(documents)
        self.k1 = k1
        lengths = np.array([sum(doc.values()) for doc in documents])
        if not lengths.sum():
            raise ValueError("Нет текста для индексации.")
        self.norm = k1 * (1 - b + b * lengths / lengths.mean())
        df = Counter(word for doc in documents for word in doc)
        weights = {
            word: log(self.corpus_size - n + 0.5) - log(n + 0.5)
            for word, n in df.items()
        }
        floor = epsilon * sum(weights.values()) / len(weights)
        self.index = {}
        for word, weight in weights.items():
            freq = np.array([doc[word] for doc in documents])
            idf = floor if weight < 0 else weight
            self.index[word] = idf * (freq * (k1 + 1) / (freq + self.norm))

    def get_scores(self, tokens):
        """Суммирует вклад слов запроса для каждой статьи."""
        scores = np.zeros(self.corpus_size)
        for word in tokens:
            if word in self.index:
                scores += self.index[word]
        return scores
