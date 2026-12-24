"""
Keyword retrieval (BM25) and rank fusion, with no extra dependencies.

WHY KEYWORD SEARCH IN ADDITION TO EMBEDDINGS:
Dense embeddings capture meaning but blur exact tokens. Contracts and filings are full of exact
tokens that matter: "$2,400.00", "Clause 9", "60.4%", defined terms. BM25 ranks by exact term
overlap, weighted so rare terms count more and long passages are not favoured, so it is strong
precisely where embeddings are weakest. Combining the two (hybrid search) is the standard remedy.
Reciprocal rank fusion merges the two rankings without having to calibrate their very different
score scales.
"""

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have how if in into is it its of on or that the their "
    "there these this to was were what when where which who whom why will with within would your you i "
    "does do did can may shall not no per".split()
)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d)")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_WHOLE_AMOUNT = re.compile(r"(\d+)\.0+")


def tokenize(text: str) -> List[str]:
    """
    Lowercase word tokens. Numbers keep their decimals and lose thousands separators
    ("6.75%" -> "6.75", "2,400.00" -> "2400.00"). A whole amount written with zero decimals also
    yields its plain form ("2400"), so a question that says "$2,400" still finds "$2,400.00".
    """
    text = _THOUSANDS.sub("", (text or "").lower())
    tokens: List[str] = []
    for token in _TOKEN.findall(text):
        if token in _STOPWORDS:
            continue
        tokens.append(token)
        whole = _WHOLE_AMOUNT.fullmatch(token)
        if whole:
            tokens.append(whole.group(1))
    return tokens


class BM25Index:
    """Okapi BM25 over a fixed list of passages."""

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._tf: List[Counter] = [Counter(tokenize(d)) for d in documents]
        self._lengths = np.array([sum(tf.values()) for tf in self._tf], dtype="float64")
        self._avg_len = float(self._lengths.mean()) if len(self._lengths) else 0.0
        document_frequency: Counter = Counter()
        for tf in self._tf:
            document_frequency.update(tf.keys())
        n = len(self._tf)
        # "plus one" form of inverse document frequency: never negative, even for very common terms.
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (n - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()
        }

    def __len__(self) -> int:
        return len(self._tf)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every passage for the query (zeros where no query term appears)."""
        out = np.zeros(len(self._tf), dtype="float64")
        if not len(self._tf) or self._avg_len == 0:
            return out
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self._lengths[i] / self._avg_len)
                    out[i] += idf * f * (self.k1 + 1) / norm
        return out

    def top(self, query: str, k: int) -> List[Tuple[int, float]]:
        """(passage index, score) for the best k passages that match at least one query term."""
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


def reciprocal_rank_fusion(rankings: Iterable[Sequence[int]], k: int = 60) -> List[Tuple[int, float]]:
    """
    Merge several ranked lists of ids. An id's fused score is the sum of 1 / (k + rank) over the
    lists it appears in, so items ranked well by several lists rise to the top. k=60 is the value
    from the original paper and rarely needs tuning. Ties keep the order of first appearance.
    """
    fused: Dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda pair: -pair[1])
