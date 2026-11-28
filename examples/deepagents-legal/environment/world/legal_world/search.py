"""A small BM25 over the articles: the world's search, deterministic and offline.

An article is indexed with its act's number, counted twice as a title field would be (so a question that names
"Luật 05/2090/QH90" finds that act's articles), its heading and its text. Words are folded (no accents, no case), so a question typed without a
Vietnamese input method finds what the accented one does.
"""

from __future__ import annotations

import math
from collections import Counter

from legal_world.text import tokens

K1, B = 1.2, 0.75
SNIPPET_CHARS = 600


class Index:
    def __init__(self, corpus):
        self.articles = list(corpus.articles())
        self.docs: list[Counter] = []
        for article in self.articles:
            ref = article.id.split("#")[0]
            self.docs.append(Counter(tokens(f"{ref} {ref} {article.render()}")))
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.mean_length = sum(self.lengths) / len(self.lengths)
        frequency = Counter(token for doc in self.docs for token in doc)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in frequency.items()}

    def search(self, query: str, k: int) -> list[tuple]:
        """The k best (article, score), best first; ties go to the lower id."""
        words = Counter(tokens(query))
        scored = []
        for article, doc, length in zip(self.articles, self.docs, self.lengths, strict=True):
            score = 0.0
            for word in words:
                tf = doc.get(word, 0)
                if tf:
                    norm = tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / self.mean_length))
                    score += self.idf[word] * norm
            if score > 0:
                scored.append((article, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))
        return scored[:k]


def snippet(article) -> str:
    """The article's heading and the start of its text, in one line, cut after SNIPPET_CHARS."""
    flat = " ".join(article.render().split())
    return flat if len(flat) <= SNIPPET_CHARS else flat[:SNIPPET_CHARS].rstrip() + "…"
