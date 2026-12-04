"""In-memory BM25 retrieval using term postings, not full-corpus scans."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from math import log1p

from cs329z_hw1.tokenizer import tokenize


K1 = 1.5
B = 0.75


@dataclass
class BM25Index:
    postings: dict[str, list[tuple[int, int]]]
    doc_lengths: list[int]
    avgdl: float
    n_docs: int
    idf: dict[str, float]


def build_index(docs: list[str]) -> BM25Index:
    """Index list positions as document IDs, including empty documents."""
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_lengths = []
    for doc_id, doc in enumerate(docs):
        tokens = tokenize(doc)
        doc_lengths.append(len(tokens))
        for term, frequency in Counter(tokens).items():
            postings[term].append((doc_id, frequency))

    n_docs = len(docs)
    avgdl = sum(doc_lengths) / n_docs if n_docs else 0.0
    idf = {
        term: log1p((n_docs - len(entries) + 0.5) / (len(entries) + 0.5))
        for term, entries in postings.items()
    }
    return BM25Index(dict(postings), doc_lengths, avgdl, n_docs, idf)


def search(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    """Score only matching documents; break score ties by lower document ID."""
    if k <= 0 or not index.avgdl:
        return []

    scores: dict[int, float] = defaultdict(float)
    # Preserve query order for reproducible sums while counting each term once.
    for term in dict.fromkeys(tokenize(query)):
        entries = index.postings.get(term)
        if not entries:
            continue
        weight = index.idf[term] * (K1 + 1)
        for doc_id, frequency in entries:
            normalization = K1 * (1 - B + B * index.doc_lengths[doc_id] / index.avgdl)
            scores[doc_id] += weight * frequency / (frequency + normalization)

    return nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
