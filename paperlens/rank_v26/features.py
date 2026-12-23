"""Training and production features. One complete paper at a time, no annotations."""

from __future__ import annotations

import itertools
import re
from math import log1p

import numpy as np
import torch

from paperlens.rank_v2.features import LEXICAL_FEATURES, build_features
from paperlens.ranking.features import BM25, order, words

BASE = (*LEXICAL_FEATURES, "v2b")
EXTRA = (
    "v2b_z",
    "qwen_z",
    "bm25_z",
    "qwen_rr",
    "v2b_rr",
    "bm25_rr",
    "log_length",
    "numeric_fraction",
    "number_request",
    "number_alignment",
    "content_overlap",
    "pair_overlap",
    "named_overlap",
    "relative_position",
    "adjacent_cos",
    "cosine_advantage",
    "v2b_gap",
    "bm25_gap",
    "log_pool",
    "cosine_spread",
    "query_length",
    "quote_overlap",
)
FEATURES = BASE + EXTRA
LEGACY = "46020db14ec1ab541f079778182cb264447d4206f8b515cdb2de0da3f88a1090"

STOP = frozenset(
    [
        "a",
        "an",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "for",
        "from",
        "give",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "many",
        "may",
        "of",
        "on",
        "one",
        "or",
        "our",
        "paper",
        "papers",
        "reported",
        "results",
        "should",
        "show",
        "some",
        "study",
        "such",
        "than",
        "that",
        "the",
        "their",
        "these",
        "they",
        "this",
        "those",
        "to",
        "using",
        "used",
        "use",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "and",
        "authors",
        "method",
        "model",
        "two",
    ]
)
NUMERIC = re.compile(
    r"(?i)\b(?:how many|how much|accuracy|score|value|speed|times?|rate|measurements?|number|percent|size|ratio|percentage|difference|total|data|examples|increase|decrease|relative|absolute|precision|recall|table|improvement|performance|latency)\b|[%\d]|多少|比例|数值|速度|时间|差值|相对|测量|准确率"
)
ENTITY = re.compile(r"\b[A-Za-z0-9][\w.-]*[A-Z0-9][\w.-]*\b")
NUMBER = re.compile(r"\d")


def scaled(values):
    return (values - values.mean()) / max(float(values.std()), 1e-4)


def reciprocal(ids, values):
    ranks = np.empty(len(ids), dtype=np.float32)
    ranks[order(ids, values)] = 1.0 / np.sqrt(np.arange(1, len(ids) + 1))
    return ranks


def fraction(a, b):
    return len(a & b) / max(len(a), 1)


class Paper:
    """Precompute terms and neighborhoods once per set of contiguous passages."""

    def __init__(self, paragraphs, vectors):
        self.paragraphs = paragraphs
        self.ids = [p.id for p in paragraphs]
        self.p = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index = BM25(paragraphs)
        self.terms = [words(p.text) for p in paragraphs]
        self.pairs = [set(itertools.pairwise(row)) for row in self.terms]
        self.case = [" ".join(row) for row in self.terms]
        self.length = [log1p(len(row)) for row in self.terms]
        self.numeric = np.array(
            [
                sum(1 for t in row if NUMBER.search(t)) / max(1, len(row))
                for row in self.terms
            ]
        )

    def matrix(self, query, q, legacy):
        basic = build_features(query, self.paragraphs, q, self.p, bm25=self.index)
        with torch.inference_mode():
            v2 = legacy(
                torch.from_numpy(basic),
                torch.tensor(q, dtype=torch.float32),
                torch.tensor(self.p),
            ).numpy()
        n = len(basic)
        cosine, bm25 = basic.T[:2]
        num = float(bool(NUMERIC.search(query)))
        terms = words(query)
        content = set(terms) - STOP
        entities = set(words(" ".join(ENTITY.findall(query))))
        pairs = set(itertools.pairwise(terms))
        literals = [
            " ".join(words(s)) for s in re.findall(r'["“]([^"”\n]{2,96})["”]', query)
        ]
        tokens = [set(t) for t in self.index.counts]
        overlap = [fraction(content, t) for t in tokens]
        bigrams = [fraction(pairs, t) for t in self.pairs]
        names = [fraction(entities, t) for t in tokens]
        quotes = [
            sum(s in t for s in literals) / max(len(literals), 1) for t in self.case
        ]
        neighbors = basic[:, 8]
        rr = lambda scores: reciprocal(self.ids, scores)
        result = np.column_stack(
            (
                basic[:, :7],
                v2,
                scaled(v2),
                scaled(cosine),
                scaled(bm25),
                rr(cosine),
                rr(v2),
                rr(bm25),
                self.length,
                self.numeric,
                np.full(n, num),
                self.numeric * num,
                overlap,
                bigrams,
                names,
                basic[:, 9],
                neighbors,
                cosine - neighbors,
                v2.max() - v2,
                bm25.max() - bm25,
                np.full(n, log1p(n)),
                np.full(n, cosine.std()),
                np.full(n, log1p(len(terms))),
                quotes,
            )
        ).astype(np.float32)
        if result.shape != (n, len(FEATURES)) or not np.isfinite(result).all():
            raise ValueError("Invalid ranking features")
        return result
