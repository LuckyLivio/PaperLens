"""Features shared by experiments and the local workbench."""

from collections import Counter
from dataclasses import dataclass
from math import log
import re
import unicodedata

import numpy as np


FEATURE_NAMES = (
    "query_paragraph_cosine",
    "bm25_minmax",
    "query_section_title_cosine",
    "relative_paragraph_position",
    "train_standardized_log1p_token_count",
    "same_section_neighbor_cosine_mean",
)
TOKEN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class Paragraph:
    id: str
    text: str
    section_path: tuple[str, ...]
    section_id: str

    @property
    def heading(self):
        return " > ".join(part for part in self.section_path if part.strip())


def words(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def minmax(values):
    low, high = values.min(), values.max()
    if high == low:
        return np.zeros_like(values)
    return (values - low) / (high - low)


class BM25:
    def __init__(self, paragraphs):
        tokens = [words(p.text) for p in paragraphs]
        self.counts = [Counter(row) for row in tokens]
        self.document_frequency = Counter(word for count in self.counts for word in count)
        lengths = np.asarray([len(row) for row in tokens], dtype=np.float32)
        average = max(float(lengths.mean()), 1e-12)
        self.length_factor = 1.5 * (0.25 + 0.75 * lengths / average)

    def score(self, query):
        scores = np.zeros(len(self.counts), dtype=np.float32)
        for word in sorted(set(words(query))):
            df = self.document_frequency[word]
            if df:
                idf = log(1.0 + (len(self.counts) - df + 0.5) / (df + 0.5))
                tf = np.asarray([count[word] for count in self.counts], dtype=np.float32)
                scores += idf * tf * 2.5 / (tf + self.length_factor)
        return scores


def length_statistics(paragraphs):
    lengths = np.log1p([len(words(p.text)) for p in paragraphs])
    if not len(lengths):
        raise ValueError("No training paragraphs for feature normalization")
    return {"mean": float(lengths.mean()), "std": float(lengths.std()) or 1.0}


def dot_rows(matrix, query):
    result = matrix @ query.T
    if hasattr(result, "toarray"):
        result = result.toarray()
    return np.asarray(result, dtype=np.float32).reshape(-1)


class DocumentFeatures:
    def __init__(self, paragraphs, encoder, length_stats):
        self.paragraphs = tuple(paragraphs)
        if not self.paragraphs or len({p.id for p in self.paragraphs}) != len(self.paragraphs):
            raise ValueError("Candidate IDs must be unique and nonempty")
        self.bm25 = BM25(self.paragraphs)
        self.encoder = encoder
        self.paragraph_vectors = encoder.encode([p.text for p in self.paragraphs])
        self.heading_rows = [i for i, p in enumerate(self.paragraphs) if p.heading]
        self.heading_vectors = encoder.encode([self.paragraphs[i].heading for i in self.heading_rows])
        self.position = np.arange(len(self.paragraphs), dtype=np.float32) / max(len(self.paragraphs) - 1, 1)
        lengths = np.log1p([len(words(p.text)) for p in self.paragraphs])
        self.lengths = (lengths - length_stats["mean"]) / length_stats["std"]
        self.same_as_previous = np.array([
            left.section_id == right.section_id
            for left, right in zip(self.paragraphs, self.paragraphs[1:])
        ], dtype=bool)

    def for_query(self, query):
        query_vector = self.encoder.encode([query], query=True)
        cosine = dot_rows(self.paragraph_vectors, query_vector)
        bm25 = minmax(self.bm25.score(query))
        headings = np.zeros(len(cosine), dtype=np.float32)
        if self.heading_rows:
            headings[self.heading_rows] = dot_rows(self.heading_vectors, query_vector)
        neighbor_total = np.zeros_like(cosine)
        neighbor_count = np.zeros_like(cosine)
        neighbor_total[1:] += cosine[:-1] * self.same_as_previous
        neighbor_total[:-1] += cosine[1:] * self.same_as_previous
        neighbor_count[1:] += self.same_as_previous
        neighbor_count[:-1] += self.same_as_previous
        neighbor = neighbor_total / np.maximum(neighbor_count, 1)
        return np.column_stack((cosine, bm25, headings, self.position, self.lengths, neighbor)).astype(np.float32)


def order(paragraph_ids, scores):
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), paragraph_ids[i]))
