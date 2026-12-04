"""Label-free scalar features shared by offline evaluation and the workbench."""

from math import log

import numpy as np

from paperlens.ranking.features import BM25, dot_rows, minmax, order, words


LEXICAL_FEATURES = (
    "qwen_cosine",
    "bm25_minmax",
    "query_term_coverage",
    "query_paragraph_jaccard",
    "qwen_relative_rank",
    "qwen_gap_to_best",
    "query_idf_coverage",
)
STRUCTURE_FEATURES = (
    "section_title_cosine",
    "same_section_neighbor_cosine_mean",
    "relative_paragraph_position",
)
FEATURE_NAMES = LEXICAL_FEATURES + STRUCTURE_FEATURES


def _lexical_scalars(query, bm25):
    terms = set(words(query))
    n = len(bm25.counts)
    if not terms:
        return np.zeros((n, 3), dtype=np.float32)
    # Sort for stable floating-point summation across PYTHONHASHSEED values.
    idf = {
        term: log(1.0 + (n - bm25.document_frequency[term] + 0.5) /
                  (bm25.document_frequency[term] + 0.5))
        for term in sorted(terms)
    }
    maximum = sum(idf.values())
    result = np.empty((n, 3), dtype=np.float32)
    for i, counts in enumerate(bm25.counts):
        matched = sorted(terms.intersection(counts))
        size = len(matched)
        result[i] = (
            size / len(terms),
            size / (len(terms) + len(counts) - size),
            sum(idf[term] for term in matched) / maximum,
        )
    return result


def _assemble(query, paragraphs, cosine, normalized_bm25, heading_scores, neighbor_scores, positions, bm25):
    ids = [p.id for p in paragraphs]
    ranking = order(ids, cosine)
    ranks = np.empty(len(ids), dtype=np.float32)
    ranks[ranking] = np.arange(len(ids), dtype=np.float32) / max(len(ids) - 1, 1)
    coverage, overlaps, idf_coverage = _lexical_scalars(query, bm25).T
    return np.column_stack((
        cosine, normalized_bm25, coverage, overlaps, ranks,
        cosine.max() - cosine, idf_coverage,
        heading_scores, neighbor_scores, positions,
    )).astype(np.float32, copy=False)


def from_v1_features(query, paragraphs, v1_features, *, bm25=None):
    """Add V2 features to an already computed V1 matrix for the same candidates."""
    if len(paragraphs) == 0 or np.shape(v1_features) != (len(paragraphs), 6):
        raise ValueError("V1 features must provide six columns per candidate")
    bm25 = bm25 if bm25 is not None else BM25(paragraphs)
    v1 = np.asarray(v1_features, dtype=np.float32)
    return _assemble(query, paragraphs, v1[:, 0], v1[:, 1], v1[:, 2], v1[:, 5], v1[:, 3], bm25)


def build_features(query, paragraphs, query_vector, paragraph_vectors, *, heading_vectors=None, bm25=None):
    """Construct feature rows in PDF/document order from fixed Qwen embeddings."""
    if not len(paragraphs):
        raise ValueError("At least one paragraph is required")
    if len({paragraph.id for paragraph in paragraphs}) != len(paragraphs):
        raise ValueError("Candidate paragraph IDs must be unique")
    if np.ndim(paragraph_vectors) != 2 or len(paragraph_vectors) != len(paragraphs):
        raise ValueError("Paragraph vectors must be aligned one-to-one with paragraph IDs")
    query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    bm25 = bm25 if bm25 is not None else BM25(paragraphs)
    cosine = dot_rows(paragraph_vectors, query_vector)
    headings = np.zeros_like(cosine)
    if heading_vectors is not None:
        if np.shape(heading_vectors) != np.shape(paragraph_vectors):
            raise ValueError("Heading vectors must be aligned one-to-one with paragraph IDs")
        headings = dot_rows(heading_vectors, query_vector)
        headings[[not paragraph.heading for paragraph in paragraphs]] = 0.0
    same_section = np.array([
        left.section_id == right.section_id
        for left, right in zip(paragraphs, paragraphs[1:])
    ], dtype=bool)
    neighbor_total = np.zeros_like(cosine)
    neighbor_count = np.zeros_like(cosine)
    neighbor_total[1:] += cosine[:-1] * same_section
    neighbor_total[:-1] += cosine[1:] * same_section
    neighbor_count[1:] += same_section
    neighbor_count[:-1] += same_section
    neighbors = neighbor_total / np.maximum(neighbor_count, 1)
    positions = np.arange(len(paragraphs), dtype=np.float32) / max(len(paragraphs) - 1, 1)
    return _assemble(query, paragraphs, cosine, minmax(bm25.score(query)), headings, neighbors, positions, bm25)
