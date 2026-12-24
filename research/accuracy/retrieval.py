"""Full-paper retrieval with independent lexical, learned and cross-encoder scores."""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from paperlens.rank_v26.features import LEGACY, Paper
from paperlens.rank_v26.model import load_heads, predict
from paperlens.ranking.features import BM25, Paragraph
from paperlens.ranking.runtime import create_encoder
from research import ranking, slots

from .runtime import clean

TABLE_REF = re.compile(
    r"(?i)(?:\btab(?:le)?s?\.?|表)\s*([a-z]?(?:\d+(?:\.\d+)?|[ivx]+\b))"
)
MEASURE = re.compile(
    r"(?i)\b(?:tables?|entries|runtimes?|runtime|how (?:many|much|fast)|ratio|factor|values?|percent(?:age)?|difference|changes?|digits?|decimals?|speedup|compute|calculate|measured|columns?|scores?|figures?|costs?|number)\b|%|×|表|比值|多少|变化|提升|计算|相差|百分点|百分之"
)
TOKEN = re.compile(r"[a-z]+(?:\d+[a-z]*)?|\d+(?:\.\d+)?%?", re.IGNORECASE)
IGNORE = frozenset(
    [
        "the",
        "and",
        "that",
        "which",
        "this",
        "how",
        "what",
        "was",
        "were",
        "using",
        "use",
        "paper",
        "study",
        "their",
        "with",
        "from",
        "are",
        "also",
        "can",
        "into",
        "each",
        "does",
        "for",
        "all",
        "under",
        "its",
        "same",
        "much",
        "give",
        "different",
        "both",
        "would",
        "about",
        "and",
        "any",
        "not",
        "may",
        "has",
        "these",
        "whether",
        "model",
        "method",
        "approach",
        "table",
        "show",
        "please",
        "data",
        "result",
        "reported",
    ]
)
VIEWS = (
    "bm25",
    "dense",
    "v2b",
    "rank26",
    "rrf",
    "lexical",
    "hybrid",
    "cross",
    "reranked",
)


def lexical(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return [
        x
        for x in TOKEN.findall(text)
        if x not in IGNORE and (len(x) > 1 or x.isdigit())
    ]


def primary(topic):
    return {
        "query": topic,
        "facets": [],
        "quantitative": bool(MEASURE.search(topic)),
        "sources": [],
    }


def ranked(scores, indices=None):
    return sorted(
        range(len(scores)) if indices is None else indices,
        key=lambda i: (-float(scores[i]), i),
    )


def weights(scores, offset=12):
    result = np.empty(len(scores), dtype=np.float64)
    result[ranked(scores)] = offset / (offset + np.arange(len(scores)))
    return result


def split_fields(topic):
    parts = re.split(
        r"(?<=[?!。？！;；])\s*|(?<=\.)\s+(?=[A-Z])|\s+(?=(?:and |but )?(?:how|which|what|why|whether|when)\b)",
        topic,
    )
    unique = []
    for t in parts:
        t = t.strip()
        if 14 <= len(t) < len(topic) and t not in unique:
            unique.append(t)
    return unique[:4]


def scores_lexical(query, index, meta, tables):
    tokens = lexical(query)
    terms = set(tokens)
    pairs = set(itertools.pairwise(tokens))
    out = np.zeros(len(meta))
    base = index.score(" ".join(tokens))
    scale = float(base.max())
    if scale > 0:
        out = base / scale
    refs = set(TABLE_REF.findall(query.casefold()))
    for i, (words, adj) in enumerate(meta):
        hit = len(terms & words) / max(1, len(terms))
        bi = len(pairs & adj) / max(1, len(pairs))
        out[i] += hit + 0.65 * bi
        if (table := tables.get(i)) is not None:
            if refs and table in refs:
                out[i] += 0.48
            if not MEASURE.search(query):
                out[i] *= 0.6
    return out


def encoder():
    stable = ranking.stable
    if stable.encoder is None:
        stable.encoder = create_encoder(
            stable._metadata(), stable.model_dir, ranking.EMBED
        )
        stable.encoder.batch_size = 12
    return stable.encoder


def legacy_head():
    selected = ranking.model.selection(ranking.stable.model_info())
    if not selected or selected["sha256"] != LEGACY:
        raise ValueError("The selected PaperRank V2-B is unavailable")
    return ranking.model.load_model(selected)


def balanced(order, rows, k, minimum=1, include=()):
    """Give each requested paper an opportunity, preserving the global order within the chosen set."""
    order = list(order)
    counts = defaultdict(int)
    chosen = set(include)
    for i in chosen:
        counts[rows[i]["paper_id"]] += 1
    for _ in range(minimum):
        for i in order:
            if len(chosen) >= k:
                break
            pid = rows[i]["paper_id"]
            if counts[pid] <= _ and i not in chosen:
                chosen.add(i)
                counts[pid] += 1
    for i in order:
        if len(chosen) >= k:
            break
        chosen.add(i)
    return [i for i in order if i in chosen][:k]


@dataclass
class Ranking:
    rows: list
    orders: dict
    scores: dict
    queries: list
    provenance: dict

    def choose(self, view="reranked", limit=32, per_paper=3):
        order = self.orders[view]
        return [
            self.rows[i] | {"score": float(self.scores[view][i])}
            for i in balanced(order, self.rows, limit, per_paper)
        ]

    def trace(self, limit=80):
        return {
            "versions": self.provenance,
            "queries": self.queries,
            "candidates": len(self.rows),
            "orders": {
                name: [self.rows[i]["id"] for i in order[:limit]]
                for name, order in self.orders.items()
            },
        }


class Index:
    """Embedding computation is shared across the base query and targeted requests."""

    def __init__(self, papers, by_paper, variant="full"):
        self.papers = {p["id"]: p["title"] for p in papers}
        self.groups = {}
        self.rows = []
        self.variant = variant
        self.docs = {}
        self.tables = {}
        self.meta = []
        self.legacy = legacy_head()
        self.heads = load_heads(variant) if variant != "v2b" else ()
        self.model = encoder()
        for pid in self.papers:
            group = by_paper[pid]
            if not group:
                continue
            start = len(self.rows)
            for row in group:
                if row["paper_id"] != pid:
                    raise ValueError("Document identity mismatch")
                tokens = lexical(row["text"])
                self.meta.append((set(tokens), set(itertools.pairwise(tokens))))
                if row["kind"] == "table":
                    self.tables[len(self.rows)] = str(
                        row.get("table_number", "")
                    ).casefold()
                self.rows.append(row)
            self.groups[pid] = np.arange(start, len(self.rows))
            paragraphs = [
                Paragraph(e["id"], e["text"], (), str(e.get("page", 0))) for e in group
            ]
            self.docs[pid] = Paper(
                paragraphs, self.model.encode([p.text for p in paragraphs])
            )
        if not len(self.rows):
            raise ValueError("No usable evidence")
        self.lex = BM25(
            [
                Paragraph(e["id"], " ".join(lexical(e["text"])), (), "")
                for e in self.rows
            ]
        )
        self.standard = BM25([Paragraph(e["id"], e["text"], (), "") for e in self.rows])

    def features(self, query, vector):
        features = np.empty((len(self.rows), 3), np.float32)
        for pid, doc in self.docs.items():
            spans = self.groups[pid]
            matrix = doc.matrix(query, vector, self.legacy)
            features[spans, 0] = matrix[:, 0]
            features[spans, 1] = matrix[:, 7]
            features[spans, 2] = (
                predict(matrix, self.heads) if self.heads else matrix[:, 7]
            )
        return features.T

    def search(
        self, plan, *, cross=True, limit=54, ranker="rank26", semantic=True, cover=False
    ):
        query = plan["query"]
        queries = [query]
        scopes = [list(self.groups)]
        dimensions = []
        for item in plan.get("facets", [])[:8]:
            if item.get("query") and (cover or item["query"] not in queries):
                if (
                    plan.get("focus40")
                    and item.get("papers")
                    and not any(pid in self.groups for pid in item["papers"])
                ):
                    continue
                dimensions.append(item["id"] if cover else "")
                queries.append(item["query"])
                scopes.append(
                    [pid for pid in item.get("papers", []) if pid in self.groups]
                    or list(self.groups)
                )
        encoded = self.model.encode(queries, query=True)
        signals = {}
        mix = np.zeros(len(self.rows))
        seed = np.zeros(len(self.rows))
        checks = []
        scoped = []
        for j, (part, vector, scope) in enumerate(
            zip(queries, encoded, scopes, strict=True)
        ):
            dense, v2, trained = self.features(part, vector)
            bm25 = self.standard.score(part)
            lex = scores_lexical(part, self.lex, self.meta, self.tables)
            if not j:
                signals.update(
                    bm25=bm25,
                    dense=dense,
                    v2b=v2,
                    rank26=trained,
                    lexical=lex,
                    rrf=weights(dense, 60) + weights(bm25, 60),
                )
            learned = (
                trained if ranker == "rank26" else v2 if ranker == "v2b" else dense
            )
            blend = (
                (
                    0.48 * weights(learned)
                    + 0.15 * weights(dense)
                    + 0.23 * weights(lex)
                    + 0.14 * weights(bm25)
                )
                if semantic
                else weights(lex)
            )
            allowed = np.concatenate([self.groups[pid] for pid in scope])
            if j:
                local = np.zeros_like(blend)
                local[allowed] = blend[allowed]
                mix = np.maximum(mix, local)
                k = min(8, max(2, limit // len(queries)))
                best = ranked(local, allowed)
                if cover:
                    # Preserve an exact phrase or sparse header even when dense scores are weak.
                    exact = ranked(lex, allowed)
                    best = list(
                        dict.fromkeys(
                            best[:k] + [i for i in exact[:3] if lex[i] > 0] + best
                        )
                    )
                    scoped.append(best[: max(k + 3, 12)])
                checks.append((part, best[: k + 3 if cover else k]))
            else:
                seed = blend
        hybrid = seed if not checks else 0.51 * seed + 0.49 * mix
        signals["hybrid"] = hybrid
        orders = {k: ranked(s) for k, s in signals.items()}
        device = {
            "head": self.variant,
            "v2b": LEGACY,
            "encoder": self.model.revision,
            "device": str(self.model.device),
            "ranker": ranker,
            "cross": cross,
        }
        facet_orders = {}
        if cover:
            facet_orders = {
                d: list(map(int, ids))
                for d, ids in zip(dimensions, scoped, strict=True)
            }
        if cross:
            neural = slots.reranker()
            ranking_candidates = balanced(
                orders["hybrid"],
                self.rows,
                limit,
                min(10, max(1, limit // (2 * len(self.groups)))),
            )
            searches = [(query, ranking_candidates), *checks]
            logits = np.full(len(self.rows), -1e4)
            for j, (q, selected) in enumerate(searches):
                # Sort by length to limit padding without reordering the returned ids.
                selected = sorted(selected, key=lambda i: len(self.rows[i]["text"]))
                passages = [clean(self.rows[i]["text"], 4200) for i in selected]
                scored = neural.score(clean(q, 1100), passages)
                values = np.asarray(scored, dtype=np.float64) - (0.65 if j else 0.0)
                logits[selected] = np.maximum(logits[selected], values)
                if j and cover:
                    name = dimensions[j - 1]
                    reranked = [int(selected[n]) for n in ranked(values)]
                    facet_orders[name] = list(
                        dict.fromkeys(reranked + facet_orders[name])
                    )
            cross_order = ranked(logits, np.flatnonzero(logits > -1e3))
            orders["cross"] = cross_order
            signals["cross"] = logits
            signals["reranked"] = 0.64 * weights(logits) + 0.36 * weights(hybrid)
            orders["reranked"] = ranked(signals["reranked"], cross_order)
            device["cross_pairs"] = sum(len(ids) for _, ids in searches)
            device["cross_revision"] = neural.fingerprint()["revision"]
            device["cross_fingerprint"] = neural.fingerprint()
            from hashlib import sha256
            import json

            device["cross_inputs_sha256"] = sha256(
                json.dumps(
                    [
                        (
                            clean(q, 1100),
                            [
                                clean(self.rows[i]["text"], 4200)
                                for i in sorted(
                                    ids, key=lambda i: len(self.rows[i]["text"])
                                )
                            ],
                        )
                        for q, ids in searches
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf8")
            ).hexdigest()
        else:
            signals["reranked"] = hybrid
            orders["reranked"] = orders["hybrid"]
        if cover:
            device["by_facet"] = {
                k: [self.rows[i]["id"] for i in ids] for k, ids in facet_orders.items()
            }
        return Ranking(self.rows, orders, signals, queries, device)
