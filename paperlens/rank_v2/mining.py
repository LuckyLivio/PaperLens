"""Deterministic QASPER training-only negative mining."""

from collections import Counter
from dataclasses import dataclass
import hashlib

import numpy as np

from paperlens.ranking.features import order, words
from paperlens.ranking.qasper import normalized


QUOTA = 2
HARD_DEPTH = 12
GROUPS = ("random", "qwen_hard", "bm25_hard", "section_hard")


@dataclass(frozen=True)
class Sample:
    positive: int
    negative: int
    group: str
    weight: float
    protection: str


class MiningDocument:
    def __init__(self, paragraphs):
        self.paragraphs = tuple(paragraphs)
        self.ids = [item.id for item in self.paragraphs]
        token_lists = [words(item.text) for item in self.paragraphs]
        self.terms = [set(tokens) for tokens in token_lists]
        self.text = [normalized(item.text).casefold() for item in self.paragraphs]
        self.token_text = [f" {' '.join(tokens)} " for tokens in token_lists]

    def negative_candidates(self, question, gold, counts):
        ambiguity = set(question.get("ambiguous_ids", ()))
        spans = set()
        for phrase in question.get("extractive_answer_phrases", ()):
            tokens = words(phrase)
            if 3 <= len(tokens) <= 32:
                spans.add(f" {' '.join(tokens)} ")
        eligible = {}
        for candidate, identifier in enumerate(self.ids):
            if candidate in gold:
                continue
            if identifier in ambiguity:
                counts["excluded_ambiguous_evidence"] += 1
                continue
            weight = 1.0
            protection = "none"
            for positive in gold:
                terms = self.terms[candidate]
                evidence = self.terms[positive]
                overlap = len(terms & evidence)
                jaccard = overlap / max(len(terms | evidence), 1)
                shorter, longer = sorted((len(terms), len(evidence)))
                containment = overlap / max(shorter, 1)
                comparable = shorter >= 8 and shorter / longer >= .65
                if self.text[candidate] == self.text[positive] or jaccard >= .80 or (comparable and containment >= .90):
                    counts["excluded_evidence_duplicate"] += 1
                    break
                if jaccard >= .55 or (comparable and containment >= .75):
                    weight, protection = .35, "partial_evidence_overlap"
            else:
                if any(span in self.token_text[candidate] for span in spans):
                    weight, protection = .25, "observed_extractive_span"
                if protection != "none":
                    counts[f"downweighted_pool_{protection}"] += 1
                eligible[candidate] = (weight, protection)
        return eligible

    def mine(self, question, scalar_matrix, seed, strategy="hard"):
        """Return disjoint training triplets and question-candidate protection statistics."""
        counts = Counter()
        gold_ids = set(question["gold"])
        gold = [i for i, identifier in enumerate(self.ids) if identifier in gold_ids]
        if len(gold) != len(gold_ids):
            raise ValueError(f"Lost gold candidates for {question['id']}")
        eligible = self.negative_candidates(question, set(gold), counts)
        semantic = order(self.ids, scalar_matrix[:, 0])
        lexical = order(self.ids, scalar_matrix[:, 1])
        seed_hash = hashlib.sha256(f"{seed}|{question['id']}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(seed_hash[:8], "little"))
        lower = set(semantic[len(semantic) // 2:]) & set(lexical[len(lexical) // 2:])
        examples = []

        for positive in gold:
            picked = {}

            def take(pool, group, limit):
                count = 0
                for index in pool:
                    if index in eligible and index not in picked:
                        picked[index] = group
                        count += 1
                        if count == limit:
                            break
                return count

            # Allocate limited hard slots before random slots. Protect candidate uniqueness within each positive.
            take(semantic[:HARD_DEPTH], "qwen_hard", QUOTA)
            take(lexical[:HARD_DEPTH], "bm25_hard", QUOTA)
            same_section = self.paragraphs[positive].section_id
            neighbors = (index for index in semantic if self.paragraphs[index].section_id == same_section)
            take(neighbors, "section_hard", QUOTA)
            strict_random = sorted(index for index in lower if index in eligible and eligible[index][0] == 1)
            count = take(rng.permutation(strict_random), "random", QUOTA)
            if count < QUOTA:
                filled = take(rng.permutation(sorted(eligible)), "random", QUOTA - count)
                counts["random_fallback_slots"] += filled
            if strategy == "random":
                # Match the pair budget per positive, while drawing uniformly from protected eligible negatives.
                picked = {index: "random" for index in rng.permutation(sorted(eligible))[:len(picked)]}
            elif strategy != "hard":
                raise ValueError(f"Unknown sampling strategy {strategy!r}")
            if not picked:
                counts["positives_without_negative"] += 1
            for negative, group in picked.items():
                weight, protection = eligible[negative]
                counts[f"sampled_{group}"] += 1
                if protection != "none":
                    counts[f"sampled_downweighted_{protection}"] += 1
                examples.append(Sample(positive, int(negative), group, weight, protection))
        counts["annotated_positives"] = len(gold)
        counts["eligible_negative_question_pairs"] = len(eligible)
        counts["triplets"] = len(examples)
        return examples, counts
