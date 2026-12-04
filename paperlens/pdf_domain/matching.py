"""Score distinct annotated evidence using text and real PDF provenance."""

from collections import Counter
from math import ceil
import re

from paperlens.ranking.features import words


THRESHOLD = .80
MIN_REGION_OVERLAP = .15
TOP_LIMIT = 30
TOKEN_BUDGET = 3072
_PLACEHOLDER = re.compile(r"\b(?:tabref|figref|bibref|eqref|secref)[_\-]?\d+\b", re.IGNORECASE)
_WRAP_HYPHEN = re.compile(r"(?<=\w)[\-‐]\s*\r?\n\s*(?=\w)")


def tokens(text):
    return words(_PLACEHOLDER.sub(" ", _WRAP_HYPHEN.sub("", text.replace("\u00ad", ""))))


def units(text):
    row = tokens(text)
    return list(zip(row, row[1:])) if len(row) > 1 else [(t,) for t in row]


def region_overlap(left, right):
    if left["page_index"] != right["page_index"]:
        return False, False
    a, b = left.get("bbox"), right.get("bbox")
    if a is None or b is None:
        return True, False
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smallest = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    good = smallest > 0 and overlap / smallest >= MIN_REGION_OVERLAP
    return good, good


class EvidencePanel:
    def __init__(self, evidence, paragraphs):
        self.evidence = evidence
        self.paragraphs = paragraphs
        self.units = [units(g["text"]) for g in evidence]
        self.matches = [{} for _ in paragraphs]
        self.box_matches = [{} for _ in paragraphs]
        self.thresholds = [max(1, ceil(len(u) * THRESHOLD)) for u in self.units]
        for index, row in enumerate(paragraphs):
            body = Counter(units(row["text"]))
            for gold, (item, wanted) in enumerate(zip(evidence, self.units)):
                linked = [region_overlap(a, b) for a in row["sources"] for b in item["locations"]]
                if not any(match for match, _ in linked):
                    continue
                remaining = body.copy()
                matches = set()
                for place, shingle in enumerate(wanted):
                    if remaining[shingle]:
                        matches.add(place)
                        remaining[shingle] -= 1
                if matches:
                    self.matches[index][gold] = matches
                    if any(valid for _, valid in linked):
                        self.box_matches[index][gold] = matches

    def coverage(self):
        denominators = [len(x) or 1 for x in self.units]
        unions = [set() for _ in denominators]
        boxed = [set() for _ in denominators]
        best = [0 for _ in denominators]
        for matches, box_matches in zip(self.matches, self.box_matches):
            for gold, places in matches.items():
                unions[gold].update(places)
                best[gold] = max(best[gold], len(places))
            for gold, places in box_matches.items():
                boxed[gold].update(places)
        details = [
            {"id": item["id"], "original_mapping_status": item["mapping_status"],
             "text_coverage": len(united) / n, "single_paragraph_coverage": one / n,
             "candidate_available": len(united) >= bound, "single_paragraph_recovered": one >= bound,
             "verified_box_coverage": len(located) / n, "localized": len(located) >= bound}
            for item, united, one, located, n, bound in zip(
                self.evidence, unions, best, boxed, denominators, self.thresholds, strict=True)
        ]
        for gold, detail in enumerate(details):
            best_rows = sorted(
                ((index, len(row[gold])) for index, row in enumerate(self.matches) if gold in row),
                key=lambda item: (-item[1], item[0]))[:2]
            detail["candidate_examples"] = [
                {"id": self.paragraphs[index]["paragraph_id"],
                 "matched_shingles": matched, "text": self.paragraphs[index]["text"][:300],
                 "sources": self.paragraphs[index]["sources"]} for index, matched in best_rows
            ]
        return details

    def rank(self, order, token_costs):
        combined = [set() for _ in self.evidence]
        positions = [None for _ in self.evidence]
        consumed = 0
        used = []
        for index in order[:TOP_LIMIT]:
            tokens_used = token_costs[index]
            if consumed + tokens_used > TOKEN_BUDGET:
                break
            consumed += tokens_used
            used.append(index)
            for gold, places in self.matches[index].items():
                combined[gold].update(places)
                if positions[gold] is None and len(combined[gold]) >= self.thresholds[gold]:
                    positions[gold] = len(used)
        first = min((r for r in positions if r is not None), default=None)
        hits = {f"hit_at_{k}": int(first is not None and first <= k) for k in (1, 3, 5)}
        recall = {f"recall_at_{k}": sum(r is not None and r <= k for r in positions) / len(positions)
                  for k in (10, TOP_LIMIT)}
        return {"mrr_at_30": 1 / first if first else 0.0, **hits, **recall,
                "first_rank": first, "gold_positions": dict(zip([g["id"] for g in self.evidence], positions)),
                "multi_complete_at_30": int(all(positions)) if len(positions) > 1 else None,
                "returned_count": len(used), "returned_tokens": consumed}, used
