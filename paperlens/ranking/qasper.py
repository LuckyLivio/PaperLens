"""Load and freeze paper-level splits from the official QASPER data."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import unicodedata

from .features import Paragraph


SPLIT_FILES = {
    "train": "qasper-train-v0.3.json",
    "validation": "qasper-dev-v0.3.json",
    "test": "qasper-test-v0.3.json",
}
TARGETS = {"train": 120, "validation": 40, "test": 60}
SEED = 17
QASPER_SOURCE = "https://huggingface.co/datasets/allenai/qasper"


def load_json(path):
    # Fail closed on colliding paper keys instead of dropping official records silently.
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8-sig") as source:
        return json.load(source, object_pairs_hook=unique_pairs)


def file_digest(path):
    with Path(path).open("rb") as source:
        from hashlib import file_digest as hash_file
        return hash_file(source, "sha256").hexdigest()


def text_digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def rows(value):
    """Yield records from original nested and HF column-oriented structures."""
    if value is None:
        return []
    if isinstance(value, list):
        if any(not isinstance(row, dict) for row in value):
            raise ValueError("QASPER nested row is not an object")
        return value
    if isinstance(value, dict):
        if not value:
            return []
        if any(not isinstance(column, list) for column in value.values()):
            raise ValueError("QASPER column-oriented field contains a non-list value")
        names = value.keys()
        return [dict(zip(names, row, strict=True)) for row in zip(*value.values(), strict=True)]
    raise ValueError("Unsupported QASPER container")


def paper_rows(raw):
    if isinstance(raw, list):
        return [(str(p["id"]), p) for p in raw]
    return [(str(key), p) for key, p in raw.items()]


def paragraph_rows(paper_id, record):
    sections = rows(record.get("full_text"))
    body = []
    for section_number, section in enumerate(sections, start=1):
        heading = section.get("section_name") or ""
        path = tuple(part for piece in re.split(r"\s*:::\s*", heading) if (part := piece.strip()))
        section_id = f"{paper_id}/s{section_number:03d}"
        for paragraph_number, text in enumerate(section.get("paragraphs") or ()):
            if isinstance(text, str) and normalized(text):
                body.append(Paragraph(f"{section_id}/p{paragraph_number:03d}", text, path, section_id))
    abstract = record.get("abstract")
    if isinstance(abstract, str) and normalized(abstract) and not any(
        normalized(abstract) == normalized(p.text) for p in body
    ):
        section_id = f"{paper_id}/s000"
        body.insert(0, Paragraph(f"{section_id}/p000", abstract, ("Abstract",), section_id))
    return body


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    gold: frozenset[str]


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    paragraphs: tuple[Paragraph, ...]
    questions: tuple[Question, ...]
    counts: dict
    alignment: list


def extract_paper(paper_id, record):
    paragraphs = paragraph_rows(paper_id, record)
    exact, folded = defaultdict(list), defaultdict(list)
    for paragraph in paragraphs:
        exact[paragraph.text].append(paragraph.id)
        folded[normalized(paragraph.text)].append(paragraph.id)
    questions, traces = [], []
    counts = Counter(qasper_questions=0)
    question_ids = set()
    for index, row in enumerate(rows(record.get("qas"))):
        counts["qasper_questions"] += 1
        question_id = str(row.get("question_id") or f"{paper_id}/q{index:03d}")
        if question_id in question_ids:
            raise ValueError(f"Duplicate question ID in {paper_id}: {question_id}")
        question_ids.add(question_id)
        query = row.get("question")
        if not isinstance(query, str) or not query.strip():
            counts["excluded_invalid_question"] += 1
            continue
        gold = set()
        details = []
        text_evidence = visual_evidence = answerable = 0
        for annotation in rows(row.get("answers")):
            answer = annotation.get("answer") or {}
            if answer.get("unanswerable", False):
                counts["unanswerable_annotations"] += 1
                continue
            answerable += 1
            for evidence in answer.get("evidence") or ():
                if not isinstance(evidence, str) or not evidence.strip():
                    counts["invalid_evidence"] += 1
                    continue
                if evidence.lstrip().upper().startswith("FLOAT SELECTED"):
                    visual_evidence += 1
                    continue
                text_evidence += 1
                matches = exact.get(evidence)
                method = "exact"
                if not matches:
                    matches = folded.get(normalized(evidence), [])
                    method = "whitespace_nfkc"
                if len(matches) == 1:
                    gold.add(matches[0])
                    counts[f"evidence_matched_{method}"] += 1
                elif matches:
                    method = "ambiguous"
                    counts["evidence_ambiguous"] += 1
                else:
                    method = "unmatched"
                    counts["evidence_unmatched"] += 1
                details.append({"evidence_sha256": text_digest(evidence), "status": method, "candidate_ids": matches})
        if len(paragraphs) == 0:
            status = "excluded_empty_candidates"
        elif gold:
            status = "accepted"
            questions.append(Question(question_id, query.strip(), frozenset(gold)))
            counts["gold_pairs"] += len(gold)
            counts["candidate_pairs"] += len(paragraphs)
            if visual_evidence:
                counts["mixed_text_visual_questions"] += 1
        elif not answerable:
            status = "excluded_unanswerable"
        elif visual_evidence and not text_evidence:
            status = "excluded_visual_only"
        else:
            status = "excluded_no_aligned_text"
        counts[status] += 1
        traces.append({
            "paper_id": paper_id, "question_id": question_id, "status": status,
            "answerable_annotations": answerable, "visual_evidence_items": visual_evidence,
            "gold_ids": sorted(gold), "evidence": details,
        })
    return Paper(paper_id, str(record.get("title") or ""), tuple(paragraphs), tuple(questions), dict(counts), traces)


def input_paths(data_dir):
    return {split: Path(data_dir) / name for split, name in SPLIT_FILES.items()}


def freeze_splits(data_dir, targets=TARGETS, smoke=False):
    paths = input_paths(data_dir)
    if smoke:
        paths.pop("test")
    raw = {split: paper_rows(load_json(path)) for split, path in paths.items()}
    lookup = {}
    inverted = defaultdict(list)
    for split, records in raw.items():
        for paper_id, record in records:
            ident = (split, paper_id)
            if ident in lookup:
                raise ValueError(f"Duplicate ID inside {split}: {paper_id}")
            lookup[ident] = record
            body = paragraph_rows(paper_id, record)
            main = [normalized(p.text) for p in body if not p.section_id.endswith("/s000")]
            body_hash = text_digest("\n".join(main)) if main else ""
            title = normalized(str(record.get("title") or "")).casefold()
            for kind, key in (("id", paper_id), ("title", title), ("body_sha256", body_hash)):
                if key:
                    inverted[(kind, key)].append(ident)
    groups, excluded = [], set()
    for (kind, key), occurrences in sorted(inverted.items()):
        if len(occurrences) > 1:
            groups.append({"key_type": kind, "key": key, "members": sorted(occurrences)})
            excluded.update(occurrences)
    selected, stats = {}, {}
    for split, records in raw.items():
        ids = sorted(paper_id for paper_id, _ in records if (split, paper_id) not in excluded)
        random.Random(SEED).shuffle(ids)
        selected[split] = []
        rejected = Counter()
        for paper_id in ids:
            paper = extract_paper(paper_id, lookup[(split, paper_id)])
            if len(paper.paragraphs) < 2:
                rejected["fewer_than_two_candidates"] += 1
            elif not paper.questions:
                rejected["no_usable_question"] += 1
            else:
                selected[split].append(paper)
            if len(selected[split]) == targets[split]:
                break
        counts = Counter()
        for paper in selected[split]:
            counts.update(paper.counts)
        stats[split] = {
            "source_papers": len(records), "target_papers": targets[split],
            "papers": len(selected[split]), "paragraphs": sum(len(p.paragraphs) for p in selected[split]),
            "eligible_questions": sum(len(p.questions) for p in selected[split]),
            "scanned_and_rejected_papers": dict(rejected),
            "overlap_excluded_papers": sum(other_split == split for other_split, _ in excluded),
            **counts,
        }
    manifest = {
        "schema_version": 1, "source": QASPER_SOURCE, "source_release": "v0.3", "license": "CC BY 4.0",
        "seed": SEED, "smoke": smoke, "sources_sha256": {path.name: file_digest(path) for path in paths.values()},
        "excluded_overlap_groups": groups,
        "splits": {
            split: [{"paper_id": p.id, "candidate_ids": [c.id for c in p.paragraphs],
                     "body_sha256": text_digest("\n".join(c.text for c in p.paragraphs)),
                     "questions": [{"id": q.id, "query_sha256": text_digest(q.text), "gold": sorted(q.gold)}
                                   for q in p.questions]}
                    for p in papers]
            for split, papers in selected.items()
        },
    }
    return manifest, stats, selected


def load_selected(data_dir, manifest, splits):
    selected = {}
    paths = input_paths(data_dir)
    for split in splits:
        path = paths[split]
        if file_digest(path) != manifest["sources_sha256"][path.name]:
            raise ValueError(f"Frozen QASPER source hash changed: {path.name}")
        originals = dict(paper_rows(load_json(path)))
        selected[split] = []
        for paper_entry in manifest["splits"][split]:
            ident = paper_entry["paper_id"]
            paper = extract_paper(ident, originals[ident])
            candidates = [p.id for p in paper.paragraphs]
            labels = [(q.id, text_digest(q.text), sorted(q.gold)) for q in paper.questions]
            expected = [(q["id"], q["query_sha256"], q["gold"]) for q in paper_entry["questions"]]
            if (candidates != paper_entry["candidate_ids"] or labels != expected
                    or text_digest("\n".join(p.text for p in paper.paragraphs)) != paper_entry["body_sha256"]):
                raise ValueError(f"Frozen candidates or labels changed for {ident}")
            selected[split].append(paper)
    return selected
