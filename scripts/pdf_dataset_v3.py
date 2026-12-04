"""Freeze public paper PDFs and automatically map Ai2 evidence to physical pages."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from difflib import SequenceMatcher
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pymupdf

from paperlens.ranking.qasper import file_digest, input_paths, load_json, normalized, paragraph_rows, rows


PROJECT = Path(__file__).resolve().parents[1]
CACHE = Path("E:/PaperLensCache/pdf-domain-v3")
OUT = PROJECT / "artifacts" / "v3"
SEED = 80327
TARGETS = {"dev": 10, "holdout": 14}
MIN_QUESTIONS = {"dev": 3, "holdout": 4}
MAX_PAGES = 14
BIB_URL = "https://aclanthology.org/anthology.bib.gz"
ACL_POLICY = "https://aclanthology.org/faq/copyright/"
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_suffix(path.suffix + ".pending")
    candidate.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    candidate.replace(path)


def source_title(title):
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", title).casefold())


def tokens(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold().replace("\u00ad", ""))


def official_download(url, target, *, max_bytes):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        return
    temporary = target.with_suffix(target.suffix + ".pending")
    with urlopen(Request(url, headers={"User-Agent": "PaperLens academic evaluation/3.0"}), timeout=18) as source:
        landing = urlsplit(source.geturl())
        if landing.scheme != "https" or landing.hostname != "aclanthology.org":
            raise ValueError("Download redirected away from the official Anthology host")
        length = int(source.headers.get("Content-Length", 0))
        if length > max_bytes:
            raise ValueError("Declared download exceeds project bounds")
        with temporary.open("wb") as destination:
            written = 0
            for data in iter(lambda: source.read(256 * 1024), b""):
                written += len(data)
                if written > max_bytes:
                    raise ValueError("Download exceeds project bounds")
                destination.write(data)
    temporary.replace(target)


def acl_records(bib_path):
    official_download(BIB_URL, bib_path, max_bytes=30 * 1024**2)
    with gzip.open(bib_path, "rt", encoding="utf-8") as source:
        content = source.read()
    index = defaultdict(list)
    for match in re.finditer(r"(?ms)^@inproceedings\{([^,]+),\s*(.*?)(?=^\})", content):
        fields = dict(re.findall(r'(?m)^\s*(\w+) = "([^\n]*)"', match[2]))
        url = fields.get("url", "").rstrip("/")
        if (fields.get("publisher") != "Association for Computational Linguistics"
                or not fields.get("year", "").isdigit() or int(fields["year"]) < 2016
                or not re.fullmatch(r"https://aclanthology\.org/[A-Za-z0-9][A-Za-z0-9.-]+", url)
                or not fields.get("title")):
            continue
        index[source_title(fields["title"])].append({
            "anthology_id": urlsplit(url).path.lstrip("/"), "landing_url": url + "/",
            "pdf_url": url + ".pdf", "year": int(fields["year"]), "license": "CC BY 4.0",
            "license_source": ACL_POLICY, "citation_key": match[1], "doi": fields.get("doi"),
        })
    return index


class PDFWords:
    """Align on the original PDF text layer, keeping the matched words' geometry."""

    def __init__(self, path):
        self.words, self.coordinates = [], []
        with pymupdf.open(path) as pdf:
            self.pages = len(pdf)
            self.page_sizes = [(page.rect.width, page.rect.height) for page in pdf]
            for page_index, page in enumerate(pdf):
                for x0, y0, x1, y1, word, block, line, ordinal in page.get_text("words"):
                    box = pymupdf.Rect(x0, y0, x1, y1) * page.rotation_matrix
                    box = box & page.rect
                    if box.is_empty:
                        continue
                    norm_box = [box.x0 / page.rect.width, box.y0 / page.rect.height,
                                box.x1 / page.rect.width, box.y1 / page.rect.height]
                    for token in tokens(word):
                        self.words.append(token)
                        self.coordinates.append((page_index, block, norm_box))
        self.anchors = defaultdict(list)
        for i in range(len(self.words) - 2):
            self.anchors[tuple(self.words[i:i + 3])].append(i)

    def align(self, text):
        gold = tokens(text)
        if not gold:
            return {"mapping_status": "unmapped", "coverage": 0.0, "locations": []}
        if len(gold) < 8:
            return {"mapping_status": "short_unverifiable", "coverage": 0.0, "locations": []}
        starts = Counter()
        for offset in range(len(gold) - 2):
            occurrences = self.anchors.get(tuple(gold[offset:offset + 3]), ())
            if len(occurrences) <= 12:
                for start in occurrences:
                    starts[start - offset] += 1
        best = []
        wiggle = max(7, min(len(gold) // 4, 120))
        inspected = set()
        for offset, _ in starts.most_common(20):
            start = max(0, offset - wiggle)
            stop = max(start + len(gold), offset + len(gold) + wiggle)
            window = self.words[start:stop]
            match = SequenceMatcher(None, gold, window, autojunk=False).get_matching_blocks()
            indices = tuple(start + target + step for _, target, size in match for step in range(size))
            if not indices or indices in inspected:
                continue
            inspected.add(indices)
            coverage = len(indices) / len(gold)
            precision = len(indices) / (indices[-1] - indices[0] + 1)
            distinct_pages = self.coordinates[indices[-1]][0] - self.coordinates[indices[0]][0]
            if distinct_pages <= 1 and coverage >= .86 and precision >= .78:
                best.append((coverage, precision, indices))
        if not best:
            return {"mapping_status": "unmapped", "coverage": 0.0, "locations": []}
        best.sort(key=lambda one: (-one[0], -one[1], one[2][0]))
        coverage, precision, matched = best[0]
        for alt_coverage, alt_precision, alt in best[1:]:
            if (min(matched[-1], alt[-1]) < max(matched[0], alt[0])
                    and alt_coverage >= coverage - .005 and alt_precision >= precision - .01):
                return {"mapping_status": "ambiguous", "coverage": coverage, "locations": []}
        block_matches = defaultdict(list)
        for i in matched:
            page, block, rect = self.coordinates[i]
            block_matches[(page, block)].append((i, rect))
        locations = []
        for (page, block), matches in block_matches.items():
            boxes = [box for _, box in matches]
            locations.append({"page_index": page, "pdf_text_block_index": block,
                              "bbox": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                       max(b[2] for b in boxes), max(b[3] for b in boxes)],
                              "coordinate_space": "pdf-rotated-normalized-top-left",
                              "matched_text": " ".join(self.words[i] for i, _ in matches)})
        return {"mapping_status": "matched", "coverage": coverage, "precision": precision, "locations": locations}


def labeled_questions(paper_id, paper):
    by_text = defaultdict(list)
    for para in paragraph_rows(paper_id, paper):
        by_text[normalized(para.text)].append(para.id)
    every = []
    for index, row in enumerate(rows(paper.get("qas"))):
        qid = str(row.get("question_id") or f"{paper_id}/q{index:03d}")
        text = (row.get("question") or "").strip()
        evidence = {}
        visual = frozenset()
        annotations = [annot.get("answer") or {} for annot in rows(row.get("answers"))]
        answerable = [annot for annot in annotations if not annot.get("unanswerable", False)]
        for answer in answerable:
            for explicit in answer.get("evidence") or ():
                if not isinstance(explicit, str) or not (key := normalized(explicit)):
                    continue
                if key.upper().startswith("FLOAT SELECTED"):
                    visual = visual | {key}
                    continue
                ids = by_text.get(key, ())
                identifier = ids[0] if len(ids) == 1 else f"{paper_id}/e-{sha256(key.encode()).hexdigest()[:20]}"
                evidence[key] = {"id": identifier, "text": explicit, "qas_alignment": "unique" if len(ids) == 1 else
                                 "ambiguous" if ids else "unmatched", "qas_candidate_ids": ids}
        status = ("invalid_question" if not text else "answerable" if evidence else "visual_only" if visual else
                  "unanswerable" if annotations and not answerable else "no_text_evidence")
        every.append({"id": qid, "text": text, "status": status, "annotators": len(annotations),
                      "answerable_annotators": len(answerable), "visual_evidence_count": len(visual),
                      "evidence": sorted(evidence.values(), key=lambda item: item["id"])})
    return every


def order_key(paper_id):
    return sha256(f"{SEED}/{paper_id}".encode()).hexdigest()


def check_record(item, cache):
    split, paper_id, record, official_split, source, questions = item
    pdf = cache / "papers" / f"{source['anthology_id']}.pdf"
    audit = {"split": split, "paper_id": paper_id, "official_qasper_split": official_split, "source": source}
    try:
        official_download(source["pdf_url"], pdf, max_bytes=18 * 1024**2)
        with pdf.open("rb") as document:
            if document.read(5) != b"%PDF-":
                raise ValueError("Downloaded content is not a PDF")
        with pymupdf.open(pdf) as document:
            if not 4 <= len(document) <= MAX_PAGES:
                return None, audit | {"status": "page_limit", "pages": len(document)}
        original = PDFWords(pdf)
        abstract = original.align(record["abstract"])
        anchors = []
        if abstract["mapping_status"] != "matched":
            # Compatibility check only. Prefer body paragraphs independently of which passages are labeled.
            body = [p for p in paragraph_rows(paper_id, record) if p.section_path != ("Abstract",)
                    and 20 <= len(tokens(p.text)) <= 170]
            selected = sorted(body, key=lambda para: order_key(para.id))[:6]
            anchors = [{"id": p.id, "mapping_status": (match := original.align(p.text))["mapping_status"],
                        "coverage": match["coverage"]} for p in selected]
            if sum(a["mapping_status"] == "matched" for a in anchors) < 2:
                return None, audit | {"status": "version_not_confirmed", "pages": original.pages,
                                     "abstract_status": abstract["mapping_status"], "body_anchors": anchors}
        mapping = {}
        for q in questions:
            for evidence in q["evidence"]:
                identifier = evidence["id"]
                if identifier not in mapping:
                    mapping[identifier] = original.align(evidence["text"])
                evidence.update(mapping[identifier])
        return {"paper_id": paper_id, "title": record["title"], "source": source, "sources": [source],
                "official_qasper_split": official_split, "pdf_path": str(pdf.resolve()), "pdf_sha256": file_digest(pdf),
                "pages": original.pages, "page_sizes": original.page_sizes, "body_anchors": anchors,
                "abstract_match": abstract, "questions": questions}, audit | {"status": "accepted"}
    except (OSError, ValueError, pymupdf.FileDataError) as error:
        return None, audit | {"status": "pdf_failed", "message": str(error)}


def freeze(data, cache, output, targets=None):
    targets = targets or TARGETS
    final = output / "manifest.json"
    if final.exists():
        raise ValueError("The frozen dataset exists; use its immutable manifest")
    bib = cache / "anthology.bib.gz"
    anthology = acl_records(bib)
    paths = input_paths(data)
    candidates = defaultdict(list)
    for official_split, path in paths.items():
        split = "holdout" if official_split == "test" else "dev"
        for paper_id, record in sorted(load_json(path).items(), key=lambda pair: order_key(pair[0])):
            occurrences = anthology.get(source_title(record["title"]), ())
            if len(occurrences) != 1:
                continue
            questions = labeled_questions(paper_id, record)
            if sum(q["status"] == "answerable" for q in questions) >= MIN_QUESTIONS[split]:
                candidates[split].append((split, paper_id, record, official_split, occurrences[0], questions))
    audit, paper_ids, pdf_hashes = [], set(), set()
    splits = {}
    for split in ("dev", "holdout"):
        selected = []
        # Stable input order governs acceptance even though downloads are parallel.
        with ThreadPoolExecutor(max_workers=5) as pool:
            queue = candidates[split]
            for i in range(0, len(queue), 5):
                for row, trace in pool.map(lambda item: check_record(item, cache), queue[i:i + 5]):
                    if row is not None:
                        if row["paper_id"] in paper_ids or row["pdf_sha256"] in pdf_hashes:
                            trace["status"] = "duplicate_paper_or_pdf"
                        elif len(selected) < targets[split]:
                            selected.append(row)
                            paper_ids.add(row["paper_id"])
                            pdf_hashes.add(row["pdf_sha256"])
                            print(f"{split} accepted {row['paper_id']} · {row['source']['anthology_id']} · {row['pages']} pages", flush=True)
                        else:
                            trace["status"] = "after_target"
                    audit.append(trace)
                if len(selected) >= targets[split]:
                    break
        splits[split] = selected
        atomic_json(output / "dataset_acquisition.json", {"candidate_counts": {k: len(v) for k, v in candidates.items()},
                                                         "attempts_in_order": audit})
    historical = load_json(PROJECT / "artifacts" / "v2" / "data_manifest.json")["splits"]["test"]
    historic_ids = {row["paper_id"] for row in historical}
    for paper in splits["holdout"]:
        paper["previously_scored_structured_in_v2"] = paper["paper_id"] in historic_ids
    stats = {}
    for split, selected in splits.items():
        q = [item for paper in selected for item in paper["questions"]]
        gold = [e for item in q for e in item["evidence"]]
        stats[split] = {"papers": len(selected), "pages": sum(p["pages"] for p in selected),
                        "question_status": dict(Counter(item["status"] for item in q)),
                        "gold_mapping_status": dict(Counter(e["mapping_status"] for e in gold)),
                        "previously_scored_structured_in_v2": sum(bool(p.get("previously_scored_structured_in_v2")) for p in selected)}
    manifest = {"schema_version": 1, "created_utc": now(), "seed": SEED, "target_papers": targets,
                "annotation_source": "Ai2 QASPER v0.3 CC BY 4.0; automated physical mapping, not student annotations",
                "rules": {"selection": "ACL exact unique title + independent version check + fixed resource bounds; no model rankings",
                          "version_check": "positioned abstract or >=2/6 hash-ordered body paragraphs; before target evidence",
                          "page_range": [4, MAX_PAGES], "minimum_answerable_questions": MIN_QUESTIONS,
                          "qasper_splits": {"dev": ["train", "validation"], "holdout": ["test"]},
                          "physical_mapping": "trigram anchors + ordered normalized token alignment, >=0.86 coverage, >=0.78 span precision, max two adjacent pages; near-tied disconnected spans ambiguous"},
                "sources_sha256": {path.name: file_digest(path) for path in paths.values()},
                "anthology_bib_url": BIB_URL, "anthology_bib_sha256": file_digest(bib),
                "stats": stats, "splits": splits}
    atomic_json(final, manifest)
    atomic_json(output / "dataset_freeze.json", {"manifest_sha256": file_digest(final), "stats": stats})
    print(f"Frozen {len(paper_ids)} papers, SHA-256 {file_digest(final)}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=CACHE.parent / "qasper")
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    freeze(args.data, args.cache, args.out)


if __name__ == "__main__":
    main()
