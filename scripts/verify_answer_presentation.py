"""Verify frozen original-PDF references or join the recorded browser and semantic checks."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import unicodedata

import fitz


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "answer-presentation"
MODES = ("quick-off", "precision-off", "precision-on")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized_block(raw):
    text = unicodedata.normalize("NFKC", raw).replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=[a-z])", "", text)
    return " ".join(text.split())


def check_reference():
    path = ARTIFACTS / "reference.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = (ARTIFACTS / "reference.sha256").read_text().split()[0]
    if expected != digest:
        raise ValueError("Changed frozen reference.json bytes")
    reference = read_json(path)
    questions = {q["id"]: q for q in reference["questions"]}
    for letter, record in reference["documents"].items():
        pdf = ROOT / ".local" / "library" / "pdf" / (record["document_id"] + ".pdf")
        with pdf.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"{pdf.name}: original PDF hash mismatch")
        with fitz.open(pdf) as document:
            if len(document) != record["pages"]:
                raise ValueError(f"{pdf.name}: page count mismatch")
            for q in questions.values():
                if q["document"] != letter:
                    continue
                for proof in q["proofs"]:
                    blocks = document[proof["page"] - 1].get_text("blocks")
                    block = next(b for b in blocks if b[5] == proof["pdf_block"])
                    start, end = proof["span_in_normalized_block"]
                    if normalized_block(block[4])[start:end] != proof["quote"]:
                        raise ValueError(f"{q['id']}: PDF quotation mismatch, p.{proof['page']}")
                    if any(abs(a - b) > 0.001 for a, b in zip(block, proof["bbox_pt"])):
                        raise ValueError(f"{q['id']}: block coordinates differ, p.{proof['page']}")
    print(f"Verified {len(questions)} questions, {len(reference['documents'])} original PDFs, reference {digest}.")
    return questions


def answer_signature(row):
    # A replay with different wording, ranking or attribution requires a fresh semantic review.
    reviewed = {k: row[k] for k in ("run_id", "question", "answer_text", "answer_status")}
    reviewed["items"] = [
        {k: item.get(k) for k in ("text", "quote", "rank", "paragraph_id", "source_pages")}
        for item in row["items"]
    ]
    return hashlib.sha256(json.dumps(reviewed, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def pdf_letters(text):
    """Compare actual glyph order while tolerating layout whitespace, punctuation and ligatures."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def source_matches(document, item):
    # DOM boxes have already been checked by the browser; also read the words underneath them.
    selected = []
    for location in item.get("locations", []):
        page = document[location["page"] - 1]
        bounds = page.rect
        rects = [
            fitz.Rect(box["bbox"]) * fitz.Matrix(bounds.width, bounds.height) + (-2, -2, 2, 2)
            for box in location["boxes"]
        ]
        for word in page.get_text("words"):
            center = fitz.Point((word[0] + word[2]) / 2, (word[1] + word[3]) / 2)
            if any(center in rect for rect in rects):
                selected.append(word[4])
    quote = pdf_letters(item["quote"])
    return bool(quote) and quote in pdf_letters(" ".join(selected))


def unique_rows(rows):
    indexed = {r["run_id"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate browser/review run_id")
    return indexed


def markdown_cell(text):
    return " ".join(text.split()).replace("|", "\\|")


def write_table(rows, documents, directory):
    verdicts = {"complete": "完整", "partial": "部分", "unanswered": "未回答", "pending_verification": "待核验"}
    lines = [
        "# 45 次实际阅读查询",
        "",
        "下表记录浏览器中显示的关键答案。原排名指该引文在本次检索列表中的位置，页码从 1 开始。"
        "功能通过包含页面操作与来源检查。出现证据不足提示时，另行点击首条候选检查 PDF 定位。",
        "",
        "内容判定依据事先从三篇原始 PDF 冻结的要点，由 AI 辅助逐条审阅。"
        "展开其他段落后才能找到的答案不计入当前关键答案。完整引文、分项判定、来源坐标与耗时见"
        " [45 条原始结果与审阅](results.json)。",
        "",
    ]
    number = 0
    for doc_id, doc in documents.items():
        lines.extend([
            f"## {doc['title']}",
            "",
            "| 序号与题目 | 配置 | 页面关键答案 | 来源页 / 原排名 | 功能 / 内容 | 缺失或误答 |",
            "|---|---|---|---|---|---|",
        ])
        for row in rows:
            if row["id"][0] != doc_id:
                continue
            number += 1
            items = row["items"]
            if not items:
                answer = row["answer_text"].removeprefix("Key answer").strip()
            elif len(items) == 1:
                answer = items[0]["text"]
            else:
                answer = " · ".join(f"{i}. {item['text']}" for i, item in enumerate(items, 1))
            origins = dict.fromkeys(
                f'p.{",".join(map(str, item["source_pages"]))} / #{item["rank"]}' for item in items
            )
            assembly = "开启" if row["assembly"] else "关闭"
            function = "通过" if row["function_result"] == "pass" else str(row["function_result"])
            review = row["content_review"]
            missing = review.get("shortfall", "—")
            cells = (
                f'{number}. {row["id"]} {row["question"]}', f'{row["mode"]} · 组装{assembly}',
                answer, "；".join(origins) or "无答案引文", f'{function} / {verdicts[row["content_result"]]}', missing,
            )
            lines.append("| " + " | ".join(map(markdown_cell, cells)) + " |")
        lines.append("")
    (directory / "results.md").write_bytes(("\n".join(lines).rstrip() + "\n").encode())


def summarize(questions, browser_path, directory):
    actual = unique_rows(read_json(browser_path))
    reviews = unique_rows(read_json(ARTIFACTS / "review.json")["runs"])
    documents = read_json(ARTIFACTS / "reference.json")["documents"]
    reference_hash = (ARTIFACTS / "reference.sha256").read_text().split()[0]
    expected = {f"{q}-{mode}" for q in questions for mode in MODES}
    if set(actual) != expected or set(reviews) != expected:
        raise ValueError("Incomplete browser or review matrix")
    counts = Counter()
    merged = []
    for run_id, row in actual.items():
        reference = questions[row["id"]]
        review = reviews[run_id]
        if (row["document_id"] != documents[reference["document"]]["document_id"]
                or row["reference_sha256"] != reference_hash):
            raise ValueError(f"{run_id}: wrong PDF or reference revision")
        mode = row["mode"].lower() + ("-on" if row["assembly"] else "-off")
        if run_id != f"{row['id']}-{mode}":
            raise ValueError(f"{run_id}: recorded configuration mismatch")
        if row["question"] != reference["question"] or answer_signature(row) != review["answer_sha256"]:
            raise ValueError(f"{run_id}: this browser output has not been reviewed")
        if [p["id"] for p in review["points"]] != [p["id"] for p in reference["points"]]:
            raise ValueError(f"{run_id}: missing or duplicate point judgments")
        for point in review["points"]:
            if not point["reason"] or point["status"] not in {"supported", "partial", "missing", "incorrect", "uncertain"}:
                raise ValueError(f"{run_id}: invalid point judgment")
            if any(i < 1 or i > len(row["items"]) for i in point["answer_items"]):
                raise ValueError(f"{run_id}: cited a nonexistent answer item")
        verdict = review["content_result"]
        if verdict not in {"complete", "partial", "unanswered", "pending_verification"}:
            raise ValueError(f"{run_id}: unknown content verdict")
        if verdict == "complete" and any(p["status"] != "supported" for p in review["points"]):
            raise ValueError(f"{run_id}: unsupported complete verdict")
        counts[verdict] += 1
        with fitz.open(ROOT / ".local" / "library" / "pdf" / (row["document_id"] + ".pdf")) as document:
            region_checks = [source_matches(document, item) for item in row["items"]]
        merged.append({**row, "content_result": verdict, "reference_question": reference,
                       "content_review": review, "pdf_quote_in_highlight_text_layer": region_checks})
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "results.json"
    destination.write_bytes((json.dumps(merged, ensure_ascii=False, indent=2) + "\n").encode())
    write_table(merged, documents, directory)
    print(f"{destination}: {len(merged)} rows; content: {dict(counts)}")
    print("Functional outcomes:", dict(Counter(str(r["function_result"]) for r in merged)))
    timings = [r["elapsed_ms"] for r in merged if isinstance(r.get("elapsed_ms"), (int, float))]
    if timings:
        print(f"Browser wall time, median {statistics.median(timings):.1f} ms across {len(timings)} observations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--queries", type=Path, default=ARTIFACTS / "browser" / "final" / "queries.json")
    parser.add_argument("--output-dir", type=Path, help="Destination for this run's reviewed JSON and Markdown")
    args = parser.parse_args()
    frozen = check_reference()
    if not args.reference_only:
        official = ARTIFACTS / "browser" / "final" / "queries.json"
        output = args.output_dir or (ARTIFACTS if args.queries.resolve() == official else args.queries.parent)
        summarize(frozen, args.queries, output)
