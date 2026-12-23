"""Single-sentence, source-bound keyword audit. Reads development inputs only; emits JSON to stdout."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import unicodedata

import pymupdf

from general_eval.metrics import has, norm
from paperlens.ranking.features import BM25, Paragraph, minmax, order
from research import reading
from research.checks import words
from research.documents import box, card

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "general_eval"
ARMS = ("reader", "contribution", "plus_page_one")
OWNER = re.compile(r"\b(?:we|our|this (?:paper|study|work|article))\b", re.I)
ACTION = re.compile(
    r"\b(?:propos\w*|introduc\w*|design\w*|develop\w*|adopt\w*|present\w*|train\w*|"
    r"employ\w*|uses?|leverag\w*|construct\w*|formulat\w*|combin\w*|extend\w*|learn\w*)\b", re.I
)
CITATION = re.compile(
    r"\bet al\.|\b(?:19|20)\d{2}[a-z]?\b|\[\d+(?:[, –-]+\d+)*\]|(?:\b[A-Z]\., ){2}|"
    r"\b(?:prior|previous|existing) (?:work|methods|models|approaches)\b", re.I
)
OUTCOME = re.compile(r"\b(?:outperform\w*|improv\w*|achiev\w*|accuracy|scores?|results?|performance)\b", re.I)


def digest(data):
    return sha256(data).hexdigest()


def text_blocks(data, pid):
    """Mirror documents.ingest text blocks without writing PDFs or rebuilding tables."""
    seen = set()
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        for page in pdf:
            for block in page.get_text("blocks", sort=True):
                if block[6] != 0:
                    continue
                raw = unicodedata.normalize("NFKC", block[4].replace("\x00", " "))
                clean = " ".join(re.sub(r"(?<=\w)-\n(?=[a-z])", "", raw).split())
                if len(clean) < 36 or clean in seen:
                    continue
                seen.add(clean)
                for i in range(0, len(clean), 1500):
                    yield card(pid, clean[i:i+1500], page.number+1, box(page, block[:4]), "text")


def shortlist(topic, blocks):
    items = [Paragraph(r["id"], r["text"], (), str(r["page"])) for r in blocks]
    scores = minmax(BM25(items).score(topic))
    ranked = [blocks[i] | {"score": float(scores[i])} for i in order([p.id for p in items], scores)]
    return reading.passages(topic, ranked, 8)


def stems(text):
    return {w[:6] for w in words(text)}


def pick(topic, rows):
    q = stems(topic)
    best, chosen = float("-inf"), None
    for i, row in enumerate(rows):
        if not reading.eligible(row):
            continue
        for line in reading.split_sentences(row["text"]):
            if not line[0].isupper() or len(line) > 570 or len(words(line)) < 6:
                continue
            action = bool(ACTION.search(line))
            if not action and not re.search(reading.CATEGORIES["方法"], line, re.I):
                continue
            score = (
                min(6, len(q & stems(line))) + 3 * (row["page"] == 1)
                + 4 * bool(OWNER.search(line)) + 3 * action - 6 * bool(CITATION.search(line))
                - 3 * (not action and bool(OUTCOME.search(line))) - 0.12 * i
            )
            if score > best:
                best = score
                chosen = dict(eid=row["id"], text=line, score=round(score, 4))
    return chosen


def select(topic, blocks):
    pool = shortlist(topic, blocks)
    base = next((i for i in reading.select_quotes(topic, pool) if i["facet"] == "方法"), None)
    selected = {r["id"] for r in pool}
    extra = [r for r in blocks if r["page"] == 1 and r["id"] not in selected]
    return len(extra), dict(reader=base, contribution=pick(topic, pool), plus_page_one=pick(topic, pool+extra))


def main():
    paper_file = DEV / "dev_papers.jsonl"
    task_file = DEV / "dev.jsonl"
    papers = {}
    files = {}
    for p in map(json.loads, paper_file.read_text("utf8").splitlines()):
        pid = p["id"]
        if not re.fullmatch(r"[a-z0-9]+", pid):
            raise ValueError(pid)
        data = (ROOT / "artifacts/general_eval/cache" / (pid + ".pdf")).read_bytes()
        if digest(data) != p["sha256"]:
            raise ValueError("Unexpected PDF digest: " + pid)
        blocks = list(text_blocks(data, pid))
        papers[pid] = blocks
        files[pid] = dict(sha256=p["sha256"], blocks=len(blocks), url=p["url"])
    tasks = [q for q in map(json.loads, task_file.read_text("utf8").splitlines())
             if q["kind"] not in {"numeric", "unanswerable"} and q["refs"]]
    if (len(papers), len(tasks), sum(len(q["refs"]) for q in tasks)) != (9, 9, 20):
        raise ValueError("Unexpected development manifest")
    quotes, choices = {}, {}
    for task in tasks:
        choices[task["id"]] = {}
        for pid, blocks in papers.items():
            extra, selections = select(task["topic"], blocks)
            row = {"extra_page_one_blocks": extra}
            lookup = {r["id"]: r for r in blocks}
            for arm, item in selections.items():
                row[arm] = None
                if item is not None:
                    e = lookup[item["eid"]]
                    if item["text"] not in e["text"]:
                        raise ValueError("Quotation drift")
                    uid = digest((item["eid"] + item["text"]).encode())[:24]
                    quotes[uid] = dict(paper=pid, page=e["page"], block=e["id"], text=item["text"])
                    row[arm] = uid
            choices[task["id"]][pid] = row
    # Gold references are consulted for scoring only after all selections.
    scores, totals = {}, {}
    for arm in ARMS:
        counts = Counter(strict=0, aliases=0, complete=0, selected=0)
        for task in tasks:
            qid = task["id"]
            rows = choices[qid]
            counts["selected"] += sum(bool(r[arm]) for r in rows.values())
            refs = []
            for ref in task["refs"]:
                pid = ref["paper_id"]
                entry = quotes.get(rows[pid][arm], {})
                text = norm(entry.get("text", "")) if entry.get("paper") == pid else ""
                hit = has(text, ref["answer"])
                relaxed = hit or any(has(text, alias) for alias in ref["aliases"])
                counts["strict"] += hit
                counts["aliases"] += relaxed
                refs.append(dict(paper=pid, answer=ref["answer"], strict=hit, aliases=relaxed))
            counts["complete"] += all(r["strict"] for r in refs)
            scores.setdefault(qid, {})[arm] = refs
        totals[arm] = dict(counts)
    hashes = {p.name: digest(p.read_bytes()) for p in (paper_file, task_file, Path(__file__),
              ROOT/"research/reading.py", ROOT/"paperlens/ranking/features.py")}
    print(json.dumps(dict(python=platform.python_version(), pymupdf=pymupdf.VersionBind,
                          hashes=hashes, totals=totals, denominators=dict(selected=81, refs=20, questions=9),
                          scores=scores, choices=choices, quotes=quotes, files=files),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
