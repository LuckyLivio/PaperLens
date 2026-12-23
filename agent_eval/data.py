"""Curate paired, numeric evidence questions from open, versioned ACL abstracts."""
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parent
CACHE = BASE.parent / ".local/agent_eval"
REV = "61f318d"
HASH = {
    "2024": "79ba5e706bd5f57d5d57ae53a268e3274b1f23b1dd4152134fe7fd3b4469189b",
    "2025": "fe2e8778248553bf829a4893e3240af1a2b59f6f54c76f1c4a12159e9b6b0a42",
}
MISSING = [
    "energy measurements in joules per query",
    "decoding throughput in tokens per second",
    "peak memory measurements in GiB",
    "latency measurements in milliseconds per prediction",
    "numbers of server CPU cores",
]


def load(year):
    path = CACHE / f"{year}.xml"
    url = f"https://raw.githubusercontent.com/acl-org/acl-anthology/{REV}/data/xml/{year}.semeval.xml"
    if not path.exists():
        with urlopen(url, timeout=20) as response:
            data = response.read(2_000_000)
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASH[year]:
        raise ValueError(f"Unexpected ACL XML version for {year}")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    root = ET.fromstring(data)
    volume = root.find("volume")
    assert volume.findtext("meta/publisher") == "Association for Computational Linguistics"
    return {paper.get("id"): paper for paper in volume.findall("paper")}


def paper(year, xml):
    title = "".join(xml.find("title").itertext())
    abstract = "".join(xml.find("abstract").itertext())
    authors = [" ".join((a.findtext(k) or "").strip() for k in ("first", "last")).strip()
               for a in xml.findall("author")]
    pid = f"{year}.semeval-1.{xml.get('id')}"
    return dict(id=pid, title=title, abstract=abstract, authors=authors,
                url=f"https://aclanthology.org/{pid}/", doi=xml.findtext("doi"),
                license="https://creativecommons.org/licenses/by/4.0/")


def reference(p, value):
    start = p["abstract"].index(value)
    assert p["abstract"].count(value) == 1, (p["id"], value)
    return dict(paper_id=p["id"], value=value.replace(" %", "%"), start=start, end=start+len(value))


def prepare():
    sources = {year: load(year) for year in HASH}
    ids = set()
    rows = {"dev": [], "test": []}
    for line in (BASE / "pairs.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        split, year, task, a, value_a, b, value_b, measure = line.split(" ", 7)
        docs = [paper(year, sources[year][key]) for key in (a, b)]
        for p in docs:
            assert p["id"] not in ids
            ids.add(p["id"])
            assert re.search(r"(?i)task\s*" + task + r"\b", p["title"]), p["title"]
        names = " and ".join(re.split(r"(?i)\s+(?:at|on|)\s*SemEval", p["title"])[0] for p in docs)
        refs = [reference(p, value.replace("_", " ")) for p, value in zip(docs, (value_a, value_b))]
        n = len(rows[split]) + 1
        topic = f"What {measure} do {names} report in SemEval {year} task {task}? Cite each abstract."
        rows[split].append(dict(id=f"{split}-{n:02d}", topic=topic, papers=docs, refs=refs))
    for split, cases in rows.items():
        negatives = []
        for i, row in enumerate(cases[::5]):
            # Same corpus as an answerable question, but no measurements of this type.
            measure = MISSING[i % len(MISSING)]
            assert all(not re.search(r"(?i)joules|tokens per|GiB|milliseconds|CPU cores", p["abstract"])
                       for p in row["papers"])
            prompt = f"What {measure} do " + row["topic"].split(" do ", 1)[1]
            negatives.append(dict(id=f"{split}-missing-{i+1:02d}", topic=prompt, papers=row["papers"], refs=[]))
        cases.extend(negatives)
        path = BASE / f"{split}.jsonl"
        data = "".join(json.dumps(c, ensure_ascii=False)+"\n" for c in cases).encode()
        path.write_bytes(data)
        print(path, len(cases), hashlib.sha256(data).hexdigest())


def cases(split):
    for line in (BASE / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        yield json.loads(line)


def inputs(case):
    return case["topic"], [{k: p[k] for k in ("id", "title", "abstract")} for p in case["papers"]]


if __name__ == "__main__":
    prepare()
