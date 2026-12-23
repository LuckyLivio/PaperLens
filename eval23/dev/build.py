"""Build the source pool from public ICML articles. The annotations do not enter this step."""

import hashlib
import json
import re
import time
from pathlib import Path
from urllib.request import urlopen

import pymupdf
from bs4 import BeautifulSoup

from eval22.heldout.extract import group, normalize, split

BASE = Path(__file__).resolve().parent
CACHE = BASE.parents[1] / "artifacts/eval23/dev-cache"
SERIES = "https://proceedings.mlr.press/v119/"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
TOPICS = {
    "fairness": "kim20a martinez20a saha20c",
    "label_noise": "bahri20a han20c jiang20c",
    "federated_optimization": "hamer20a karimireddy20a rothchild20a",
    "contextual_bandits": "foster20a zhou20a si20a",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def title_key(text):
    return re.sub(r"[^a-z0-9]+", "", normalize(text).lower())


def obtain(name, path):
    CACHE.mkdir(parents=True, exist_ok=True)
    if not (CACHE / ".gitignore").exists():
        (CACHE / ".gitignore").write_bytes(b"*\n")
    target = CACHE / name
    if not target.exists():
        with urlopen(SERIES + path, timeout=40) as response:
            raw = response.read(32 * 1024 * 1024)
        if len(raw) >= 32 * 1024 * 1024 or (name.endswith(".pdf") and not raw.startswith(b"%PDF-")):
            raise ValueError(name)
        target.write_bytes(raw)
        time.sleep(0.4)
    return target.read_bytes()


def article(pid):
    page = BeautifulSoup(obtain(pid + ".html", pid + ".html"), "html.parser", from_encoding="utf8")

    def tags(field):
        return [t["content"] for t in page.select(f"meta[name=citation_{field}]")]

    path = f"{pid}/{pid}.pdf"
    if tags("pdf_url")[0].replace("http:", "https:") != SERIES + path:
        raise ValueError(f"Unexpected article URL for {pid}")
    pdf = obtain(pid + ".pdf", path)
    abstract = normalize(page.select_one("#abstract").get_text(" ", strip=True))
    blocks = [{"kind": "abstract", "text": t, "page": 0} for t in split(abstract)]
    start = refs = 0
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        pages = len(doc)
        title = tags("title")[0]
        if pages != int(tags("lastpage")[0]) - int(tags("firstpage")[0]) + 1:
            raise ValueError("Incomplete PDF: " + pid)
        # The publisher index uses "A ... Algorithm" and the PDF uses the plural.
        pdf_title = {"hamer20a": "FedBoost: Communication-Efficient Algorithms for Federated Learning"}
        if title_key(pdf_title.get(pid, title)) not in title_key(doc[0].get_text()):
            raise ValueError("Title mismatch: " + pid)
        for n, pdf_page in enumerate(doc, 1):
            parts = []
            for _, y, _, _, raw, *_ in pdf_page.get_text("blocks"):
                text = normalize(raw)
                if not start:
                    if text == "1. Introduction":
                        start = n
                    else:
                        continue
                if text == "References":
                    refs = n
                    break
                if not text or (n > 1 and y < 50) or re.fullmatch(r"\d{1,4}", text):
                    continue
                if text.startswith(("Proceedings of the 37", "∗Corresponding author")):
                    continue
                parts.append(text)
            blocks.extend({"page": n, "kind": "text", "part": "body", "text": t} for t in group(parts))
            if refs:
                break
    if not refs or start != 1:
        raise ValueError((pid, start, refs))
    return {
        "id": pid,
        "title": title,
        "authors": tags("author"),
        "doi": "",
        "url": SERIES + pid + ".html",
        "pdf_url": SERIES + path,
        "year": 2020,
        "publication": "ICML 2020, PMLR 119",
        "abstract": abstract,
        "license": LICENSE,
        "sha256": digest(pdf),
        "pages": pages,
        "references_start": refs,
        "appendix_start": 0,
        "blocks": blocks,
    }


def save(name, data):
    path = BASE / name
    if path.exists() and path.read_bytes().replace(b"\r\n", b"\n") != data:
        raise ValueError(f"Rebuilt {name} differs from the repository. Inspect before replacing.")
    if not path.exists():
        path.write_bytes(data)
    print(name, digest(data))


def encode(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def main():
    papers = [article(k) for ids in TOPICS.values() for k in ids.split()]
    save("papers.jsonl", encode(papers))
    bibliography = [
        "# ICML 2020 sources",
        "",
        "Copyright © 2020 the respective authors. Article texts and quotations are adapted under",
        (
            f"[CC BY 4.0]({LICENSE}) under the [PMLR publication agreement]"
            "(https://proceedings.mlr.press/pmlr-license-agreement.html)."
        ),
        "Abstracts and PDF text were normalized and split by paragraph and page. Front matter and",
        "references were excluded from the body. The questions and short paraphrases are AI annotations.",
        "Retain attribution and links to the original publications. No endorsement is implied.",
    ]
    for group_name, ids in TOPICS.items():
        bibliography.extend(("", "## " + group_name.replace("_", " ").title(), ""))
        for p in papers:
            if p["id"] not in ids.split():
                continue
            bibliography.append(
                f"- {', '.join(p['authors'])} (2020). [{p['title']}]({p['url']}). "
                f"{p['publication']}. [PDF]({p['pdf_url']})"
            )
    save("SOURCES.md", ("\n".join(bibliography) + "\n").encode())


if __name__ == "__main__":
    main()
