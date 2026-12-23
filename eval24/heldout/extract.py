"""Extract every page of each article. Split prose by page and paragraph."""

import hashlib
import json
import re
import unicodedata
from collections import Counter

import pymupdf

from .sources import BASE, article, clean, jobs


def normalize(raw):
    raw = re.sub(r"\S+@\w+(?:\.\w+)+", "[contact omitted]", raw)
    text = unicodedata.normalize("NFKC", raw).replace("\u00ad", "")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = clean(re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text))
    # Only diagrams in the TeX layer contain these encoded annotations.
    # Keep the human-readable labels and never interpret the payload.
    return re.sub(r'[A-Za-z0-9+/=">]{150,}</latexit>', "", text).strip()


def split(text):
    """Prefer a full sentence. Never silently truncate a long paragraph."""
    while len(text) > 700:
        window = text[:700]
        stops = [m.end() for m in re.finditer(r"[.!?](?=\s+[A-Z0-9])", window) if m.end() >= 180]
        cut = stops[-1] if stops else window.rfind(" ", 200)
        if cut < 1:
            cut = 700
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def group(paragraphs):
    current = ""
    for paragraph in paragraphs:
        for chunk in split(paragraph):
            if current and (len(current) + len(chunk) >= 700 or (len(current) >= 100 and len(chunk) >= 100)):
                yield current
                current = ""
            current = (current + " " + chunk).strip()
    if current:
        yield current


def parse(job):
    meta, data = article(job)
    meta["abstract"] = normalize(meta["abstract"])
    pid = meta["id"]
    joss = pid.startswith("joss-")
    blocks = [{"kind": "abstract", "page": 0, "text": s} for s in split(normalize(meta["abstract"]))]
    # Printed section boundaries checked on the publisher PDFs. Some papers
    # repeat their bibliography after the supplementary sections.
    appendix = {
        "v258-cheshire25a": 12,
        "v258-aoki-sherwood25a": 12,
        "v258-sadiku25a": 13,
        "v258-fumagalli25a": 15,
        "v258-xu25d": 14,
        "v258-chen25e": 12,
        "v258-yao25a": 14,
        "v258-kostic25a": 14,
        "v258-lazzaro25a": 12,
        "v258-gao25g": 14,
        "v270-bauer25a": 12,
        "v270-bhattacharya25a": 12,
        "v270-hirose25b": 14,
        "v270-zhang25e": 13,
    }.get(pid, 0)
    start = refs = appendix_refs = 0
    in_references = False
    in_appendix = False
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if joss and meta["doi"] not in doc[0].get_text().replace(" ", ""):
            raise ValueError(f"DOI mismatch {pid}")
        for n, page in enumerate(doc, 1):
            # A final supplementary figure follows the supplementary references.
            if n == appendix or (pid == "v258-kostic25a" and n == 25):
                in_references = False
                in_appendix = True
            paragraphs = []
            for x, y, r, b, raw, *_ in page.get_text("blocks"):
                text = normalize(raw)
                if not text or re.fullmatch(r"\d{1,4}", text):
                    continue
                if not start:
                    if pid in {"v270-bauer25a", "v270-bhattacharya25a"} and text.startswith("Figure 1:"):
                        start = n
                    elif (
                        joss
                        and text.lower() in ("summary", "introduction", "statement of need", "background")
                    ) or (
                        not joss
                        and re.fullmatch(
                            r"1\.?\s+Introduction",
                            text,
                            re.IGNORECASE,
                        )
                    ):
                        start = n
                    else:
                        continue
                if re.fullmatch(r"(?:references|bibliography)", text, re.IGNORECASE):
                    if in_appendix:
                        appendix_refs = n
                    else:
                        refs = n
                    in_references = True
                    continue
                if in_references:
                    continue
                if joss and (y > 765 or (n == 1 and r < 162)):
                    continue
                if pid.startswith("v258") and n > 1 and y < 50:
                    continue
                if text.startswith(
                    (
                        "Proceedings of the 28",
                        "8th Conference on Robot Learning",
                        "∗These authors contributed equally",
                        "∗Corresponding author",
                    )
                ):
                    continue
                if re.fullmatch(r"Acknowledg(?:e)?ments?", text, re.IGNORECASE):
                    continue
                paragraphs.append(text)
            for text in dict.fromkeys(group(paragraphs)):
                blocks.append(
                    {
                        "kind": "text",
                        "page": n,
                        "text": text,
                        "part": "appendix" if in_appendix else "body",
                    }
                )
        if not refs or start != 1:
            raise ValueError((pid, "unexpected section boundaries", start, refs))
        return dict(
            **meta,
            pages=len(doc),
            references_start=refs,
            appendix_start=appendix,
            appendix_references=appendix_refs,
            supplement_resume=25 if pid == "v258-kostic25a" else 0,
            blocks=blocks,
        )


def save(name, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    dest = BASE / name
    if dest.exists() and (BASE / "manifest.json").exists():
        if dest.read_bytes().replace(b"\r\n", b"\n") != data:
            raise ValueError(f"Do not overwrite sealed data: {name}")
    else:
        dest.write_bytes(data)
    print(name, len(data), hashlib.sha256(data).hexdigest())


def build():
    papers = [parse(job) for job in jobs()]
    print("blocks", Counter(b["kind"] for p in papers for b in p["blocks"]))
    save("papers.jsonl", sorted(papers, key=lambda p: p["id"]))


if __name__ == "__main__":
    build()
