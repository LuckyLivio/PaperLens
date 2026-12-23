"""Rebuild the public evidence excerpts. No retrieval-model outputs are used."""
from pathlib import Path
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from urllib.request import urlopen
from functools import lru_cache

import pymupdf
from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent
CACHE = BASE.parent / "artifacts/general_eval/cache"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
DEV = {
    "pruning": "benbaki23a gadhikar23a nova23a",
    "robotics": "jiang23b ma23b seo23a",
    "conformal": "bhatnagar23a zaffran23a humbert23a",
}
TEST = {
    "segmentation": "ding23c luo23a liang23h",
    "vision-transformers": "dehghani23a hatamizadeh23a ryali23a",
    "detection": "cui23f dong23b kaul23a",
    "sound": "liu23f huang23i mo23b",
    "speech": "radford23a le23a raffel23a",
    "pde": "liu23o takamoto23a sun23o",
    "gnn": "guo23i hansen23a xue23c",
    "summary": "21-536 23-344 23-844",
    "translation": "21-267 23-599 24-712",
    "retrieval": "24-9 24-59 24-702",
    "grammar": "21-462 23-380 24-96",
    "database": "07932 01945 05149",
    "storage": "00890 00830 08846",
    "parallel": "00357 07895 08295",
    "astronomy": "03067 02641 05296",
}
PMLR = "https://proceedings.mlr.press/v202/"


def read(name, url):
    dest = CACHE / name
    if not dest.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=45) as response:
            data = response.read(48*1024**2+1)
        if len(data) > 48*1024**2:
            raise ValueError(name)
        dest.write_bytes(data)
    return dest.read_bytes()


def clean(text):
    return " ".join(re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text.replace("\u00ad","")).split())


def metadata(k):
    if "-" in k:
        year = int("20"+k[:2])
        volume = ET.fromstring(read(f"acl{year}",
            f"https://raw.githubusercontent.com/acl-org/acl-anthology/61f318d/data/xml/{year}.acl.xml")).find("volume[@id='long']")
        assert volume.findtext("meta/publisher") == "Association for Computational Linguistics"
        paper = volume.find(f"paper[@id='{k[3:]}']")
        url = f"https://aclanthology.org/{year}.acl-long.{k[3:]}"
        return dict(doi=paper.findtext("doi"), title="".join(paper.find("title").itertext()),
                    authors=[" ".join(a.findtext(i,"") for i in ("first","last")) for a in paper.findall("author")],
                    abstract=clean("".join(paper.find("abstract").itertext())), url=url+"/", pdf_url=url+".pdf",
                    year=year, publication="Proceedings of ACL")
    if k.isdigit():
        doi = "10.21105/joss."+k
        ref = json.loads((BASE/"joss.json").read_text(encoding="utf8"))[k]
        return dict(doi=doi, abstract="", url="https://joss.theoj.org/papers/"+doi, **ref,
                    pdf_url=f"https://www.theoj.org/joss-papers/joss.{k}/{doi}.pdf",
                    publication="Journal of Open Source Software")
    url = PMLR+k+".html"
    page = BeautifulSoup(read(k+".html",url), "html.parser", from_encoding="utf8")
    tags = lambda name: [i["content"] for i in page.select(f'meta[name=citation_{name}]')]
    return dict(doi="",title=tags("title")[0],authors=tags("author"),year=2023,url=url,
                abstract=clean(page.select_one("#abstract").get_text(" ",strip=True)),
                pdf_url=tags("pdf_url")[0],publication="Proceedings of the 40th International Conference on Machine Learning, PMLR 202")


def record(k):
    meta = metadata(k)
    pdf = read(k+".pdf",meta["pdf_url"])
    blocks = [dict(text=t,page=0,kind="abstract") for t in
              re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])',meta["abstract"]) if t]
    with pymupdf.open(stream=pdf,filetype="pdf") as doc:
        pages = len(doc)
        if k.isdigit():
            assert meta["doi"] in doc[0].get_text()
            meta["title"] = doc.metadata["title"]
        alltext = "\n".join(p.get_text() for p in doc)
        layout = []
        if pages >= 16:
            layout.append("long")
        for label, pattern in [("figure",r"(?i)\bfigure\s+1[:.]"),("table",r"(?i)\btable\s+1[:.]"),
                               ("appendix",r"(?i)\bappendix\b|supplementary material")]:
            if re.search(pattern, alltext):
                layout.append(label)
        for number in sorted(set([1,2, min(4,pages),max(1,pages//2),pages])):
            page = doc[number-1]
            lines = []
            sides = set()
            for x,y,r,b,raw,*extra in page.get_text("blocks"):
                line = clean(re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", raw))
                if len(line)<90 or len(line)>1800 or line.count(" ")<12:
                    continue
                if r < page.rect.width*.54:
                    sides.add("left")
                if x > page.rect.width*.47:
                    sides.add("right")
                if not line.startswith(("DOI:", "Published:", "License", "Copyright")):
                    lines.append(line)
            if len(sides)==2 and "two-column" not in layout:
                layout.append("two-column")
            for line in lines[:(5 if k.isdigit() else 1)]:
                blocks.append(dict(text=line,page=number,kind="text"))
        return dict(id=k,**meta,pages=pages,blocks=blocks,layout=layout,
                    sha256=hashlib.sha256(pdf).hexdigest(),license=LICENSE)


def save(path, rows):
    data="".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows).encode()
    (BASE/path).write_bytes(data)
    print(path, len(rows),len(data),hashlib.sha256(data).hexdigest())


def build(split):
    groups=DEV if split=="dev" else TEST
    papers={k:record(k) for keys in groups.values() for k in keys.split()}
    save(split+"_papers.jsonl",[papers[k] for k in sorted(papers)])
    return papers


if __name__=="__main__":
    import sys
    build(sys.argv[1])
