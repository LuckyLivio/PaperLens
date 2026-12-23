"""Resolve published article metadata. Only explicitly listed public papers are downloaded."""

import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
CACHE = ROOT / ".local/agent25/heldout"

GROUPS = {
    "color": ("perceptual_palettes", "joss-08936 joss-07120"),
    "survey": ("questionnaire_methods", "joss-00690 joss-08382 joss-06181"),
    "sports": ("sports_analytics", "joss-04588 joss-04362 joss-06849"),
    "linguistics": ("linguistic_annotation", "joss-04825 joss-04140 joss-02989"),
    "qualitative": ("qualitative_research", "joss-03522 joss-02506 joss-05135"),
    "workflow": ("scientific_workflows", "joss-05995 joss-03274 joss-00737"),
    "symbolic": ("symbolic_regression", "v202-bendinelli23a v202-kamienny23a"),
    "outliers": ("anomaly_detection", "v202-li23d v202-chu23b v206-kumagai23a"),
    "selection": ("feature_selection", "v202-cohen23b v202-covert23a"),
    "payoffs": ("game_equilibria", "v202-duan23d v202-gerstgrasser23a"),
    "weak_labels": ("semi_supervised_learning", "v202-jia23a v206-huang23c"),
    "spiking": ("spiking_networks", "v202-deng23d v206-lee23b"),
    "multitask": ("multi_task_learning", "v202-dimitriadis23a v216-dai23a"),
    "curvature": ("hyperbolic_representations", "v202-desai23a v206-nikolentzos23a"),
}
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
JOSS = "https://joss.theoj.org/papers/"
ARCHIVE = (
    "https://raw.githubusercontent.com/openjournals/joss-papers/6119c904c1fbce4d014994e759a884ad840bcd75/"
)


def read(name, url):
    CACHE.mkdir(parents=True, exist_ok=True)
    if not (CACHE / ".gitignore").exists():
        (CACHE / ".gitignore").write_text("*\n", encoding="utf-8")
    path = CACHE / name
    if not path.exists():
        for attempt in range(2):
            try:
                with urlopen(url, timeout=25) as reply:
                    data = reply.read(48 * 1024 * 1024 + 1)
                if len(data) > 48 * 1024 * 1024 or (name.endswith(".pdf") and not data.startswith(b"%PDF-")):
                    raise ValueError(f"Unexpected response for {name}")
                path.write_bytes(data)
                break
            except OSError as exc:
                if attempt or getattr(exc, "code", None) in (403, 404, 429):
                    raise
                time.sleep(2)
        time.sleep(0.25)
    return path.read_bytes()


def clean(text):
    return " ".join(text.replace("\u00ad", "").split())


def metadata(pid, cluster, frozen=True):
    series, pid = pid.split("-", 1)
    if series == "joss":
        doi = "10.21105/joss." + pid
        snapshot = BASE / "joss_records.json"
        # Search results change over time. The stable publisher PDFs are still
        # fetched and their first-page DOIs matched on every rebuild.
        if frozen and snapshot.exists():
            entry = json.loads(snapshot.read_bytes())[pid]
            return {
                "title": entry["title"],
                "doi": doi,
                "authors": entry["authors"],
                "year": entry["year"],
                "url": JOSS + doi,
                "abstract": "",
                "publication": "Journal of Open Source Software",
                "pdf_url": ARCHIVE + f"joss.{pid}/10.21105.joss.{pid}.pdf",
            }
        xml = ElementTree.fromstring(read(cluster + ".xml", JOSS + "search.atom?q=" + cluster))
        match = next(p for p in xml.findall("{*}entry") if p.findtext("{*}content/{*}doi") == doi)
        info = match.find("{*}content")
        if info.findtext("{*}state") != "accepted":
            raise ValueError(pid)
        authors = [
            clean(" ".join(a.findtext("{*}" + k, "") for k in ("given_name", "middle_name", "last_name")))
            for a in info.findall("{*}authors/{*}author")
        ]
        return {
            "title": clean(match.findtext("{*}title")),
            "doi": doi,
            "authors": authors,
            "year": int(info.findtext("{*}year")),
            "url": JOSS + doi,
            "abstract": "",
            "publication": "Journal of Open Source Software",
            "pdf_url": ARCHIVE + f"joss.{pid}/10.21105.joss.{pid}.pdf",
        }
    conf, year = {
        "v202": ("ICML 2023, PMLR 202", 2023),
        "v206": ("AISTATS 2023, PMLR 206", 2023),
        "v216": ("UAI 2023, PMLR 216", 2023),
    }[series]
    PMLR = f"https://proceedings.mlr.press/{series}/"
    url = PMLR + pid + ".html"
    page = BeautifulSoup(read(pid + ".html", url), "html.parser", from_encoding="utf8")

    def tags(name):
        return [e["content"] for e in page.select(f"meta[name=citation_{name}]")]

    pdf = PMLR + f"{pid}/{pid}.pdf"
    if not any(link.get("href") == pdf for link in page.select("a")):
        raise ValueError(f"Publisher PDF link not found for {pid}")
    return {
        "title": clean(tags("title")[0]),
        "authors": tags("author"),
        "doi": "",
        "url": url,
        "pdf_url": pdf,
        "year": year,
        "publication": conf,
        "abstract": clean(page.select_one("#abstract").get_text(" ", strip=True)),
    }


def article(job):
    cluster, pid = job
    meta = metadata(pid, cluster)
    data = read(pid + ".pdf", meta["pdf_url"])
    return dict(id=pid, **meta, sha256=hashlib.sha256(data).hexdigest(), license=LICENSE), data


def jobs():
    return [(cluster, pid) for cluster, (_, keys) in GROUPS.items() for pid in keys.split()]


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        for m, d in pool.map(article, jobs()):
            print(m["id"], len(d), m["title"][:55], flush=True)
