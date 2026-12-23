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
CACHE = ROOT / "artifacts/eval23/cache"

GROUPS = {
    "battery": ("energy_storage", "joss-07474 joss-06236 joss-04051"),
    "optics": ("optical_engineering", "joss-05478 joss-09734 joss-01352"),
    "orbital": ("orbital_dynamics", "joss-06756 joss-08550 joss-07009"),
    "snow": ("cryosphere", "joss-01699 joss-08973 joss-01018"),
    "geospatial": ("cartography", "joss-09497 joss-03414 joss-10812"),
    "econometrics": ("economics", "joss-03496 joss-01038 joss-06441"),
    "geodesy": ("general_relativity", "joss-08765 joss-07273 joss-06587"),
    "acoustics": ("acoustics", "joss-11111 joss-03740 joss-06390"),
    "transport": ("optimal_transport", "v238-lin24a v238-le24a"),
    "gaussian": ("regression", "v238-tighineanu24a v238-wu24d v238-li24o"),
    "variational": (
        "probabilistic_inference",
        "v238-kim24a v238-shao24a v238-hotti24a",
    ),
    "touch": ("tactile_perception", "v229-oller23a v229-guzey23a v229-yu23c"),
    "walking": ("legged_locomotion", "v229-tang23a v229-widmer23a v229-defazio23a"),
}
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
JOSS = "https://joss.theoj.org/papers/"
ARCHIVE = "https://raw.githubusercontent.com/openjournals/joss-papers/6119c904c1fbce4d014994e759a884ad840bcd75/"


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
                if len(data) > 48 * 1024 * 1024 or (
                    name.endswith(".pdf") and not data.startswith(b"%PDF-")
                ):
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
        xml = ElementTree.fromstring(
            read(cluster + ".xml", JOSS + "search.atom?q=" + cluster)
        )
        match = next(
            p for p in xml.findall("{*}entry") if p.findtext("{*}content/{*}doi") == doi
        )
        info = match.find("{*}content")
        if info.findtext("{*}state") != "accepted":
            raise ValueError(pid)
        authors = [
            clean(
                " ".join(
                    a.findtext("{*}" + k, "")
                    for k in ("given_name", "middle_name", "last_name")
                )
            )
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
        "v229": ("CoRL 2023, PMLR 229", 2023),
        "v238": ("AISTATS 2024, PMLR 238", 2024),
    }[series]
    PMLR = f"https://proceedings.mlr.press/{series}/"
    url = PMLR + pid + ".html"
    page = BeautifulSoup(read(pid + ".html", url), "html.parser", from_encoding="utf8")

    def tags(name):
        return [e["content"] for e in page.select(f"meta[name=citation_{name}]")]

    return {
        "title": clean(tags("title")[0]),
        "authors": tags("author"),
        "doi": "",
        "url": url,
        "pdf_url": PMLR + pid + "/" + pid + ".pdf",
        "year": year,
        "publication": conf,
        "abstract": clean(page.select_one("#abstract").get_text(" ", strip=True)),
    }


def article(job):
    cluster, pid = job
    meta = metadata(pid, cluster)
    data = read(pid + ".pdf", meta["pdf_url"])
    return dict(
        id=pid, **meta, sha256=hashlib.sha256(data).hexdigest(), license=LICENSE
    ), data


def jobs():
    return [
        (cluster, pid) for cluster, (_, keys) in GROUPS.items() for pid in keys.split()
    ]


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(2) as pool:
        for m, d in pool.map(article, jobs()):
            print(m["id"], len(d), m["title"][:55], flush=True)
