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
CACHE = ROOT / "artifacts/eval22/cache"

GROUPS = {
    "seismic": ("seismology", "02565 06840 06768"),
    "hydrology": ("water_resources", "06623 06752 05446"),
    "ocean": ("physical_oceanography", "02425 06742 07942"),
    "wind": ("wind_energy", "04852 02171 05464"),
    "solar": ("solar_energy", "01865 00884 06984"),
    "music": ("music_theory", "00981 03784 06002"),
    "archaeology": ("archaeology", "01821 04335 05811"),
    "diffraction": ("materials_science", "03546 02381 06024"),
    "traffic": ("transportation", "04593 07617 10619"),
    "climate": ("climatology", "05415 06426 00360"),
    "optimization": ("numerical_optimization", "00615 05320 09467"),
    "coreference": ("computational_linguistics", "22-91 22-199 22-519"),
    "word_senses": ("computational_linguistics", "22-323 22-324 22-325"),
    "tabular": ("machine_learning", "chen23c zhu23k montanari23a"),
    "view_synthesis": ("computer_vision", "fu23b gu23a kwak23a"),
    "memory_scheduling": ("ml_systems", "geiping23a kim23l sheng23a"),
}
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
JOSS = "https://joss.theoj.org/papers/"
ARCHIVE = "https://raw.githubusercontent.com/openjournals/joss-papers/6119c904c1fbce4d014994e759a884ad840bcd75/"
ACL = "https://raw.githubusercontent.com/acl-org/acl-anthology/61f318d/data/xml/2022.acl.xml"
PMLR = "https://proceedings.mlr.press/v202/"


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
    if pid.isdigit():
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
    if pid.startswith("22-"):
        xml = ElementTree.fromstring(read("acl.xml", ACL))
        volume = xml.find("volume[@id='long']")
        if (
            volume.findtext("meta/publisher")
            != "Association for Computational Linguistics"
        ):
            raise ValueError(pid)
        item = volume.find(f"paper[@id='{pid[3:]}']")
        url = f"https://aclanthology.org/2022.acl-long.{pid[3:]}"
        authors = [
            clean(" ".join(a.findtext(k, "") for k in ("first", "last")))
            for a in item.findall("author")
        ]
        return {
            "title": clean("".join(item.find("title").itertext())),
            "authors": authors,
            "doi": item.findtext("doi"),
            "url": url + "/",
            "pdf_url": url + ".pdf",
            "year": 2022,
            "abstract": clean("".join(item.find("abstract").itertext())),
            "publication": "Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics",
        }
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
        "year": 2023,
        "publication": "ICML 2023, PMLR 202",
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
