"""Acquire only selected public text-layer papers from the official publishers.
The candidate system and its prompt or scoring code are never imported.
"""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from bs4 import BeautifulSoup

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
HELD = BASE.parent / "heldout"
CACHE = ROOT / ".local" / "agent26" / "holdout"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
GROUPS = {
    "codec": ("perceptual_image_compression", "v267-ke25c v267-liang25m v267-wu25e"),
    "image_editing": (
        "drag_based_image_editing",
        "v267-koo25a v267-shi25g v267-xia25d",
    ),
    "test_adaptation": (
        "continual_test_time_adaptation",
        "v267-han25e v267-lee25b v267-zhang25bf",
    ),
    "sequence": (
        "sequential_recommendation",
        "v267-hou25f 2025.acl-long.949 v286-ning25a",
    ),
    "point_clouds": (
        "point_cloud_recognition",
        "v267-ai25a v267-zha25a v267-grande25a",
    ),
    "ts_classification": (
        "time_series_classification",
        "v267-chen25cq v267-liu25by 2025.acl-long.1557",
    ),
    "imbalance": (
        "long_tailed_classification",
        "v267-chen25bb v267-li25dk v267-zhao25v",
    ),
    "preferences": (
        "human_preference_modeling",
        "v267-shen25c v267-feng25g v267-liu25az",
    ),
    "teaming": ("multi_agent_coordination", "v267-jha25b v267-li25dq v267-goel25a"),
    "missing_data": (
        "missing_observations",
        "v267-gorla25a v267-fons25a v260-pachal25a",
    ),
    "sentiment": (
        "aspect_based_sentiment",
        "2025.acl-long.41 2025.acl-long.752 2025.acl-long.913",
    ),
    "emotion": (
        "emotion_recognition",
        "2025.acl-long.102 2025.acl-long.436 2025.acl-long.1148",
    ),
    "temporal_graph": (
        "temporal_knowledge_graphs",
        "2025.acl-long.231 2025.acl-long.473 2025.acl-long.537",
    ),
    "events": (
        "event_discovery",
        "2025.acl-long.233 2025.acl-long.356 2025.acl-long.412",
    ),
    "named_entities": (
        "named_entity_recognition",
        "2025.acl-long.215 2025.acl-long.487 v260-yang25a",
    ),
    "grid": ("electric_power_network_models", "joss-08035 joss-10557 joss-08782"),
    "demography": ("population_estimation", "joss-06097 joss-00803 joss-10335"),
    "waves": ("continuous_gravitational_waves", "joss-04568 joss-03000 joss-00707"),
}
PIDS = [pid for _, ids in GROUPS.values() for pid in ids.split()]
ALLOWED = {
    "proceedings.mlr.press",
    "raw.githubusercontent.com",
    "joss.theoj.org",
    "aclanthology.org",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def clean(text):
    return " ".join(text.replace("\u00ad", "").split())


def lines(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def records(rows):
    """Stable, compact UTF-8 JSON Lines with LF endings for data checksums."""
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")


def json_bytes(data):
    return (
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def urls(pid):
    require(pid in PIDS, "Unknown paper")
    if re.fullmatch(r"v\d+-[-a-z]+25[a-z]+", pid):
        v, key = pid.split("-", 1)
        return (
            f"https://proceedings.mlr.press/{v}/{key}.html",
            f"https://raw.githubusercontent.com/mlresearch/{v}/main/assets/{key}/{key}.pdf",
        )
    if re.fullmatch(r"joss-\d{5}", pid):
        url = "https://joss.theoj.org/papers/10.21105/joss." + pid[-5:]
        return url, url + ".pdf"
    if re.fullmatch(r"2025\.acl-long\.\d+", pid):
        url = "https://aclanthology.org/" + pid
        return url + "/", url + ".pdf"
    raise ValueError(pid)


class PublisherOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect from publisher")


def download(path, url, expected="", offline=False):
    """Bound requests by type, protect prior files and reject changed bytes."""
    require(urlsplit(url).scheme == "https" and urlsplit(url).hostname in ALLOWED, url)
    limit = (48 if path.suffix == ".pdf" else 4) * 1024**2
    present = path.exists()
    if present:
        data = path.read_bytes()
    elif offline:
        raise FileNotFoundError(path)
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                with build_opener(PublisherOnly).open(url, timeout=50) as resp:
                    data = resp.read(limit + 1)
                break
            except OSError as exc:
                if attempt or getattr(exc, "code", 500) < 500:
                    raise
                time.sleep(2)
        time.sleep(0.4)
    require(0 < len(data) <= limit, ("File size", path))
    if path.suffix == ".pdf":
        require(
            data.startswith(b"%PDF-") and b"%%EOF" in data[-8192:],
            ("Malformed PDF", path),
        )
    else:
        require(b"citation_title" in data, ("Missing publisher metadata", path))
    require(not expected or sha(data) == expected, ("Changed bytes", path))
    if not present:
        with path.open("xb") as out:
            out.write(data)
    return data


def article(pid, expected="", offline=False):
    url, pdf_url = urls(pid)
    raw = download(CACHE / (pid + ".html"), url, offline=offline)
    page = BeautifulSoup(raw, "html.parser", from_encoding="utf8")

    def tags(field):
        return [
            clean(e["content"]) for e in page.select(f"meta[name=citation_{field}]")
        ]

    title = tags("title")[0]
    authors = tags("author")
    year = int(tags("publication_date")[0][:4])
    doi = (tags("doi") or [""])[0]
    if pid.startswith("joss-"):
        publication = tags("journal_title")[0]
        require(doi == f"10.21105/joss.{pid[-5:]}", ("DOI", pid))
    elif pid.startswith("2025.acl"):
        publication = tags("conference_title")[0]
        require(doi == "10.18653/v1/" + pid, ("DOI", pid))
    else:
        publication = tags("conference_title")[0] + ", PMLR " + pid.split("-", 1)[0][1:]
    abstract = page.select_one("#abstract, .acl-abstract .acl-markup-paragraphs")
    abstract = clean(abstract.get_text(" ", strip=True)) if abstract is not None else ""
    require(title and authors and all(authors) and 2016 <= year <= 2026, pid)
    require(
        tags("pdf_url") == [pdf_url]
        and any(a.get("href") == pdf_url for a in page.select("a")),
        ("Unverified publisher PDF link", pid, tags("pdf_url")),
    )
    data = download(CACHE / (pid + ".pdf"), pdf_url, expected, offline)
    return {
        "id": pid,
        "title": title,
        "authors": authors,
        "year": year,
        "publication": publication,
        "doi": doi,
        "url": url,
        "pdf_url": pdf_url,
        "license": LICENSE,
        "sha256": sha(data),
        "abstract": abstract,
    }, data


def acquire():
    require(len(PIDS) == len(set(PIDS)), "Duplicate source")
    frozen = HELD / "papers.jsonl"
    checks = {r["id"]: r["sha256"] for r in lines(frozen)} if frozen.exists() else {}

    def one(pid):
        try:
            meta, data = article(pid, checks.get(pid, ""))
            print(pid, len(data), meta["title"][:65], flush=True)
            return True
        except (OSError, ValueError, IndexError) as exc:
            print(pid, repr(exc), flush=True)
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        done = list(pool.map(one, PIDS))
    require(all(done), f"{len(done) - sum(done)} source(s) unavailable")


if __name__ == "__main__":
    acquire()
