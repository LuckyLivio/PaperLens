"""Verify frozen PMLR 235 inputs. Fetch only missing, checksum-pinned official PDFs."""

from hashlib import sha256
from pathlib import Path
import json
import re
import time
from urllib.request import HTTPRedirectHandler, build_opener

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGET = ROOT / ".local" / "quality22"
LIMIT = 48 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def norm(title):
    return re.sub("[^a-z0-9]", "", title.lower())


def check_disjoint(entries):
    """Check identities, not task answers. Never inspect held-out rubrics."""
    titles = {norm(r["title"]) for r in entries}
    hashes = {r["sha256"] for r in entries}
    if not len(entries) == len(hashes) == len(titles):
        raise ValueError("Duplicate inputs")
    for path in [
        *sorted((ROOT / "general_eval").glob("*_papers.jsonl")),
        ROOT / "eval22" / "heldout" / "papers.jsonl",
    ]:
        if not path.exists():
            print(path.relative_to(ROOT), "not available for cross-check")
            continue
        count = 0
        with path.open(encoding="utf8") as source:
            for line in source:
                ref = json.loads(line)
                if ref["sha256"] in hashes or norm(ref["title"]) in titles:
                    raise ValueError(f"Source collision in {path.name}")
                count += 1
        print(path.relative_to(ROOT), count, "references, no title or SHA-256 collision")
    for name in ("sources.json", "synthesis-sources.json"):
        if any(r["sha256"] in hashes for r in json.loads((HERE / name).read_text(encoding="utf8"))):
            raise ValueError(f"Demo collision in {name}")


def fetch(entries, target, volume, year):
    target.mkdir(parents=True, exist_ok=True)
    opener = build_opener(NoRedirect)
    for entry in entries:
        key = entry["id"]
        url = f"https://raw.githubusercontent.com/mlresearch/v{volume}/main/assets/{key}/{key}.pdf"
        if not re.fullmatch(f"[a-z]+{year}[a-z]+", key) or url != entry["url"]:
            raise ValueError(f"Expected the official PMLR {volume} asset path")
        path = target / (key + ".pdf")
        cached = path.exists()
        if cached:
            data = path.read_bytes()
        else:
            time.sleep(1)
            with opener.open(url, timeout=90) as response:
                data = response.read(LIMIT + 1)
        if not data.startswith(b"%PDF-") or len(data) > LIMIT or sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unexpected file or changed PDF for {key}")
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if not 0 < len(pdf) == entry["pages"] <= 150:
                raise ValueError(f"Page count mismatch for {key}")
        if not cached:
            with path.open("xb") as out:
                out.write(data)
        print(key, entry["pages"], "pages", entry["sha256"])


if __name__ == "__main__":
    entries = json.loads((HERE / "quality22-sources.json").read_text(encoding="utf8"))
    check_disjoint(entries)
    fetch(entries, TARGET, 235, 24)
