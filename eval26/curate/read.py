"""Read selected publisher blocks and their physical table labels during annotation."""

import argparse
import re

import pymupdf

from .extract import draft
from .sources import CACHE, GROUPS


def inspect(
    group,
    papers="abc",
    match="",
    pages="",
    indices="",
    length=700,
    cells=False,
    abstract=False,
):
    pids = GROUPS[group][1].split()

    def expand(values):
        result = set()
        for item in values.split(","):
            if item:
                start, _, end = item.partition("-")
                result.update(range(int(start), int(end or start) + 1))
        return result

    pages, indices = expand(pages), expand(indices)
    for name in papers:
        pid = pids["abc".index(name)]
        paper, coords = draft(pid)
        print(name, pid, paper["title"])
        if abstract:
            print(paper["abstract"])
        if not cells:
            for idx, b in enumerate(paper["blocks"]):
                if (
                    (not pages or b["page"] in pages)
                    and (not indices or idx in indices)
                    and re.search(match, b["text"], re.IGNORECASE)
                ):
                    print(f"{name}{idx} p{b['page']} {b['text'][:length]}")
            continue
        with pymupdf.open(CACHE / (pid + ".pdf")) as doc:
            for page in doc:
                if pages and page.number + 1 not in pages:
                    continue
                raw_map = {
                    s["raw_block"]: i
                    for i, bb in enumerate(coords)
                    if paper["blocks"][i]["page"] == page.number + 1
                    for s in bb
                }
                lines = {}
                for n, (x, y, _, _, word, block, *_) in enumerate(
                    page.get_text("words")
                ):
                    if indices and raw_map.get(block) not in indices:
                        continue
                    if not re.search(match, word, re.IGNORECASE):
                        continue
                    rows = [i for i in lines if abs(i - y) < 2]
                    lines.setdefault(rows[0] if rows else round(y), []).append(
                        (x, n, word)
                    )
                for y, line in sorted(lines.items()):
                    print(
                        f"p{page.number + 1} y{y}",
                        " ".join(f"{n}:{w}({round(x)})" for x, n, w in sorted(line)),
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("papers", nargs="?", default="abc")
    parser.add_argument("--match", default="")
    parser.add_argument("--pages", default="")
    parser.add_argument("--indices", default="")
    parser.add_argument("--length", type=int, default=700)
    parser.add_argument("--cells", action="store_true")
    parser.add_argument("--abstract", action="store_true")
    inspect(**vars(parser.parse_args()))
