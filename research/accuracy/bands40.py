"""Recover centered block captions."""

from __future__ import annotations

from dataclasses import replace

from . import layout_regions as layout
from .pairs40 import resolve


def _full_titles(frame):
    """A stand-alone table number and centered text in the same PDF block."""
    for block in frame.tp.extractDICT()["blocks"]:
        rows = block.get("lines", [])
        if not 2 <= len(rows) <= 10:
            continue
        lines = [
            frame.span(line["bbox"], "".join(s["text"] for s in line["spans"]).strip())
            for line in rows
        ]
        top = lines[0]
        if not layout.CAPTION.fullmatch(top.text) or top.height <= 0:
            continue
        if len(lines[1].text) < 18 or not lines[-1].text.endswith((".", ":")):
            continue
        for a, b in zip(lines, lines[1:]):
            if (
                not b.text
                or abs(b.x - top.x) > top.height
                or not 0.62 * top.height < b.y - a.y < 1.7 * top.height
                or layout.CAPTION.match(b.text)
            ):
                break
        else:
            title = layout.combine(lines, dehyphenate=True)
            if len(title.text) <= 1300:
                yield top.rect, title


def candidates(frame):
    """Only a continuation above the grid may reduce the measured distance."""
    extra = dict(_full_titles(frame))
    if not extra:
        return resolve(layout.regions(frame))
    outcomes = []
    for r in layout._candidates(frame):
        title = extra.get(r.title.rect)
        if (
            title
            and title.y1 <= r.area[1]
            and 0 <= r.area[1] - title.y1 <= 42
            and layout._overlap(title, r.area[0], r.area[2])
        ):
            r = replace(r, title=title, distance=r.area[1] - title.y1)
        elif title and title.y0 >= r.area[3]:
            r = replace(r, title=title)
        outcomes.append(r)
    return resolve(layout.nearby(outcomes))
