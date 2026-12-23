"""Verify official ICML 2025 full text, identities and the cells for the UI-only question.

Neither this check nor the browser's grading protocol supplies hints to the backend.
"""
import json

import pymupdf
from fetch_quality22 import HERE, ROOT, check_disjoint
from fetch_quality23 import check_and_fetch


def check_tables():
    # Physical page and row/column evidence were checked on 144 dpi renders.
    # Rectangles below are in PDF points measured from the top-left corner.
    cases = (
        ("galoaa25a", 8, (54, 226, 298, 310), ("SportsMOT", "MOTA", "FPS", "MOTE (Ours) 45.7 50.2 22.2")),
        ("tang25p", 7, (54, 64, 555, 299),
         ("nuScenes test set", "AMOTA", "RECALL↑MOTA", "S2-Track-F (Ours) ViT-L 0.663 0.815 72.3% 0.554")),
        ("zhao25e", 7, (52, 454, 299, 543),
         ("A100", "FPS", "OSTrack (128) 31.2G 92M 94", "+MPT (128) 35.9G 105M 86")),
    )
    for key, page, box, labels in cases:
        with pymupdf.open(ROOT / ".local" / "quality25" / (key+".pdf")) as pdf:
            text = " ".join(pdf[page-1].get_text(clip=pymupdf.Rect(*box)).split())
        for label in labels:
            if label not in text:
                raise ValueError(f"Reinspect {key}, page {page}, {label}")
        print("Verified table region", key, page)


if __name__ == "__main__":
    prior = [HERE / f"quality{v}-sources.json" for v in (23,24)]
    prior += [ROOT / f"eval{v}" / split / "papers.jsonl" for v in (23,24) for split in ("dev","heldout")]
    sources = json.loads((HERE / "quality25-sources.json").read_text(encoding="utf8"))
    check_disjoint(sources)
    check_and_fetch("quality25", extra=prior)
    check_tables()
