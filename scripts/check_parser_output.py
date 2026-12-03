"""Verify a real normalized parse against its PDF and render a locator sample."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw
import pymupdf


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.casefold()))


def box_in_points(box: list[float], rect: pymupdf.Rect) -> pymupdf.Rect:
    x0, y0, x1, y1 = box
    return pymupdf.Rect(x0 * rect.width, y0 * rect.height, x1 * rect.width, y1 * rect.height)


def check(source: Path, document_path: Path, output: Path, require_visual: bool) -> dict:
    document = json.loads(document_path.read_text(encoding="utf-8"))
    with source.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == document["id"]
    blocks = {block["block_id"]: block for block in document["blocks"]}
    assert len(blocks) == len(document["blocks"])
    assert document["paragraphs"]
    counts = Counter(block["type"] for block in blocks.values())
    if require_visual:
        assert document["parser"]["name"] == "MinerU"
        assert any(block.get("latex") and block["location"]["bbox"] for block in blocks.values())
        assert any(block.get("table_rows") and block["location"]["bbox"] for block in blocks.values())
    verified = []
    with pymupdf.open(source) as pdf:
        assert len(pdf) == document["source"]["page_count"]
        for paragraph in document["paragraphs"]:
            for location in paragraph["sources"]:
                block = blocks[location["block_id"]]
                assert block["location"] == location
                if not location["bbox"]:
                    continue
                page = pdf[location["page_index"]]
                assert 0 <= location["page_index"] < len(pdf)
                visible = box_in_points(location["bbox"], page.rect)
                source_rect = visible * page.derotation_matrix
                original = page.get_textbox(source_rect + (-2, -2, 2, 2))
                extraction_vocabulary = words(block["text"])
                original_vocabulary = words(original)
                if len(extraction_vocabulary) < 12:
                    continue
                match = len(extraction_vocabulary & original_vocabulary) / len(extraction_vocabulary)
                verified.append((match, len(extraction_vocabulary), block, original))
        verified.sort(key=lambda item: (-item[0], -item[1], item[2]["block_id"]))
        assert verified and verified[0][0] >= 0.7, "No sufficient PDF text overlap at a source location"
        score, _, sample, source_text = verified[0]
        page = pdf[sample["location"]["page_index"]]
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.75, 1.75), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples).convert("RGBA")
        overlay = Image.new("RGBA", image.size)
        ink = ImageDraw.Draw(overlay)
        x0, y0, x1, y1 = sample["location"]["bbox"]
        ink.rectangle((x0 * image.width, y0 * image.height, x1 * image.width, y1 * image.height),
                      fill=(45, 91, 201, 36), outline=(45, 91, 201, 255), width=4)
        output.mkdir(parents=True, exist_ok=True)
        Image.alpha_composite(image, overlay).convert("RGB").save(output / "original-locator.png")
        summary = {
            "document_id": document["id"],
            "parser": document["parser"],
            "block_counts": dict(sorted(counts.items())),
            "paragraphs": len(document["paragraphs"]),
            "source_text_location": sample["location"],
            "source_text_excerpt": " ".join(source_text.split()[:20]),
            "source_token_overlap": score,
            "blocks_with_enough_text": len(verified),
            "blocks_with_overlap_70_percent": sum(item[0] >= 0.7 for item in verified),
        }
    (output / "parse-check.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("document", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-visual", action="store_true")
    args = parser.parse_args()
    result = check(args.source, args.document, args.output, args.require_visual)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
