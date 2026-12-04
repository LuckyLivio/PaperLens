"""Draw a reproducible before/after from a verified two-page PDF reconstruction."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pymupdf
from transformers import AutoTokenizer

from paperlens.pdf_domain.reconstruct import reconstruct_document


INK = "#142034"
MUTED = "#54627a"
INDIGO = "#3d4f92"
BACKGROUND = "#f4f6fa"


def render_source(ax, pdf, location):
    page = pdf[location["page_index"]]
    if page.rotation or location["coordinate_space"] != "pdf-rotated-normalized-top-left":
        raise ValueError("The historical figure requires the verified unrotated ROUGE pages")
    scaled = pymupdf.Rect(*(location["bbox"][i] * (page.rect.width if i % 2 == 0 else page.rect.height)
                            for i in range(4)))
    clip = pymupdf.Rect(scaled.x0 - 7, scaled.y0 - 2, scaled.x1 + 7, scaled.y1 + 4) & page.rect
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False)
    pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
    ax.imshow(pixels, extent=(pixmap.x / 2, (pixmap.x + pixmap.width) / 2,
                              (pixmap.y + pixmap.height) / 2, pixmap.y / 2), interpolation="none")
    ax.add_patch(Rectangle((scaled.x0, scaled.y0), scaled.width, scaled.height,
                           facecolor="#6270ca", alpha=.13, edgecolor="none"))
    ax.add_patch(Rectangle((scaled.x0, scaled.y0), scaled.width, scaled.height,
                           fill=False, edgecolor=INDIGO, linewidth=1.15))
    ax.axis("off")
    ax.set_title(f"PDF page {location['page_index'] + 1}   ·   {location['block_id']}",
                 color=INDIGO, loc="left", fontsize=11, pad=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--parsed", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("artifacts/v3/reconstruction_examples.png"))
    args = ap.parse_args()

    doc = json.loads(args.parsed.read_text(encoding="utf-8"))
    if sha256(args.pdf.read_bytes()).hexdigest() != doc["id"]:
        raise ValueError("PDF and MinerU parse hashes disagree")
    model_dir = json.loads(Path("artifacts/model/model.json").read_text(encoding="utf-8"))["embedding_config"]["model_dir"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
    rebuilt = reconstruct_document(doc, count_tokens=count)

    ids = ["p0006-0010", "p0007-0000"]
    raw = {row["paragraph_id"]: row for row in doc["paragraphs"]}
    left, right = (raw[identifier] for identifier in ids)
    joined = next(row for row in rebuilt["paragraphs"] if row["original_paragraph_ids"] == ids)
    original_sources = left["sources"] + right["sources"]
    if joined["sources"] != original_sources or "join_next_page" not in joined["reconstruction_rules"]:
        raise ValueError("The selected cross-page case did not preserve its verified sources")

    left_excerpt = left["text"][left["text"].index("In a separate study"):]
    right_excerpt = right["text"].split(". ", 1)[0] + "."
    bridge = left_excerpt + " " + right_excerpt
    if bridge not in joined["text"]:
        raise ValueError("The requested excerpt is absent from the reconstruction")

    fig = plt.figure(figsize=(12, 7), facecolor=BACKGROUND)
    fig.text(.055, .94, "Restoring a paragraph across PDF pages", color=INK, fontweight="bold", fontsize=22)
    fig.text(.055, .887, "ROUGE · Conclusion · MinerU Basic · original PDF excerpts and source coordinates",
             color=MUTED, fontsize=11)

    first = fig.add_axes([.053, .65, .54, .135])
    second = fig.add_axes([.053, .19, .54, .365])
    with pymupdf.open(args.pdf) as pdf:
        for ax, source in zip((first, second), original_sources):
            render_source(ax, pdf, source)

    fig.text(.62, .79, "Before    2 separate candidates", color=INDIGO, fontweight="bold", fontsize=13)
    fig.text(.62, .737, fill(left_excerpt, 50), color=INK, fontsize=11, va="top", linespacing=1.5)
    fig.text(.62, .652, fill(right_excerpt, 50), color=INK, fontsize=11, va="top", linespacing=1.5)
    fig.add_artist(plt.Line2D([.62, .95], [.528, .528], transform=fig.transFigure, color="#d4daea", lw=1))
    fig.text(.62, .47, "After    1 retrieval candidate", color=INDIGO, fontweight="bold", fontsize=13)
    fig.text(.62, .405, fill(bridge, 50), color=INK, fontsize=11, va="top", linespacing=1.5)
    fig.text(.62, .218, f"{joined['token_count']} Qwen tokens in the full candidate\n"
             "Both source boxes retained", color=MUTED, fontsize=10, va="top", linespacing=1.5)
    fig.text(.055, .078, "Shading shows the MinerU source boxes on the original pages. Text shown is an excerpt.",
             color=MUTED, fontsize=9)
    fig.text(.055, .044, "Source: Chin-Yew Lin · ROUGE (2004).", color=MUTED, fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f"{args.output}: {len(original_sources)} verified PDF sources, {joined['token_count']} tokens")


if __name__ == "__main__":
    main()
