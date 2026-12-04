"""Inspect missing bullet glyphs on the frozen historical PDFs without reading question labels."""

import argparse
import json
from pathlib import Path

from paperlens.pdf_domain.assembly import assemble_document
from paperlens.pdf_domain.list_markers import restore_list_markers
from paperlens.pdf_domain.ranking import token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.ranking.runtime import Ranker

ROOT = Path(__file__).resolve().parents[1]


def documents():
    depth = json.loads((ROOT / "artifacts/v5/integrity.json").read_text(encoding="utf8"))["hashes"]["source.pdf"]
    library = ROOT / ".local/library"
    yield "Depth", next((library / "parsed").glob(depth + "-*/document.json")), library / "pdf" / (depth + ".pdf")
    for index in ("v3/parse_index.json", "v4/external_parse_index.json", "v5/new_parse_index.json"):
        data = json.loads((ROOT / "artifacts" / index).read_text(encoding="utf8"))
        for paper_id, paper in data["documents"].items():
            if paper["document_path"]:
                yield paper_id, Path(paper["document_path"]), Path(paper["pdf_path"])


def audit():
    count = token_counter(Ranker(ROOT / "artifacts/model"))
    results = []
    for paper_id, source, pdf in documents():
        doc = json.loads(source.read_text(encoding="utf8"))
        base = reconstruct_document(doc, count_tokens=count, context_tokens=0)["paragraphs"]
        rows, observations = restore_list_markers(doc, base, pdf)
        if observations:
            archives = doc["parser"].get("chunk_archives") or [source.with_name("raw.zip")]
            units = assemble_document(doc, rows, raw_archives=archives, count_tokens=count)
            blocks = {b["block_id"]: b for b in doc["blocks"]}
            for obs in observations:
                block_id = obs["block_id"]
                obs["mineru_text"] = blocks[block_id]["text"]
                obs["groups"] = [
                    {"id": u["paragraph_id"], "parts": u["assembly_part_count"], "tokens": u["token_count"],
                     "section": u["section_path"], "blocks": [s["block_id"] for s in u["sources"]], "text": u["text"]}
                    for u in units if any(part.get("pdf_list_marker", {}).get("block_id") == block_id
                                          for part in u["original_parts"])]
        results.append({"paper": paper_id, "blocks": len(doc["blocks"]), "restored": observations})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write details to a new file")
    args = parser.parse_args()
    results = audit()
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(results, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(f"{len(results)} PDFs; {sum(len(row['restored']) for row in results)} verified glyphs")
