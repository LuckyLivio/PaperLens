"""Verify an archived public PDF parse and stage it for a fresh browser upload."""

from argparse import ArgumentParser
import os
import re
from pathlib import Path
import shutil

from paperlens.app import Library, ROOT
from scripts.v2_pdf_regression import FIXTURE, digest, load_json, paragraph_sources, write_json


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--tier", choices=("standard", "basic"), default="standard")
    args = cli.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9-]+", args.tag):
        raise ValueError("Invalid isolated browser run tag")
    spec = next(item for item in load_json(FIXTURE)["documents"] if item["tier"] == args.tier)
    cache = Path(os.environ.get("PAPERLENS_CACHE", "E:/PaperLensCache"))
    pdf = cache / "parser" / "papers" / spec["filename"]
    source = ROOT / spec["parse_directory"]
    document_json = source / "document.json"
    parsed = load_json(document_json)
    assert digest(pdf) == parsed["id"] == spec["sha256"]
    assert digest(document_json) == spec["parser_document_sha256"]
    assert parsed["parser"]["name"] == "MinerU" and parsed["parser"]["tier"] == spec["tier"]
    links = paragraph_sources(parsed, spec, pdf)
    run = ROOT / ".local" / "phase08-workbench" / args.tag
    run.mkdir(parents=True)
    library = Library(
        run / "library", spec["tier"], ROOT / ".venv-parser" / "Scripts" / "python.exe",
        ROOT / "artifacts" / "model", None, cache, ROOT / "artifacts" / "v2" / "models",
    )
    target = library.output_dir(spec["sha256"])
    target.mkdir(parents=True)
    for file in (document_json, source / "raw.zip"):
        shutil.copyfile(file, target / file.name)
    write_json(run / "stage.json", {
        "pdf_sha256": spec["sha256"], "parser_document_sha256": spec["parser_document_sha256"],
        "cache_profile": library.profile, "tier": spec["tier"], "gold_source_check": links,
    })
    print(f"Staged hash-matched MinerU {args.tier} cache and verified {len(links)} PDF source anchors.")


if __name__ == "__main__":
    main()
