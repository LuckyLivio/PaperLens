"""Fingerprint the installed official-registry Hugging Face model assets."""

import argparse
import hashlib
import json
from pathlib import Path


REPOS = {
    "MinerU-4_models_onnx": ("opendatalab/MinerU-4_models_onnx", ".mineru_files.json"),
    "MinerU2.5-Pro-2605-1.2B-GGUF": (
        "jinzhenj/MinerU2.5-Pro-2605-1.2B-GGUF", ".mineru_complete",
    ),
}


def repo_provenance(model_dir: Path, name: str) -> dict:
    repository, manifest_file = REPOS[name]
    repo = model_dir / name
    files = json.loads((repo / manifest_file).read_text(encoding="utf-8"))["files"]
    revisions = set()
    assets = {}
    for relative, size in sorted(files.items()):
        asset = repo / relative
        hf_meta = repo / ".cache" / "huggingface" / "download" / (relative + ".metadata")
        revision, etag, _ = hf_meta.read_text(encoding="utf-8").splitlines()
        if asset.stat().st_size != size:
            raise ValueError(f"{asset} size does not match the MinerU marker")
        revisions.add(revision)
        with asset.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if len(etag) == 64 and digest != etag:
            raise ValueError(f"{asset} SHA-256 does not match Hugging Face download metadata")
        assets[relative] = {"bytes": size, "sha256": digest}
    if len(revisions) != 1:
        raise ValueError(f"{repository} contains files from more than one revision")
    return {"repository": repository, "revision": revisions.pop(), "assets": assets}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="PaperLens parser home directory")
    parser.add_argument("evidence", type=Path, help="Directory for the model evidence JSON")
    parser.add_argument("--tier", choices=("basic", "standard"), default="standard")
    args = parser.parse_args()
    models = args.cache / "mineru" / "models"
    names = list(REPOS) if args.tier == "standard" else ["MinerU-4_models_onnx"]
    repositories = [repo_provenance(models, name) for name in names]
    args.evidence.mkdir(parents=True, exist_ok=True)
    for tier, used in {args.tier: repositories, "basic": repositories[:1]}.items():
        raw = json.dumps({"repositories": used}, indent=2) + "\n"
        for target in (args.cache / f"models-{tier}.json", args.evidence / f"models-{tier}.json"):
            temporary = target.with_suffix(".pending.json")
            temporary.write_text(raw, encoding="utf-8")
            temporary.replace(target)
    print(json.dumps([
        {key: repo[key] for key in ("repository", "revision")} for repo in repositories
    ], indent=2))


if __name__ == "__main__":
    main()
