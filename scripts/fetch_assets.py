import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import urllib.request

CACHE = Path(r"E:\PaperLensCache")
META = Path("artifacts")
QWEN_ID = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
QWEN_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "README.md", "model.safetensors")
DATA_FILES = {
    "qasper-train-dev-v0.3.tgz": {"qasper-train-v0.3.json", "qasper-dev-v0.3.json"},
    "qasper-test-and-evaluator-v0.3.tgz": {"qasper-test-v0.3.json"},
}

def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    temp = path.with_suffix(path.suffix + ".part")
    print(f"GET {url} -> {temp}", flush=True)
    with urllib.request.urlopen(url, timeout=90) as source, temp.open("wb") as output:
        expected = source.headers.get("Content-Length")
        shutil.copyfileobj(source, output, length=2**20)
    if expected is not None and temp.stat().st_size != int(expected):
        raise ValueError(f"Incomplete download {temp}: {temp.stat().st_size}/{expected}")
    temp.replace(path)
    print(f"OK {path.name} {path.stat().st_size} bytes", flush=True)

def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def data():
    directory = CACHE / "qasper"
    base = "https://qasper-dataset.s3.us-west-2.amazonaws.com"
    hashes = {}
    for name, targets in DATA_FILES.items():
        archive = directory / name
        fetch(f"{base}/{name}", archive)
        hashes[name] = sha256(archive)
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                filename = Path(member.name).name
                if filename not in targets or not member.isfile():
                    continue
                file = directory / filename
                with tar.extractfile(member) as source, file.open("wb") as output:
                    shutil.copyfileobj(source, output)
                hashes[filename] = sha256(file)
            if not targets.issubset(hashes):
                raise ValueError(f"Missing expected files in {archive}: {tar.getnames()}")
    train = json.loads((directory / "qasper-train-v0.3.json").read_text(encoding="utf-8"))
    paper_id, paper = next((k, v) for k, v in train.items() if v.get("qas") and v.get("full_text"))
    examples = {
        "paper_id": paper_id, "title": paper["title"], "paper_fields": list(paper),
        "section_fields": list(paper["full_text"][0]), "question_fields": list(paper["qas"][0]),
        "annotation_fields": list(paper["qas"][0]["answers"][0]["answer"]),
    }
    (META / "qasper_source.json").write_text(json.dumps({
        "source": base, "release": "0.3", "license_metadata": "CC BY 4.0",
        "hub_metadata": "https://huggingface.co/datasets/allenai/qasper/tree/fdc9d8214fbab5dd782958601db4d678e6934a54",
        "sha256": hashes, "probe": examples,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(examples, flush=True)

def qwen():
    dest = CACHE / "models" / f"Qwen3-Embedding-0.6B-{REVISION}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: fetch(f"https://huggingface.co/{QWEN_ID}/resolve/{REVISION}/{name}", dest / name), QWEN_FILES))
    (META / "qwen_source.json").write_text(json.dumps({
        "id": QWEN_ID, "revision": REVISION, "license": "Apache-2.0",
        "first_published_utc": "2025-06-03", "local_directory": str(dest),
        "sha256": {name: sha256(dest / name) for name in QWEN_FILES},
    }, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("asset", choices=["data", "qwen"])
    {"data": data, "qwen": qwen}[cli.parse_args().asset]()
