"""Download only the pinned official 0.6B reranker and verify every asset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha1
import json
from pathlib import Path
from urllib.request import Request, urlopen
from time import sleep

MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
MS_REVISION = "0311d7b88fd535395d154b17fe08f85327306508"
DEST = Path(r"E:\PaperLensCache\models") / f"Qwen3-Reranker-0.6B-{REVISION}"
META = Path(__file__).resolve().parents[1] / "artifacts/v4/reranker_source.json"
FILES = ("README.md", "config.json", "generation_config.json", "chat_template.jinja",
         "model.safetensors", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")


def verify(path, info):
    size = path.stat().st_size
    if size != info["size"]:
        raise ValueError(f"Wrong size for {path}: {size}/{info['size']}")
    with path.open("rb") as src:
        digest = file_digest(src, "sha256").hexdigest()
    if "lfs" in info:
        valid = digest == info["lfs"]["sha256"]
    else:
        blob = sha1(f"blob {size}\0".encode())
        blob.update(path.read_bytes())
        valid = blob.hexdigest() == info["blobId"]
    if not valid:
        raise ValueError(f"Unexpected official asset digest for {path.name}")
    return {"sha256": digest, "bytes": size}


def download_weight_ranges(url, part, size):
    chunk_size = 16 * 2**20
    def receive(start):
        end = min(size, start + chunk_size) - 1
        for attempt in range(3):
            try:
                request = Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=75) as response:
                    if response.getheader("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Official mirror did not return the requested byte range")
                    block = response.read(end - start + 2)
                if len(block) != end - start + 1:
                    raise ValueError("Incomplete model byte range")
                with part.open("r+b") as dst:
                    dst.seek(start)
                    dst.write(block)
                return
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                sleep(1)
    with part.open("wb") as out:
        out.truncate(size)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(receive, range(0, size, chunk_size)))


def fetch(info, mirror):
    name = info["rfilename"]
    path = DEST / name
    if path.is_file():
        return name, verify(path, info)
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
    part = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {name} ({info['size']} bytes)", flush=True)
    if mirror and name == "model.safetensors":
        url = f"https://modelscope.cn/models/{MODEL_ID}/resolve/{MS_REVISION}/{name}"
        download_weight_ranges(url, part, info["size"])
    else:
        with urlopen(url, timeout=90) as response, part.open("wb") as out:
            for block in iter(lambda: response.read(2**20), b""):
                out.write(block)
    result = verify(part, info)
    part.replace(path)
    print(f"Verified {name}", flush=True)
    return name, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelscope-weights", action="store_true", help="Use the official Qwen ModelScope mirror for the same weight hash")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    existing_weight = (DEST / "model.safetensors").is_file()
    with urlopen(f"https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}?blobs=true", timeout=30) as source:
        metadata = json.load(source)
    if metadata["sha"] != REVISION:
        raise ValueError("Unexpected model revision")
    assets = {entry["rfilename"]: entry for entry in metadata["siblings"]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(lambda name: fetch(assets[name], args.modelscope_weights), FILES))
    if existing_weight:
        # Verifying an existing file alone cannot establish which mirror served it.
        previous = json.loads(META.read_text(encoding="utf8")) if META.is_file() else {}
        same_weight = previous.get("files", {}).get("model.safetensors") == files["model.safetensors"]
        origin = previous.get("weight_origin") if same_weight else None
    elif args.modelscope_weights:
        origin = f"https://modelscope.cn/models/{MODEL_ID}/resolve/{MS_REVISION}/model.safetensors"
    else:
        origin = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/model.safetensors"
    report = {"id": MODEL_ID, "revision": REVISION, "license": metadata["cardData"]["license"],
              "official_card": f"https://huggingface.co/{MODEL_ID}/blob/{REVISION}/README.md",
              "official_code": "https://github.com/QwenLM/Qwen3-Embedding",
              "weight_origin": origin,
              "download_bytes": sum(x["bytes"] for x in files.values()), "files": files}
    META.parent.mkdir(parents=True, exist_ok=True)
    temp = META.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    temp.replace(META)
    print(f"Verified {report['download_bytes']} bytes in {DEST}")
