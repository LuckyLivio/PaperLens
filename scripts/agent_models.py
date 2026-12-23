"""Restore pinned public Qwen files under the project, verifying before installation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlopen

from scripts.fetch_v4_reranker import download_weight_ranges

ROOT = Path(__file__).resolve().parents[1]
GEN_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def restore(key):
    if key == "chat":
        model, rev = "Qwen/Qwen3-1.7B", GEN_REV
        with urlopen(f"https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true", timeout=35) as r:
            meta = json.load(r)
        assert meta["sha"] == rev
        files = {
            f["rfilename"]: f.get("lfs", {}).get("sha256")
            for f in meta["siblings"]
            if f["rfilename"].endswith((".json", ".txt", ".safetensors"))
        }
    else:
        source = "qwen_source.json" if key == "embed" else "v4/reranker_source.json"
        info = json.loads((ROOT / "artifacts" / source).read_text())
        model, rev = info["id"], info["revision"]
        files = info.get("sha256") or {k: v["sha256"] for k, v in info["files"].items()}
    dest = ROOT / ".local/cache/models" / f"{model.split('/')[-1]}-{rev}"
    dest.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        assert name == Path(name).name
        path, part = dest / name, dest / (name + ".part")
        digest = files[name]

        def check(p):
            with p.open("rb") as f:
                return not digest or file_digest(f, "sha256").hexdigest() == digest

        if path.exists() and check(path):
            return
        if name.endswith(".safetensors"):
            size = {"embed": 1191586416, "rerank": 1191588280}.get(key)
            if key == "chat":
                size = next(f["size"] for f in meta["siblings"] if f["rfilename"] == name)
            temp = path.with_suffix(".ranged")
            download_weight_ranges(f"https://huggingface.co/{model}/resolve/{rev}/{name}", temp, size)
            if not check(temp):
                raise ValueError("Wrong weights")
            temp.replace(path)
            print("verified", name, size, flush=True)
            return
        for url in [
            f"https://huggingface.co/{model}/resolve/{rev}/{name}",
            f"https://modelscope.cn/models/{model}/resolve/master/{name}",
        ][: 2 if digest else 1]:
            try:
                with urlopen(url, timeout=60) as r, part.open("wb") as out:
                    for buf in iter(lambda: r.read(2**20), b""):
                        out.write(buf)
                if not check(part):
                    raise ValueError(f"hash mismatch {part.stat().st_size}")
                part.replace(path)
                print("verified", name, path.stat().st_size, flush=True)
                return
            except Exception as exc:
                print(name, type(exc).__name__, str(exc)[:80], flush=True)
        raise RuntimeError(name)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, files))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["embed", "rerank", "chat"])
    restore(p.parse_args().model)
