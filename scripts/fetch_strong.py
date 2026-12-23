"""Pinned, resumable project-local Windows inference runtime and MXFP4 weights."""

import hashlib
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

HOME = Path(__file__).resolve().parents[1] / ".local/agent24"
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13656/"
ASSETS = [
    (
        RELEASE + "llama-b13656-bin-win-cuda-13.5-x64.zip",
        241009422,
        "05295bf0eeba9d869405901d6f2f18615c5cecaa0be2ef7eb96154fed61b2844",
    ),
    (
        RELEASE + "cudart-llama-bin-win-cuda-13.5-x64.zip",
        426314199,
        "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    ),
    (
        "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/41e8a94d15d62070b36cf4553a0250717ecf46b8/gpt-oss-20b-MXFP4.gguf",
        12109566624,
        "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    ),
]
BLOCK = 8 * 1024**2


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def acquire(asset):
    url, size, sha = asset
    path = HOME / url.split("/")[-1]
    if path.exists():
        if digest(path) != sha:
            raise ValueError(f"unexpected hash: {path}")
        return path
    tmp = path.with_suffix(".partial")
    done = path.with_suffix(".parts")
    seen = set(done.read_text().split()) if done.exists() and tmp.exists() else set()
    if not tmp.exists():
        with tmp.open("wb") as f:
            f.truncate(size)

    def block(start):
        end = min(size, start + BLOCK) - 1
        for attempt in range(6):
            try:
                with requests.get(
                    url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 65), stream=True
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError(f"HTTP {r.status_code} range {r.headers.get('Content-Range')}")
                    data = r.content
                    if len(data) != end - start + 1:
                        raise ValueError("length mismatch")
                    with tmp.open("r+b") as f:
                        f.seek(start)
                        f.write(data)
                    return start
            except (requests.RequestException, ValueError) as e:
                print(
                    path.name,
                    start,
                    attempt,
                    type(e).__name__,
                    str(e) if isinstance(e, ValueError) else "",
                    flush=True,
                )
                time.sleep(2**attempt)
        raise RuntimeError(f"retry download for {start} with this script")

    todo = [i for i in range(0, size, BLOCK) if str(i) not in seen]
    t = time.monotonic()
    with ThreadPoolExecutor(12) as pool, done.open("a") as out:
        tasks = [pool.submit(block, i) for i in todo]
        try:
            for i, task in enumerate(as_completed(tasks), 1):
                print(task.result(), file=out, flush=True)
                if i % 10 == 1:
                    print(
                        path.name,
                        i,
                        len(todo),
                        round(i * BLOCK / 1e6 / (time.monotonic() - t), 2),
                        "MB/s",
                        flush=True,
                    )
        except BaseException:
            for task in tasks:
                task.cancel()
            raise
    if digest(tmp) != sha:
        done.unlink()
        raise ValueError(f"digest mismatch: {tmp}")
    tmp.replace(path)
    print("verified", path.name, sha, flush=True)
    return path


if __name__ == "__main__":
    HOME.mkdir(exist_ok=True, parents=True)
    for asset in ASSETS:
        path = acquire(asset)
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                z.extractall(HOME / "bin")
