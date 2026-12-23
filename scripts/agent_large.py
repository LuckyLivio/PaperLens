"""Download pinned Qwen3-8B assets from the official repository with resumable ranges."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

from scripts.fetch_v4_reranker import verify

ROOT = Path(__file__).resolve().parents[1]
REV = "b968826d9c46dd6066d109eabc6255188de91218"
MODEL = "Qwen/Qwen3-8B"
DEST = ROOT / ".local/cache/models" / ("Qwen3-8B-" + REV)


def main():
    with urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true", timeout=25) as src:
        meta = json.load(src)
    if meta["sha"] != REV or meta["cardData"]["license"] != "apache-2.0":
        raise ValueError("Unexpected model identity")
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for spec in meta["siblings"]:
        name = spec["rfilename"]
        if name != Path(name).name or not name.endswith((".json", ".txt", ".safetensors")):
            continue
        path = DEST / name
        size = spec["size"]
        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
        if not path.exists():
            parts = DEST / (name + ".parts")
            parts.mkdir(exist_ok=True)
            chunk = 16 * 2**20

            def get(i):
                start = i * chunk
                end = min(start + chunk, size) - 1
                target = parts / str(i)
                if target.exists() and target.stat().st_size == end - start + 1:
                    return target
                for trial in range(4):
                    try:
                        headers = {"Range": f"bytes={start}-{end}"} if size > chunk else {}
                        with urlopen(Request(url, headers=headers), timeout=65) as r:
                            if headers and r.getheader("Content-Range") != f"bytes {start}-{end}/{size}":
                                raise ValueError("Invalid range")
                            data = r.read(end - start + 2)
                        if len(data) != end - start + 1:
                            raise ValueError("Short range")
                        target.write_bytes(data)
                        if not i % 24:
                            print(name, i, "of", size // chunk + 1, flush=True)
                        return target
                    except (OSError, ValueError):
                        if trial == 3:
                            raise
                        sleep(2 + trial)

            with ThreadPoolExecutor(6) as pool:
                blocks = list(pool.map(get, range((size + chunk - 1) // chunk)))
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                for b in blocks:
                    f.write(b.read_bytes())
            manifest[name] = verify(tmp, spec)
            tmp.replace(path)
            for b in blocks:
                b.unlink()
            parts.rmdir()
        else:
            manifest[name] = verify(path, spec)
        print("verified", name, flush=True)
    (ROOT / "artifacts/agent22").mkdir(parents=True, exist_ok=True)
    (ROOT / "artifacts/agent22/large.json").write_text(
        json.dumps(dict(model=MODEL, revision=REV, license="Apache-2.0", files=manifest), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
