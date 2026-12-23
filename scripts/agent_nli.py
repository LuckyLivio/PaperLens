"""Restore the pinned English NLI cross-encoder using only official, verified assets."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

from scripts.fetch_v4_reranker import verify, download_weight_ranges

MODEL = "cross-encoder/nli-deberta-v3-small"
REV = "fa2804872c3b4bd748f38c0185cc85775361e735"
NAME = MODEL.split("/")[1] + "-" + REV
FILES = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
    "model.safetensors",
]
ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT / ".local/cache/models" / NAME
    folder.mkdir(exist_ok=True, parents=True)
    with urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true", timeout=25) as src:
        data = json.load(src)
    if data["sha"] != REV or data["cardData"]["license"] != "apache-2.0":
        raise ValueError("Model identity mismatch")

    def get(name):
        info = next(row for row in data["siblings"] if row["rfilename"] == name)
        dest = folder / name
        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
        if not dest.exists():
            temp = folder / (name + ".part")
            if info["size"] > 20 * 1024**2:
                download_weight_ranges(url, temp, info["size"])
            else:
                with urlopen(url, timeout=60) as src:
                    temp.write_bytes(src.read(info["size"] + 1))
            verify(temp, info)
            temp.replace(dest)
        print(name, flush=True)
        return name, verify(dest, info)

    with ThreadPoolExecutor(4) as pool:
        files = dict(pool.map(get, FILES))
    out = ROOT / "artifacts/agent21"
    out.mkdir(parents=True, exist_ok=True)
    (out / "nli.json").write_text(
        json.dumps(dict(model=MODEL, revision=REV, license="apache-2.0", files=files), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
