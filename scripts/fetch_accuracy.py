"""Optional offline experiment weights. Download only pinned public data, never remote code."""

import argparse
import shutil
from pathlib import Path

import requests

from scripts import fetch_strong

HOME = Path(__file__).resolve().parents[1] / ".local/agent26/models"
GEMMA_REV = "501d13dba70e3c02b1b12c78fd9e6b08ad413960"
GEMMA = "ggml-org/gemma-4-12B-it-GGUF"
GEMMA_FILE = "gemma-4-12B-it-Q4_0.gguf"
NLI_REV = "b5113eb38ab63efdd7f280f8c144ea8b13f978ce"
NLI = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
MODELS = {
    "gemma": (
        GEMMA,
        GEMMA_REV,
        {
            GEMMA_FILE: (
                7219673216,
                "3712b9bd32cae83a22f67ee7a4466d8d7a4f21646ac8a07d19bf9418e8767a70",
            ),
        },
    ),
    "xnli": (
        NLI,
        NLI_REV,
        {
            "config.json": (
                1093,
                "bc7b85f164a17c1b007d87fb99d3676f4a4d2e6511d2288dd3f5334dc0f34e6b",
            ),
            "special_tokens_map.json": (
                173,
                "311de3f4eed9d76a43bf0d71f10e62e086ca65ccce9f15d5da0d2098bf519ecc",
            ),
            "spm.model": (
                4305025,
                "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
            ),
            "tokenizer.json": (
                16316151,
                "e23095eb61ba944c7be3a5d3e8ec19e37ce7ced0daa03550bde03e83c21b3f8a",
            ),
            "tokenizer_config.json": (
                467,
                "25e9f84c6b43da7bff43a0aee8eeee2c8a39d246823d8464b9275ef704eab42f",
            ),
            "model.safetensors": (
                557652046,
                "7c8e29f1115986d032e92b0fbaa0bdef1062a46f658b08705f237c05014a8541",
            ),
        },
    ),
}


def directory(model):
    repo, rev, _ = MODELS[model]
    return HOME / (repo.split("/")[1] + "-" + rev)


def download(model, verify_only=False):
    repo, revision, files = MODELS[model]
    folder = directory(model)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in files.items():
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        path = folder / name
        if not path.exists() and not verify_only:
            if shutil.disk_usage(folder).free < size + (8 << 30):
                raise OSError("Not enough free space")
            if size < 20_000_000:
                res = requests.get(url, timeout=(15, 100))
                res.raise_for_status()
                data = res.content
                from hashlib import sha256

                if len(data) != size or sha256(data).hexdigest() != digest:
                    raise ValueError(name)
                with path.open("xb") as output:
                    output.write(data)
            else:
                # Reuse 2.4's range, length and digest checks in a dedicated cache.
                old = fetch_strong.HOME
                try:
                    fetch_strong.HOME = folder
                    fetch_strong.acquire((url, size, digest))
                finally:
                    fetch_strong.HOME = old
        if path.stat().st_size != size or fetch_strong.digest(path) != digest:
            raise ValueError("Cached file failed verification: " + name)
        print("Verified", model, name, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS, nargs="+")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for name in args.model:
        download(name, args.verify_only)
