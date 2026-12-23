"""Fetch three versioned public research inputs via the PaperLens MCP client."""
from hashlib import sha256

from research import ROOT
from research.literature import download, search

SOURCES = {
    "SAM": ("2304.02643v1", "c6ca524e47200c3e542587ca76ac1dbc89cc67340f948c819250d16fdbd90cfb"),
    "MobileSAM": ("2306.14289v2", "499874fda6321c8e9171e9bceadc5b26bb0d5584396b56d6376173033e2e2f6d"),
    "EdgeSAM": ("2312.06660v3", "6497b7b62fd33d833f848cee05eed775f48c7fad44a006c0771b255897c35563"),
}


def main():
    directory = ROOT / ".local/agent-demos"
    directory.mkdir(exist_ok=True, parents=True)
    for name, (code, digest) in SOURCES.items():
        target = directory / (name + ".pdf")
        if target.exists():
            payload = target.read_bytes()
        else:
            response = search("arxiv:" + code, sources=["arxiv"])
            record = next((p for p in response["papers"] if p["arxiv"] == code), None)
            if record is None:
                raise RuntimeError(f"Cannot confirm arXiv version {code}: {response['errors']}")
            payload = download(record).read_bytes()
        if sha256(payload).hexdigest() != digest:
            raise ValueError(f"Different bytes for {code}. Check the official source. No overwrite.")
        if not target.exists():
            with target.open("xb") as output:
                output.write(payload)
        print(name, "https://arxiv.org/abs/" + code, digest, flush=True)


if __name__ == "__main__":
    main()
