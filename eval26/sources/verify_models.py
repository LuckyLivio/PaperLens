"""Check the candidate metadata snapshot. Never fetch, load or execute weights."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen


def hub_url(model, revision):
    if not re.fullmatch(r"[\w-]+/[\w.-]+", model) or not re.fullmatch(
        r"[0-9a-f]{40}", revision
    ):
        raise ValueError("Invalid model or revision")
    return f"https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true"


def read_json(url):
    with urlopen(url, timeout=20) as response:
        payload = response.read(4 * 1024**2 + 1)
        if len(payload) > 4 * 1024**2:
            raise ValueError("Unexpected metadata size")
        return json.loads(payload)


def remote(entry):
    model, rev = entry["model"], entry["revision"]
    data = read_json(hub_url(model, rev))
    if data["sha"] != rev or data["id"] != model:
        raise ValueError(f"{model} identity mismatch")
    available = {x["rfilename"]: x for x in data["siblings"]}
    files = {}
    for name in entry["files"]:
        item = available[name]
        files[name] = {"bytes": item["size"], "sha256": item["lfs"]["sha256"]}
    license_tag = (data.get("cardData") or {}).get("license") or "[uncertain]"
    fields = {"files": files, "card_license": license_tag, "gated": data["gated"]}
    if entry["role"] == "nli":
        config = read_json(f"https://huggingface.co/{model}/raw/{rev}/config.json")
        fields["label_order"] = [config["id2label"][str(i)] for i in range(3)]
    return fields


def inspect_entry(entry):
    model, rev = entry["model"], entry["revision"]
    if (
        hub_url(model, rev) != entry["source"]
        or not entry["role"]
        or not entry["caveat"]
    ):
        raise ValueError(f"{model} incomplete metadata")
    if entry["gated"] is not False:
        raise ValueError(f"{model} requires additional access")
    expected = ["card_license"] if entry["card_license"] == "[uncertain]" else []
    if not entry["card_license"] or expected != entry["uncertain"]:
        raise ValueError(f"{model} inconsistent license flag")
    if entry["role"] == "nli" and set(entry["label_order"]) != {
        "neutral",
        "contradiction",
        "entailment",
    }:
        raise ValueError(f"{model} NLI labels")
    total = 0
    for name, f in entry["files"].items():
        if not name or not re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) or f["bytes"] < 1:
            raise ValueError(f"{model} bad digest metadata")
        total += f["bytes"]
    if total < 1 or total != entry["selected_bytes"]:
        raise ValueError(f"{model} byte count")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--online",
        action="store_true",
        help="Re-read public revision metadata and NLI labels",
    )
    entries = json.loads(
        Path(__file__).with_name("models.json").read_text(encoding="utf-8")
    )
    if not entries or len({e["model"] for e in entries}) != len(entries):
        raise ValueError("Empty or duplicate model entries")
    for entry in entries:
        inspect_entry(entry)
    mode = "schema and byte totals"
    if cli.parse_args().online:
        with ThreadPoolExecutor(max_workers=3) as workers:
            for entry, check in zip(entries, workers.map(remote, entries), strict=True):
                for field, value in check.items():
                    if value != entry[field]:
                        raise ValueError(f"{entry['model']} changed {field}")
        mode += ", pinned Hub metadata"
    print(f"{len(entries)} models checked ({mode}). No weight contents checked.")


if __name__ == "__main__":
    main()
