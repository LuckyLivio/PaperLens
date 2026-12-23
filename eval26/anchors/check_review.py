"""Check the historical AI audit using only the masked packet and the labels."""

import hashlib
import json
from collections import Counter
from pathlib import Path

PACKET = Path(".local/agent26/review25/input.jsonl")
REVIEW = Path(__file__).with_name("review25.jsonl")


def read(path: Path, digest: str) -> list[dict]:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: contents differ from reviewed packet (LF)")
    return [json.loads(line) for line in data.splitlines()]


def indices(items: list[int], size: int) -> set[int]:
    assert isinstance(items, list) and items == sorted(set(items))
    assert all(type(i) is int and 0 <= i < size for i in items)
    return set(items)


def check() -> Counter:
    if not __debug__:
        raise RuntimeError("Validation requires Python without -O.")
    cases = read(PACKET, "11715b7e3a3822b9595b0bdb5e3749c34c2dd2d75b98fecfc74ca02eccf0b898")
    reviews = read(REVIEW, "809af3b56480910ee43c4b3d581c5c6afb278186ba4740b13ef63c98786ec5a9")
    assert len(cases) == len(reviews) == len({case["case"] for case in cases}) == 65
    counts = Counter()
    for case, item in zip(cases, reviews, strict=True):
        assert case["case"] == item["case"] and item["reason"].strip()
        facts, claims = case["facts"], case["claims"]
        indices(item["correction"], len(claims))
        counts.update(cases=1, facts=len(facts), claims=len(claims))
        counts.update(empty=int(not claims), with_facts=int(bool(facts)))
        covered, mentioned = set(), set()
        for i, (claim, label) in enumerate(zip(claims, item["labels"], strict=True)):
            status = label["s"]
            assert status in {"S", "P", "C", "U"} and label["why"].strip()
            assert type(label["r"]) is int and label["r"] in (0, 1)
            counts.update([status])
            counts.update(relevant=label["r"])
            c = indices(label["covers"], len(facts))
            m = indices(label["mentions"], len(facts))
            assert c <= m and (not c or status != "U")
            assert all(facts[f]["paper"] == claim["paper"] for f in c)
            for fact, refs in label.get("requires", {}).items():
                assert int(fact) in m and indices(refs, i)
            mentioned |= m
            covered |= c
        counts.update(mentions=len(mentioned), covers=len(covered))
    assert counts["claims"] == 264 and counts["facts"] == 182
    return counts


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
