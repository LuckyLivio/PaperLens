"""Extract a fixed ScholarQA-CS prompt and expert rubric subset.

Contains information from https://github.com/AkariAsai/ScholarQABench
under the ODC Attribution License https://opendatacommons.org/licenses/by/1-0/.
No evaluated system outputs, paper snippets or annotator identifiers are retained.
"""
import hashlib
import json

from .corpus import read, save

REVISION = "95e6fc52b0a8a0ce0a74956029991e3bb00c38b9"
URL = (f"https://raw.githubusercontent.com/AkariAsai/ScholarQABench/{REVISION}/"
       "data/scholarqa_cs/test_configs_snippets.json")
SHA256 = "61cd2d82c0a4bf2a4a474a033c61311f927ecb7a0bfe31fcf4570f3333dce830"
LICENSE = "https://opendatacommons.org/licenses/by/1-0/"
ATTRIBUTION = "ScholarQABench, OpenScholar project, https://github.com/AkariAsai/ScholarQABench"
INDICES = (0, 32, 39, 62, 108)


def build():
    data = read("scholar.json", URL)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected ScholarQA-CS revision")
    records = json.loads(data)
    rows = []
    for index in INDICES:
        item = records[index]
        config = item["metric_config"]["config"]
        criteria = config["other_properties"]
        assert item["initial_prompt"] == config["question"]
        rows.append(dict(
            id=f"scholar-{index:03d}", case_id=item["case_id"], topic=item["initial_prompt"],
            domain="computer_science", kind="expert_rubric",
            rubric=[prop["criterion"] for prop in criteria],
            weights=[prop["weight"] for prop in criteria],
            names=[prop["name"] for prop in criteria],
            parameters={k: v for k, v in config.items() if k not in ("question", "other_properties")},
            source=URL, attribution=ATTRIBUTION, license=LICENSE,
        ))
    save("scholar_cs.jsonl", rows)


if __name__ == "__main__":
    build()
