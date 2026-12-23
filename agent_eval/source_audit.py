"""Spot-check fixed XML labels against the publisher's other public representation."""
import hashlib
import json
import time
from datetime import datetime, timezone
from urllib.request import urlopen
from urllib.error import HTTPError
from bs4 import BeautifulSoup

from .data import cases, BASE

SAMPLE = {"dev-01", "dev-06", "test-03", "test-14", "test-20", "test-33", "test-41", "test-47"}


def main():
    result = []
    for split in ["dev", "test"]:
        for case in cases(split):
            if case["id"] not in SAMPLE:
                continue
            for p, target in zip(case["papers"], case["refs"]):
                assert p["url"] == f"https://aclanthology.org/{p['id']}/"
                check = {"id": case["id"], "url": p["url"], "when": datetime.now(timezone.utc).isoformat()}
                result.append(check)
                try:
                    with urlopen(check["url"], timeout=15) as response:
                        page = BeautifulSoup(response.read(2_000_000), "html.parser", from_encoding="utf-8")
                    body = " ".join(x.get_text() for x in page.select(".acl-abstract p"))
                    check["sha256"] = hashlib.sha256(body.encode()).hexdigest()
                    check["same_abstract"] = body.split() == p["abstract"].split()
                    check["contains_target"] = target["value"] in body.replace(" %", "%")
                except HTTPError as e:
                    check["error"] = str(e)
                    if e.code == 429:
                        raise
                except OSError as e:
                    check["error"] = str(e)
                print(check, flush=True)
                time.sleep(1.2)
    out = BASE.parent / "artifacts/agent_eval/acl_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
