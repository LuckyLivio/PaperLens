"""Verify the v1 reader and both trained ranking and cross-encoder paths over HTTP."""

import json
import time
from pathlib import Path

import httpx


def main():
    with httpx.Client(base_url="http://127.0.0.1:8770/api", timeout=160, trust_env=False) as api:
        with open(".local/agent-demos/DPR.pdf", "rb") as pdf:
            doc = api.post("/documents", files={"file": pdf}).raise_for_status().json()
        endpoint = "/documents/" + doc["id"]
        for _ in range(200):
            data = api.get(endpoint).raise_for_status().json()
            if data["state"] in ("ready", "failed"):
                break
            time.sleep(2)
        assert data["state"] == "ready", data.get("error")
        results = {}
        for method in ("bm25", "ablated", "qwen", "paperrank-v2-uniform", "paperrank-hybrid"):
            response = api.post(
                endpoint + "/search",
                json={
                    "method": method,
                    "query": "How are negative passages selected for training the dense passage retriever?",
                },
            )
            r = response.raise_for_status().json()
            first = r["results"][0]
            assert first["sources"] and r["answer"].get("reason") != "extraction_error"
            results[method] = dict(
                timing_ms=r["timing_ms"],
                answer=r["answer"]["status"],
                cached=r["cache_hit"],
                sha256=r["serving"].get("weights_sha256"),
                reranker=r["serving"].get("reranker", {}).get("revision"),
                first=first["paragraph_id"],
                score=first["score"],
                sources=len(first["sources"]),
            )
            print(method, results[method], flush=True)
        record = dict(id=data["id"], pages=data.get("page_count"), parser=data.get("parser"), methods=results)
        Path("artifacts/agent/legacy.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
