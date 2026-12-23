"""Probe the actual tool call, streamed output chunks and usage, without logging hidden reasoning."""

import json
from pathlib import Path
from time import perf_counter

import torch

from research.provider import GEN_REV, propose

if __name__ == "__main__":
    report = []
    for topic in (
        "Compare dense passage retrieval and late interaction for passage ranking.",
        "How do BERT and SciBERT pretrain language models for scientific text?",
    ):
        started = perf_counter()
        chunks = []
        try:
            plan, tokens, provider = propose(topic, chunks.append)
            info = dict(
                plan=plan.model_dump(),
                total_tokens=tokens,
                provider=provider,
                stream_chunks=len(chunks),
                revision=GEN_REV if provider == "Qwen3-1.7B" else None,
                tool="research_plan",
                peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            )
            assert len(chunks) > 1
        except Exception as exc:
            info = dict(error=type(exc).__name__, stream_chunks=len(chunks))
        report.append(dict(topic=topic, seconds=perf_counter() - started, **info))
        print(json.dumps(report[-1]), flush=True)
    Path("artifacts/agent/provider.json").write_text(json.dumps(report, indent=2) + "\n")
    assert all("error" not in row for row in report)
