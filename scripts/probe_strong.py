"""Run an offline channel, tokenizer and long-context smoke test; retain only safe operational data."""

import json
import re
import subprocess
import time
from threading import Event, Thread

from research import ROOT
from research import strong_runtime as rt
from scripts.fetch_strong import ASSETS, digest


def main():
    if digest(rt.FILE) != ASSETS[2][2]:
        raise ValueError("Model integrity check failed")
    samples = []
    done = Event()
    start = time.monotonic()

    def monitor():
        while not done.is_set():
            samples.append([round(time.monotonic() - start, 3), rt.vram()[0]])
            done.wait(0.4)

    record = {
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True
        ).strip(),
        "model": rt.MODEL,
        "sha256": ASSETS[2][2],
        "context": rt.CTX,
        "output_cap": rt.OUTPUT,
        "reasoning_effort": rt.EFFORT,
        "tests": [],
    }
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    log = rt.HOME / "startup.log"
    try:
        with log.open("wb") as logs, rt.server(logs) as client:

            def prompt(n):
                # Operational stress probe only. Never included in QA scoring.
                body = "There are measured observations in the appendix. " * n
                return [
                    dict(role="system", content="Answer with a single JSON object, no Markdown."),
                    dict(
                        role="user",
                        content="The sequence marker is ORBIT.\n"
                        + body
                        + "\nReturn the sequence marker under key marker.",
                    ),
                ]

            short = client.count(prompt(0))
            unit = (client.count(prompt(64)) - short) / 64
            for n in [0, int((rt.LIMIT - short - 32) / unit)]:
                m = prompt(n)
                count = client.count(m)
                if count > rt.LIMIT:
                    raise ValueError("Input too long")
                text, usage = client.complete(m)
                ok = bool(re.fullmatch(r'\s*\{\s*"marker"\s*:\s*"ORBIT"\s*\}\s*', text))
                record["tests"].append(dict(tokenized=count, usage=usage, marker_correct=ok))
                print(record["tests"][-1], flush=True)
                if not ok:
                    raise ValueError("Final JSON failed")
        time.sleep(1)
    finally:
        done.set()
        thread.join()
        record["device_samples_seconds_MiB"] = samples
        record["peak_device_MiB"] = max(v for _, v in samples)
        record["after_release_MiB"] = rt.vram()[0]
        record["startup"] = [
            s[:240]
            for s in log.read_text("utf8", errors="ignore").splitlines()
            if re.search(
                r"offloaded .* layers|compute capability|CUDA\d+ (?:model|compute|KV)|KV buffer size|n_ctx_per_seq|KV self size|type .*mxfp4|model size|n_layer\s*=|n_expert_used|flash_attn|Windows x86|^build:",
                s,
                re.I,
            )
            and not re.search(r"(?i)key|auth|request|prompt|[/\\]", s)
        ]
        path = ROOT / "artifacts/agent24/hardware.json"
        if (
            record["tests"]
            and len(record["tests"]) == 2
            and all(r["marker_correct"] for r in record["tests"])
        ):
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        else:
            (rt.HOME / "probe-failure.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        print("Peak", record["peak_device_MiB"], "MiB, released", record["after_release_MiB"], "MiB")


if __name__ == "__main__":
    main()
