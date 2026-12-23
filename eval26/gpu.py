"""Read-only device sampling for the duration of a native evaluation."""

from __future__ import annotations

import subprocess
from threading import Thread
from time import monotonic


class Monitor:
    def __init__(self):
        self.samples = []
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "--loop-ms=250",
                "-i",
                "0",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.reader = Thread(target=self.read, daemon=True)
        self.reader.start()
        return self

    def read(self):
        for line in self.process.stdout:
            try:
                mem, load, temp, power = [
                    float(x.strip()) if x.strip() not in {"[N/A]", "N/A"} else None
                    for x in line.split(",")
                ]
                if mem:
                    self.samples.append((monotonic(), int(mem), load, temp, power))
            except ValueError:
                continue

    def measure(self, since):
        rows = [r for r in self.samples if r[0] >= since]
        stats = {"sample_count": len(rows)}
        for k, label in enumerate(("mem_MiB", "util_pct", "celsius", "watts"), 1):
            valid = [r[k] for r in rows if r[k] is not None]
            if valid:
                stats["peak_" + label] = max(valid)
                stats["mean_" + label] = round(sum(valid) / len(valid), 2)
        return stats

    def __exit__(self, *exc):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=10)
        self.reader.join(timeout=3)
        self.process.stdout.close()
