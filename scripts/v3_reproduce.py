"""Re-run the seven frozen Phase 07 PDF questions in an isolated library."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import httpx

from scripts import v2_pdf_regression as legacy


def run():
    root = legacy.ROOT
    out = root / "artifacts" / "v3" / "reproduction"
    work = root / ".local" / "phase08-repro"
    legacy.OUTPUT = out
    legacy.regression_root = lambda tier: work / tier
    cache = Path(os.environ.get("PAPERLENS_CACHE", "E:/PaperLensCache"))
    port = 8768
    origin = f"http://127.0.0.1:{port}"
    if (out / "summary.json").exists():
        raise SystemExit("Reproduction results already exist.")
    spec = legacy.load_json(legacy.FIXTURE)
    for doc in spec["documents"]:
        tier = doc["tier"]
        if (out / f"{tier}.json").is_file():
            continue
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", port))
        legacy.stage(doc, cache)
        stop = work / tier / "stop-request"
        if stop.exists():
            raise SystemExit(f"An existing stop request needs inspection: {stop}")
        env = os.environ | {
            "PAPERLENS_CACHE": str(cache), "PAPERLENS_LIBRARY": str(work / tier / "library"),
            "PAPERLENS_PARSER_HOME": str(cache / "parser"), "PAPERLENS_TIER": tier,
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PAPERLENS_SOCKET_GUARD": "1",
            "PYTHONPATH": str(root / "scripts" / "offline_guard"), "PYTHONUTF8": "1",
        }
        with (work / tier / "api.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-m", "paperlens.server", "--port", str(port),
                                        "--stop-file", str(stop)], cwd=root, env=env,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                with httpx.Client(base_url=origin, timeout=2, trust_env=False) as client:
                    for _ in range(50):
                        if process.poll() is not None:
                            raise RuntimeError("Isolated reproduction service exited")
                        try:
                            if client.get("/api/health").is_success:
                                break
                        except httpx.RequestError:
                            pass
                        time.sleep(.25)
                    else:
                        raise RuntimeError("Isolated reproduction health check timed out")
                legacy.run(doc, cache, origin, out / f"{tier}.json")
            finally:
                if process.poll() is None:
                    stop.touch()
                    process.wait(timeout=30)
    legacy.summarize(out / "summary.json")
    prior = legacy.load_json(root / "artifacts" / "v2" / "pdf" / "summary.json")
    measured = legacy.load_json(out / "summary.json")
    assert prior["per_question_first_ranks"] == measured["per_question_first_ranks"]
    assert prior["per_method_means"] == measured["per_method_means"]
    legacy.write_json(out / "parity.json", {"all_seven_ranks_and_metrics_equal": True,
            "baseline_sha256": legacy.digest(root / "artifacts" / "v2" / "pdf" / "summary.json")})


if __name__ == "__main__":
    run()
