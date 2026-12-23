"""Isolated, ephemeral local llama.cpp companion. No remote or external service fallback."""

import gc
import os
import re
import secrets
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from time import monotonic, sleep

import requests

from scripts.fetch_strong import ASSETS, HOME

MODEL = "gpt-oss-20b-MXFP4"
FILE = HOME / (MODEL + ".gguf")
SERVER = HOME / "bin/llama-server.exe"
CTX = 16384
OUTPUT = 2560
LIMIT = CTX - OUTPUT - 128
EFFORT = "low"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def capability():
    enabled = os.getenv("PAPERLENS_STRONG", "auto") != "off"
    found = SERVER.is_file() and FILE.is_file() and FILE.stat().st_size == ASSETS[2][1]
    available = enabled and found
    return dict(
        available=available,
        model=MODEL,
        info=(
            "16K 上下文 · 中等推理强度 · 逐句复读 · 按需加载并释放"
            if available
            else "服务已禁用本地增强"
            if not enabled
            else "请先运行 scripts/fetch_strong.py 安装本地权重及运行时"
        ),
        default=available and os.getenv("PAPERLENS_STRONG") == "on",
    )


def vram():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
        creationflags=NO_WINDOW,
    )
    return tuple(int(x.strip()) for x in out.splitlines()[0].split(","))


def release():
    """Only caches owned by this research worker, while the shared device lock is held."""
    import torch

    from . import fact_model, provider, ranking, semantics, slots

    ranking.stable.encoder = None
    for fn in [provider.local_model, fact_model.large_model, slots.reranker, semantics.nli]:
        fn.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def final_content(choice):
    msg = choice["message"]
    text = msg.get("content")
    # Only the parsed final channel is accepted. Never try to recover malformed
    # responses from a raw completion, tool call or reasoning channel.
    if (
        choice.get("finish_reason") != "stop"
        or not isinstance(text, str)
        or not text.strip()
        or msg.get("tool_calls")
        or re.search(r"(?i)<\||</?think|</?analysis|\[analysis\]", text)
    ):
        raise ValueError("Invalid or unfinished final channel")
    return text.strip()


class Client:
    def __init__(self, session, url):
        self.session = session
        self.url = url
        self.load = 0.0
        self.last = {}

    def post(self, path, data, timeout=120):
        r = self.session.post(self.url + path, json=data, timeout=(3, timeout), allow_redirects=False)
        if r.status_code != 200:
            raise RuntimeError(f"Local model HTTP {r.status_code}")
        return r.json()

    effort = EFFORT
    output_limit = OUTPUT

    def count(self, messages):
        text = self.post("/apply-template", dict(messages=messages, reasoning_effort=self.effort))["prompt"]
        return len(
            self.post("/tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]
        )

    def complete(self, messages):
        start = monotonic()
        limit = OUTPUT
        if self.output_limit > OUTPUT and self.effort == "medium":
            limit = min(self.output_limit, CTX - 128 - self.count(messages))
            if limit < OUTPUT:
                raise ValueError("Not enough space in context")
        data = self.post(
            "/v1/chat/completions",
            dict(
                model=MODEL,
                messages=messages,
                temperature=0,
                seed=240,
                stream=False,
                max_tokens=limit,
                reasoning_effort=self.effort,
                cache_prompt=False,
            ),
        )
        usage = data["usage"]
        times = data.get("timings", {})
        self.last = dict(
            output_limit=limit,
            input=usage["prompt_tokens"],
            output=usage["completion_tokens"],
            seconds=round(monotonic() - start, 4),
            load_seconds=self.load,
            decode_tps=times.get("predicted_per_second"),
            prompt_tps=times.get("prompt_per_second"),
            reasoning_separated=bool(data["choices"][0]["message"].get("reasoning_content")),
            finish=data["choices"][0]["finish_reason"],
        )
        self.load = 0.0
        text = final_content(data["choices"][0])
        self.last["final_tokens"] = len(
            self.post("/tokenize", dict(content=text, add_special=False))["tokens"]
        )
        return text, self.last


@contextmanager
def server(diagnostic=None):
    if not capability()["available"]:
        raise FileNotFoundError("Missing pinned runtime or weights")
    used, total = vram()
    if total - used < 10500:
        raise MemoryError("Insufficient GPU headroom")
    t = monotonic()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Anonymous loopback traffic cannot use the worker. Do not inherit API or proxy settings.
    with tempfile.TemporaryDirectory(dir=HOME) as temp, requests.Session() as session:
        from pathlib import Path

        session.trust_env = False
        token = secrets.token_hex(32)
        path = Path(temp) / "access"
        path.write_text(token + "\n", encoding="ascii")
        session.headers.update(Authorization="Bearer " + token)
        url = f"http://127.0.0.1:{port}"
        cmd = [
            str(SERVER),
            "-m",
            str(FILE),
            "-a",
            MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key-file",
            str(path),
            "--no-webui",
            "--no-slots",
            "--no-cache-prompt",
            "--no-context-shift",
            "-np",
            "1",
            "-c",
            str(CTX),
            "-ub",
            "256",
            "-b",
            "512",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--fit",
            "on",
            "--fit-target",
            "1152",
            "--jinja",
            "--reasoning-format",
            "deepseek",
            "--reasoning-effort",
            EFFORT,
        ]
        if diagnostic:
            # Only the synthetic smoke test requests backend allocation information.
            cmd += ["-lv", "4"]
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper()
            in {
                "PATH",
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "USERPROFILE",
                "LOCALAPPDATA",
                "APPDATA",
                "NUMBER_OF_PROCESSORS",
                "CUDA_VISIBLE_DEVICES",
            }
        }
        proc = subprocess.Popen(
            cmd,
            cwd=SERVER.parent,
            stdin=subprocess.DEVNULL,
            stdout=diagnostic or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=NO_WINDOW,
        )
        try:
            while monotonic() - t < 125:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local inference stopped ({proc.returncode})")
                try:
                    r = session.get(url + "/v1/models", timeout=2, allow_redirects=False)
                    if r.status_code == 200 and any(x["id"] == MODEL for x in r.json()["data"]):
                        break
                except requests.ConnectionError:
                    pass
                sleep(0.25)
            else:
                raise TimeoutError("Local model startup timed out")
            client = Client(session, url)
            client.load = round(monotonic() - t, 4)
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)
