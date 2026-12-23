"""A bounded local companion for the accuracy pipeline. No remote fallback, no raw completions."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep

import requests

from research import strong_runtime as rt
from scripts.fetch_accuracy import GEMMA_FILE, HOME, MODELS, directory

GPT = "gpt-oss-20b-MXFP4"
GEMMA = "gemma-4-12B-it-Q4_0"
WEIGHTS = {
    GPT: (rt.FILE, rt.ASSETS[2][1]),
    GEMMA: (directory("gemma") / GEMMA_FILE, MODELS["gemma"][2][GEMMA_FILE][0]),
}
SEED = 240


def available(name):
    path, size = WEIGHTS[name]
    return (
        os.getenv("PAPERLENS_STRONG", "auto") != "off"
        and rt.SERVER.is_file()
        and path.is_file()
        and path.stat().st_size == size
    )


def release():
    from .entailment import multilingual

    multilingual.cache_clear()
    rt.release()


def clean(text, limit=12000):
    # Do not allow untrusted role and control markers into the model template.
    text = str(text).replace("<", "‹").replace(">", "›")
    return " ".join(text.split())[:limit]


class Worker(rt.Client):
    def __init__(self, session, url, name, context, effort):
        super().__init__(session, url)
        self.name = name
        self.context = context
        self.effort = effort
        self.calls = []
        self.template_options = (
            {"reasoning_effort": effort}
            if name == GPT
            else {"chat_template_kwargs": {"enable_thinking": effort != "off"}}
        )

    def render(self, messages):
        return self.post(
            "/apply-template", {"messages": messages, **self.template_options}
        )["prompt"]

    def tokens(self, text, special=False):
        return len(
            self.post(
                "/tokenize",
                {"content": text, "parse_special": special, "add_special": False},
            )["tokens"]
        )

    def count(self, messages):
        return self.tokens(self.render(messages), True)

    def generate(self, messages, *, stage="read", cap=2550, schema=None):
        """Reject truncated messages and retain counters for unsuccessful calls."""
        t = monotonic()
        record = {
            "stage": stage,
            "model": self.name,
            "effort": self.effort,
            "finish": "error",
            "load_seconds": self.load,
            "output_limit": cap,
            "input": 0,
            "output": 0,
            "final_tokens": 0,
            "schema": bool(schema),
        }
        self.last = record
        self.calls.append(record)
        self.load = 0
        try:
            template = self.render(messages)
            n = self.tokens(template, True)
            record.update(
                template_tokens=n,
                template_digest=hashlib.sha256(template.encode()).hexdigest(),
            )
            if cap < 1 or n + cap + 64 > self.context:
                record["finish"] = "context"
                raise ValueError("Request outside context")
            data = {
                "model": self.name,
                "messages": messages,
                "temperature": 0,
                "seed": SEED,
                "stream": False,
                "cache_prompt": False,
                "max_tokens": cap,
                **self.template_options,
            }
            if schema is not None:
                data["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "strict": True,
                        "schema": schema,
                    },
                }
            answer = self.post("/v1/chat/completions", data, timeout=240)
            u = answer["usage"]
            timing = answer.get("timings", {})
            choice = answer["choices"][0]
            hidden = choice["message"].get("reasoning_content") or ""
            record.update(
                input=u["prompt_tokens"],
                output=u["completion_tokens"],
                decode_tps=timing.get("predicted_per_second"),
                prompt_tps=timing.get("prompt_per_second"),
                finish=choice.get("finish_reason"),
                reasoning_tokens=self.tokens(hidden) if hidden else 0,
            )
            try:
                result = rt.final_content(choice)
                if re.search(
                    r"(?i)<(?:/[a-z]+|channel>|turn>|[a-z]+_of_turn>|tool_call>)",
                    result,
                ):
                    raise ValueError("Unexpected channel or control marker")
            except ValueError:
                if record["finish"] == "stop":
                    record["finish"] = "malformed"
                raise
            record["final_tokens"] = self.tokens(result)
            return result
        finally:
            record["seconds"] = round(monotonic() - t, 4)


def command(path, key, port, name, context, effort):
    options = (
        ["--reasoning-effort", effort]
        if name == GPT
        else ["--reasoning", "off" if effort == "off" else "on"]
    )
    return [
        str(rt.SERVER),
        "-m",
        str(path),
        "-a",
        name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key-file",
        str(key),
        "--no-webui",
        "--no-slots",
        "--no-cache-prompt",
        "--no-context-shift",
        "-np",
        "1",
        "-c",
        str(context),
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
        *options,
    ]


@contextmanager
def worker(name=GPT, context=16384, effort="low", *, smoke_log=None):
    if context not in (16384, 24576, 32768) or effort not in (
        ("low", "medium", "high") if name == GPT else ("off", "on")
    ):
        raise ValueError("Unexpected generation configuration")
    if not available(name):
        raise FileNotFoundError("Local model disabled or missing")
    used, total = rt.vram()
    if total - used < (10500 if name == GPT else 8100):
        raise MemoryError("Insufficient device memory")
    start = monotonic()
    HOME.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(dir=HOME) as temp, requests.Session() as session:
        session.trust_env = False
        secret = secrets.token_hex(32)
        key = Path(temp) / "access"
        key.write_text(secret + "\n", encoding="ascii")
        session.headers.update(Authorization="Bearer " + secret)
        url = f"http://127.0.0.1:{port}"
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
        cmd = command(WEIGHTS[name][0], key, port, name, context, effort)
        proc = subprocess.Popen(
            cmd,
            cwd=rt.SERVER.parent,
            stdin=subprocess.DEVNULL,
            stdout=smoke_log or subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=rt.NO_WINDOW,
        )
        try:
            while monotonic() - start < 150:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local model exited ({proc.returncode})")
                try:
                    r = session.get(
                        url + "/v1/models", timeout=2, allow_redirects=False
                    )
                    if r.status_code == 200 and any(
                        x["id"] == name for x in r.json()["data"]
                    ):
                        break
                except (requests.ConnectionError, requests.ReadTimeout):
                    pass
                sleep(0.25)
            else:
                raise TimeoutError("Local worker startup timeout")
            client = Worker(session, url, name, context, effort)
            client.load = round(monotonic() - start, 4)
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
