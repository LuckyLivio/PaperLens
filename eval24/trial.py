"""Serial-by-model, paired evidence replay. Inference never consumes labels except dev oracle selection."""

import argparse
import gzip
import hashlib
import json
import os
from contextlib import nullcontext
from time import perf_counter

from eval22.trial import grade
from eval23.trial import invoke
from research import fact_model
from research import strong_runtime as rt
from research.strong_answer import fit, sections

from .corpus import LOCAL, OUT, benchmark

TAGS = {"small": fact_model.SMALL, "large": fact_model.LARGE, "oss": rt.MODEL}


class Qwen:
    def __init__(self, model):
        import torch

        start = perf_counter()
        self.tok, self.model = fact_model.bundle(model)
        torch.cuda.synchronize()
        self.load = round(perf_counter() - start, 4)
        self.last = {}

    def tokenize(self, messages):
        return self.tok.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, tokenize=True, return_tensors="pt"
        )

    def count(self, messages):
        return self.tokenize(messages).shape[-1]

    def complete(self, messages):
        import torch

        start = perf_counter()
        x = self.tokenize(messages).to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                max_new_tokens=rt.OUTPUT,
                max_time=180,
                pad_token_id=self.tok.eos_token_id,
            )[0, x.shape[-1] :].tolist()
        elapsed = perf_counter() - start
        text = self.tok.decode(output, skip_special_tokens=True)
        stop = output[-1] in {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        self.last = dict(
            input=x.shape[-1],
            output=len(output),
            seconds=round(elapsed, 4),
            load_seconds=self.load,
            decode_tps=None,
            combined_tps=round(len(output) / elapsed, 3),
            final_tokens=len(self.tok.encode(text, add_special_tokens=False)),
            finish="stop" if stop else "length",
        )
        self.load = 0
        return rt.final_content(
            dict(message=dict(content=text), finish_reason=self.last["finish"])
        ), self.last


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return [json.loads(x) for x in f]


def oracle(q, pool):
    from eval23.report import matching_ids

    ids = set()
    for r in q["refs"]:
        hit = list(matching_ids(r, pool))
        if not hit:
            raise ValueError("Missing reference block")
        ids.add(hit[0])
    return [e for e in pool if e["id"] in ids]


def measured(q, docs, pool, base, arm, model, client):
    start = perf_counter()
    ev = base["evidence"]
    if arm.endswith("oracle"):
        ev = oracle(q, pool)
    if "pages" in arm:
        ev = sections(ev, pool)
    plan = base["slot_plan"]
    if arm.startswith(("read", "focus")):
        from research.strong_read import context, read

        ev = context(plan, base["evidence"], pool) if "pages" in arm else base["evidence"]
    if arm in ("focus", "focus-low"):
        from research.strong_focus import compact

        ev = compact(plan, ev, pool, 48)
    policy = "guided" if arm.endswith("guided") else "direct"
    warnings = []
    raw = ""
    usage = {}
    n = None
    client.last = {}
    try:
        if arm.startswith(("read", "focus")):
            policy = "read"
            ev, raw, usage = read(
                client,
                q["topic"],
                docs,
                ev,
                plan,
                focused=arm.startswith("focus"),
                effort="low" if arm == "focus-low" else "medium",
            )
            n = usage["input"]
        else:
            ev, prompt, n = fit(client, q["topic"], docs, ev, policy, plan)
            raw, usage = client.complete(prompt)
    except (ValueError, RuntimeError) as exc:
        warnings = [type(exc).__name__]
        usage = client.last
    shared = [x for x in base["events"] if x["node"] in {"planner", "retrieval", "evidence_agent"}]
    seconds = perf_counter() - start + sum(x["ms"] for x in shared) / 1000 + usage.get("load_seconds", 0)
    b = dict(
        tokens=usage.get("input", 0) + usage.get("output", 0),
        completion_tokens=usage.get("output", 0),
        calls=base["budget"]["calls"]
        - int(base["budget"]["tokens"] > 0)
        + usage.get("calls", int(bool(usage))),
        max_calls=64,
        max_tokens=2 * rt.CTX if policy == "read" else rt.CTX,
        retries=0,
    )
    return dict(
        id=q["id"],
        topic=q["topic"],
        arm=arm,
        local_name=model,
        policy=policy,
        slot_plan=plan,
        events=shared,
        raw=raw,
        usage=usage,
        template_tokens=n,
        seconds=seconds,
        warnings=warnings,
        budget=b,
        evidence=ev,
    )


def run(split, track, resume):
    if split == "heldout":
        from .seal import ARMS, check

        seal = check()
        arms = ARMS[track]
    else:
        seal = "dev"
        arms = {
            "matrix": ["matrix"],
            "small": ["small"],
            "large": ["large"],
            "oss": ["oss", "oss-guided", "oss-pages", "oss-oracle"],
            "oss-low": ["focus-low"],
            "oss-focus": ["focus"],
            "oss-read": ["read", "read-pages"],
            "large-context": ["large-pages", "large-oracle"],
        }[track]
    matrix = OUT / f"{split}-matrix.jsonl.gz"
    path = OUT / f"{split}-{track}.jsonl.gz"
    log = LOCAL / path.stem
    if path.exists() or (log.exists() and not resume):
        raise FileExistsError(path.name)
    if track == "matrix" and fact_model.active() != fact_model.SMALL:
        raise ValueError("matrix requires 1.7B")
    runner = track.split("-")[0]
    if runner == "large" and os.getenv("PAPERLENS_FACT_MODEL") != fact_model.LARGE:
        raise ValueError("set PAPERLENS_FACT_MODEL=Qwen3-8B-NF4")
    bases = {i["id"]: i for i in rows(matrix)} if track != "matrix" else {}
    prefix = rows(log) if log.exists() else []
    with (
        benchmark(split) as (qs, docs, pool, score),
        log.open("a" if resume else "x", encoding="utf8", newline="\n") as f,
    ):
        order = [
            (q, arm)
            for i, q in enumerate(qs)
            for arm in arms[i % len(arms) :] + arms[: i % len(arms)]
            if not (arm.endswith("oracle") and not q["refs"])
        ]
        for old, (q, arm) in zip(prefix, order):
            if (old["id"], old["arm"], old["seal"]) != (q["id"], arm, seal):
                raise ValueError("Non-prefix")
        if len(prefix) > len(order):
            raise ValueError("Unexpected extra rows")
        with (
            rt.server() if runner == "oss" else nullcontext(None if track == "matrix" else Qwen(TAGS[runner]))
        ) as client:
            for i, (q, arm) in enumerate(order[len(prefix) :], len(prefix)):
                if track == "matrix":
                    data = grade(q, invoke(q["topic"], "matrix", docs, pool), score)
                    data.update(arm=arm)
                else:
                    base = bases[q["id"]]
                    assert base["topic"] == q["topic"] and base["seal"] == seal
                    data = measured(q, docs, pool, base, arm, TAGS[runner], client)
                if runner != "oss":
                    import torch

                    data["torch_peak_MiB"] = round(torch.cuda.max_memory_allocated() / 1024**2)
                data.update(seal=seal, cold=i == len(prefix), device_MiB=rt.vram()[0])
                print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=f, flush=True)
                print(
                    i + 1,
                    len(order),
                    q["id"],
                    arm,
                    round(data["seconds"], 1),
                    data["budget"]["tokens"],
                    data.get("usage", {}).get("output"),
                    data["warnings"],
                    flush=True,
                )
    with gzip.open(path, "xb") as f:
        f.write(log.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "heldout"])
    parser.add_argument(
        "track", choices=["matrix", *TAGS, "large-context", "oss-read", "oss-focus", "oss-low"]
    )
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    run(a.split, a.track, a.resume)
