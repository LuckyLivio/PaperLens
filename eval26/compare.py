"""Oracle E. Replay the exact same source messages through a common pre-verifier parser."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager
from statistics import mean
from time import perf_counter

from eval25.corpus import benchmark
from research import fact_model, strong_answer
from research import strong_runtime as rt
from research.accuracy.runtime import GEMMA, GPT, worker
from research.strong_verify import with_gaps
from scripts import agent_large, agent_models, fetch_accuracy

from .ledger import LOCAL, OUT, ROOT, event, experiment, pack, read, sha
from .oracle import documents

SOURCE = OUT / "26-OA.jsonl.gz"
ARMS = {
    "low": (
        GPT,
        "low",
        2550,
        "MXFP4",
        "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    ),
    "medium": (
        GPT,
        "medium",
        2550,
        "MXFP4",
        "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    ),
    "extended": (
        GPT,
        "high",
        4096,
        "MXFP4",
        "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",
    ),
    "gemma": (GEMMA, "off", 2550, "QAT Q4_0", fetch_accuracy.GEMMA_REV),
    "gthink": (GEMMA, "on", 2550, "QAT Q4_0", fetch_accuracy.GEMMA_REV),
    "small": (fact_model.SMALL, "off", 2550, "BF16", agent_models.GEN_REV),
    "qwen": (fact_model.LARGE, "off", 2550, "NF4 / double quant BF16", agent_large.REV),
}


class Qwen:
    def __init__(self, name):
        import torch

        t = perf_counter()
        self.tok, self.net = fact_model.bundle(name)
        if self.net.device.type != "cuda":
            raise RuntimeError("Expected a GPU")
        torch.cuda.synchronize()
        self.load = perf_counter() - t
        self.last = {}

    def generate(self, messages, cap):
        import torch

        t = perf_counter()
        tok = self.tok
        x = tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_tensors="pt",
        ).to(self.net.device)
        if x.shape[-1] + cap + 64 > 16384:
            raise ValueError("Context too large")
        with torch.inference_mode():
            ids = self.net.generate(
                x,
                attention_mask=torch.ones_like(x),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=cap,
                max_time=220,
                pad_token_id=tok.eos_token_id,
            )[0, x.shape[-1] :].tolist()
        text = tok.decode(ids, skip_special_tokens=True)
        end = ids and ids[-1] in {
            tok.eos_token_id,
            tok.convert_tokens_to_ids("<|im_end|>"),
        }
        self.last = {
            "input": x.shape[-1],
            "output": len(ids),
            "seconds": round(perf_counter() - t, 4),
            "load_seconds": self.load,
            "reasoning_tokens": 0,
            "final_tokens": len(tok.encode(text, add_special_tokens=False)),
            "finish": "stop" if end else "length",
        }
        self.load = 0
        return rt.final_content(
            {"message": {"content": text}, "finish_reason": self.last["finish"]}
        )


@contextmanager
def backend(name, effort, replay):
    if replay:
        yield None
    elif name in (GPT, GEMMA):
        with worker(name, 16384, effort) as client:
            yield client
    else:
        yield Qwen(name)


def smoke(arm, tag):
    name, effort, _cap, _, _ = ARMS[arm]
    cases = [
        (
            "plain",
            "Return the requested city name only. The excerpt names Lisbon. Which city is named?",
            None,
        ),
        (
            "schema",
            "Which city does the excerpt name? The excerpt names Lisbon. Return a JSON object with key city.",
            {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        ),
    ]
    with (
        experiment(
            tag,
            [x[0] for x in cases],
            {"model": name, "effort": effort, "synthetic": True},
        ) as (_, save),
        (LOCAL / (tag + ".log")).open("xb") as log,
        worker(name, effort=effort, smoke_log=log) as client,
    ):
        for kind, body, schema in cases:
            msg = [
                {
                    "role": "system",
                    "content": "Answer using only the provided excerpt.",
                },
                {"role": "user", "content": body},
            ]
            raw = ""
            error = ""
            try:
                raw = client.generate(msg, stage=kind, cap=512, schema=schema)
                ok = (
                    json.loads(raw) == {"city": "Lisbon"}
                    if schema
                    else raw.strip(". \n") == "Lisbon"
                )
            except (RuntimeError, ValueError) as exc:
                error = str(exc)
                ok = False
            save(
                {
                    "id": kind,
                    "usage": client.last,
                    "raw": raw,
                    "ok": ok,
                    "warnings": [error] if error else [],
                    "seconds": client.last["seconds"],
                    "device_MiB": rt.vram()[0],
                }
            )


def run(arm, tag, resume):
    rows = read(SOURCE)
    docs = documents()
    name, effort, cap, quant, rev = ARMS[arm]
    cfg = {
        "role": "diagnosis",
        "source": sha(SOURCE),
        "model": name,
        "rev": rev,
        "format": quant,
        "effort": effort,
        "output_cap": cap,
        "context": 16384,
        "temperature": 0,
        "seed": 240,
        "prompt": sha(ROOT / "research/strong_answer.py"),
        "replay": arm == "low",
        "checker": "none",
    }
    with (
        experiment(tag, [x["id"] for x in rows], cfg, resume=resume) as (n, save),
        backend(name, effort, arm == "low") as client,
    ):
        for row in rows[n:]:
            msg = strong_answer.messages(row["topic"], docs, row["evidence"])
            errors = []
            if arm == "low":
                raw = row["raw_stages"][0]
                usage = row["usage"]["stages"][0]
                vram = row["device_MiB"]
            else:
                try:
                    raw = client.generate(msg, cap=cap)
                except ValueError as exc:
                    raw = ""
                    errors.append(str(exc))
                usage = client.last
                vram = rt.vram()[0]
            save(
                {
                    "id": row["id"],
                    "raw": raw,
                    "usage": usage,
                    "prompt_digest": hashlib.sha256(pack(msg).encode()).hexdigest(),
                    "seconds": usage["seconds"] + usage.get("load_seconds", 0),
                    "device_MiB": vram,
                    "warnings": errors,
                }
            )


def grade(arm, tag):
    rows = read(SOURCE)
    docs = documents()
    judged = []
    with benchmark("heldout") as (qs, score):
        qs = {q["id"]: q for q in qs if q["refs"]}
        for row, ans in zip(rows, read(OUT / (tag + ".jsonl.gz")), strict=True):
            assert row["id"] == ans["id"]
            msg = strong_answer.messages(row["topic"], docs, row["evidence"])
            assert (
                ans["prompt_digest"] == hashlib.sha256(pack(msg).encode()).hexdigest()
            )
            items, gaps, invalid = strong_answer.parse(
                ans["raw"], row["evidence"], docs, row["slot_plan"]
            )
            kept = [i | {"status": "supported"} for i in items]
            out = with_gaps(row["topic"], kept, gaps) if kept or gaps else []
            q = qs[row["id"]]
            metric = score(q, row["evidence"], out)
            judged.append(
                {
                    "id": row["id"],
                    "kind": q["kind"],
                    "n": len(q["refs"]),
                    "complete": int(metric["complete"]),
                    "hits": metric["counts"]["grounded"],
                    "claims": len(items),
                    "unparsed": len(invalid),
                    "invalid": not bool(items or gaps),
                    "truncated": ans["usage"]["finish"] == "length",
                    "seconds": ans["usage"]["seconds"],
                    "tokens": ans["usage"]["output"],
                    "reason": ans["usage"].get("reasoning_tokens", 0),
                }
            )
    assert len(judged) == 56 and sum(r["n"] for r in judged) == 182
    from .diagnosis import write_csv

    write_csv(tag + "-draft.csv", judged)
    result = {
        k: sum(x[k] for x in judged)
        for k in ("n", "complete", "hits", "claims", "unparsed", "invalid", "truncated")
    }
    result.update(
        {
            k: round(mean(x[k] for x in judged), 3)
            for k in ("seconds", "tokens", "reason")
        }
    )
    result["types"] = {
        k: sum(r["complete"] for r in judged if r["kind"] == k)
        for k in sorted({r["kind"] for r in judged})
    }
    event(tag, "scored", arm=arm, questions=len(judged), **result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--tag")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--grade-only", action="store_true")
    args = p.parse_args()
    name = args.tag or ("26-SM-" if args.smoke else "26-OE-") + args.arm
    if args.smoke:
        smoke(args.arm, name)
    else:
        if not args.grade_only:
            run(args.arm, name, args.resume)
        grade(args.arm, name)
