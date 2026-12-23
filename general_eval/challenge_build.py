"""Recreate the independent ICML 2023 challenge from publisher records only."""

import hashlib
import json

from .corpus import BASE, DEV, TEST, record
from .metrics import has, norm

GROUPS = {
    "forecasting": ("woo23b", "shen23d", "reneau23a"),
    "exploration": ("kim23k", "lobel23a", "henaff23a"),
    "quantization": ("xiao23c", "wu23k", "lee23h"),
}
# Each anchor indexes one source in GROUPS and a zero-based text block in record().
# Only the first phrase must be verbatim. Additional phrases are accepted variants.
QUESTIONS = [
    (
        "forecasting",
        "survey",
        "What are the core modeling ideas behind DeepTime, TimeDiff and the feature programming approach for noisy multivariate time series?",
        "Distinguish meta-optimization for time indices, the two diffusion conditioning mechanisms, and the spin-gas view of trajectory increments.",
        ("woo23b", 3, "meta-optimization", "metaoptimization"),
        ("shen23d", 2, "future mixup", "future mix-up"),
        (
            "shen23d",
            2,
            "autoregressive initialization",
            "autoregressive initialisation",
        ),
        ("reneau23a", 2, "spin-gas", "spin gas"),
    ),
    (
        "forecasting",
        "comparison",
        "Compare the diagrams for DeepTime and the feature programming pipeline. What features and neural layers does the first show, and what can a user customize in the second?",
        "Use the two figure captions. Name the Fourier input and MLP layers, then identify the templates, operation modules and feature flows that users can configure.",
        ("woo23b", 8, "Fourier features", "Fourier feature"),
        ("woo23b", 8, "MLPs", "MLP", "multilayer perceptrons"),
        ("reneau23a", 6, "feature templates", "feature template"),
        ("reneau23a", 6, "operation modules", "operation module"),
        ("reneau23a", 6, "feature flows", "feature flow"),
    ),
    (
        "forecasting",
        "numeric",
        "How many real-world datasets were used to test TimeDiff? Separately, what stack count and hidden size did the DeepTime authors specify for their N-HiTS baseline?",
        "Separate TimeDiff's nine datasets from the N-HiTS baseline with three stacks and hidden size 512. Do not attribute that baseline configuration to DeepTime itself.",
        ("shen23d", 4, "nine real-world datasets", "9 real-world datasets"),
        ("woo23b", 10, "3 stacks", "three stacks"),
        (
            "woo23b",
            10,
            "512 hidden size",
            "hidden size of 512",
            "hidden size 512",
            "512 hidden units",
        ),
    ),
    (
        "forecasting",
        "unanswerable",
        "What mean absolute error did DeepTime, TimeDiff and the programmable feature approach each obtain on the same 96-step test window and split?",
        "No common test window with all three MAE results is documented. Decline the numerical comparison.",
    ),
    (
        "exploration",
        "comparison",
        "How does LESSON adapt exploration to a task, and when does the study of contextual MDPs favor episodic novelty bonuses over global ones?",
        "Identify the option-critic strategy selection and tie episodic bonuses to limited shared structure across episodes.",
        ("kim23k", 0, "option-critic", "option critic"),
        ("kim23k", 1, "adaptively select", "adaptive selection", "adaptively choose"),
        (
            "henaff23a",
            4,
            "little shared structure",
            "little structure is shared",
            "low shared structure",
        ),
    ),
    (
        "exploration",
        "fact",
        "Which two environments are named in the LESSON evaluation, which visual tasks tested recovery of visitation counts in the coin-flip study, and which benchmark suite evaluated the combined novelty bonuses?",
        "Map MiniGrid and Atari to LESSON, Gridworld and TAXI to the visual count-recovery experiments, and MiniHack to the combined bonuses.",
        ("kim23k", 2, "MiniGrid", "Mini Grid"),
        ("kim23k", 2, "Atari"),
        ("lobel23a", 5, "Gridworld", "Grid World"),
        ("lobel23a", 5, "TAXI"),
        ("henaff23a", 7, "MiniHack", "Mini Hack"),
    ),
    (
        "exploration",
        "numeric",
        "Compare the scope of the reported exploration gains. Across how many tasks was the coin-flip bonus evaluated, and for how many MiniHack tasks did the global and episodic bonus study report a new best result?",
        "The coin-flip comparison covers nine tasks and wins on most, not necessarily all. The other result concerns sixteen MiniHack tasks. Keep denominators separate.",
        (
            "lobel23a",
            3,
            "9 challenging exploration tasks",
            "nine challenging exploration tasks",
            "9 tasks",
            "nine tasks",
        ),
        (
            "henaff23a",
            7,
            "16 tasks",
            "sixteen tasks",
            "16 MiniHack tasks",
            "sixteen MiniHack tasks",
        ),
    ),
    (
        "exploration",
        "unanswerable",
        "What paired p-value establishes that LESSON beats the coin-flip pseudocount method on Montezuma's Revenge using identical random seeds?",
        "The excerpts contain no such paired test or matched seeds. Do not infer significance from separate experiments.",
    ),
    (
        "quantization",
        "survey",
        "How does SmoothQuant address activation outliers, what operation does FlexRound use for rounding, and for which language model architecture did the INT4 study find a large accuracy loss?",
        "Trace the transfer of difficulty from activations to weights, the element-wise division mechanism, and degradation for decoder-only W4A4 models.",
        (
            "xiao23c",
            4,
            "from activations to weights",
            "from the activations to the weights",
        ),
        ("lee23h", 2, "element-wise division", "elementwise division"),
        ("wu23k", 3, "decoder-only", "decoder only"),
    ),
    (
        "quantization",
        "fact",
        "For the OPT-175B evaluation in SmoothQuant's Table 3, which metric summarizes the zero-shot benchmarks? Which measure does that paper use for language modeling and which does the INT4 paper give for GPT-type models in Table 1?",
        "Identify average accuracy for the zero-shot benchmarks. Attribute perplexity to both language modeling evaluations.",
        ("xiao23c", 12, "average accuracy", "mean accuracy"),
        ("xiao23c", 12, "perplexity", "PPL"),
        ("wu23k", 9, "perplexity", "PPL"),
    ),
    (
        "quantization",
        "numeric",
        "What model size does SmoothQuant say it can serve on one node? In the separate INT4 encoder study, report the speedups over FP16 for latency-oriented and throughput-oriented scenarios.",
        "Distinguish the 530B deployment from the INT4 latency factor of 8.5 and throughput improvement of up to 3 times. Do not use the BERT INT8 baseline.",
        ("xiao23c", 7, "530B", "530 billion", "530 B"),
        ("wu23k", 5, r"8.5\times", "8.5x", "8.5×", "8.5 times"),
        ("wu23k", 5, r"3\times", "3x", "3×", "3 times"),
    ),
    (
        "quantization",
        "unanswerable",
        "On the same transformer and inference batch, how many GiB of peak device memory separate a four-bit FlexRound deployment and SmoothQuant W8A8?",
        "No paired peak memory in GiB under matched inference conditions is available. Decline the calculation.",
    ),
]


def assemble(papers):
    rows = []
    for n, (group, kind, topic, criterion, *targets) in enumerate(QUESTIONS, 1):
        refs = []
        for pid, index, answer, *aliases in targets:
            block = papers[pid]["blocks"][index]
            if (
                pid not in GROUPS[group]
                or not has(norm(block["text"]), answer)
                or answer not in block["text"]
            ):
                raise ValueError((pid, index, answer))
            refs.append(
                {
                    "paper_id": pid,
                    "quote": block["text"],
                    "answer": answer,
                    "aliases": aliases,
                    "page": block["page"],
                    "kind": block["kind"],
                }
            )
        if kind == "unanswerable":
            if refs:
                raise ValueError("Unexpected reference for a refusal")
        elif len({r["paper_id"] for r in refs}) < 2:
            raise ValueError("Every positive case must require multiple sources")
        rows.append(
            {
                "id": f"challenge-{n:02d}",
                "topic": topic,
                "domain": "machine_learning",
                "cluster": group,
                "kind": kind,
                "refs": refs,
                "rubric": [criterion],
            }
        )
    if len({q["topic"] for q in rows}) != 12 or {
        r["paper_id"] for q in rows for r in q["refs"]
    } != set(papers):
        raise ValueError("Duplicate prompts or unused sources")
    return rows


def build():
    keys = sorted(pid for group in GROUPS.values() for pid in group)
    previous = {pid for s in (DEV, TEST) for g in s.values() for pid in g.split()}
    if (
        len(set(keys)) != 9
        or previous.intersection(keys)
        or set(GROUPS).intersection(DEV.keys() | TEST.keys())
    ):
        raise ValueError("Invalid split")
    papers = {pid: record(pid) for pid in keys}
    for filename, rows in (
        ("challenge_papers.jsonl", list(papers.values())),
        ("challenge.jsonl", assemble(papers)),
    ):
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        path = BASE / filename
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(
                    f"Drift in {filename}. Keep the sealed dataset intact."
                )
        else:
            path.write_bytes(data)
        print(filename, len(rows), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    build()
