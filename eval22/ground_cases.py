"""Development probes. Only use the public development abstracts, never a held-out pool."""

import hashlib
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "general_eval" / "dev_papers.jsonl"
EXPECTED = {
    "faithful": "supported",
    "contradiction": "conflict",
    "misattribution": "insufficient",
    "missing": "insufficient",
    "incomparable": "insufficient",
}


# Original evidence is indexed by paper ID and zero-based block index. Only the hypotheses
# are transformed. Optional last field supplies a different asserted publication.
REAL = [
    (
        "benbaki23a",
        4,
        "faithful",
        "paraphrase",
        "CHITA extends the classical Optimal Brain Surgeon framework.",
    ),
    (
        "benbaki23a",
        7,
        "faithful",
        "numeric",
        "With only 2% of MLPNet weights retained, the approach improves accuracy by 63% relative to the state of the art.",
    ),
    (
        "jiang23b",
        5,
        "faithful",
        "paraphrase",
        "VIMA is a transformer-based robot agent that outputs motor actions autoregressively.",
    ),
    (
        "jiang23b",
        3,
        "faithful",
        "paraphrase",
        "Multimodal prompts for robot manipulation can interleave textual and visual tokens.",
    ),
    (
        "nova23a",
        4,
        "faithful",
        "paraphrase",
        "The gradient-free structured pruning framework uses only unlabeled data.",
    ),
    (
        "ma23b",
        2,
        "faithful",
        "paraphrase",
        "LIV is used to pre-train a vision-language representation from large human video datasets such as EpicKitchen.",
    ),
    (
        "humbert23a",
        2,
        "faithful",
        "paraphrase",
        "The authors describe a locally differentially private version of their estimator.",
    ),
    ("bhatnagar23a", 4, "faithful", "qualifier", "The methods achieve approximately valid coverage."),
    (
        "seo23a",
        3,
        "faithful",
        "paraphrase",
        "A multi-view masked autoencoder reconstructs pixels of randomly masked viewpoints.",
    ),
    (
        "gadhikar23a",
        6,
        "faithful",
        "paraphrase",
        "Random source networks also contain strong lottery tickets.",
    ),
    (
        "zaffran23a",
        2,
        "faithful",
        "qualifier",
        "Marginal coverage holds on imputed data for any missingness distribution and almost all imputation functions.",
    ),
    ("humbert23a", 1, "faithful", "paraphrase", "The paper introduces a quantile-of-quantiles estimator."),
    (
        "jiang23b",
        5,
        "misattribution",
        "wrong_paper",
        "VIMA is a transformer-based robot agent that outputs motor actions autoregressively.",
        "ma23b",
    ),
    (
        "benbaki23a",
        4,
        "misattribution",
        "wrong_paper",
        "CHITA extends the classical Optimal Brain Surgeon framework.",
        "nova23a",
    ),
    (
        "humbert23a",
        2,
        "misattribution",
        "wrong_paper",
        "The authors describe a locally differentially private version of their estimator.",
        "zaffran23a",
    ),
    (
        "nova23a",
        4,
        "misattribution",
        "wrong_paper",
        "The gradient-free structured pruning framework uses only unlabeled data.",
        "gadhikar23a",
    ),
    (
        "ma23b",
        2,
        "misattribution",
        "wrong_paper",
        "LIV is used to pre-train a vision-language representation from large human video datasets such as EpicKitchen.",
        "seo23a",
    ),
    (
        "gadhikar23a",
        6,
        "misattribution",
        "wrong_paper",
        "Random source networks also contain strong lottery tickets.",
        "benbaki23a",
    ),
    (
        "jiang23b",
        5,
        "misattribution",
        "entity_swap",
        "LIV is a transformer-based robot agent that outputs motor actions autoregressively.",
    ),
    (
        "benbaki23a",
        4,
        "misattribution",
        "entity_swap",
        "VIMA extends the classical Optimal Brain Surgeon framework.",
    ),
    (
        "ma23b",
        3,
        "misattribution",
        "entity_swap",
        "Given only a language or image goal, VIMA can assign dense rewards to frames in videos of unseen robots.",
    ),
    ("humbert23a", 1, "misattribution", "entity_swap", "CHITA introduces a quantile-of-quantiles estimator."),
    (
        "benbaki23a",
        7,
        "contradiction",
        "number_swap",
        "For MLPNet with only 63% of the weights retained, the approach improves accuracy by 2% relative to the state of the art.",
    ),
    (
        "benbaki23a",
        7,
        "contradiction",
        "number_change",
        "For MLPNet with only 2% of the weights retained, the approach improves accuracy by 61% relative to the state of the art.",
    ),
    (
        "benbaki23a",
        7,
        "contradiction",
        "direction",
        "For MLPNet with 2% of weights retained, the approach reduces accuracy by 63% relative to the state of the art.",
    ),
    (
        "nova23a",
        4,
        "contradiction",
        "negation",
        "The gradient-free structured pruning framework uses only labeled data.",
    ),
    ("jiang23b", 5, "contradiction", "negation", "VIMA does not output motor actions autoregressively."),
    (
        "gadhikar23a",
        6,
        "contradiction",
        "negation",
        "Random source networks do not contain strong lottery tickets.",
    ),
    (
        "humbert23a",
        2,
        "contradiction",
        "negation",
        "The authors do not describe a locally differentially private version of their estimator.",
    ),
    ("bhatnagar23a", 3, "contradiction", "direction", "The new methods maximize strongly adaptive regret."),
    (
        "nova23a",
        6,
        "missing",
        "drop_bound",
        "On a single GPU, this method reduces the original FLOP count by exactly 40%.",
    ),
    (
        "zaffran23a",
        2,
        "missing",
        "drop_qualifier",
        "Marginal coverage holds on imputed data for any missingness distribution and all imputation functions.",
    ),
    ("bhatnagar23a", 4, "missing", "drop_qualifier", "The authors prove exactly valid coverage."),
    (
        "ma23b",
        3,
        "missing",
        "new_measure",
        "LIV assigns dense rewards to each frame in videos and requires 26 ms per frame.",
    ),
    (
        "jiang23b",
        5,
        "missing",
        "new_measure",
        "VIMA outputs motor actions autoregressively and achieves a success rate of 91%.",
    ),
    (
        "benbaki23a",
        4,
        "missing",
        "new_measure",
        "CHITA extends the Optimal Brain Surgeon framework and requires 32 GB of memory.",
    ),
    (
        "seo23a",
        3,
        "missing",
        "causality",
        "Reconstructing masked viewpoints causes better real-world performance.",
    ),
    (
        "gadhikar23a",
        0,
        "missing",
        "universal",
        "Random masks always define effective sparse neural network models.",
    ),
    (
        "nova23a",
        6,
        "incomparable",
        "hardware",
        "Using a single CPU, up to 40% of the original FLOP count can be reduced.",
    ),
    (
        "nova23a",
        5,
        "incomparable",
        "benchmark",
        "The proposed approach was evaluated on ImageNet using BERT and DistilBERT.",
    ),
    (
        "benbaki23a",
        7,
        "incomparable",
        "metric",
        "For MLPNet with 2% of weights retained, recall improves by 63% relative to the state of the art.",
    ),
    ("jiang23b", 5, "incomparable", "subtask", "VIMA outputs motor actions autoregressively on subtask C."),
    (
        "ma23b",
        2,
        "incomparable",
        "date",
        "In 2018, LIV was used to pre-train the vision-language representation from EpicKitchen.",
    ),
    (
        "humbert23a",
        3,
        "incomparable",
        "dataset",
        "On dataset Alpha, prediction sets have coverage and length similar to those obtained in a centralized setting.",
    ),
]


# These artificial statements are stress tests, never literature or measured benchmark results.
FIXTURES = [
    (
        "Decoder latency on CPU is 25 ms.",
        [
            ("faithful", "unit_alias", "Decoder latency on CPU is 25 milliseconds."),
            ("contradiction", "unit_change", "Decoder latency on CPU is 25 seconds."),
            ("incomparable", "hardware", "Decoder latency on GPU is 15 ms."),
            ("missing", "new_measure", "Decoder latency on CPU is 25 ms and memory usage is 4 GiB."),
        ],
    ),
    (
        "On subtask A the macro F1 score was 82%.",
        [
            ("faithful", "metric_alias", "On subtask A the F1macro score was 82%."),
            ("incomparable", "aggregation", "On subtask A the micro F1 score was 82%."),
            ("incomparable", "subtask", "On subtask B the macro F1 score was 90%."),
            ("contradiction", "number_change", "On subtask A the macro F1 score was 83%."),
        ],
    ),
    (
        "Higher precision was associated with faster decoding.",
        [
            ("faithful", "copy", "Higher precision was associated with faster decoding."),
            ("missing", "causality", "Higher precision caused faster decoding."),
            (
                "missing",
                "new_measure",
                "Higher precision was associated with faster decoding and lower power consumption.",
            ),
        ],
    ),
    (
        "Throughput was 30 FPS in 2021 and 60 FPS in 2023.",
        [
            ("faithful", "copy", "Throughput was 30 FPS in 2021 and 60 FPS in 2023."),
            ("contradiction", "year_swap", "Throughput was 60 FPS in 2021 and 30 FPS in 2023."),
            ("incomparable", "date", "Throughput was 60 FPS in 2024."),
        ],
    ),
    (
        "In the validation split, latency ranged from 12 to 18 ms.",
        [
            ("faithful", "copy", "In the validation split, latency ranged from 12 to 18 ms."),
            ("missing", "range_collapse", "In the validation split, latency was exactly 18 ms."),
            ("incomparable", "split", "In the test split, latency ranged from 10 to 17 ms."),
        ],
    ),
    (
        "The system reached 91% accuracy but did not improve throughput.",
        [
            ("faithful", "single_fact", "The system reached 91% accuracy."),
            ("contradiction", "negation", "The system reached 91% accuracy and improved throughput."),
            ("missing", "new_measure", "The system reached 91% accuracy and improved power efficiency."),
        ],
    ),
]


def cases():
    papers = {r["id"]: r for r in map(json.loads, SOURCE.read_text(encoding="utf8").splitlines())}
    for i, (source, index, category, change, text, *owner) in enumerate(REAL, 1):
        block = papers[source]["blocks"][index]
        assert block["page"] == 0
        paper = owner[0] if owner else source
        yield {
            "id": f"abstract-{i:02}",
            "family": category,
            "change": change,
            "expected": EXPECTED[category],
            "url": papers[source]["url"],
            "block": index,
            "row": {
                "text": text,
                "paper_id": paper,
                "title": papers[paper]["title"],
                "source_id": source,
                "premise": block["text"],
                "evidence_id": hashlib.sha256(
                    f"{source}\0{block['page']}\0{block['text']}".encode()
                ).hexdigest()[:24],
            },
        }
    for i, (premise, tests) in enumerate(FIXTURES, 1):
        for j, (category, change, text) in enumerate(tests, 1):
            yield {
                "id": f"fixture-{i:02}-{j}",
                "family": category,
                "change": change,
                "expected": EXPECTED[category],
                "row": {
                    "text": text,
                    "paper_id": f"fixture-{i}",
                    "title": "Synthetic unit test",
                    "source_id": f"fixture-{i}",
                    "evidence_id": f"fixture-{i}-excerpt",
                    "premise": premise,
                },
            }
