"""Evaluate the frozen development winner and separately specified deployed routes."""

import os

import torch

from paperlens.ranking.hybrid import CONTROL, HYBRID
from paperlens.ranking import Paragraph
from paperlens.ranking.qasper import file_digest, load_json
from scripts.final_retrieval_benchmark import Evaluator, OUT, ROOT, aggregate, fingerprints, intervals, run_suite
from scripts.hybrid_benchmark import save, utc


class ProductEvaluator(Evaluator):
    def prepare(self, doc, pdf_path):
        pools, paragraphs, observations = super().prepare(doc, pdf_path)
        pools["original"] = doc["paragraphs"]
        self.quick_paragraphs = [Paragraph(r["paragraph_id"], r["text"], tuple(r["section_path"]), r["section_id"])
                                 for r in doc["paragraphs"]]
        self.encoder.encode([p.text for p in self.quick_paragraphs])
        self.encoder.encode([p.heading for p in self.quick_paragraphs if p.heading])
        return pools, paragraphs, observations

    def rank(self, query, pools, paragraphs, method, profile, prompt):
        if profile == "original":
            return super().rank(query, pools, self.quick_paragraphs, method, "raw", prompt)
        return super().rank(query, pools, paragraphs, method, profile, prompt)


def main():
    selection = load_json(OUT / "selection.json")
    if fingerprints() != selection["frozen_files"]:
        raise ValueError("Frozen files differ from development")
    start = OUT / "holdout_start.json"
    if start.exists():
        raise FileExistsError(start)
    prompt = selection["instruction_key"]
    bonus = selection["coverage_bonus_enabled"]
    plans = {
        "bm25": ("bm25", "raw", "", False),
        "qwen": ("qwen", "raw", "", False),
        "v2_uniform": ("v2", "raw", "", False),
        "v1_ablated": ("ablated", "raw", "", False),
        "product_quick": ("ablated", "original", "", False),
        "p10_hybrid": (HYBRID, "raw", "answer", False),
        "p11_assembly": (HYBRID, "p11", "answer", False),
        "final_precision": (HYBRID, "raw", prompt, bonus),
        "dev_selected_assembly": (HYBRID, selection["selected_structure_profile"], prompt, bonus),
        "final_precision_assembly": (HYBRID, "markers", prompt, bonus),
        "open_control": (CONTROL, "raw", prompt, bonus),
        "open_control_assembly": (CONTROL, "markers", prompt, bonus),
    }
    save(start, {"started_utc": utc(), "selection_sha256": file_digest(OUT / "selection.json"),
                 "parse_index_sha256": file_digest(OUT / "parse_index.json"),
                 "release_protocol_sha256": file_digest(OUT / "deployment_protocol.md"),
                 "release_runner_sha256": file_digest(ROOT / "scripts/final_release_holdout.py"),
                 "plans": plans})
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(2)
    evaluator = ProductEvaluator()
    records, observations = run_suite(evaluator, "holdout", plans, "holdout")
    pairs = [("final_precision", m) for m in ("p10_hybrid", "open_control", "v1_ablated", "bm25", "product_quick")]
    pairs += [("final_precision_assembly", m) for m in ("p11_assembly", "open_control_assembly", "final_precision")]
    save(OUT / "holdout_summary.json", {"completed_utc": utc(), "n": len(records), "metrics": aggregate(records),
         "paired_bootstrap": intervals(records, pairs), "reranker": evaluator.scorer.fingerprint(),
         "pdf_marker_counts": {pid: len(v) for pid, v in observations.items()},
         "gpu": torch.cuda.get_device_name(), "peak_allocated_mib": torch.cuda.max_memory_allocated()/1048576})


if __name__ == "__main__":
    main()
