"""Validate SM120 and the pinned encoder against an official training-only sample."""
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

BASE = Path(r"E:\PaperLensCache")
MODEL = BASE / "models" / "Qwen3-Embedding-0.6B-97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DATA = BASE / "qasper" / "qasper-train-v0.3.json"
TASK = "Given a web search query, retrieve relevant passages that answer the query"

def sample():
    papers = json.loads(DATA.read_text(encoding="utf-8"))
    for paper_id, paper in papers.items():
        paragraphs = {p for section in paper["full_text"] for p in section["paragraphs"] if p.strip()}
        for qa in paper["qas"]:
            evidence = sorted({p for annotation in qa["answers"] if not annotation["answer"]["unanswerable"]
                               for p in annotation["answer"]["evidence"] if p in paragraphs})
            if evidence:
                unrelated = next(p["abstract"] for k, p in papers.items() if k != paper_id and p["abstract"].strip())
                return paper_id, qa["question_id"], [f"Instruct: {TASK}\nQuery:{qa['question']}", evidence[0], unrelated]
    raise ValueError("No training example with exact text evidence")

def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    t = torch.arange(4, device=device)
    assert int(t.square().sum().item()) == 14
    model_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    model = AutoModel.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.bfloat16,
                                      attn_implementation="sdpa").to(device).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - model_start
    paper_id, question_id, texts = sample()
    start = time.perf_counter()
    with torch.inference_mode():
        batch = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        states = model(**batch).last_hidden_state
        vectors = F.normalize(states[:, -1].float(), dim=-1)
        similarities = (vectors[0] @ vectors[1:].T).tolist()
    report = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(), "arch_list": torch.cuda.get_arch_list(),
        "cuda_tensor_check": 14, "dtype": str(model.dtype), "pooling": "last non-padding, left padding",
        "shape": list(vectors.shape), "norms": vectors.norm(dim=1).tolist(),
        "cosine_related_unrelated": similarities, "train_paper_id": paper_id, "train_question_id": question_id,
        "load_seconds": load_s, "encode_seconds": time.perf_counter() - start,
        "gpu_peak_allocated": torch.cuda.max_memory_allocated(),
    }
    assert all(abs(n - 1.0) < 1e-5 for n in report["norms"])
    value = json.dumps(report, ensure_ascii=False, indent=2)
    Path("artifacts/qwen_probe.json").write_text(value + "\n", encoding="utf-8")
    print(value)

if __name__ == "__main__":
    main()
