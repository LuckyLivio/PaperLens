"""One-pair local-only LoRA correctness and GPU smoke for the Qwen reranker."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from paperlens.ranking.cross_encoder import ANSWER_INSTRUCTION, PAIR_FORMAT, PREFIX, SUFFIX

REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
MODEL = ROOT / ".local/cache/models" / f"Qwen3-Reranker-0.6B-{REVISION}"
TRAIN = ROOT / "artifacts/v2/train/index.json"
OUT = ROOT / ".local/agent30/rank-smoke"
YES, NO = 9692, 2753  # replaced with tokenizer-derived IDs at runtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUT)
    args = ap.parse_args()
    random.seed(30)
    torch.manual_seed(30)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required")
    model_files = list(MODEL.iterdir())
    if not (MODEL / "model.safetensors").is_file() or not TRAIN.is_file():
        raise FileNotFoundError("Pinned local base model and QASPER training index are required")
    data = json.loads(TRAIN.read_text("utf8"))
    paper = data["papers"][0]
    query = next(q for q in paper["queries"] if q.get("gold"))
    by_id = {p["id"]: p["text"] for p in paper["paragraphs"]}
    positive = by_id[query["gold"][0]]
    negative = next(p["text"] for p in paper["paragraphs"] if p["id"] not in query["gold"])
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, padding_side="left")
    prefix, suffix = tokenizer(PREFIX, add_special_tokens=False)["input_ids"], tokenizer(SUFFIX, add_special_tokens=False)["input_ids"]
    if not tokenizer.pad_token_id:
        tokenizer.pad_token = tokenizer.eos_token
    def pack(document):
        text = PAIR_FORMAT.format(instruction=ANSWER_INSTRUCTION, query=query["text"], document=document)
        body = tokenizer(text, add_special_tokens=False, truncation=True, max_length=384-len(prefix)-len(suffix))["input_ids"]
        return prefix + body + suffix
    batch = tokenizer.pad([{"input_ids": pack(x)} for x in [positive, negative]], padding=True, return_tensors="pt").to("cuda")
    yes, no = tokenizer.convert_tokens_to_ids("yes"), tokenizer.convert_tokens_to_ids("no")
    if tokenizer.encode("yes", add_special_tokens=False) != [yes] or tokenizer.encode("no", add_special_tokens=False) != [no]:
        raise RuntimeError("yes/no labels must each be one token")
    base = AutoModelForCausalLM.from_pretrained(str(MODEL), local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    base.config.use_cache = False
    base.eval()
    with torch.no_grad():
        logits = base(**batch).logits[:, -1, :][:, [yes, no]].float()
    before_margin = logits[:, 0] - logits[:, 1]
    wrapped = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    wrapped.train()
    optimizer = torch.optim.AdamW((p for p in wrapped.parameters() if p.requires_grad), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    out = wrapped(**batch).logits[:, -1, :][:, [yes, no]].float()
    margin = out[:, 0] - out[:, 1]
    loss = F.softplus(-(margin[0] - margin[1]))
    loss.backward()
    grads = [p.grad for p in wrapped.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads) or sum(g.abs().sum().item() for g in grads) <= 0:
        raise RuntimeError("LoRA gradients are missing, nonfinite, or zero")
    torch.nn.utils.clip_grad_norm_((p for p in wrapped.parameters() if p.requires_grad), 1.0)
    trainable = [(n, p) for n,p in wrapped.named_parameters() if p.requires_grad]
    snapshot = {n: p.detach().clone() for n,p in wrapped.named_parameters() if not p.requires_grad}
    adapter_before = [p.detach().clone() for _,p in trainable]
    optimizer.step()
    changed = any(not torch.equal(old,p.detach()) for old,(_,p) in zip(adapter_before,trainable))
    base_ok = all(torch.equal(snapshot[n],p.detach()) for n,p in wrapped.named_parameters() if not p.requires_grad)
    if not changed or not base_ok:
        raise RuntimeError("Adapter did not update or frozen base changed")
    wrapped.eval()
    with torch.no_grad():
        tuned_margin = wrapped(**batch).logits[:, -1, :][:, [yes,no]].float()
        tuned_margin = tuned_margin[:,0]-tuned_margin[:,1]
    args.output.mkdir(parents=True, exist_ok=True)
    wrapped.save_pretrained(args.output)
    reloaded = PeftModel.from_pretrained(base, args.output, is_trainable=False).eval()
    with torch.no_grad():
        reload_margin = reloaded(**batch).logits[:, -1, :][:, [yes,no]].float()
        reload_margin = reload_margin[:,0]-reload_margin[:,1]
    delta = float((reload_margin-tuned_margin).abs().max())
    if delta > 0.02:
        raise RuntimeError(f"Reload score mismatch: {delta}")
    report = {"model_revision":REVISION,"training_split":"train","paper_id":paper["paper_id"],"query_id":query["id"],"trainable_parameters":sum(p.numel() for _,p in trainable),"loss":float(loss.detach()),"gradient_l1":sum(float(g.abs().sum()) for g in grads),"adapter_changed":changed,"base_frozen_unchanged":base_ok,"reload_max_abs_margin_delta":delta,"baseline_margins":before_margin.tolist(),"trained_margins":tuned_margin.tolist(),"cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(),"cuda_peak_reserved_bytes":torch.cuda.max_memory_reserved(),"output":str(args.output),"model_files_present":len(model_files)}
    (args.output/"smoke.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))

if __name__ == "__main__": main()
