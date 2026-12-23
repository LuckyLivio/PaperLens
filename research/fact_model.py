"""Local model backend for source selection and short, claim-level generation."""

import os
import sys
from functools import lru_cache
from time import perf_counter

from . import ROOT, ranking
from .provider import local_model

SMALL = "Qwen3-1.7B"
LARGE = "Qwen3-8B-NF4"


def active():
    name = os.getenv("PAPERLENS_FACT_MODEL", SMALL)
    if name not in (SMALL, LARGE):
        raise ValueError("Unsupported local model")
    return name


@lru_cache(1)
def large_model():
    import torch

    from scripts.agent_large import DEST

    folder = ROOT / ".local/agent22/quant"
    if not torch.cuda.is_available() or not folder.is_dir() or not (DEST / "tokenizer.json").exists():
        raise FileNotFoundError("Local NF4 installation unavailable")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(DEST, local_files_only=True, trust_remote_code=False)
    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        DEST,
        device_map={"": 0},
        quantization_config=config,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    )
    return tok, model.eval()


def bundle(name):
    return {LARGE: large_model, SMALL: local_model}[name]()


def complete(name, role, prompts, budget, new_tokens):
    """Return one per request, counting EOS but not padding. No execution of model outputs."""
    if not prompts:
        return [], []
    import torch

    start = perf_counter()
    with ranking.gpu, torch.inference_mode():
        tok, model = bundle(name)
        texts = [
            tok.apply_chat_template(
                [{"role": "system", "content": role}, {"role": "user", "content": p}],
                tokenize=False,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        old = tok.padding_side
        tok.padding_side = "left"
        try:
            batch = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
        finally:
            tok.padding_side = old
        lengths = batch.attention_mask.sum(dim=1).tolist()
        if (
            max(lengths) + new_tokens > 3072
            or sum(lengths) + len(texts) * new_tokens + budget["tokens"] > budget["max_tokens"]
            or budget["calls"] >= budget["max_calls"]
        ):
            raise ValueError("Exceeded fact model budget")
        batch = batch.to(model.device)
        ids = model.generate(
            **batch,
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            max_new_tokens=new_tokens,
            max_time=65,
        )
        answers = []
        usage = []
        duration = perf_counter() - start
        for n, line in zip(lengths, ids[:, batch.input_ids.shape[-1] :].tolist()):
            if tok.eos_token_id in line:
                line = line[: line.index(tok.eos_token_id) + 1]
            while line and line[-1] == tok.pad_token_id and tok.pad_token_id != tok.eos_token_id:
                line.pop()
            text = tok.decode(line, skip_special_tokens=True).strip()
            answers.append(text)
            usage.append(dict(input=n, output=len(line), batch_seconds=round(duration, 4)))
            budget["tokens"] += n + len(line)
            budget["completion_tokens"] = budget.get("completion_tokens", 0) + len(line)
        budget["calls"] += 1
        return answers, usage
