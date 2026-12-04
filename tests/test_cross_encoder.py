import ast
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from time import perf_counter

import pytest
import torch

from paperlens.ranking.cross_encoder import (ANSWER_INSTRUCTION, DEFAULT_INSTRUCTION, MODEL_DIR,
                                            SOURCE, QwenReranker, RerankerUnavailable)

LOCAL_SNAPSHOT = Path(os.environ.get("PAPERLENS_RERANKER_DIR") or MODEL_DIR)


def test_missing_reranker_has_explicit_error(tmp_path):
    scorer = QwenReranker(tmp_path, device="cpu")
    with pytest.raises(RerankerUnavailable, match="local files are missing or invalid"):
        scorer.score("Question", ["Document"])
    assert scorer.model is None


@pytest.mark.skipif(not (LOCAL_SNAPSHOT / "model.safetensors").is_file(), reason="requires the pinned local reranker snapshot")
def test_model_card_template_and_real_logits():
    # Read the official literal strings as data; no model-card code is executed.
    with (LOCAL_SNAPSHOT / "README.md").open("rb") as card_file:
        assert file_digest(card_file, "sha256").hexdigest() == json.loads(SOURCE.read_text())["files"]["README.md"]["sha256"]
    card = (LOCAL_SNAPSHOT / "README.md").read_text(encoding="utf8")
    prefix, suffix = (ast.literal_eval(re.search(r"^" + key + r" = (.+)$", card, re.M)[1])
                      for key in ("prefix", "suffix"))
    query = "Which city is the capital of China?"
    passages = ["Beijing is the capital of China.", "The tides respond to gravity. " * 55]
    scorer = QwenReranker(max_length=160, batch_size=2)
    started = perf_counter()
    scorer.load()
    tokenizer = scorer.tokenizer
    assert tokenizer.padding_side == "left"
    prefix_ids, suffix_ids = (tokenizer.encode(value, add_special_tokens=False) for value in (prefix, suffix))
    assert scorer.yes != scorer.no
    assert not scorer.model.training
    assert not any(p.requires_grad for p in scorer.model.parameters())
    runs = []
    for instruction in (DEFAULT_INSTRUCTION, ANSWER_INSTRUCTION):
        raw = [f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {p}" for p in passages]
        encoded = tokenizer(raw, padding=False, truncation="longest_first", return_attention_mask=False,
                            max_length=scorer.max_length-len(prefix_ids)-len(suffix_ids))["input_ids"]
        ref = tokenizer.pad({"input_ids": [prefix_ids + body + suffix_ids for body in encoded]},
                            padding=True, return_tensors="pt").to(scorer.device)
        actual = scorer.inputs(query, passages, instruction)
        assert torch.equal(actual.input_ids, ref.input_ids)
        assert torch.equal(actual.attention_mask, ref.attention_mask)
        assert actual.attention_mask[0, 0] == 0 and actual.attention_mask[:, -1].all()
        assert actual.input_ids.shape == (2, 160)
        with torch.inference_mode():
            # The reference evaluates the complete vocabulary at every position, as in the model card.
            full = scorer.model(**ref).logits[:, -1]
            logit_pair = full[:, [tokenizer.convert_tokens_to_ids("no"), tokenizer.convert_tokens_to_ids("yes")]].float()
            official = logit_pair.log_softmax(-1)[:, 1].exp()
        measured = scorer.score(query, passages, instruction)
        measured_t = torch.tensor(measured, device=scorer.device)
        reference = logit_pair[:, 1] - logit_pair[:, 0]
        torch.testing.assert_close(measured_t, reference, atol=0.075, rtol=0)
        torch.testing.assert_close(measured_t.sigmoid(), official, atol=0.002, rtol=0)
        assert measured[0] > measured[1]
        runs.append({"instruction": instruction, "reference_logits": reference.tolist(),
                     "measured_logits": measured, "max_abs_logit_difference": (measured_t-reference).abs().max().item(),
                     "max_abs_two_class_score_difference": (measured_t.sigmoid()-official).abs().max().item(),
                     "score_seconds": scorer.last_score_seconds})
    elapsed = perf_counter()-started
    if out := os.environ.get("PAPERLENS_PARITY_REPORT"):
        import transformers
        Path(out).write_text(json.dumps({"method": "independent official template and full-vocabulary forward",
                                        "passages": 2, "query": query, "runs": runs, "seconds": elapsed,
                                        "torch": torch.__version__, "transformers": transformers.__version__,
                                        "yes_token": scorer.yes, "no_token": scorer.no,
                                        "resource_scope": "process peak includes full-vocabulary reference run",
                                        "runtime": scorer.metadata()}, indent=2) + "\n", encoding="utf8")
