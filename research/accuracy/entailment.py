"""Score short premise / claim pairs, always in contradiction, entailment, neutral order."""

from functools import lru_cache

from scripts.fetch_accuracy import directory


@lru_cache(maxsize=1)
def multilingual():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    folder = directory("xnli")
    options = {"local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(folder, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, use_safetensors=True, **options
    )
    label = {v.lower(): k for k, v in model.config.id2label.items()}
    order = [label[k] for k in ("contradiction", "entailment", "neutral")]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tokenizer, model.eval().to(device), order


def predict(pairs, *, cross_language=False):
    if not pairs:
        return []
    if not cross_language:
        from research.semantics import predict as english

        return english(pairs)
    import torch

    from research.ranking import gpu

    scores = []
    with gpu, torch.inference_mode():
        tok, model, order = multilingual()
        for start in range(0, len(pairs), 6):
            items = pairs[start : start + 6]
            batch = tok(
                [p for p, _ in items],
                [h for _, h in items],
                return_tensors="pt",
                padding=True,
                truncation="only_first",
                max_length=512,
            )
            probs = model(**batch.to(model.device)).logits.float().softmax(-1)
            scores.extend(probs[:, order].cpu().tolist())
    return scores
