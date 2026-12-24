"""Local Qwen3 passage adjudication using the official Transformers template."""

from functools import lru_cache
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
from threading import RLock
from time import perf_counter

MODEL_ID = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
MODEL_DIR = Path(r"E:\PaperLensCache\models") / f"Qwen3-Reranker-0.6B-{REVISION}"
SOURCE = Path(__file__).resolve().parents[2] / "artifacts/v4/reranker_source.json"
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
ANSWER_INSTRUCTION = (
    "Given a question about a scientific paper, retrieve passages that directly provide evidence "
    "needed to answer the question, rather than passages that merely discuss the same topic."
)
PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PAIR_FORMAT = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
INFERENCE_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
                   "tokenizer_config.json", "chat_template.jinja", "merges.txt", "vocab.json")


class RerankerUnavailable(RuntimeError):
    """The requested local model cannot be used for this query."""


@lru_cache(maxsize=64)
def _file_hash(path, size, mtime_ns, ctime_ns):
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


class QwenReranker:
    def __init__(self, model_dir=None, device=None, max_length=1024, batch_size=8):
        import torch
        self.model_dir = Path(model_dir or os.environ.get("PAPERLENS_RERANKER_DIR") or MODEL_DIR)
        self.device = str(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        if not 128 <= max_length <= 8192 or batch_size < 1:
            raise ValueError("Reranker max_length must be 128–8192 and batch_size positive")
        self.max_length, self.batch_size = max_length, batch_size
        self.model = self.tokenizer = None
        self.load_seconds = self.last_score_seconds = 0.0
        self.lock = RLock()

    def fingerprint(self):
        """The deployed revision, tokenizer, template and numerics, without loading weights into GPU memory."""
        try:
            finetune_manifest = self.model_dir / "paperrank_finetune.json"
            if finetune_manifest.is_file():
                deployed = json.loads(finetune_manifest.read_text(encoding="utf8"))
                if deployed.get("base_model") != MODEL_ID or deployed.get("base_revision") != REVISION:
                    raise ValueError("Fine-tuned model base revision mismatch")
                expected_files = deployed["files"]
                if not set(INFERENCE_FILES).issubset(expected_files):
                    raise ValueError("Fine-tuned manifest is missing inference file hashes")
                model_identity = deployed["model_id"]
            else:
                manifest = json.loads(SOURCE.read_text(encoding="utf8"))
                if manifest["id"] != MODEL_ID or manifest["revision"] != REVISION:
                    raise ValueError("Source manifest revision mismatch")
                expected_files = {name: {"bytes": manifest["files"][name]["bytes"],
                                         "sha256": manifest["files"][name]["sha256"]}
                                  for name in INFERENCE_FILES}
                model_identity = MODEL_ID
            hashes = {}
            for name in INFERENCE_FILES:
                path = self.model_dir / name
                info = path.stat()
                expected = expected_files[name]
                if info.st_size != expected["bytes"]:
                    raise ValueError(f"Incorrect file size: {name}")
                digest = _file_hash(path, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                if digest != expected["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {name}")
                hashes[name] = digest
            if finetune_manifest.is_file():
                for name, spec in expected_files.items():
                    path = self.model_dir / name
                    if name in hashes:
                        continue
                    info = path.stat()
                    if info.st_size != spec["bytes"] or _file_hash(path, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != spec["sha256"]:
                        raise ValueError(f"Fine-tuned file integrity check failed: {name}")
        except (OSError, KeyError, ValueError) as exc:
            raise RerankerUnavailable(
                f"Qwen3-Reranker-0.6B local files are missing or invalid ({exc}). "
                "Run scripts/fetch_v4_reranker.py or select an existing ranking method."
            ) from exc
        return {"model": model_identity, "revision": REVISION, "files_sha256": hashes,
                "template_sha256": sha256((PREFIX + PAIR_FORMAT + SUFFIX).encode()).hexdigest(),
                "max_length": self.max_length, "batch_size": self.batch_size, "padding": "left",
                "attention": "sdpa", "dtype": str(self.dtype), "device": self.device,
                "score": "last_position_logit_yes_minus_no_fp32_v1"}

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with self.lock:
            if self.model is not None:
                return
            started = perf_counter()
            self.fingerprint()
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    self.model_dir, padding_side="left", local_files_only=True, trust_remote_code=False,
                )
                self.prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
                self.suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
                self.yes, self.no = (tokenizer.convert_tokens_to_ids(word) for word in ("yes", "no"))
                if [tokenizer.encode(word, add_special_tokens=False) for word in ("yes", "no")] != [[self.yes], [self.no]]:
                    raise ValueError("Expected single-token yes and no labels")
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=self.dtype,
                    use_safetensors=True, attn_implementation="sdpa",
                ).to(self.device).eval().requires_grad_(False)
            except torch.OutOfMemoryError as exc:
                raise RerankerUnavailable("GPU memory is insufficient to load the reranker. Select an existing ranking method.") from exc
            except (OSError, ValueError, RuntimeError) as exc:
                raise RerankerUnavailable(f"Local reranker loading failed ({exc}). Select an existing ranking method.") from exc
            self.tokenizer, self.model = tokenizer, model
            self.load_seconds = perf_counter() - started

    def inputs(self, query, passages, instruction):
        texts = [PAIR_FORMAT.format(instruction=instruction, query=query, document=doc) for doc in passages]
        body = self.tokenizer(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                              max_length=self.max_length - len(self.prefix) - len(self.suffix))
        body["input_ids"] = [self.prefix + ids + self.suffix for ids in body["input_ids"]]
        return self.tokenizer.pad(body, padding=True, return_tensors="pt").to(self.device)

    def score(self, query, passages, instruction=ANSWER_INSTRUCTION):
        import torch
        if not query.strip() or not instruction.strip():
            raise ValueError("Reranker question and instruction must be nonempty")
        if not passages:
            return []
        with self.lock, torch.inference_mode():
            self.load()
            started = perf_counter()
            scores = []
            try:
                for start in range(0, len(passages), self.batch_size):
                    inputs = self.inputs(query, passages[start:start + self.batch_size], instruction)
                    # The decision uses only the last token. Discard earlier vocabulary logits.
                    logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                    scores.extend((logits[:, self.yes].float() - logits[:, self.no].float()).tolist())
            except torch.OutOfMemoryError as exc:
                raise RerankerUnavailable("GPU memory is insufficient for this reranker query. Select an existing ranking method.") from exc
            except RuntimeError as exc:
                raise RerankerUnavailable(f"Local reranker inference failed ({exc}). Select an existing ranking method.") from exc
            if not all(map(math.isfinite, scores)):
                raise RerankerUnavailable("Local reranker returned a non-finite score")
            self.last_score_seconds = perf_counter() - started
            return scores

    def metadata(self):
        import torch
        on_cuda = self.device.startswith("cuda") and self.model is not None
        return self.fingerprint() | {"loaded": self.model is not None, "load_seconds": self.load_seconds,
                                    "last_score_seconds": self.last_score_seconds,
                                    "gpu": torch.cuda.get_device_name(self.device) if on_cuda else None,
                                    "process_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if on_cuda else None}
