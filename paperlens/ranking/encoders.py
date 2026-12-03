"""Frozen local encoders and content-addressed vector caching."""

from hashlib import sha256
import gzip
import json
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np

from .features import words


QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
QWEN_DIMENSION = 1024


class QwenEncoder:
    def __init__(self, model_dir, revision, cache_file, device=None, max_tokens=512, batch_size=32):
        import torch

        self.torch = torch
        self.model_dir = str(Path(model_dir).resolve())
        self.revision = revision
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.model = self.tokenizer = None
        self.vectors = {}
        self.load_seconds = 0.0
        self.lookup_seconds = 0.0
        self.inference_seconds = 0.0
        self.cache_hits = 0
        self.cache_misses = 0
        self.namespace = json.dumps({
            "model": QWEN_MODEL,
            "revision": revision,
            "max_tokens": max_tokens,
            "query_instruction": QWEN_INSTRUCTION,
            "pooling": "last_leftpad_norm_fp32_v1",
            "dtype": str(self.dtype),
        }, sort_keys=True)
        with sqlite3.connect(self.cache_file, timeout=30) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)")

    @staticmethod
    def input_text(text, query):
        if query:
            return f"Instruct: {QWEN_INSTRUCTION}\nQuery:{text}"
        return text

    def load(self):
        if self.model is not None:
            return
        from transformers import AutoTokenizer, AutoModel

        started = perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, padding_side="left", local_files_only=True, trust_remote_code=False,
        )
        model = AutoModel.from_pretrained(
            self.model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=self.dtype,
            attn_implementation="sdpa", use_safetensors=True,
        )
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.load_seconds += perf_counter() - started

    def _forward(self, texts):
        self.load()
        started = perf_counter()
        torch = self.torch
        with torch.inference_mode():
            tokens = self.tokenizer(
                texts, padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt",
            ).to(self.device)
            pooled = self.model(**tokens, use_cache=False).last_hidden_state[:, -1]
            vectors = torch.nn.functional.normalize(pooled.float(), dim=1).cpu().numpy()
        self.inference_seconds += perf_counter() - started
        if vectors.shape != (len(texts), QWEN_DIMENSION) or not np.isfinite(vectors).all():
            raise RuntimeError("Invalid Qwen embedding output")
        return vectors

    def encode(self, texts, query=False, progress=False):
        if not texts:
            return np.empty((0, QWEN_DIMENSION), dtype=np.float32)
        started = perf_counter()
        # Keep role in the key, including when a document literally contains the query prefix.
        inputs = [self.input_text(text, query) for text in texts]
        role = "query" if query else "document"
        keys = [sha256(f"{self.namespace}\0{role}\0{text}".encode("utf-8")).hexdigest() for text in inputs]
        uncached = {key: value for key, value in zip(keys, inputs) if key not in self.vectors}
        missing = []
        if uncached:
            with sqlite3.connect(self.cache_file, timeout=30) as conn:
                key_list = list(uncached)
                for start in range(0, len(key_list), 500):
                    batch = key_list[start:start + 500]
                    args = ",".join("?" for _ in batch)
                    for key, blob in conn.execute(f"SELECT key, value FROM vectors WHERE key IN ({args})", batch):
                        vector = np.frombuffer(blob, dtype="<f4")
                        if len(vector) == QWEN_DIMENSION and np.isfinite(vector).all():
                            self.vectors[key] = vector
                missing = [(key, text) for key, text in uncached.items() if key not in self.vectors]
        self.cache_hits += len(set(keys)) - len(missing)
        self.cache_misses += len(missing)
        self.lookup_seconds += perf_counter() - started
        # Group similarly sized strings so the encoder does little padding work.
        missing.sort(key=lambda item: len(item[1]))
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            vectors = self._forward([text for _, text in batch])
            rows = []
            for (key, _), vector in zip(batch, vectors, strict=True):
                self.vectors[key] = vector.copy()
                rows.append((key, vector.astype("<f4", copy=False).tobytes()))
            with sqlite3.connect(self.cache_file, timeout=30) as conn:
                conn.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", rows)
            if progress and (start % (self.batch_size * 20) == 0 or start + len(batch) == len(missing)):
                print(f"Qwen {role} cache misses encoded {start + len(batch)}/{len(missing)}", flush=True)
        result = np.stack([self.vectors[key] for key in keys])
        if len(self.vectors) > 30000:
            self.vectors.clear()
        return result

    def timing(self):
        return {key: getattr(self, key) for key in (
            "load_seconds", "lookup_seconds", "inference_seconds", "cache_hits", "cache_misses",
        )}


class TfidfEncoder:
    def __init__(self, vectorizer):
        self.vectorizer = vectorizer
        self.device = "cpu"

    @staticmethod
    def vectorizer_config():
        return {"tokenizer": words, "token_pattern": None, "lowercase": False, "ngram_range": (1, 2),
                "sublinear_tf": True, "min_df": 2, "max_features": 100000, "dtype": np.float32}

    @classmethod
    def fit(cls, texts, save_to):
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(**cls.vectorizer_config())
        vectorizer.fit(texts)
        saved = {"vocabulary": {k: int(v) for k, v in vectorizer.vocabulary_.items()}, "idf": vectorizer.idf_.tolist()}
        with gzip.open(save_to, "wt", encoding="utf-8") as output:
            json.dump(saved, output, ensure_ascii=False, sort_keys=True)
        return cls(vectorizer)

    @classmethod
    def load(cls, path):
        from sklearn.feature_extraction.text import TfidfVectorizer

        with gzip.open(path, "rt", encoding="utf-8") as source:
            saved = json.load(source)
        vectorizer = TfidfVectorizer(vocabulary=saved["vocabulary"], **cls.vectorizer_config())
        vectorizer.idf_ = np.asarray(saved["idf"], dtype=np.float32)
        return cls(vectorizer)

    def encode(self, texts, query=False, progress=False):
        if not texts:
            return None
        return self.vectorizer.transform(texts)

    def timing(self):
        return {}
