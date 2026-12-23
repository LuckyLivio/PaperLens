"""Loopback-only workbench API and persistent parser queue."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import csv
from contextlib import asynccontextmanager, contextmanager, suppress
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
from stat import S_ISREG
import subprocess
import tempfile
import threading
import time
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from . import answer_presentation
from .manual_annotations import (
    AnnotationDraft, AnnotationError, AnnotationStore, EvidenceRegion, evaluate_annotation, preview,
)
from .pdf_domain.ranking import METHOD as PDF_METHOD
from .rank_v2.runtime import ExperimentalRanker, METHOD as V2_METHOD, UNIFORM_METHOD
from .ranking.hybrid import CONTROL, HYBRID, HYBRID_METHODS, RRF_K


ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("uvicorn.error")
PDF_LIMIT = 48 * 1024 * 1024
PREVIEW_CHUNK_LIMIT = 1024 * 1024
MAX_PAGES = 150
HEX_ID = re.compile(r"^[0-9a-f]{64}$")
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
RECONSTRUCTED_PROFILES = ("reconstructed", "context")
QASPER_RESULTS = ROOT / "artifacts" / "v2" / "test_metrics.json"
PDF_RESULTS = ROOT / "artifacts" / "v3" / "evaluation_summary.json"
HYBRID_SELECTION = ROOT / "artifacts" / "v4" / "selection.json"
FINAL_SELECTION = ROOT / "artifacts" / "final" / "benchmark" / "selection.json"
LABELS = {
    "bm25": "BM25", "qwen": "Qwen", "tfidf": "TF-IDF", "fusion": "固定融合",
    "ablated": "学习式语义／词法", "paperrank": "PaperRank",
    V2_METHOD: "PaperRank V2 (experimental)",
    UNIFORM_METHOD: "PaperRank V2 (uniform, experimental)",
    PDF_METHOD: "PaperRank V2 (PDF, experimental)",
    HYBRID: "PaperRank Hybrid · Answer-aware",
    CONTROL: "BM25 + Qwen · Answer-aware control",
}


class Search(BaseModel):
    query: str = Field(min_length=1, max_length=512)
    method: str | None = None
    limit: int = Field(default=10, ge=1, le=30)
    reconstruction: bool = False
    assembly: bool = False


class RankComparison(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    qwen_rank: int = Field(ge=1)
    v2_rank: int = Field(ge=1)
    qwen_cosine: float
    residual: float


class RetrievalTrace(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    bm25_rank: int = Field(ge=1)
    semantic_rank: int = Field(ge=1)
    fusion_rank: int = Field(ge=1)
    rrf_score: float
    reranker_score: float
    final_rank: int = Field(ge=1)
    anchor_id: str | None = None
    anchor_fusion_rank: int | None = Field(default=None, ge=1)


class ExportHit(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    paragraph_id: str = Field(max_length=240)
    score: float
    comparison: RankComparison | None = None
    retrieval: RetrievalTrace | None = None


class EvidenceExport(BaseModel):
    query: str = Field(max_length=512)
    method: str = Field(max_length=32)
    results: list[ExportHit] = Field(max_length=30)
    profile: Literal["raw", "reconstructed", "context"] = "raw"
    assembly: Literal["off", "before_recall", "before_rerank"] = "off"


class TableExport(BaseModel):
    rows: list[list[str]] | None = None


class RenameDocument(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class AnnotationEvaluation(BaseModel):
    method: str | None = None
    reconstruction: bool = False
    assembly: bool = False
    limit: int = Field(default=10, ge=1, le=30)


@lru_cache(maxsize=40)
def fingerprint(path, _mtime, _size):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_hash(path):
    stat = path.stat()
    return fingerprint(path, stat.st_mtime_ns, stat.st_size)


def pdf_source_stat(path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info if info.st_size > 0 and S_ISREG(info.st_mode) else None


def preview_chunk(path, offset, length):
    if length == 0:
        return ""
    with path.open("rb") as file:
        file.seek(offset)
        data = file.read(length)
    if len(data) != length:
        raise OSError("The original PDF changed while reading the preview chunk")
    return base64.b64encode(data).decode("ascii")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def download(value, content_type, filename):
    return Response(value, media_type=content_type, headers={
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "no-store",
    })


class Library:
    def __init__(self, directory, tier, parser_python, model_dir, embeddings, cache_root, v2_model_dir,
                 pdf_selection=ROOT / "artifacts" / "v3" / "selection.json",
                 hybrid_selection=HYBRID_SELECTION,
                 assembly_selection=ROOT / "artifacts" / "v5" / "selection.json", parser_device=None):
        self.directory = directory
        self.tier = tier
        self.parser_device = parser_device or os.environ.get(
            "PAPERLENS_PARSER_DEVICE", "gpu" if os.name == "nt" else "auto")
        if self.parser_device not in {"auto", "cpu", "gpu"}:
            raise ValueError("PAPERLENS_PARSER_DEVICE must be auto, cpu or gpu")
        self.parser_python = parser_python
        self.model_dir = model_dir
        self.embeddings = embeddings
        self.cache_root = cache_root
        self.pdf_selection = pdf_selection
        self.hybrid_selection = hybrid_selection
        self.final_selection = FINAL_SELECTION if hybrid_selection == HYBRID_SELECTION else None
        self.assembly_selection = assembly_selection
        self.cross_encoder = None
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pdf_dir = self.directory / "pdf"
        self.pdf_dir.mkdir(exist_ok=True)
        (self.directory / "parsed").mkdir(exist_ok=True)
        self.db_path = self.directory / "library.sqlite3"
        self.rank_instance = None
        self.experimental = {
            V2_METHOD: ("v2", ExperimentalRanker(v2_model_dir)),
            UNIFORM_METHOD: ("v2_uniform", ExperimentalRanker(v2_model_dir, "challenger.json")),
        }
        self.rank_lock = threading.Lock()
        self.compute_lock = asyncio.Lock()
        self.query_cache = OrderedDict()
        self.queue = asyncio.Queue()
        self.stopping = False
        self.profile = self._profile()
        self.annotations = AnnotationStore(self.directory)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, state TEXT NOT NULL,
                created_at TEXT NOT NULL, profile TEXT NOT NULL, error TEXT,
                last_opened_at TEXT, sample INTEGER NOT NULL DEFAULT 0, cached INTEGER NOT NULL DEFAULT 0
            )""")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(documents)")}
            for name, definition in (("last_opened_at", "TEXT"), ("sample", "INTEGER NOT NULL DEFAULT 0"),
                                     ("cached", "INTEGER NOT NULL DEFAULT 0")):
                if name not in columns:
                    db.execute(f"ALTER TABLE documents ADD COLUMN {name} {definition}")
            db.execute("""UPDATE documents SET state='queued', profile=?, error=NULL, cached=0
                WHERE sample=0 AND state IN ('queued', 'parsing')""", (self.profile,))
            for row in db.execute("SELECT id, profile, sample FROM documents WHERE state='ready'").fetchall():
                if self.usable_parse(row["id"], row["profile"], sample=bool(row["sample"])):
                    continue
                if row["sample"]:
                    db.execute("UPDATE documents SET state='failed', error=? WHERE id=?",
                               ("已缓存示例缺少解析文件，请从示例入口重新打开。", row["id"]))
                else:
                    db.execute("UPDATE documents SET state='queued', profile=?, error=NULL, cached=0 WHERE id=?",
                               (self.profile, row["id"]))
            for row in db.execute("SELECT id FROM documents WHERE state='queued'"):
                self.queue.put_nowait(row["id"])

    def _profile(self):
        markers = {"tier": self.tier, "pages": "all", "parser_python": str(self.parser_python),
                   "requested_device": "cpu" if self.tier == "native" else self.parser_device}
        parser_files = sorted((ROOT / "paperlens" / "parsing").iterdir())
        parser_home = Path(os.environ.get("PAPERLENS_PARSER_HOME", self.cache_root / "parser"))
        parser_files.append(parser_home / f"models-{self.tier}.json")
        for path in parser_files:
            if path.suffix not in {".py", ".yaml", ".json"} or not path.is_file():
                continue
            markers[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name in ("mineru", "docvortex", "mineru_llama_cpp", "onnxruntime_directml", "pymupdf"):
            pkgs = self.parser_python.parent.parent / "Lib" / "site-packages"
            markers[name] = sorted(path.name for path in pkgs.glob(f"{name}-*.dist-info"))
        return hashlib.sha256(json.dumps(markers, sort_keys=True).encode()).hexdigest()[:24]

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def pdf_path(self, doc_id):
        return self.pdf_dir / f"{doc_id}.pdf"

    def output_dir(self, doc_id, profile=None):
        return self.directory / "parsed" / f"{doc_id}-{profile or self.profile}"

    def document_json(self, doc_id, profile=None):
        return self.output_dir(doc_id, profile) / "document.json"

    def row(self, doc_id):
        if not HEX_ID.fullmatch(doc_id):
            raise HTTPException(404, "文献不存在")
        with self.connect() as db:
            row = db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "文献不存在")
        return row

    def rows(self):
        with self.connect() as db:
            return list(db.execute("SELECT * FROM documents ORDER BY created_at DESC"))

    def summary(self, row):
        summary = {name: row[name] for name in ("id", "name", "state", "created_at", "error", "last_opened_at")}
        summary.update(sample=bool(row["sample"]), cached=bool(row["cached"]))
        if row["state"] == "ready":
            path = self.document_json(row["id"], row["profile"])
            try:
                stat = path.stat()
            except OSError as error:
                raise HTTPException(409, "解析缓存缺失，请重启服务恢复任务。") from error
            summary.update(self.parse_summary(row["id"], row["profile"], stat.st_mtime_ns, stat.st_size))
        return summary

    @lru_cache(maxsize=128)
    def parse_summary(self, doc_id, profile, _mtime, _size):
        doc = self.result(doc_id, profile)
        formula_count = table_count = image_count = 0
        for block in doc.get("blocks", []):
            kind = block["type"]
            formula_count += kind == "formula"
            table_count += kind == "table"
            image_count += kind in {"image", "chart"}
        return dict(parser=doc["parser"], page_count=len(doc.get("pages", [])), formula_count=formula_count,
                    table_count=table_count, image_count=image_count, elapsed_seconds=doc["parser"].get("seconds"))

    def result(self, doc_id, profile=None):
        try:
            return json.loads(self.document_json(doc_id, profile).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise HTTPException(409, "解析缓存无法读取，请重启服务恢复任务") from error

    def usable_parse(self, doc_id, profile, *, sample=False):
        """Reuse complete same-tier outputs while keeping their original device and provenance."""
        try:
            doc = self.result(doc_id, profile)
            parser = doc["parser"]
            if (doc["id"] != doc_id or not isinstance(parser, dict)
                    or not isinstance(doc["paragraphs"], list) or not isinstance(doc["blocks"], list)):
                return False
            if sample:
                return True
            if "pages" not in parser:
                # Custom adapters may lack a full MinerU/PyMuPDF manifest. Never
                # migrate those across profiles or accept an incomplete built-in result.
                return (profile == self.profile and "source" not in doc
                        and parser.get("name") not in {"MinerU", "PyMuPDF"})
            count = doc["source"]["page_count"]
            if not (parser["tier"] == self.tier and count == len(doc["pages"]) and count > 0
                    and parser["pages"] == list(range(count)) and doc["source"]["sha256"] == doc_id):
                return False
            if parser.get("archive"):
                archive = self.output_dir(doc_id, profile) / "raw.zip"
                return archive.is_file() and archive.stat().st_size > 0
            return True
        except (HTTPException, KeyError, TypeError, ValueError, OSError):
            return False

    def update(self, doc_id, state, error=None, *, cached=False):
        with self.connect() as db:
            if state == "queued":
                db.execute("UPDATE documents SET state=?, profile=?, error=?, cached=? WHERE id=?",
                           (state, self.profile, error, cached, doc_id))
            else:
                db.execute("UPDATE documents SET state=?, error=?, cached=? WHERE id=?", (state, error, cached, doc_id))

    def rename(self, doc_id, raw_name):
        name = raw_name.strip()
        if not name or any(not c.isprintable() or c in '/\\' for c in name):
            raise HTTPException(422, "请输入不含路径符号的文献名称。")
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        if len(name) > 200:
            raise HTTPException(422, "文献名称最多 200 个字符。")
        self.row(doc_id)
        with self.connect() as db:
            db.execute("UPDATE documents SET name=? WHERE id=?", (name, doc_id))
        return self.summary(self.row(doc_id))

    def opened(self, doc_id):
        self.row(doc_id)
        with self.connect() as db:
            db.execute("UPDATE documents SET last_opened_at=? WHERE id=?", (utc_now(), doc_id))
        return self.summary(self.row(doc_id))

    def remove(self, doc_id):
        row = self.row(doc_id)
        if row["state"] in {"queued", "parsing"}:
            raise HTTPException(409, "请等待当前解析任务结束后移除文献。")
        with self.connect() as db:
            db.execute("DELETE FROM documents WHERE id=?", (doc_id,))

    def sample_files(self):
        spec = json.loads((ROOT / "benchmarks" / "pdf_regression_v2.json").read_text(encoding="utf-8"))["documents"][0]
        pdf = self.cache_root / "parser" / "papers" / spec["filename"]
        parsed = ROOT / spec["parse_directory"] / "document.json"
        return spec, pdf, parsed

    def sample_info(self):
        spec, pdf, parsed = self.sample_files()
        return {"available": pdf.is_file() and parsed.is_file(),
                "name": "BLEU: a Method for Automatic Evaluation of Machine Translation",
                "source_url": spec["source"]}

    def open_sample(self):
        spec, pdf, parsed = self.sample_files()
        doc_id = spec["sha256"]
        try:
            if file_hash(pdf) != doc_id or file_hash(parsed) != spec["parser_document_sha256"]:
                raise ValueError("Public example did not match its frozen manifest")
        except (OSError, ValueError) as error:
            raise HTTPException(409, "已缓存的公开示例不可用。可从来源手动下载 PDF 并导入。") from error
        profile = "cached-sample-" + spec["parser_document_sha256"][:16]
        with self.connect() as db:
            existing = db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
            if existing is not None and existing["state"] in {"queued", "parsing", "ready"}:
                return self.summary(existing) | {"cache_hit": existing["state"] == "ready"}
            self.output_dir(doc_id, profile).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pdf, self.pdf_path(doc_id))
            shutil.copyfile(parsed, self.document_json(doc_id, profile))
            db.execute("""INSERT INTO documents (id, name, state, created_at, profile, sample, cached)
                VALUES (?, ?, 'ready', ?, ?, 1, 1)
                ON CONFLICT(id) DO UPDATE SET state='ready', profile=excluded.profile, sample=1, cached=1, error=NULL""",
                (doc_id, spec["filename"], utc_now(), profile))
        return self.summary(self.row(doc_id)) | {"cache_hit": True}

    async def upload(self, file):
        name = str(file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        name = "".join(c for c in name if c.isprintable())[-200:]
        if not name.lower().endswith(".pdf"):
            raise HTTPException(415, "请选择 PDF 文件")
        digest = hashlib.sha256()
        size = 0
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.pdf_dir, suffix=".tmp", delete=False) as target:
                temp = Path(target.name)
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > PDF_LIMIT:
                        raise HTTPException(413, "PDF 超出 48 MiB 上限")
                    if size == len(chunk) and not chunk.startswith(b"%PDF-"):
                        raise HTTPException(415, "文件头与 PDF 格式不符")
                    digest.update(chunk)
                    target.write(chunk)
            await asyncio.to_thread(validate_pdf, temp)
            doc_id = digest.hexdigest()
            with self.connect() as db:
                existing = db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
                if existing is not None:
                    if pdf_source_stat(self.pdf_path(doc_id)) is None:
                        os.replace(temp, self.pdf_path(doc_id))
                    reused = existing["state"] == "ready"
                    if reused:
                        db.execute("UPDATE documents SET cached=1 WHERE id=?", (doc_id,))
                    return self.summary(existing) | {"cache_hit": reused, "cached": reused}
                os.replace(temp, self.pdf_path(doc_id))
                db.execute("INSERT INTO documents (id, name, state, created_at, profile, error) VALUES (?, ?, ?, ?, ?, ?)",
                           (doc_id, name, "queued", utc_now(), self.profile, None))
            self.queue.put_nowait(doc_id)
            return self.summary(self.row(doc_id)) | {"cache_hit": False}
        finally:
            if temp:
                temp.unlink(missing_ok=True)
            await file.close()

    async def worker(self):
        while not self.stopping:
            doc_id = await self.queue.get()
            try:
                if not self.stopping and doc_id:
                    await self.parse(doc_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                LOG.exception("Parse task failed for %s", doc_id)
                self.update(doc_id, "failed", "本地解析失败。请检查解析日志后重试。")
            finally:
                self.queue.task_done()

    async def parse(self, doc_id):
        if self.usable_parse(doc_id, self.profile):
            self.update(doc_id, "ready", cached=True)
            return
        output_dir = self.output_dir(doc_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
            "MINERU_MODEL_SOURCE": "local", "PYTHONUTF8": "1",
            "PAPERLENS_CACHE": str(self.cache_root),
        })
        command = [
            str(self.parser_python), "-m", "paperlens.parsing", str(self.pdf_path(doc_id)),
            str(output_dir), "--tier", self.tier, "--device", self.parser_device,
        ]
        with (output_dir / "worker.log").open("ab") as log:
            async with self.compute_lock:
                self.update(doc_id, "parsing")
                log.write(f"{utc_now()} {subprocess.list2cmdline(command)}\n".encode())
                log.flush()
                child = await asyncio.create_subprocess_exec(
                    *command, stdout=log, stderr=log, cwd=ROOT, env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                try:
                    code = await asyncio.wait_for(child.wait(), timeout=3600)
                except (asyncio.TimeoutError, asyncio.CancelledError) as error:
                    if child.returncode is None:
                        if os.name == "nt":
                            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
                            kill = await asyncio.create_subprocess_exec(
                                str(taskkill), "/PID", str(child.pid), "/T", "/F",
                                stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW,
                            )
                            await kill.wait()
                        else:
                            child.terminate()
                        await child.wait()
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    self.update(doc_id, "failed", "本地解析超时，详见 worker.log。")
                    return
        if code:
            self.update(doc_id, "failed", f"本地解析进程退出（{code}）。模型运行信息见 parser.log，进程信息见 worker.log。")
            return
        if not self.usable_parse(doc_id, self.profile):
            self.update(doc_id, "failed", "解析进程已结束，但原文标识、页数或输出文件不完整。请检查 parser.log 后重试。")
            return
        self.update(doc_id, "ready")

    def ranker(self):
        with self.rank_lock:
            if self.rank_instance is None:
                from paperlens.ranking import Ranker
                self.rank_instance = Ranker(self.model_dir, self.embeddings)
            return self.rank_instance

    def model_info(self):
        from .ranking.runtime import CHECKPOINTS

        ranker = self.ranker()
        info = ranker.model_info()
        meta = ranker._metadata() or {}
        if info.get("semantic_method") == "qwen" and not self.qwen_ready():
            info["embedding_notice"] = "Local Qwen model files are missing. Check the model setup in README or use BM25."
        info["embedding_available"] = self.qwen_ready()
        info["stable_checkpoints"] = {
            method: {"name": filename, "weights_sha256": meta["weights_sha256"][method], "features": width}
            for method, (filename, width) in CHECKPOINTS.items() if method in meta.get("weights_sha256", {})
        }
        for method, (key, experimental) in self.experimental.items():
            try:
                details = experimental.model_info(info)
            except (OSError, ValueError, KeyError, TypeError):
                LOG.exception("Could not inspect the experimental model %s", method)
                info[f"{key}_error"] = "无法读取 PaperRank V2 模型"
                continue
            if details is not None:
                info["available_methods"].append(method)
                info[key] = details
        if "v2_uniform" in info:
            try:
                policy = self.pdf_policy()
                if policy and policy["checkpoint_sha256"] != info["v2_uniform"]["weights_sha256"]:
                    raise ValueError("The experimental PDF policy uses a different V2 checkpoint")
            except (OSError, ValueError, KeyError, TypeError):
                LOG.exception("Could not inspect the experimental PDF policy")
            else:
                if policy is not None:
                    info["available_methods"].append(PDF_METHOD)
                    info["v2_pdf"] = info["v2_uniform"] | {
                        "alpha": policy["alpha"], "profile": policy["profile"],
                    }
        if info.get("semantic_method") == "qwen":
            from .ranking.cross_encoder import INFERENCE_FILES
            folder = self.reranker_directory()
            if not self.hybrid_selection.is_file() or (self.final_selection and not self.final_selection.is_file()):
                info["hybrid_notice"] = "The local hybrid retrieval policy is missing."
            elif not self.qwen_ready() or not all((folder / name).is_file() for name in INFERENCE_FILES):
                info["hybrid_notice"] = "Hybrid retrieval requires local Qwen embedding and reranker files. BM25 is available."
            else:
                info["available_methods"].append(CONTROL)
                if "v2_uniform" in info:
                    info["available_methods"].append(HYBRID)
        return info

    def qwen_ready(self):
        return bool(self.embeddings and all((self.embeddings / name).is_file()
                                          for name in ("config.json", "tokenizer.json", "model.safetensors")))

    def pdf_policy(self):
        try:
            policy = json.loads(self.pdf_selection.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        if not isinstance(policy, dict):
            raise ValueError("Invalid experimental PDF policy")
        alpha = policy.get("alpha")
        assets = policy.get("frozen_weight_sha256")
        weights = assets.get("selected_random_only.pt") if isinstance(assets, dict) else None
        if (not isinstance(weights, str) or not HEX_ID.fullmatch(weights)
                or type(alpha) not in (int, float) or not math.isfinite(alpha) or not 0 <= alpha <= .08
                or policy.get("profile") not in RECONSTRUCTED_PROFILES):
            raise ValueError("Invalid experimental PDF policy")
        source_hashes = policy.get("code_sha256", {})
        for name in ("ranking.py", "reconstruct.py"):
            code = ROOT / "paperlens" / "pdf_domain" / name
            if hashlib.sha256(code.read_bytes()).hexdigest() != source_hashes.get(name):
                raise ValueError("The experimental PDF policy uses different runtime code")
        return policy | {"checkpoint_sha256": weights}

    @lru_cache(maxsize=8)
    def reconstructed(self, doc_id, _revision, profile):
        from .pdf_domain.ranking import token_counter
        from .pdf_domain.reconstruct import reconstruct_document

        return reconstruct_document(
            self.result(doc_id, _revision[0]), count_tokens=token_counter(self.ranker()),
            max_tokens=512, context_tokens=48 if profile == "context" else 0,
        )["paragraphs"]

    def candidate_set(self, document, profile, parser_profile=None):
        if profile == "raw":
            return document["paragraphs"]
        parser_profile = parser_profile or self.profile
        path = self.document_json(document["id"], parser_profile)
        stat = path.stat()
        return self.reconstructed(document["id"], (parser_profile, stat.st_mtime_ns, stat.st_size), profile)

    @lru_cache(maxsize=8)
    def search_inputs(self, doc_id, parser_profile, document_sha256, profile):
        document = self.result(doc_id, parser_profile)
        candidates = self.candidate_set(document, profile, parser_profile)
        # Include section and order: V2 uses lexical features and relative ranks.
        inputs = [(p["paragraph_id"], p["section_id"], p["section_path"], p["text"], p.get("context_text"))
                  for p in candidates]
        digest = hashlib.sha256(json.dumps(inputs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        return len(document["paragraphs"]), candidates, digest

    def assembly_inputs(self, row, profile):
        doc_id, parser = row["id"], row["profile"]
        path = self.document_json(doc_id, parser)
        archive = path.with_name("raw.zip")
        archive_hash = file_hash(archive) if archive.is_file() else None
        source = self.pdf_path(doc_id)
        pdf_hash = file_hash(source) if source.is_file() else None
        if pdf_hash and pdf_hash != doc_id:
            raise ValueError("The original PDF does not match this document's content hash")
        return self._assembled(doc_id, parser, file_hash(path), profile, archive_hash, pdf_hash)

    @lru_cache(maxsize=8)
    def _assembled(self, doc_id, parser, document_hash, profile, archive_hash, pdf_hash):
        from .pdf_domain.assembly import assemble_document
        from .pdf_domain.list_markers import restore_list_markers
        from .pdf_domain.ranking import token_counter

        _, base, _ = self.search_inputs(doc_id, parser, document_hash, profile)
        archives = [self.document_json(doc_id, parser).with_name("raw.zip")] if archive_hash else []
        document = self.result(doc_id, parser)
        source_rows, _ = restore_list_markers(document, base, self.pdf_path(doc_id) if pdf_hash else None)
        units = assemble_document(document, source_rows, raw_archives=archives,
                                  count_tokens=token_counter(self.ranker()), max_tokens=512)
        digest = hashlib.sha256(json.dumps(units, sort_keys=True, ensure_ascii=False,
                                          separators=(",", ":")).encode()).hexdigest()
        return units, digest, archive_hash

    def result_candidates(self, row, profile, assembly):
        if assembly != "off":
            return self.assembly_inputs(row, profile)[0]
        return self.candidate_set(self.result(row["id"], row["profile"]), profile, row["profile"])

    def selected_assembly_stage(self, budget):
        selected = json.loads(self.assembly_selection.read_text(encoding="utf-8"))
        stage = selected["strategy"]
        if stage not in ("before_recall", "before_rerank") or selected["candidate_budget"] != budget:
            raise ValueError("Invalid frozen evidence assembly policy")
        if selected["retrieval_config_source_sha256"] != file_hash(self.hybrid_selection):
            raise ValueError("Hybrid configuration differs from the assembly evaluation")
        for path in ("paperlens/pdf_domain/assembly.py", "paperlens/pdf_domain/context_ranking.py",
                     "paperlens/pdf_domain/reconstruct.py", "paperlens/ranking/hybrid.py"):
            if selected["frozen_files"].get(path) != file_hash(ROOT / path):
                raise ValueError(f"Evidence assembly implementation differs from its evaluation: {path}")
        if self.final_selection is not None:
            release = json.loads(self.final_selection.read_text(encoding="utf-8"))
            marker = "paperlens/pdf_domain/list_markers.py"
            if (release["stage"] != stage or release["frozen_files"].get(marker) != file_hash(ROOT / marker)
                    or release["frozen_files"].get("artifacts/v5/selection.json") != file_hash(self.assembly_selection)):
                raise ValueError("The optional evidence assembly differs from the evaluated release")
        return stage

    def embedding_identity(self):
        from .pdf_domain.ranking import local_encoder

        encoder = local_encoder(self.ranker())
        source = json.loads((ROOT / "artifacts/qwen_source.json").read_text(encoding="utf-8"))
        names = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json")
        actual = {name: file_hash(Path(encoder.model_dir) / name) for name in names}
        if source["revision"] != encoder.revision or any(source["sha256"][name] != actual[name] for name in names):
            raise ValueError("Local embedding assets do not match the frozen Qwen revision")
        return {"files_sha256": actual, "device": encoder.device, "namespace": json.loads(encoder.namespace)}

    def serving_config(self, method, policy):
        from .ranking.runtime import CHECKPOINTS

        ranker = self.ranker()
        stable = ranker.model_info()
        meta = ranker._metadata() or {}
        current = {"method": method, "embedding_revision": stable["embedding_revision"] if
                   method != "bm25" and stable.get("embedding_revision") else None}
        if method in HYBRID_METHODS:
            base = self.serving_config(UNIFORM_METHOD if method == HYBRID else "qwen", None)
            if method == HYBRID and base["weights_sha256"] != policy["uniform_sha256"]:
                raise ValueError("The selected PaperRank weights differ from the hybrid evaluation")
            return base | current | policy | {
                "feature_pipeline": "bm25-rrf-cross-encoder-v1", "semantic_method": base["method"],
                "rrf_k": RRF_K,
            }
        if method in CHECKPOINTS:
            name, width = CHECKPOINTS[method]
            checkpoint = self.model_dir / name
            expected = meta.get("weights_sha256", {}).get(method)
            current.update(checkpoint=name, feature_count=width, feature_pipeline="v1", weights_sha256=expected)
        elif method in self.experimental or method == PDF_METHOD:
            experimental = self.experimental[UNIFORM_METHOD if policy else method][1]
            spec = experimental.selection(stable)
            if spec is None:
                raise ValueError("Missing V2 configuration")
            checkpoint = experimental.directory / spec["checkpoint"]
            expected = spec["sha256"]
            current.update(checkpoint=checkpoint.name, weights_sha256=expected, feature_pipeline="v2",
                           residual_alpha=policy["alpha"] if policy else spec["config"]["alpha"],
                           network=spec["config"])
        else:
            current.update(feature_pipeline={"qwen": "cosine", "bm25": "bm25"}.get(method, "v1"))
            return current
        if not expected or file_hash(checkpoint) != expected or policy and expected != policy["checkpoint_sha256"]:
            raise ValueError("The selected checkpoint does not match its manifest")
        return current

    def reranker_directory(self):
        from .ranking.cross_encoder import REVISION

        default = self.cache_root / "models" / f"Qwen3-Reranker-0.6B-{REVISION}"
        return Path(os.environ.get("PAPERLENS_RERANKER_DIR", default))

    def reranker(self):
        from .ranking.cross_encoder import QwenReranker

        if self.cross_encoder is None:
            self.cross_encoder = QwenReranker(model_dir=self.reranker_directory(), max_length=1024, batch_size=8)
        return self.cross_encoder

    def hybrid_policy(self):
        from .ranking.cross_encoder import ANSWER_INSTRUCTION, DEFAULT_INSTRUCTION

        selected = json.loads(self.hybrid_selection.read_text(encoding="utf-8"))
        if selected["budget"] not in (20, 30) or selected["instruction_key"] not in ("official", "answer"):
            raise ValueError("Invalid frozen hybrid retrieval policy")
        instruction = ANSWER_INSTRUCTION if selected["instruction_key"] == "answer" else DEFAULT_INSTRUCTION
        runtime = self.reranker().fingerprint()
        checked = ("revision", "files_sha256", "template_sha256", "padding", "attention", "score", "max_length", "batch_size")
        if (instruction != selected["instruction"] or selected["rrf_k"] != RRF_K
                or any(runtime[key] != selected["scorer"][key] for key in checked)
                or any(runtime[key] != selected[key] for key in ("max_length", "batch_size"))):
            raise ValueError("Local reranking configuration differs from the frozen development selection")
        policy = {"profile": "reconstructed", "budget": selected["budget"], "instruction": instruction,
                "reranker": runtime, "uniform_sha256": selected["frozen_files"]["artifacts/v2/models/selected_random_only.pt"],
                "selection_sha256": file_hash(self.hybrid_selection)}
        if self.final_selection is not None:
            release = json.loads(self.final_selection.read_text(encoding="utf-8"))
            if (release["budget"] != policy["budget"] or release["instruction"] != instruction
                    or release["instruction_key"] != selected["instruction_key"]
                    or release["coverage_bonus_enabled"] is not False or release["assembly_default"] is not False
                    or release["frozen_files"]["artifacts/v4/selection.json"] != policy["selection_sha256"]):
                raise ValueError("Precision settings differ from the frozen final development selection")
            policy.update(release_selection_sha256=file_hash(self.final_selection),
                          instruction_key=release["instruction_key"], coverage_bonus_enabled=False)
        return policy

    def search_arguments(self, row, method, reconstruction):
        policy = self.pdf_policy() if method == PDF_METHOD else None
        if method in HYBRID_METHODS:
            policy = self.hybrid_policy()
        if method == PDF_METHOD and policy is None:
            raise ValueError("The experimental PDF policy is unavailable")
        profile = policy["profile"] if policy else "reconstructed" if reconstruction else "raw"
        serving = self.serving_config(method, policy) | {"candidate_profile": profile, "parser_profile": row["profile"]}
        if serving.get("embedding_revision"):
            serving["embedding_runtime"] = self.embedding_identity()
        if profile != "raw":
            serving["reconstruction_sha256"] = file_hash(ROOT / "paperlens/pdf_domain/reconstruct.py")
        return policy, profile, serving

    def search(self, row, query, method, limit, reconstruction, assembly=False):
        started = time.perf_counter()
        policy, profile, serving = self.search_arguments(row, method, reconstruction or assembly)
        doc_id = row["id"]
        serving["document_json_sha256"] = file_hash(self.document_json(doc_id, row["profile"]))
        raw_count, candidates, serving["candidate_sha256"] = self.search_inputs(
            doc_id, row["profile"], serving["document_json_sha256"], profile)
        base = candidates
        stage = "off"
        if assembly:
            stage = "before_recall"
            if method in HYBRID_METHODS:
                stage = self.selected_assembly_stage(policy["budget"])
                serving["assembly_selection_sha256"] = file_hash(self.assembly_selection)
            candidates, digest, raw_archive_hash = self.assembly_inputs(row, profile)
            serving.update(assembly=stage, assembled_sha256=digest, archive_sha256=raw_archive_hash,
                           list_marker_source="pdf_text_layer_if_verified",
                           list_marker_sha256=file_hash(ROOT / "paperlens/pdf_domain/list_markers.py"),
                           assembly_max_tokens=512, assembly_sha256=file_hash(ROOT / "paperlens/pdf_domain/assembly.py"),
                           assembly_ranking_sha256=file_hash(ROOT / "paperlens/pdf_domain/context_ranking.py"))
        serving["answer_version"] = answer_presentation.VERSION
        key = (doc_id, query, limit, json.dumps(serving, sort_keys=True))
        lookup_started = time.perf_counter()
        cached = key in self.query_cache
        retrieval_ms = answer_ms = 0.
        if cached:
            self.query_cache.move_to_end(key)
            payload = self.query_cache[key]
        else:
            rank_started = time.perf_counter()
            by_id = {p["paragraph_id"]: p for p in candidates}
            if assembly and method in HYBRID_METHODS:
                from .pdf_domain.context_ranking import rank_context_hybrid

                hits = rank_context_hybrid(query, base, candidates, method, ranker=self.ranker(),
                                           uniform=self.experimental[UNIFORM_METHOD][1], scorer=self.reranker(),
                                           config=policy, strategy=stage, limit=limit)
            else:
                hits = self.rank(query, method, limit, candidates, policy)
            for field in ("results", "qwen_results"):
                if field in hits:
                    hits[field] = [by_id[hit["paragraph_id"]] | hit for hit in hits[field]]
            retrieval_ms = (time.perf_counter() - rank_started) * 1000
            answer_started = time.perf_counter()
            try:
                rows = hits["results"][:answer_presentation.MAX_PASSAGES]
                block_text = {}
                if any(len(h.get("sources", [])) > 1 and not h.get("original_parts") for h in rows):
                    block_text = self.answer_blocks(doc_id, row["profile"], serving["document_json_sha256"])
                answer = answer_presentation.extract(
                    query, rows, scorer=self.reranker().score if method in HYBRID_METHODS else None,
                    block_text=block_text,
                )
            except Exception:
                logging.getLogger(__name__).exception("Answer extraction failed for document %s", doc_id)
                answer = {"version": answer_presentation.VERSION, "status": "insufficient", "items": [],
                          "reason": "extraction_error"}
            answer_ms = (time.perf_counter() - answer_started) * 1000
            payload = {
                "query": query, "method": method, "model": self.model_info(), "serving": serving,
                "answer": answer,
                "reconstruction": {"mode": profile, "raw_count": raw_count,
                                   "candidate_count": len(candidates)},
                **hits,
            }
            if assembly:
                payload["reconstruction"].update(assembly=stage, base_count=len(base))
            if answer.get("reason") != "extraction_error":
                self.query_cache[key] = payload
                if len(self.query_cache) > 32:
                    self.query_cache.popitem(last=False)
        end = time.perf_counter()
        return payload | {"cache_hit": cached, "timing_ms": round((end - started) * 1000, 2),
                          "stages_ms": {"retrieval": round(retrieval_ms, 2), "answer": round(answer_ms, 2),
                                        "cache_lookup": round(((end - lookup_started) if cached else
                                                               (rank_started - lookup_started)) * 1000, 2),
                                        "prepare": round((lookup_started - started) * 1000, 2)}}

    @lru_cache(maxsize=8)
    def answer_blocks(self, doc_id, profile, document_hash):
        return {b["block_id"]: b.get("text") or "" for b in self.result(doc_id, profile).get("blocks", [])}

    def rank(self, query, method, limit, paragraphs, policy=None):
        from paperlens.ranking import Paragraph
        candidates = [
            Paragraph(p["paragraph_id"], p["text"], tuple(p["section_path"]), p["section_id"])
            for p in paragraphs
        ]
        ranker = self.ranker()
        if method in HYBRID_METHODS:
            from .ranking.hybrid import search_hybrid

            return search_hybrid(
                ranker, self.experimental[UNIFORM_METHOD][1], self.reranker(), query, candidates, method,
                budget=policy["budget"], instruction=policy["instruction"], limit=limit,
            )
        if method == PDF_METHOD:
            from .pdf_domain.ranking import compare_pdf

            experimental = self.experimental[UNIFORM_METHOD][1]
            frozen = experimental.selection(ranker.model_info())
            if frozen is None or frozen["sha256"] != policy["checkpoint_sha256"]:
                raise ValueError("The experimental PDF policy uses a different V2 checkpoint")
            retrieval_texts = None
            if policy["profile"] == "context":
                retrieval_texts = [p.get("context_text") or p["text"] for p in paragraphs]
            return compare_pdf(
                ranker, experimental, query, candidates,
                retrieval_texts=retrieval_texts, alpha=policy["alpha"], limit=limit,
            )
        if method in self.experimental:
            return self.experimental[method][1].compare(ranker, query, candidates, limit)
        return {"results": [
            {"paragraph_id": key, "score": float(score)}
            for key, score in ranker.rank(query, candidates, method=method, limit=limit)
        ]}


def validate_pdf(path):
    try:
        # PDF library constructor errors must not retain the upload handle on Windows.
        with pymupdf.open(stream=path.read_bytes(), filetype="pdf") as doc:
            if not doc.is_pdf or doc.needs_pass or doc.page_count < 1:
                raise HTTPException(415, "无法读取 PDF，或文件设置了密码")
            if doc.page_count > MAX_PAGES:
                raise HTTPException(413, f"PDF 超出 {MAX_PAGES} 页上限")
    except (ValueError, RuntimeError, OSError) as error:
        raise HTTPException(415, "无法读取 PDF 文件") from error


def csv_cell(value):
    value = value.replace("\x00", "")
    trigger = value.lstrip()
    if trigger[:1] in {"=", "+", "-", "@"} and not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?", trigger):
        return "'" + value
    return value


def export_rows(raw_rows):
    rows = []
    occupied = set()
    for row_index, raw in enumerate(raw_rows):
        row = []
        col = 0
        for cell in raw:
            while (row_index, col) in occupied:
                row.append("")
                col += 1
            text = str(cell.get("text", ""))
            colspan = min(max(int(cell.get("colspan", 1)), 1), 64)
            rowspan = min(max(int(cell.get("rowspan", 1)), 1), 512)
            row.extend([text] + [""] * (colspan - 1))
            for next_row in range(row_index + 1, min(len(raw_rows), row_index + rowspan)):
                for next_col in range(col, col + colspan):
                    occupied.add((next_row, next_col))
            col += colspan
        while (row_index, col) in occupied:
            row.append("")
            col += 1
        rows.append(row)
    if rows:
        width = max(len(row) for row in rows)
        for row in rows:
            row.extend([""] * (width - len(row)))
    return rows


def markdown_escape(value):
    return re.sub(r'([\\\x60*_\[\]<>#|])', r'\\\1', value).replace("\r", "")


def model_methods(info):
    available = info.get("available_methods", info.get("methods"))
    if isinstance(available, dict):
        available = [key for key, enabled in available.items() if enabled]
    if not isinstance(available, list):
        available = ["bm25"]
    available = {method for method in available if isinstance(method, str)} | {"bm25"}
    order = ("bm25", "qwen", "tfidf", "paperrank", "fusion", "ablated", V2_METHOD, UNIFORM_METHOD, PDF_METHOD, *HYBRID_METHODS)
    return [{"id": method, "label": LABELS[method], "available": method in available}
            for method in order if method in available or method == "paperrank" or method in HYBRID_METHODS]


def evaluation_rows(metrics, names, score_name):
    if not isinstance(metrics, dict):
        return []
    rows = []
    for method, metric in metrics.items():
        if not isinstance(metric, dict) or type(metric.get(score_name)) not in (int, float):
            continue
        value = metric[score_name]
        if 0 <= value <= 1:
            rows.append({"id": method, "method": names.get(method, method.replace("_", " ")), "mrr": value})
    return rows


def pdf_contrasts(summary):
    rows = []
    for key, label in (("full_vs_raw_qwen", "Selected pipeline vs raw Qwen"),
                       ("reranking_same_input", "Selected V2 vs same-input Qwen")):
        contrast = summary.get("contrasts", {}).get(key)
        if not isinstance(contrast, dict):
            continue
        delta, interval = contrast.get("mrr_delta"), contrast.get("ci95")
        if (isinstance(interval, list) and len(interval) == 2
                and all(type(x) in (int, float) and math.isfinite(x) for x in [delta, *interval])):
            rows.append({"label": label, "delta": delta, "ci95": interval})
    return rows


def evaluation_summary():
    result = {"qasper": None, "pdf": None}
    try:
        qasper = json.loads(QASPER_RESULTS.read_text(encoding="utf-8"))
        labels = {"bm25": "BM25", "qwen": "Qwen", "paperrank": "PaperRank V1",
                  "ablated": "V1 ablated", "v2_selected": "V2-B hard", "selected_random_only": "V2-B uniform"}
        metrics = {key: qasper["methods"][key] for key in labels if key in qasper["methods"]}
        result["qasper"] = {"documents": qasper["papers"], "questions": qasper["questions"],
                            "rows": evaluation_rows(metrics, labels, "mrr")}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        pdf = json.loads(PDF_RESULTS.read_text(encoding="utf-8"))
        holdout = pdf["splits"]["holdout"]
        dev = pdf["splits"]["dev"]
        labels = {"raw_bm25": "Raw · BM25", "raw_qwen": "Raw · Qwen", "raw_ablated": "Raw · V1 ablated",
                  "raw_uniform": "Raw · V2-B uniform", "raw_hard": "Raw · V2-B hard",
                  "reconstructed_qwen": "Rebuilt · Qwen", "reconstructed_uniform": "Rebuilt · V2-B uniform",
                  "context_qwen": "Context · Qwen", "context_uniform": "Context · V2-B uniform",
                  "selected": "Frozen PDF adaptation"}
        result["pdf"] = {
            "documents": holdout["papers"], "questions": holdout["answerable_questions"],
            "rows": evaluation_rows({key: holdout["metrics"][key] for key in labels if key in holdout["metrics"]},
                                    labels, "mrr_at_30"),
            "development": {"documents": dev["papers"], "questions": dev["answerable_questions"]},
            "contrasts": pdf_contrasts(pdf),
        }
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return result


def create_app(library_options=None, serve_ui=True, *, research=False):
    @asynccontextmanager
    async def lifespan(instance):
        cache = Path(os.environ.get("PAPERLENS_CACHE", r"E:\PaperLensCache"))
        options = {
            "directory": Path(os.environ.get("PAPERLENS_LIBRARY", str(ROOT / ".local" / "library"))),
            "tier": os.environ.get("PAPERLENS_TIER", "standard"),
            "parser_python": Path(os.environ.get("PAPERLENS_PARSER_PYTHON", str(
                ROOT / ".venv-parser" / "Scripts" / "python.exe"))),
            "model_dir": Path(os.environ.get("PAPERLENS_MODEL_DIR", str(ROOT / "artifacts" / "model"))),
            "v2_model_dir": Path(os.environ.get("PAPERLENS_V2_MODEL_DIR", str(ROOT / "artifacts" / "v2" / "models"))),
            "pdf_selection": Path(os.environ.get("PAPERLENS_PDF_SELECTION", str(
                ROOT / "artifacts" / "v3" / "selection.json"))),
            "embeddings": Path(os.environ.get("PAPERLENS_EMBEDDING_DIR", str(
                cache / "models" / f"Qwen3-Embedding-0.6B-{QWEN_REVISION}"))),
            "cache_root": cache,
        }
        options.update(library_options or {})
        library = Library(**options)
        instance.state.library = library
        if research:
            from research.jobs import Jobs
            instance.state.research = await asyncio.to_thread(Jobs, asyncio.get_running_loop(), library.compute_lock)
        task = asyncio.create_task(library.worker())
        try:
            yield
        finally:
            if research:
                await asyncio.to_thread(instance.state.research.close)
            library.stopping = True
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="PaperLens local API", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        try:
            host = urlsplit(f"http://{request.headers.get('host', '')}").hostname
        except ValueError:
            host = None
        if host not in {"localhost", "127.0.0.1", "::1"}:
            return JSONResponse({"detail": "仅允许本机访问"}, status_code=403)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if request.headers.get("sec-fetch-site") == "cross-site" or (
                origin and origin != f"{request.url.scheme}://{request.url.netloc}"
            ):
                return JSONResponse({"detail": "仅允许同源写入"}, status_code=403)
        if request.method in {"POST", "PATCH", "PUT"}:
            is_pdf = request.url.path == "/api/documents" or (research and bool(
                re.fullmatch(r"/api/research/projects/[a-f0-9]{32}/papers(?:/[a-f0-9]{24})?", request.url.path)))
            if "transfer-encoding" in request.headers or "content-length" not in request.headers:
                return JSONResponse({"detail": "请提供请求长度"}, status_code=411)
            try:
                size = int(request.headers["content-length"])
            except ValueError:
                return JSONResponse({"detail": "无效请求长度"}, status_code=400)
            limit = PDF_LIMIT + 1024 * 1024 if is_pdf else 3 * 1024 * 1024
            if not 0 <= size <= limit:
                return JSONResponse({"detail": "请求体超出大小限制"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
            "script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; "
            "img-src 'self' blob: data:; worker-src 'self' blob:; connect-src 'self'"
        )
        return response

    def lib():
        return app.state.library

    def ready_row(doc_id):
        row = lib().row(doc_id)
        if row["state"] != "ready":
            raise HTTPException(409, "文献等待本地解析")
        return row

    def ready(doc_id):
        return lib().result(doc_id, ready_row(doc_id)["profile"])

    @app.exception_handler(422)
    async def invalid_input(_request, _error):
        return JSONResponse({"detail": "请求参数无效，请检查输入"}, status_code=422)

    @app.exception_handler(AnnotationError)
    async def annotation_error(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=error.status_code)

    @app.get("/api/health")
    async def health():
        try:
            info = await asyncio.to_thread(lib().model_info)
        except Exception:
            LOG.exception("Could not inspect rank checkpoints")
            info = {"error": "无法读取排序检查点"}
        if research:
            from research import VERSION as app_version
        else:
            app_version = __version__
        return {"status": "ok", "version": app_version, "research": research, "methods": model_methods(info), "model": info,
                "managed_db": research and not os.getenv("PAPERLENS_DSN"),
                "default_method": info.get("default_method", "bm25"), "parser_tier": lib().tier,
                "parser_device_requested": lib().parser_device}

    @app.get("/api/evaluations")
    async def evaluations():
        return await asyncio.to_thread(evaluation_summary)

    @app.get("/api/laboratory")
    async def laboratory():
        from .laboratory import laboratory_payload

        try:
            return await asyncio.to_thread(laboratory_payload, ROOT)
        except (OSError, ValueError, KeyError) as error:
            LOG.exception("Could not load archived laboratory evidence")
            raise HTTPException(503, "本地实验资料不完整。请检查发布文档中的冻结产物清单。") from error

    @app.get("/api/sample")
    async def sample_info():
        return lib().sample_info()

    @app.post("/api/sample")
    async def sample():
        return lib().open_sample()

    @app.get("/api/documents")
    async def documents():
        return {"documents": [lib().summary(row) for row in lib().rows()]}

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile = File(...)):
        return await lib().upload(file)

    @app.get("/api/documents/{doc_id}")
    async def detail(doc_id: str):
        summary = lib().summary(lib().row(doc_id))
        if summary["state"] == "ready":
            return ready(doc_id) | summary
        return summary

    @app.post("/api/documents/{doc_id}/open")
    async def opened(doc_id: str):
        return lib().opened(doc_id)

    @app.patch("/api/documents/{doc_id}")
    async def rename(doc_id: str, body: RenameDocument):
        return lib().rename(doc_id, body.name)

    @app.delete("/api/documents/{doc_id}", status_code=204)
    async def remove(doc_id: str):
        lib().remove(doc_id)
        return Response(status_code=204)

    @app.post("/api/documents/{doc_id}/retry")
    async def retry(doc_id: str):
        row = lib().row(doc_id)
        if row["state"] != "failed":
            raise HTTPException(409, "仅失败任务可以重试")
        if row["sample"]:
            return lib().open_sample()
        lib().update(doc_id, "queued")
        lib().queue.put_nowait(doc_id)
        return lib().summary(lib().row(doc_id))

    def original_pdf(doc_id):
        row = lib().row(doc_id)
        path = lib().pdf_path(doc_id)
        headers = {"Cache-Control": "private, no-store"}
        try:
            info = pdf_source_stat(path)
        except OSError as error:
            raise HTTPException(503, "原始 PDF 暂时无法读取。", headers=headers) from error
        if info is None:
            pending = row["state"] in {"queued", "parsing"}
            headers["X-PaperLens-PDF-State"] = "pending" if pending else "missing"
            raise HTTPException(409 if pending else 404,
                                "正在等待原始 PDF 文件。" if pending else "原始 PDF 文件缺失或为空。",
                                headers=headers)
        return row, path, info, headers

    @app.api_route("/api/documents/{doc_id}/pdf", methods=["GET", "HEAD"])
    async def pdf(doc_id: str):
        row, path, info, headers = original_pdf(doc_id)
        return FileResponse(path, media_type="application/pdf", headers=headers, stat_result=info,
                            filename=row["name"], content_disposition_type="inline")

    @app.get("/api/documents/{doc_id}/preview-data")
    async def preview_data(doc_id: str, offset: Annotated[int, Query(ge=0, le=PDF_LIMIT)] = 0,
                           length: Annotated[int, Query(ge=0, le=PREVIEW_CHUNK_LIMIT)] = 262_144):
        _, path, info, headers = original_pdf(doc_id)
        size = info.st_size
        if offset > size:
            headers["Content-Range"] = f"bytes */{size}"
            raise HTTPException(416, "预览位置超出原始 PDF 范围。", headers=headers)
        try:
            data = await asyncio.to_thread(preview_chunk, path, offset, min(length, size - offset))
        except OSError as error:
            raise HTTPException(503, "原始 PDF 暂时无法读取。", headers=headers) from error
        return JSONResponse({"offset": offset, "size": size, "data": data}, headers=headers)

    @app.post("/api/documents/{doc_id}/search")
    async def search(doc_id: str, body: Search):
        query = body.query.strip()
        method = body.method if body.method is not None else lib().ranker().model_info()["default_method"]
        if not query or method not in LABELS:
            raise HTTPException(422, "请输入英文问题并选择检索方法")
        row = ready_row(doc_id)
        if (method != "bm25" or body.reconstruction or body.assembly) and lib().ranker().model_info().get("semantic_method") == "qwen" \
                and not lib().qwen_ready():
            raise HTTPException(503, "本地 Qwen 模型文件不完整。请按 README 准备权重，或使用原始段落与 BM25。")
        async with lib().compute_lock:
            try:
                return await asyncio.to_thread(lib().search, row, query, method, body.limit, body.reconstruction, body.assembly)
            except Exception as error:
                LOG.exception("Rank failed for %s with %s", doc_id, method)
                if method in HYBRID_METHODS:
                    raise HTTPException(503, f"Hybrid retrieval failed. {error} Choose BM25 or V1 ablated to continue.") from error
                raise HTTPException(503, "所选检索方法当前不可用。可切换到 BM25，或查看本地服务日志。") from error

    @app.get("/api/documents/{doc_id}/evidence-group")
    async def evidence_group(doc_id: str, group_id: Annotated[str, Query(min_length=1, max_length=240)],
                             profile: Literal["reconstructed", "context"] = "reconstructed"):
        row = ready_row(doc_id)
        async with lib().compute_lock:
            try:
                units, _, _ = await asyncio.to_thread(lib().assembly_inputs, row, profile)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                raise HTTPException(503, "当前无法读取相关证据原文。") from error
        parts = [u for u in units if u.get("assembly_group_id") == group_id]
        if not parts:
            raise HTTPException(404, "当前文献中找不到这组证据。")
        return {"parts": sorted(parts, key=lambda u: u["assembly_part_index"])}

    @app.get("/api/documents/{doc_id}/annotations")
    async def annotations(doc_id: str):
        ready_row(doc_id)
        return {"annotations": await asyncio.to_thread(lib().annotations.list, doc_id)}

    @app.post("/api/documents/{doc_id}/annotations/preview")
    async def annotation_preview(doc_id: str, body: EvidenceRegion):
        ready_row(doc_id)
        return await asyncio.to_thread(preview, lib().pdf_path(doc_id), body)

    @app.post("/api/documents/{doc_id}/annotations")
    async def save_annotation(doc_id: str, body: AnnotationDraft):
        ready_row(doc_id)
        return await asyncio.to_thread(lib().annotations.save, doc_id, lib().pdf_path(doc_id), body)

    @app.delete("/api/documents/{doc_id}/annotations/{annotation_id}", status_code=204)
    async def delete_annotation(doc_id: str, annotation_id: str):
        ready_row(doc_id)
        await asyncio.to_thread(lib().annotations.delete, doc_id, annotation_id)
        return Response(status_code=204)

    @app.post("/api/documents/{doc_id}/annotations/{annotation_id}/evaluate")
    async def evaluate_note(doc_id: str, annotation_id: str, body: AnnotationEvaluation):
        row = ready_row(doc_id)
        note = await asyncio.to_thread(lib().annotations.get, doc_id, annotation_id)
        method = body.method if body.method is not None else lib().ranker().model_info()["default_method"]
        if method not in LABELS:
            raise HTTPException(422, "请选择检索方法")
        async with lib().compute_lock:
            try:
                result = await asyncio.to_thread(lib().search, row, note["question"], method,
                                                 body.limit, body.reconstruction, body.assembly)
                profile = result["reconstruction"]["mode"]
                stage = result["reconstruction"].get("assembly", "off")
                candidates = await asyncio.to_thread(lib().result_candidates, row, profile, stage)
                measured = await asyncio.to_thread(evaluate_annotation, note, candidates, result["results"],
                                                   limit=body.limit)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                LOG.exception("Could not evaluate local annotation %s", annotation_id)
                raise HTTPException(503, "当前无法使用所选方法评估标注。") from error
        return measured | {"method": method, "profile": profile, "assembly": stage, "timing_ms": result["timing_ms"],
                           "results": result["results"]}

    @app.post("/api/documents/{doc_id}/export/{fmt}")
    async def evidence_export(doc_id: str, fmt: str, body: EvidenceExport):
        row = ready_row(doc_id)
        summary = lib().summary(row)
        async with lib().compute_lock:
            try:
                candidates = await asyncio.to_thread(lib().result_candidates, row, body.profile, body.assembly)
            except (OSError, ValueError, RuntimeError) as error:
                raise HTTPException(503, "当前无法恢复检索候选段落。") from error
        paragraphs = {p["paragraph_id"]: p for p in candidates}
        if any(hit.paragraph_id not in paragraphs for hit in body.results):
            raise HTTPException(422, "导出结果包含无效的证据段落")
        hits = [
            paragraphs[entry.paragraph_id] | entry.model_dump(exclude_none=True)
            for entry in body.results
        ]
        if fmt == "json":
            payload = {"document": summary, "query": body.query, "method": body.method,
                       "profile": body.profile, "assembly": body.assembly, "results": hits}
            return download(json.dumps(payload, ensure_ascii=False, indent=2), "application/json", "evidence.json")
        if fmt == "md":
            lines = [f"# {markdown_escape(summary['name'])}", "", markdown_escape(body.query),
                     "", f"**检索方法** {markdown_escape(body.method)} · {body.profile} · {body.assembly}", ""]
            for hit in hits:
                paths = " / ".join(hit["section_path"])
                pages = ", ".join(str(i + 1) for i in sorted({s["page_index"] for s in hit["sources"]}))
                lines += [f"## {markdown_escape(paths or hit['paragraph_id'])}", "",
                          f"页码 {pages or '不可定位'} · 排序分 {hit['score']:.5f}", ""]
                if comparison := hit.get("comparison"):
                    lines += [
                        f"Qwen 第 {comparison['qwen_rank']} 名 → PaperRank V2 第 {comparison['v2_rank']} 名"
                        f" · 余弦 {comparison['qwen_cosine']:.5f} · 残差 {comparison['residual']:+.5f}", "",
                    ]
                if trace := hit.get("retrieval"):
                    semantic = "PaperRank V2-B" if body.method == HYBRID else "Qwen"
                    lines += [f"BM25 #{trace['bm25_rank']} · {semantic} #{trace['semantic_rank']} · "
                              f"RRF #{trace['fusion_rank']} · yes−no logit {trace['reranker_score']:.5f} · "
                              f"最终 #{trace['final_rank']}", ""]
                lines += [markdown_escape(hit["text"]), ""]
                if hit.get("reconstruction_rules"):
                    rules = ", ".join(hit["reconstruction_rules"])
                    lines += [f"**重建规则** {markdown_escape(rules)}", ""]
                if hit.get("assembly_rules"):
                    lines += [f"**证据组装** {markdown_escape(', '.join(hit['assembly_rules']))}", ""]
                lines += [
                    f"- 第 {s['page_index'] + 1} 页，块 {markdown_escape(s['block_id'])}"
                    + (f"，页面框 {s['bbox']}" if s.get("bbox") is not None else "，页级定位")
                    for s in hit["sources"]
                ]
                lines.append("")
            return download("\n".join(lines), "text/markdown", "evidence.md")
        raise HTTPException(404, "导出格式不存在")

    @app.post("/api/documents/{doc_id}/tables/{block_id}/csv")
    async def csv_export(doc_id: str, block_id: str, body: TableExport):
        result = ready(doc_id)
        block = next((b for b in result["blocks"] if b["block_id"] == block_id and b["type"] == "table"), None)
        if block is None:
            raise HTTPException(404, "表格不存在")
        rows = body.rows if body.rows is not None else export_rows(block.get("table_rows", []))
        if not rows or len(rows) > 512 or any(len(row) > 128 or any(len(cell) > 8192 for cell in row) for row in rows):
            raise HTTPException(422, "表格为空或超出 CSV 导出范围")
        stream = io.StringIO(newline="")
        csv.writer(stream).writerows([[csv_cell(cell) for cell in row] for row in rows])
        return download("\ufeff" + stream.getvalue(), "text/csv", "table.csv")

    if research:
        from research.api import install
        install(app)
        if serve_ui:
            app.mount("/research", StaticFiles(directory=ROOT / "studio/dist", html=True), name="research")

    dist = ROOT / "frontend" / "dist"
    if serve_ui and dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
