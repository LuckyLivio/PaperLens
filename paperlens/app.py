"""Loopback-only workbench API and persistent parser queue."""
from __future__ import annotations

import asyncio
import csv
from contextlib import asynccontextmanager, contextmanager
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
import sqlite3
import subprocess
import tempfile
import threading
import time
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from .pdf_domain.ranking import METHOD as PDF_METHOD
from .rank_v2.runtime import ExperimentalRanker, METHOD as V2_METHOD, UNIFORM_METHOD


ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("uvicorn.error")
PDF_LIMIT = 48 * 1024 * 1024
MAX_PAGES = 150
HEX_ID = re.compile(r"^[0-9a-f]{64}$")
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
RECONSTRUCTED_PROFILES = ("reconstructed", "context")
QASPER_RESULTS = ROOT / "artifacts" / "v2" / "test_metrics.json"
PDF_RESULTS = ROOT / "artifacts" / "v3" / "evaluation_summary.json"
LABELS = {
    "bm25": "BM25", "qwen": "Qwen", "tfidf": "TF-IDF", "fusion": "固定融合",
    "ablated": "学习式语义／词法", "paperrank": "PaperRank",
    V2_METHOD: "PaperRank V2 (experimental)",
    UNIFORM_METHOD: "PaperRank V2 (uniform, experimental)",
    PDF_METHOD: "PaperRank V2 (PDF, experimental)",
}


class Search(BaseModel):
    query: str = Field(min_length=1, max_length=512)
    method: str = "paperrank"
    limit: int = Field(default=10, ge=1, le=30)
    reconstruction: bool = False


class RankComparison(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    qwen_rank: int = Field(ge=1)
    v2_rank: int = Field(ge=1)
    qwen_cosine: float
    residual: float


class ExportHit(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    paragraph_id: str = Field(max_length=240)
    score: float
    comparison: RankComparison | None = None


class EvidenceExport(BaseModel):
    query: str = Field(max_length=512)
    method: str = Field(max_length=32)
    results: list[ExportHit] = Field(max_length=30)
    profile: Literal["raw", "reconstructed", "context"] = "raw"


class TableExport(BaseModel):
    rows: list[list[str]] | None = None


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def download(value, content_type, filename):
    return Response(value, media_type=content_type, headers={
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "no-store",
    })


class Library:
    def __init__(self, directory, tier, parser_python, model_dir, embeddings, cache_root, v2_model_dir,
                 pdf_selection=ROOT / "artifacts" / "v3" / "selection.json"):
        self.directory = directory
        self.tier = tier
        self.parser_python = parser_python
        self.model_dir = model_dir
        self.embeddings = embeddings
        self.cache_root = cache_root
        self.pdf_selection = pdf_selection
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
        self.queue = asyncio.Queue()
        self.stopping = False
        self.profile = self._profile()
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, state TEXT NOT NULL,
                created_at TEXT NOT NULL, profile TEXT NOT NULL, error TEXT
            )""")
            db.execute("""UPDATE documents SET state='queued', profile=?, error=NULL
                WHERE profile<>? OR state='parsing'""", (self.profile, self.profile))
            for row in db.execute("SELECT id FROM documents WHERE state='ready'").fetchall():
                try:
                    if self.result(row["id"]).get("id") == row["id"]:
                        continue
                except HTTPException:
                    pass
                db.execute("UPDATE documents SET state='queued' WHERE id=?", (row["id"],))
            for row in db.execute("SELECT id FROM documents WHERE state='queued'"):
                self.queue.put_nowait(row["id"])

    def _profile(self):
        markers = {"tier": self.tier, "pages": "all", "parser_python": str(self.parser_python)}
        parser_files = sorted((ROOT / "paperlens" / "parsing").iterdir())
        parser_home = Path(os.environ.get("PAPERLENS_PARSER_HOME", self.cache_root / "parser"))
        parser_files.append(parser_home / f"models-{self.tier}.json")
        for path in parser_files:
            if path.suffix not in {".py", ".yaml", ".json"} or not path.is_file():
                continue
            markers[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name in ("mineru", "mineru_kit", "pymupdf"):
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

    def output_dir(self, doc_id):
        return self.directory / "parsed" / f"{doc_id}-{self.profile}"

    def document_json(self, doc_id):
        return self.output_dir(doc_id) / "document.json"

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
        summary = {name: row[name] for name in ("id", "name", "state", "created_at", "error")}
        if row["state"] == "ready":
            summary["parser"] = self.result(row["id"])["parser"]
        return summary

    def result(self, doc_id):
        try:
            return json.loads(self.document_json(doc_id).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise HTTPException(409, "解析缓存无法读取，请重启服务恢复任务") from error

    def update(self, doc_id, state, error=None):
        with self.connect() as db:
            db.execute("UPDATE documents SET state=?, error=? WHERE id=?", (state, error, doc_id))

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
                    return self.summary(existing) | {"cache_hit": existing["state"] == "ready"}
                os.replace(temp, self.pdf_path(doc_id))
                db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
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
        if self.document_json(doc_id).is_file():
            try:
                if self.result(doc_id)["id"] == doc_id:
                    self.update(doc_id, "ready")
                    return
            except (KeyError, HTTPException):
                pass
        self.update(doc_id, "parsing")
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
            str(output_dir), "--tier", self.tier,
        ]
        with (output_dir / "worker.log").open("ab") as log:
            log.write(f"{utc_now()} {subprocess.list2cmdline(command)}\n".encode())
            log.flush()
            async with self.compute_lock:
                child = await asyncio.create_subprocess_exec(
                    *command, stdout=log, stderr=log, cwd=ROOT, env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                try:
                    code = await asyncio.wait_for(child.wait(), timeout=3600)
                except asyncio.TimeoutError:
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
                    self.update(doc_id, "failed", "本地解析超时，详见 worker.log。")
                    return
        if code or self.result(doc_id)["id"] != doc_id:
            self.update(doc_id, "failed", f"本地解析进程退出（{code}）。详见 worker.log。")
            return
        self.update(doc_id, "ready")

    def ranker(self):
        with self.rank_lock:
            if self.rank_instance is None:
                from paperlens.ranking import Ranker
                self.rank_instance = Ranker(self.model_dir, self.embeddings)
            return self.rank_instance

    def model_info(self):
        info = self.ranker().model_info()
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
        return info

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
            self.result(doc_id), count_tokens=token_counter(self.ranker()),
            max_tokens=512, context_tokens=48 if profile == "context" else 0,
        )["paragraphs"]

    def candidate_set(self, document, profile):
        if profile == "raw":
            return document["paragraphs"]
        path = self.document_json(document["id"])
        stat = path.stat()
        return self.reconstructed(document["id"], (stat.st_mtime_ns, stat.st_size), profile)

    def rank(self, query, method, limit, paragraphs, policy=None):
        from paperlens.ranking import Paragraph
        candidates = [
            Paragraph(p["paragraph_id"], p["text"], tuple(p["section_path"]), p["section_id"])
            for p in paragraphs
        ]
        ranker = self.ranker()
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
        with pymupdf.open(path, filetype="pdf") as doc:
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
    order = ("bm25", "qwen", "tfidf", "paperrank", "fusion", "ablated", V2_METHOD, UNIFORM_METHOD, PDF_METHOD)
    return [{"id": method, "label": LABELS[method], "available": method in available}
            for method in order if method in available or method == "paperrank"]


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


def create_app(library_options=None, serve_ui=True):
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
        task = asyncio.create_task(library.worker())
        try:
            yield
        finally:
            library.stopping = True
            library.queue.put_nowait(None)
            await task

    app = FastAPI(title="PaperLens local API", lifespan=lifespan,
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
        if request.method == "POST":
            is_pdf = request.url.path == "/api/documents"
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

    def ready(doc_id):
        row = lib().row(doc_id)
        if row["state"] != "ready":
            raise HTTPException(409, "文献等待本地解析")
        return lib().result(doc_id)

    @app.exception_handler(422)
    async def invalid_input(_request, _error):
        return JSONResponse({"detail": "请求参数无效，请检查输入"}, status_code=422)

    @app.get("/api/health")
    async def health():
        try:
            info = await asyncio.to_thread(lib().model_info)
        except Exception:
            LOG.exception("Could not inspect rank checkpoints")
            info = {"error": "无法读取排序检查点"}
        return {"status": "ok", "methods": model_methods(info), "model": info,
                "default_method": info.get("default_method", "bm25"), "parser_tier": lib().tier}

    @app.get("/api/evaluations")
    async def evaluations():
        return await asyncio.to_thread(evaluation_summary)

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
            return lib().result(doc_id) | summary
        return summary

    @app.post("/api/documents/{doc_id}/retry")
    async def retry(doc_id: str):
        row = lib().row(doc_id)
        if row["state"] != "failed":
            raise HTTPException(409, "仅失败任务可以重试")
        lib().update(doc_id, "queued")
        lib().queue.put_nowait(doc_id)
        return lib().summary(lib().row(doc_id))

    @app.get("/api/documents/{doc_id}/pdf")
    async def pdf(doc_id: str):
        row = lib().row(doc_id)
        return FileResponse(lib().pdf_path(doc_id), media_type="application/pdf",
                            filename=row["name"], content_disposition_type="inline")

    @app.post("/api/documents/{doc_id}/search")
    async def search(doc_id: str, body: Search):
        query = body.query.strip()
        if not query or body.method not in LABELS:
            raise HTTPException(422, "请输入英文问题并选择检索方法")
        result = ready(doc_id)
        async with lib().compute_lock:
            started = time.perf_counter()
            try:
                policy = lib().pdf_policy() if body.method == PDF_METHOD else None
                if body.method == PDF_METHOD and policy is None:
                    raise ValueError("The experimental PDF policy is unavailable")
                profile = policy["profile"] if policy else "reconstructed" if body.reconstruction else "raw"
                candidates = await asyncio.to_thread(lib().candidate_set, result, profile)
                paragraphs = {p["paragraph_id"]: p for p in candidates}
                hits = await asyncio.to_thread(lib().rank, query, body.method, body.limit,
                                               candidates, policy)
                info = await asyncio.to_thread(lib().model_info)
            except Exception as error:
                LOG.exception("Rank failed for %s with %s", doc_id, body.method)
                raise HTTPException(503, "所选检索方法当前不可用。可切换到 BM25，或查看本地服务日志。") from error
        for field in ("results", "qwen_results"):
            if field in hits:
                hits[field] = [paragraphs[hit["paragraph_id"]] | hit for hit in hits[field]]
        return {
            "query": query, "method": body.method, "model": info,
            "timing_ms": round((time.perf_counter() - started) * 1000, 2),
            "reconstruction": {"mode": profile, "raw_count": len(result["paragraphs"]),
                               "candidate_count": len(candidates)},
            **hits,
        }

    @app.post("/api/documents/{doc_id}/export/{fmt}")
    async def evidence_export(doc_id: str, fmt: str, body: EvidenceExport):
        result = ready(doc_id)
        summary = lib().summary(lib().row(doc_id))
        async with lib().compute_lock:
            try:
                candidates = await asyncio.to_thread(lib().candidate_set, result, body.profile)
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
                       "profile": body.profile, "results": hits}
            return download(json.dumps(payload, ensure_ascii=False, indent=2), "application/json", "evidence.json")
        if fmt == "md":
            lines = [f"# {markdown_escape(summary['name'])}", "", markdown_escape(body.query),
                     "", f"**检索方法** {markdown_escape(body.method)} · {body.profile}", ""]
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
                lines += [markdown_escape(hit["text"]), ""]
                if hit.get("reconstruction_rules"):
                    rules = ", ".join(hit["reconstruction_rules"])
                    lines += [f"**重建规则** {markdown_escape(rules)}", ""]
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

    dist = ROOT / "frontend" / "dist"
    if serve_ui and dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
