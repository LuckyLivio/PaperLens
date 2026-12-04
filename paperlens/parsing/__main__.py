"""Run one local PDF job. Callers serialize jobs and serve only normalized data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

from .document import bbox_in_view, normalize_middle


ROOT = Path(__file__).resolve().parents[2]
LOCAL_CONFIG = Path(__file__).with_name("mineru-local.yaml")
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_PAGES = 250
MAX_MIDDLE_BYTES = 64 * 1024 * 1024


def parser_home() -> Path:
    configured = os.environ.get("PAPERLENS_PARSER_HOME")
    if configured:
        return Path(configured).resolve()
    dedicated = Path("E:/PaperLensCache/parser")
    return dedicated if dedicated.is_dir() else ROOT / ".cache" / "parser"


def mineru_environment(home: Path, device: str) -> dict[str, str]:
    tmp = home / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("MINERU_")}
    environment.update({
        "MINERU_HOME": str(home / "mineru"),
        "MINERU_CONFIG": str(LOCAL_CONFIG),
        "MINERU_MODEL_SOURCE": "local",
        "MINERU_MODEL_SMALL_BACKEND": "onnx",
        "MINERU_MODEL_ONNX_DEVICE": device,
        "MINERU_MODEL_VLM_ENGINE": "llama-cpp",
        "MINERU_UPDATE_CHECK_ENABLED": "false",
        "HF_HOME": str(home / "hf"),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "MODELSCOPE_CACHE": str(home / "modelscope"),
        "GRADIO_ANALYTICS_ENABLED": "False",
        "DO_NOT_TRACK": "1",
        "TEMP": str(tmp),
        "TMP": str(tmp),
        "TMPDIR": str(tmp),
        "PYTHONUTF8": "1",
    })
    return environment


def page_selection(selection: str, n_pages: int) -> list[int]:
    if selection == "all":
        return list(range(n_pages))
    if not re.fullmatch(r"[1-9][0-9]{0,2}(?:-[1-9][0-9]{0,2})?(?:,[1-9][0-9]{0,2}(?:-[1-9][0-9]{0,2})?)*", selection):
        raise ValueError("页范围须使用 all 或 1 起算的逗号分隔范围，如 1-3,5")
    picked = set()
    for span in selection.split(","):
        lower, _, upper = span.partition("-")
        first, last = int(lower), int(upper or lower)
        if first > last or last > n_pages:
            raise ValueError(f"页范围 {span} 超出原始 PDF（{n_pages} 页）")
        picked.update(range(first - 1, last))
    return sorted(picked)


def _inspect(source: Path) -> tuple[str, list[dict]]:
    import pymupdf

    if source.suffix.casefold() != ".pdf" or source.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("仅支持 100 MiB 及以下的 PDF")
    with source.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            raise ValueError("文件没有有效 PDF 头")
        handle.seek(0)
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    with pymupdf.open(source) as pdf:
        if pdf.needs_pass:
            raise ValueError("暂不支持需要密码解密的 PDF")
        if not pdf.is_pdf or not 1 <= len(pdf) <= MAX_PAGES:
            raise ValueError(f"PDF 必须包含 1 至 {MAX_PAGES} 页")
        pages = [
            {"page_index": index, "width": page.rect.width, "height": page.rect.height,
             "rotation": page.rotation}
            for index, page in enumerate(pdf)
        ]
    return digest, pages


def _atomic_json(path: Path, document: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".result-", suffix=".json", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(document, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _middle_from_zip(archive: Path) -> dict:
    with ZipFile(archive) as handle:
        entries = [member for member in handle.infolist() if member.filename.rsplit("/", 1)[-1] == "middle_json.json"]
        if len(entries) != 1 or entries[0].file_size > MAX_MIDDLE_BYTES:
            raise ValueError("解析 ZIP 的 Middle JSON 缺失、重复或超过大小限制")
        with handle.open(entries[0]) as payload:
            raw = json.load(payload)
        if not isinstance(raw, dict):
            raise ValueError("Middle JSON 须为 JSON 对象")
    return raw


def _maybe_native_heading(text: str) -> bool:
    return "\n" not in text and len(text) <= 100 and (
        text.casefold() in {"abstract", "introduction", "background", "related work", "methods",
                            "results", "discussion", "limitations", "conclusion", "references"}
        or bool(re.match(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Za-z]", text))
    )


def _native_middle(source: Path, selected: list[int]) -> dict:
    import pymupdf

    pages = []
    with pymupdf.open(source) as pdf:
        for page_index in selected:
            page = pdf[page_index]
            blocks = []
            for index, box in enumerate(page.get_text("blocks", flags=pymupdf.TEXTFLAGS_TEXT)):
                text = box[4].strip()
                if not text or box[6] != 0:
                    continue
                rect = pymupdf.Rect(box[:4]) * page.rotation_matrix
                visible = rect & page.rect
                kind = "paragraph_title" if _maybe_native_heading(text) else "text"
                blocks.append({
                    "index": index,
                    "type": kind,
                    "bbox": bbox_in_view(tuple(visible), page.rect.width, page.rect.height),
                    "content": [{"type": "text", "content": text}],
                })
            pages.append({"page_idx": page_index, "blocks": blocks})
    return {
        # This is an internal adapter input; the normalized source provenance identifies PyMuPDF.
        "schema": "docvortex.middle", "schema_version": "2.0", "pages": pages,
        "metadata": {"producer": {"name": "PyMuPDF", "version": importlib.metadata.version("pymupdf")}},
    }


def _run_mineru(
    source: Path, output: Path, pages: str, tier: str, device: str, home: Path, log,
) -> tuple[dict, dict]:
    temporary = output / "raw.pending.zip"
    temporary.unlink(missing_ok=True)
    args = [
        sys.executable, "-m", "paperlens.parsing.mineru_worker", "parse", str(source), "-o", str(temporary),
        "--format", "zip", "--tier", tier, "--pages", pages,
    ]
    environment = mineru_environment(home, device)
    log.flush()
    log_offset = os.fstat(log.fileno()).st_size
    log.write(f"$ {subprocess.list2cmdline(args)}\n")
    log.write(f"Local models {environment['MINERU_HOME']}; requested ONNX device {device}\n")
    log.flush()
    completed = subprocess.run(args, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
    if completed.returncode or not temporary.is_file():
        raise RuntimeError(f"MinerU 解析失败（退出码 {completed.returncode}），请查看 parser.log")
    archive = output / "raw.zip"
    temporary.replace(archive)
    raw = _middle_from_zip(archive)
    from .device_report import parser_device_report

    metadata = {
        "name": "MinerU",
        "version": importlib.metadata.version("mineru"),
        "tier": tier,
        "backend": "onnx + llama.cpp" if tier == "standard" else "onnx",
        **parser_device_report(output / "parser.log", log_offset, tier, device),
        "model_source": "local",
        "archive": archive.name,
    }
    provenance = home / f"models-{tier}.json"
    if provenance.is_file():
        metadata["models"] = json.loads(provenance.read_text(encoding="utf-8"))
    return raw, metadata


def run(source: Path, output: Path, pages: str, tier: str, device: str) -> dict:
    source = source.resolve(strict=True)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with (output / "parser.log").open("a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] start PDF analysis\n")
        log.flush()
        try:
            source_hash, pdf_pages = _inspect(source)
            selected = page_selection(pages, len(pdf_pages))
            if tier == "native":
                raw = _native_middle(source, selected)
                parser = {
                    "name": "PyMuPDF", "version": importlib.metadata.version("pymupdf"),
                    "tier": "native", "backend": "embedded PDF text", "device": "cpu",
                }
            else:
                raw, parser = _run_mineru(source, output, pages, tier, device, parser_home(), log)
            result = normalize_middle(raw, source_hash, source.name, pdf_pages, parser)
            if tier == "native":
                result["parser"]["source_schema"] = "pymupdf-text-blocks"
                result["parser"]["source_schema_version"] = None
            if result["parser"]["pages"] != selected:
                raise ValueError("解析实际页范围与请求不一致")
            result["parser"]["seconds"] = round(perf_counter() - started, 3)
            _atomic_json(output / "document.json", result)
        except Exception as problem:
            log.write(f"Error: {type(problem).__name__}: {problem}\n")
            raise
        log.write(
            f"Completed {len(selected)} pages, {len(result['paragraphs'])} paragraphs, "
            f"{len(result['blocks'])} source blocks in {result['parser']['seconds']}s\n"
        )
    return result


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--pages", default="all")
    cli.add_argument("--tier", choices=("standard", "basic", "native"), default="standard")
    cli.add_argument("--device", choices=("auto", "cpu", "gpu"),
                     default=os.environ.get("PAPERLENS_PARSER_DEVICE", "gpu" if os.name == "nt" else "auto"))
    args = cli.parse_args()
    try:
        result = run(args.source, args.output, args.pages, args.tier, args.device)
    except Exception as problem:
        print(f"{type(problem).__name__}: {problem}", file=sys.stderr)
        return 1
    print(json.dumps({
        "id": result["id"], "tier": result["parser"]["tier"],
        "pages": len(result["parser"]["pages"]), "paragraphs": len(result["paragraphs"]),
        "seconds": result["parser"]["seconds"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
