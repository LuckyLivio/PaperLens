"""Local, source-linked research workflows for PaperLens."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("PAPERLENS_CACHE", ROOT / ".local/cache"))
HOME = Path(os.environ.get("PAPERLENS_RESEARCH_HOME", ROOT / ".local/research"))
VERSION = "2.6.0"
os.environ.setdefault("PAPERLENS_CACHE", str(CACHE))
_quant = ROOT / ".local/agent22/quant"
if os.environ.get("PAPERLENS_FACT_MODEL") == "Qwen3-8B-NF4" and _quant.is_dir():
    sys.path.insert(0, str(_quant))
for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"):
    os.environ[key] = "false"
