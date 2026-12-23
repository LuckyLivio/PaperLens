"""Local, source-linked research workflows for PaperLens."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("PAPERLENS_CACHE", ROOT / ".local/cache"))
HOME = Path(os.environ.get("PAPERLENS_RESEARCH_HOME", ROOT / ".local/research"))
VERSION = "2.0.0"
os.environ.setdefault("PAPERLENS_CACHE", str(CACHE))
for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING"):
    os.environ[key] = "false"
