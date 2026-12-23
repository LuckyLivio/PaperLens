"""Isolated per-process experiment paths. No role input from a scoring file."""

from __future__ import annotations

import os
import re
from pathlib import Path

from .ledger import LOCAL, ROOT


def activate(label):
    if not re.fullmatch("[a-z0-9-]{1,32}", label):
        raise ValueError("Unknown lab folder")
    home = LOCAL / "lab" / label
    (home / "research").mkdir(parents=True, exist_ok=True)
    os.environ["PAPERLENS_RESEARCH_HOME"] = str(home / "research")
    os.environ["PAPERLENS_CACHE"] = str(ROOT / ".local/cache")
    os.environ["PAPERLENS_FACT_MODEL"] = "Qwen3-1.7B"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PAPERLENS_STRONG"] = "on"
    os.environ["PAPERLENS_READING"] = "core"
    import research

    if (
        Path(research.HOME).resolve() != (home / "research").resolve()
        or Path(research.CACHE).resolve() != (ROOT / ".local/cache").resolve()
    ):
        raise RuntimeError("Call lab.activate before importing the workbench")
    # Only frozen local model lookup uses the shared cache. Encoded documents and queries get a fresh DB.
    os.environ["PAPERLENS_CACHE"] = str(home / "vectors")
    return home
