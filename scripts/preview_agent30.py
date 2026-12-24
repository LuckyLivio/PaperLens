"""Serve an existing isolated development replay for real browser inspection."""
import os
import re
import sys
from pathlib import Path

from eval26.native import configure


def app():
    namespace = os.environ.get("PAPERLENS_PREVIEW_NAMESPACE", "dev-26-native30a")
    if not re.fullmatch(r"dev-[a-z0-9][a-z0-9-]{0,55}", namespace):
        raise ValueError("Preview requires an isolated development namespace")
    home = configure(namespace, "2.6")
    from paperlens.app import create_app
    return create_app({
        "tier": "native", "directory": home / "reader",
        "parser_python": Path(sys.executable), "parser_device": "cpu",
        "cache_root": home / "vectors",
    }, serve_ui=True, research=True)
