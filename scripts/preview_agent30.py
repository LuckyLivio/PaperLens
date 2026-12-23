"""Serve an existing isolated development replay for real browser inspection."""
from pathlib import Path
import sys

from eval26.native import configure


def app():
    home = configure("dev-26-native30a", "2.6")
    from paperlens.app import create_app
    return create_app({
        "tier": "native", "directory": home / "reader",
        "parser_python": Path(sys.executable), "parser_device": "cpu",
        "cache_root": home / "vectors",
    }, serve_ui=True, research=True)
