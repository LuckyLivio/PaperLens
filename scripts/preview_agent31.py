"""Serve the real, isolated 31E development workbench; never inject canned answers."""
import os


def app():
    os.environ["PAPERLENS_PREVIEW_NAMESPACE"] = "dev-26-numeric31e"
    from scripts.preview_agent30 import app as create
    return create()
