"""Run both workspaces with the v2 API on one loopback port."""

import argparse
import asyncio
import os

from paperlens.app import create_app
from paperlens.server import run

from . import CACHE, HOME, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--tier", choices=["native", "standard", "basic"], default="native")
    args = parser.parse_args()
    os.environ.update(
        PAPERLENS_TIER=args.tier,
        PAPERLENS_PARSER_HOME=str(CACHE / "parser"),
        PAPERLENS_LIBRARY=str(HOME / "reader"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_DATASETS_OFFLINE="1",
        DO_NOT_TRACK="1",
        PAPERLENS_PARSER_DEVICE="gpu",
        PYTHONUTF8="1",
    )
    stop = ROOT / f".local/stop-research-{args.port}"
    stop.unlink(missing_ok=True)
    asyncio.run(run(args.port, stop, create_app(research=True)))


if __name__ == "__main__":
    main()
