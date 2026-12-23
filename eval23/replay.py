"""Re-execute the sealed protocol in a separate local directory without replacing primary results."""

import argparse
import re

from . import sealed
from .corpus import LOCAL


def destination(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", name):
        raise ValueError("Supply a short local run name, not a filesystem path.")
    folder = (LOCAL / "replicas" / name).resolve()
    if not folder.is_relative_to(LOCAL.resolve()):
        raise ValueError("Invalid output directory")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("track", choices=("heldout", "reg73", "reg60"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    folder = destination(args.name)
    folder.mkdir(parents=True, exist_ok=True)
    # The input seal remains the checked-in one. Only local destinations change.
    sealed.OUT = sealed.LOCAL = folder
    sealed.run(args.track, args.resume)
    print(folder / (args.track + ".jsonl.gz"))


if __name__ == "__main__":
    main()
