"""Reproduce development interventions or writer comparisons outside the archived directories."""

import argparse
import shutil

from research.fact_model import SMALL, active

from . import oracle, pilot
from .corpus import OUT, benchmark
from .replay import destination


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("step", choices=("oracle", "scan", "writer"))
    a = p.parse_args()
    folder = destination(a.name)
    folder.mkdir(exist_ok=True, parents=True)
    if a.step != "writer" and active() != SMALL:
        raise ValueError("Use the original small model for this step")
    if a.step == "oracle":
        oracle.OUT = folder
        oracle.main()
        return
    pilot.OUT = folder
    with benchmark() as (qs, papers, pool, score):
        for name in ["dev22.jsonl"] + (["select2.jsonl"] if a.step == "writer" else []):
            src, target = OUT / name, folder / name
            if target.exists() and target.read_bytes() != src.read_bytes():
                raise ValueError("Use a separate replica name to replay the archived fixed inputs.")
            if not target.exists():
                shutil.copyfile(src, target)
        if a.step == "scan":
            pilot.compare(qs, papers, score, "scan3", pool)
        else:
            pilot.size(qs, papers, score, "small2" if active() == SMALL else "large2", "select2")


if __name__ == "__main__":
    main()
