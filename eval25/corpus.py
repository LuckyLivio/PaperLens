"""Only public question text crosses the inference boundary."""

import gzip
import importlib.util
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from eval22.sealed import build_pool

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT = ROOT / "artifacts/agent25"
LOCAL = ROOT / ".local/agent25"
for folder in (OUT, LOCAL):
    folder.mkdir(exist_ok=True, parents=True)


def rows(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as f:
        return [json.loads(x) for x in f]


def inference(split):
    data = BASE / split
    return [dict(id=q["id"], topic=q["topic"]) for q in rows(data / "questions.jsonl")], *build_pool(
        data / "papers.jsonl"
    )


@contextmanager
def benchmark(split):
    data = BASE / split
    with TemporaryDirectory(dir=LOCAL) as folder:
        tmp = Path(folder)
        shutil.copyfile(data / "papers.jsonl", tmp / "dev_papers.jsonl")
        shutil.copyfile(ROOT / "general_eval/metrics.py", tmp / "metrics.py")
        spec = importlib.util.spec_from_file_location("isolated_metrics", tmp / "metrics.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def score(q, ev, items):
            return mod.score(q | dict(id="dev-" + q["id"]), ev, items)

        yield rows(data / "questions.jsonl"), score
