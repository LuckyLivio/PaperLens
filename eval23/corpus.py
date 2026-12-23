"""Only the evaluator, never the graph, has access to reference answers."""

import importlib.util
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from eval22.sealed import build_pool, records

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
OUT = ROOT / "artifacts/agent23"
LOCAL = ROOT / ".local/agent23"
for folder in (OUT, LOCAL):
    folder.mkdir(exist_ok=True, parents=True)


@contextmanager
def benchmark(split="dev"):
    data = BASE / split
    source = data / "papers.jsonl"
    with TemporaryDirectory(dir=LOCAL) as temp:
        root = Path(temp)
        shutil.copyfile(source, root / "dev_papers.jsonl")
        shutil.copyfile(ROOT / "general_eval/metrics.py", root / "metrics.py")
        spec = importlib.util.spec_from_file_location("isolated_metrics", root / "metrics.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        def scorer(q, ev, claims):
            return mod.score(q | dict(id="dev-" + q["id"]), ev, claims)

        yield records(data / "questions.jsonl"), *build_pool(source), scorer


def pointers(ledger):
    return [dict(text=a["premise"], evidence_ids=[a["evidence_id"]], status="supported") for a in ledger]
