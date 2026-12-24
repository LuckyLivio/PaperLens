"""Serial real-workbench paired replay; development prompts only during generation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run_arm(arm):
    from eval26.dev_evidence import choose
    from eval26.devset import base_files
    from eval26.native import evaluate
    from paperlens.ranking.cross_encoder import REVISION, QwenReranker

    directory = (ROOT / '.local/agent30/paperrank-qasper-0.6b-merged' if arm == 'lora'
                 else ROOT / '.local/cache/models' / ('Qwen3-Reranker-0.6B-' + REVISION))
    os.environ['PAPERLENS_RERANKER_DIR'] = str(directory)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    fingerprint = QwenReranker(directory).fingerprint()
    prompts = {q['id']: q for suite in ('pilot', 'numeric') for q in choose(suite)}
    evaluate('26-AB30-' + arm.upper(), '2.6', list(prompts.values()), base_files(),
             namespace='dev-ab30-' + arm, role='development',
             resume=(ROOT / '.local/agent26' / ('26-AB30-' + arm.upper() + '.json')).exists(),
             options={'accuracy_profile': 'accuracy-30a'},
             seal={'reranker': fingerprint, 'design': 'same-code-same-prompts-reranker-only-v1'})


def report():
    from eval26.dev_evidence import choose
    from eval26.development_scores import score_engine, grade, aggregate
    from eval26.ledger import OUT, read

    engine = score_engine()
    results = {}
    for arm in ('base', 'lora'):
        tag = '26-AB30-' + arm.upper()
        rows = read(OUT / (tag + '.jsonl.gz'))
        labels = grade(tag, engine)
        results[arm] = {'rows': rows, 'labels': labels}
    summaries = {}
    for suite in ('mini', 'pilot', 'numeric'):
        ids = {q['id'] for q in choose(suite)}
        arms = {a: [x for x in r['labels'] if x['id'] in ids] for a, r in results.items()}
        a = {x['id']: x for x in arms['base']}
        b = {x['id']: x for x in arms['lora']}
        summaries[suite] = {k: aggregate(v) for k, v in arms.items()}
        summaries[suite]['paired'] = {
            'wins': [i for i in a if not a[i]['complete'] and b[i]['complete']],
            'losses': [i for i in a if a[i]['complete'] and not b[i]['complete']],
            'ties': [i for i in a if a[i]['complete'] == b[i]['complete']],
        }
    dest = ROOT / 'eval30/workbench-ab-summary.json'
    with dest.open('x', encoding='utf8') as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=['base', 'lora'])
    args = p.parse_args()
    if args.arm:
        run_arm(args.arm)
    else:
        for arm in ('base', 'lora'):
            archive = ROOT / 'artifacts/agent26' / ('26-AB30-' + arm.upper() + '.jsonl.gz')
            if not archive.exists():
                subprocess.run([sys.executable, '-u', '-m', 'scripts.eval_rank30_workbench', '--arm', arm], cwd=ROOT, check=True)
        report()
