"""Read saved development checkpoints after generation; never changes model inputs."""
from __future__ import annotations

import argparse
import json

from eval26.ledger import ROOT, OUT, read


def audit_arm(arm):
    from eval26.native import configure, session
    from eval26.development_scores import score_engine
    from langgraph.checkpoint.postgres import PostgresSaver

    home = configure('dev-ab30-' + arm, '2.6')
    from research import desk26

    engine = score_engine()
    rows = read(OUT / ('26-AB30-' + arm.upper() + '.jsonl.gz'))
    output = []
    with session(home) as (_, store), PostgresSaver.from_conn_string(store.url) as saver:
        graph = desk26.workflow(saver)
        for row in rows:
            cfg = {'configurable': {'thread_id': row['project'] + ':' + row['run_id']}}
            history = list(graph.get_state_history(cfg))
            final = graph.get_state(cfg).values
            writing = next((s.values for s in history if s.next == ('verification',)), None)
            evidence = final.get('evidence', [])
            trace = row.get('audit', {})
            rank = trace.get('rank', {})
            links = engine.targets(row['id'], evidence, row['mapping'])
            def hits(ids):
                if ids is None or any(i not in links for i in ids):
                    return None
                return sorted({j for i in ids for j in links[i]})
            draft_score = None
            if writing is not None:
                # Score the actual pre-verification checkpoint, including calculated facts.
                draft = [dict(i, status='supported') if i.get('origin') != 'gap' else i
                         for i in writing['insights']]
                draft_score = engine.score(row | {'insights': draft, 'evidence': writing['evidence']})
            final_score = engine.score(row)
            facts = len(engine.questions[row['id']]['refs'])
            shortlist_hits = hits(rank.get('selected'))
            context_hits = hits(trace.get('context'))
            output.append({
                'id': row['id'], 'facts': facts, 'error': row.get('error'),
                'shortlist_hits': shortlist_hits, 'context_hits': context_hits,
                'draft': draft_score, 'final': final_score,
                'seconds': row['seconds'], 'peak_device_MiB': row['device_MiB'],
                'resumed_project': row.get('resumed_project', False),
                'wall_s': row.get('wall_s'),
                'timing_note': 'Resumed project: wall time unavailable; GPU peak covers only resumed segment.' if row.get('resumed_project') else None,
                'cross_inputs_sha256': rank.get('versions', {}).get('cross_inputs_sha256'),
                'cross_fingerprint': rank.get('versions', {}).get('cross_fingerprint'),
                'queries': rank.get('queries'), 'pool': rank.get('pool'),
                'settings': row['settings'],
                'missing_before_generation': sorted(set(range(facts)) - set(context_hits or [])) if context_hits is not None else None,
                'draft_hits_removed_by_verifier': sorted(set(draft_score['hits']) - set(final_score['hits'])) if draft_score else None,
                'citation_support_rate': None,
                'citation_note': 'Automatic scorer checks required facts and citation resolution, not independent semantic support of every claim.'
            })
    path = ROOT / 'eval30' / ('workbench-ab-' + arm + '-audit.json')
    with path.open('x', encoding='utf8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(arm, 'audited', len(output), flush=True)


def compare():
    rows = {a: json.loads((ROOT / 'eval30' / ('workbench-ab-' + a + '-audit.json')).read_text('utf8')) for a in ('base', 'lora')}
    left = {r['id']: r for r in rows['base']}
    right = {r['id']: r for r in rows['lora']}
    assert left.keys() == right.keys()
    checks = []
    for qid, a in left.items():
        b = right[qid]
        checks.append({'id': qid,
                       'same_cross_inputs': bool(a['cross_inputs_sha256']) and a['cross_inputs_sha256'] == b['cross_inputs_sha256'],
                       'same_queries': a['queries'] == b['queries'],
                       'same_pool': a['pool'] == b['pool'],
                       'same_profile': a['settings']['profile26'] == b['settings']['profile26'],
                       'different_weights': bool(a['cross_fingerprint'] and b['cross_fingerprint']) and a['cross_fingerprint']['files_sha256']['model.safetensors'] != b['cross_fingerprint']['files_sha256']['model.safetensors']})
    result = {'all_controlled': all(all(v for k, v in r.items() if k != 'id') for r in checks), 'rows': checks}
    with (ROOT / 'eval30/workbench-ab-controls.json').open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['base', 'lora'])
    args = parser.parse_args()
    if args.arm:
        audit_arm(args.arm)
    else:
        compare()
