"""Verify sealed Phase 11 output, export per-question audit rows and grade blinded readings."""
from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
import json
import shutil
import numpy as np
from math import isclose
from pathlib import Path
from statistics import mean

from scripts.evidence_audit_v5 import token
from scripts.evidence_benchmark import ROOT,OUT,V4,METHODS,METRICS,fingerprint,load_json,save


def records(split):
    for path in sorted((OUT/'records'/split).glob('*.queries.json.gz')):
        with gzip.open(path,'rt',encoding='utf8') as f:
            yield from json.load(f)


def export():
    selection=load_json(OUT/'selection.json')
    assert selection['frozen_files']==fingerprint()
    stats={}
    expected={'depth':5,'historical':39,'new':9}
    old={}
    for path in (V4/'external_records').glob('*.json'):
        for r in load_json(path)['cases']:
            old[r['qid']]=r
    outpath=OUT/'per_question.csv'
    fields=['split','paper','qid','question','method','top_id','grade','covered_units',*METRICS,'first_rank','returned_count','returned_tokens']
    with outpath.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        for split,number in expected.items():
            cases=list(records(split))
            assert len(cases)==len({q['qid'] for q in cases})==number
            to_old=Counter()
            regressed=[]
            improved=[]
            rank_order_match=0
            asked_match=0
            for q in cases:
                methods=q['methods']
                delta=methods['assembly_hybrid']['mrr_at_30']-methods['old_hybrid']['mrr_at_30']
                key='higher' if delta>1e-12 else 'lower' if delta< -1e-12 else 'tied'
                to_old.update([key])
                if key!='tied':
                    (improved if key=='higher' else regressed).append(q['qid'])
                if split=='historical':
                    previous=old[q['qid']]
                    assert previous['question']==q['question']
                    asked_match+=int(isclose(previous['methods']['ce_uniform']['mrr_at_30'],methods['old_hybrid']['mrr_at_30']))
                    rank_order_match+=int(previous['ranks']['ce_uniform']==[r['id'] for r in q['rankings']['old_hybrid']])
                for name,measure in methods.items():
                    ranked=q['rankings'][name]
                    assert len(ranked)<=30 and len({r['id'] for r in ranked})==len(ranked)
                    eligible=[r for r in ranked if r['within_display_budget']]
                    assert sum(r['tokens'] for r in eligible)==measure['returned_tokens']<=3072
                    assert int(any(r['grade']==2 for r in eligible[:3]))==measure['complete_3']
                    t=ranked[0] if ranked else {'id':'','grade':0,'covered_units':[]}
                    writer.writerow({'split':split,'paper':q['paper_id'],'qid':q['qid'],'question':q['question'],
                        'method':name,'top_id':t['id'],'grade':t['grade'],'covered_units':','.join(map(str,t['covered_units'])),
                        **{k:measure[k] for k in fields if k in measure}})
            stats[split]={'questions':number,'hybrid_mrr_improved':improved,'hybrid_mrr_regressed':regressed,'paired_mrr_counts':dict(to_old)}
            if split=='historical':
                assert asked_match==39
                stats[split].update(phase10_old_query_mrr_exact_match=asked_match,phase10_top30_order_exact_match=rank_order_match)
    save(OUT/'metric_audit.json',stats)

def blind():
    path=OUT/'blind_review.json'
    audit=load_json(path)
    labels={x['key']:set(x['covered']) for x in audit['items']}
    packet=load_json(OUT/'blind_top3.json')['rows']
    assert len(labels)==len(packet)==len(audit['items']) and labels.keys()=={r['key'] for r in packet}
    rubric=load_json(ROOT/'benchmarks/v5/answer_rubric.json')['questions']
    rows=[]
    for path in sorted((OUT/'records/new').glob('*.queries.json.gz')):
        maps={k:{r['paragraph_id']:r for r in papers} for k,papers in
            json.load(gzip.open(path.with_name(path.name.replace('.queries.','.units.')),'rt',encoding='utf8')).items()}
        for q in json.load(gzip.open(path,'rt',encoding='utf8')):
            all_points=set(range(len(rubric[q['qid']])))
            case={'paper_id':q['paper_id'],'qid':q['qid'],'methods':{}}
            for method,rank in q['rankings'].items():
                row=maps['base' if method=='old_hybrid' else 'assembly']
                keys=[token(q['qid']+'|'+row[r['id']]['text']) for r in rank[:3] if r['within_display_budget']]
                covers=[labels[k] for k in keys] or [set()]
                assert all(c<=all_points for c in covers)
                case['methods'][method]={'complete_1':int(covers[0]==all_points),'complete_3':int(any(c==all_points for c in covers)),
                    'point_coverage_1':len(covers[0])/len(all_points),'point_coverage_3':len(set().union(*covers))/len(all_points),
                    'keys':keys,'grades':[2 if c==all_points else int(bool(c)) for c in covers]}
            rows.append(case)
    measures=('complete_1','complete_3','point_coverage_1','point_coverage_3')
    summary={m:{k:mean(q['methods'][m][k] for q in rows) for k in measures} for m in METHODS}
    papers=sorted({r['paper_id'] for r in rows})
    indices=np.random.default_rng(1107).integers(len(papers),size=(10000,len(papers)))
    paired=[]
    for k in measures:
        counts=np.array([sum(q['paper_id']==p for q in rows) for p in papers])
        deltas=np.array([sum(q['methods']['assembly_hybrid'][k]-q['methods']['old_hybrid'][k] for q in rows if q['paper_id']==p) for p in papers])
        values=deltas[indices].sum(axis=1)/counts[indices].sum(axis=1)
        paired.append({'metric':k,'delta':float(deltas.sum()/len(rows)),'ci95':np.quantile(values,[.025,.975]).tolist()})
    save(OUT/'blind_summary.json',{'questions':len(rows),'texts_reviewed':len(labels),'methods':summary,'paired_cluster_bootstrap':paired,'cases':rows})
    print(json.dumps(summary))

def replay(destination):
    from scripts import evidence_benchmark
    if destination is None:
        raise ValueError('Use --out to name a new, empty output directory')
    destination.mkdir(parents=True,exist_ok=False)
    for name in ('new_manifest.json','new_parse_index.json','depth_labels.json'):
        shutil.copyfile(OUT/name,destination/name)
    evidence_benchmark.OUT=destination
    evidence_benchmark.run(['dev','depth','historical','new'])
    for cohort in ('dev','depth','historical','new'):
        copies=destination/'records'/cohort
        for path in sorted(copies.glob('*.queries.json.gz')):
            original=json.load(gzip.open(OUT/'records'/cohort/path.name,'rt',encoding='utf8'))
            reproduced=json.load(gzip.open(path,'rt',encoding='utf8'))
            for old,new in zip(original,reproduced,strict=True):
                assert old['qid']==new['qid']
                assert all([r['id'] for r in old['rankings'][m]]==[r['id'] for r in new['rankings'][m]] for m in old['rankings'])
        print('Verified rank order:',cohort)

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('export','blind','replay'))
    cli.add_argument('--out',type=Path)
    opt=cli.parse_args()
    if opt.action=='replay':
        replay(opt.out)
    else:
        (export if opt.action=='export' else blind)()
