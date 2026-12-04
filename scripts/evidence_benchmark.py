"""Offline Phase 11 development selection, then one pass over frozen evaluation cohorts."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from paperlens.pdf_domain.assembly import assemble_document
from paperlens.pdf_domain.context_ranking import rank_context_hybrid
from paperlens.pdf_domain.matching import EvidencePanel, TOKEN_BUDGET
from paperlens.pdf_domain.ranking import local_encoder, token_counter
from paperlens.pdf_domain.reconstruct import reconstruct_document
from paperlens.rank_v2.runtime import ExperimentalRanker
from paperlens.ranking.cross_encoder import QwenReranker
from paperlens.ranking.features import Paragraph
from paperlens.ranking.hybrid import HYBRID, CONTROL, search_hybrid
from paperlens.ranking.qasper import file_digest,load_json
from paperlens.ranking.runtime import Ranker
from scripts.depth_points_v5 import DEPTH
from scripts.hybrid_benchmark import inputs, OUT as V4, ROOT, utc, save
from scripts.pdf_dataset_v5 import OUT

METHODS = ('old_hybrid','assembly_hybrid','assembly_bm25','assembly_open')
METRICS = ('complete_1','complete_3','point_coverage_1','point_coverage_3','located_all_1',
           'mrr_at_30','complete_mrr_at_30','top1_tokens','mean_returned_evidence_tokens','query_ms')

def gz(path,value):
    with gzip.open(path,'wt',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def cases(split):
    if split=='depth':
        directory=next((ROOT/'.local/library/parsed').glob(DEPTH+'-*'))
        yield DEPTH,load_json(directory/'document.json'),load_json(OUT/'depth_labels.json')['questions'],[directory/'raw.zip']
        return
    if split=='new':
        manifest=OUT/'new_manifest.json'
        idx=load_json(OUT/'new_parse_index.json')
        if idx['manifest_sha256']!=file_digest(manifest):
            raise ValueError('New manifest changed')
        for paper in load_json(manifest)['splits']['holdout']:
            doc_index=idx['documents'][paper['paper_id']]
            if file_digest(Path(paper['pdf_path']))!=paper['pdf_sha256']:
                raise ValueError('PDF changed')
            if doc_index['document_path']:
                path=Path(doc_index['document_path'])
                if file_digest(path)!=doc_index['document_sha256']:
                    raise ValueError('Parse changed')
                doc=load_json(path)
            else:
                doc={'paragraphs':[],'pages':[],'blocks':[],'parser':{}}
            yield paper['paper_id'],doc,paper['questions'],doc['parser'].get('chunk_archives',[])
        return
    all_papers=sorted(inputs(V4, 'dev' if split=='dev' else 'external'),key=lambda x:x[0])
    remaining=6
    for pid,doc,qs in all_papers:
        if split=='dev':
            qs=qs[:remaining]
            remaining-=len(qs)
        if qs:
            yield pid,doc,qs,doc['parser']['chunk_archives']

def score(questions,rows,order,cost_by_id):
    groups=[p['aliases'] for p in questions['answer_points']] if 'answer_points' in questions else [[g] for g in questions['evidence']]
    golds=[a for group in groups for a in group]
    panel=EvidencePanel(golds,rows)
    offsets=np.cumsum([0]+[len(g) for g in groups]).tolist()
    idx={p['paragraph_id']:i for i,p in enumerate(rows)}
    costs=[cost_by_id[r['paragraph_id']] for r in rows]
    ordered=[idx[r['paragraph_id']] for r in order]
    legacy,used=panel.rank(ordered,costs)
    union=set()
    out=[]
    final=set(used)
    for rank,(r,i) in enumerate(zip(order,ordered,strict=True),1):
        ms=panel.matches[i]
        box=panel.box_matches[i]
        def accurate(matches):
            return [g for g in range(len(groups)) if any(len(matches.get(a,()))>=panel.thresholds[a] for a in range(offsets[g],offsets[g+1]))]
        points=accurate(ms)
        located=accurate(box)
        grade=2 if len(points)==len(groups) else int(bool(points))
        out.append({'rank':rank,'id':r['paragraph_id'],'score':r['score'],'retrieval':r.get('retrieval'),
                    'grade':grade,'covered_units':points,'located_units':located,'within_display_budget':i in final,'tokens':costs[i]})
    eligible=[r for r in out if r['within_display_budget']]
    head=eligible[0] if eligible else {'covered_units':[],'located_units':[],'grade':0,'tokens':0}
    for r in eligible[:3]:
        union.update(r['covered_units'])
    first=next((r['rank'] for r in eligible if r['grade']==2),None)
    return ({'complete_1':int(head['grade']==2),'complete_3':int(any(r['grade']==2 for r in eligible[:3])),
             'point_coverage_1':len(head['covered_units'])/len(groups),'point_coverage_3':len(union)/len(groups),
             'located_all_1':int(len(head['located_units'])==len(groups)),'top1_tokens':head['tokens'],
             'mean_returned_evidence_tokens':legacy['returned_tokens']/max(1,len(used)),
             'complete_mrr_at_30':1/first if first else 0,**legacy},out)

def summary(cases,methods):
    return {m:{**{k:float(np.mean([q['methods'][m][k] for q in cases])) for k in METRICS},
               'p50_ms':float(np.percentile([q['methods'][m]['query_ms'] for q in cases],50)),
               'p95_ms':float(np.percentile([q['methods'][m]['query_ms'] for q in cases],95))}
            for m in methods}

def paired(cases):
    grouped=defaultdict(list)
    for q in cases:
        grouped[q['paper_id']].append(q)
    if len(grouped)<2:
        return []
    rng=np.random.default_rng(1107)
    papers=list(grouped.values())
    selections=rng.integers(len(papers),size=(10000,len(papers)))
    lengths=np.array([len(x) for x in papers])
    out=[]
    for a,b in [('assembly_hybrid','old_hybrid'),('assembly_hybrid','assembly_open')]:
        for key in ['mrr_at_30','complete_1','complete_3','point_coverage_1']:
            deltas=np.array([sum(q['methods'][a][key]-q['methods'][b][key] for q in x) for x in papers])
            samples=deltas[selections].sum(axis=1)/lengths[selections].sum(axis=1)
            out.append({'a':a,'b':b,'metric':key,'delta':float(deltas.sum()/len(cases)),'ci95':np.quantile(samples,[.025,.975]).tolist()})
    return out

def fingerprint():
    paths=['benchmarks/v5/protocol.md','artifacts/v5/new_manifest.json','artifacts/v5/depth_labels.json',
           'benchmarks/v5/answer_rubric.json','artifacts/v4/external_manifest.json','artifacts/v4/selection.json','scripts/evidence_benchmark.py',
           'paperlens/pdf_domain/assembly.py','paperlens/pdf_domain/context_ranking.py','paperlens/pdf_domain/matching.py',
           'paperlens/pdf_domain/reconstruct.py','paperlens/ranking/hybrid.py','paperlens/ranking/cross_encoder.py',
           'artifacts/v2/models/selected_random_only.pt','artifacts/v5/new_parse_index.json']
    return {p:file_digest(ROOT/p) for p in paths}

def run(splits):
    os.environ.setdefault('PAPERLENS_CACHE','E:/PaperLensCache')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    torch.set_num_threads(2)
    stable=Ranker(ROOT/'artifacts/model')
    count=token_counter(stable)
    encoder=local_encoder(stable)
    uniform=ExperimentalRanker(ROOT/'artifacts/v2/models','challenger.json')
    config=load_json(V4/'selection.json')
    scorer=QwenReranker(device='cuda',max_length=config['max_length'],batch_size=config['batch_size'])
    scorer.load()
    encoder.load()
    for split in splits:
        dev=split=='dev'
        if (OUT/(split+'_summary.json')).is_file():
            raise FileExistsError('Frozen evaluation exists for '+split)
        current=fingerprint()
        selection=None if dev else load_json(OUT/'selection.json')
        if selection and selection['frozen_files']!=current:
            raise ValueError('Scoring/configuration differs from dev freeze')
        methods=('before_recall','before_rerank') if dev else METHODS
        results=[]
        counts=[]
        for pid,doc,questions,archives in cases(split):
            t=perf_counter()
            base=reconstruct_document(doc,count_tokens=count)['paragraphs'] if doc.get('paragraphs') else []
            units=assemble_document(doc,base,raw_archives=archives,count_tokens=count)
            if any(count(u['text'])>512 for u in units):
                raise ValueError('Evidence exceeds encoding budget')
            index_ms=(perf_counter()-t)*1000
            def make_paragraphs(rows):
                return [Paragraph(r['paragraph_id'],r['text'],tuple(r['section_path']),r['section_id']) for r in rows]
            base_p=make_paragraphs(base)
            unit_p=make_paragraphs(units)
            for pars in (base_p,unit_p):
                encoder.encode([p.text for p in pars])
                encoder.encode([p.heading for p in pars if p.heading])
            times={r['paragraph_id']:count(r['text']) for r in base}
            utimes={r['paragraph_id']:count(r['text']) for r in units}
            docdir=OUT/'records'/split
            docdir.mkdir(parents=True,exist_ok=True)
            registry={}
            for name,rows in [('base',base),('assembly',units)]:
                registry[name]=[{k:r[k] for k in ('paragraph_id','text','section_path','sources','assembly_role','assembly_rules','original_parts','assembly_group_id','assembly_part_index','assembly_part_count') if k in r} for r in rows]
            gz(docdir/(pid+'.units.json.gz'),registry)
            counts.append({'paper_id':pid,'base':len(base),'assembly':len(units),'index_ms':index_ms,'questions':len(questions)})
            local=[]
            for q in questions:
                record={'paper_id':pid,'qid':q['id'],'question':q['text'],'methods':{},'rankings':{}}
                encoder.encode([q['text']],query=True)
                for method in methods:
                    started=perf_counter()
                    if method=='old_hybrid':
                        result=search_hybrid(stable,uniform,scorer,q['text'],base_p,HYBRID,budget=config['budget'],instruction=config['instruction'],limit=30)
                    elif method=='assembly_bm25':
                        result={'results':[{'paragraph_id':i,'score':s} for i,s in stable.rank(q['text'],unit_p,'bm25',30)]}
                    else:
                        result=rank_context_hybrid(q['text'],base,units,CONTROL if method=='assembly_open' else HYBRID,ranker=stable,
                            uniform=uniform,scorer=scorer,config=config,strategy=method if dev else selection['strategy'],limit=30)
                    ms=(perf_counter()-started)*1000
                    rows=base if method=='old_hybrid' else units
                    scores,ranks=score(q,rows,result['results'],times if method=='old_hybrid' else utimes)
                    record['methods'][method]=scores|{'query_ms':ms}
                    record['rankings'][method]=ranks
                local.append(record)
            gz(docdir/(pid+'.queries.json.gz'),local)
            results.extend(local)
            print(split,pid,len(base),len(units),len(local),flush=True)
        stats=summary(results,methods)
        save(OUT/(split+'_summary.json'),{'created_utc':utc(),'split':split,'papers':len(counts),'questions':len(results),
            'methods':stats,'document_counts':counts,'cluster_bootstrap':[] if dev else paired(results),
            'device':torch.cuda.get_device_name(),'peak_torch_allocated_mib':torch.cuda.max_memory_allocated()/1048576,'scorer':scorer.fingerprint()})
        if dev:
            winner=max(methods,key=lambda m:(stats[m]['mrr_at_30'],m=='before_recall'))
            save(OUT/'selection.json',{'strategy':winner,'candidate_budget':config['budget'],'token_budget':TOKEN_BUDGET,
               'retrieval_config_source_sha256':file_digest(V4/'selection.json'),'frozen_files':current,
               'selected_utc':utc(),'development_qids':[q['qid'] for q in results],'dev_mrr':{m:stats[m]['mrr_at_30'] for m in methods}})
            print('selected',winner,flush=True)
if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('split',choices=('dev','depth','historical','new'),nargs='+')
    run(cli.parse_args().split)

