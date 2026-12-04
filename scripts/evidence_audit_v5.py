"""Produce source-anchored, deterministic join samples and blinded answer review packets."""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path

import pymupdf

from scripts.evidence_benchmark import OUT,ROOT, cases, load_json, token_counter, Ranker, reconstruct_document, assemble_document, save


def token(s):
    return sha256(s.encode()).hexdigest()[:16]


def extract(doc,region):
    pg=doc[region['page_index']]
    box=region.get('bbox')
    if not box:
        return ''
    words=[]
    for *coords,txt,_b,_l,_n in pg.get_text('words'):
        r=pymupdf.Rect(*coords)*pg.rotation_matrix
        x=(r.x0+r.x1)/2/pg.rect.width
        y=(r.y0+r.y1)/2/pg.rect.height
        if box[0]<=x<=box[2] and box[1]<=y<=box[3]:
            words.append(txt)
    return ' '.join(words)

def joins():
    all_links={}
    papers={p['paper_id']:p for p in load_json(OUT/'new_manifest.json')['splits']['holdout']}
    count=token_counter(Ranker(ROOT/'artifacts/model'))
    for pid,doc,_,ar in cases('new'):
        base=reconstruct_document(doc,count_tokens=count)['paragraphs']
        rows=assemble_document(doc,base,raw_archives=ar,count_tokens=count)
        with pymupdf.open(papers[pid]['pdf_path']) as pdf:
            for row in rows:
                if row.get('assembly_role') not in {'list','list_context','formula_context'}:
                    continue
                for a,b in zip(row['original_parts'],row['original_parts'][1:]):
                    ar,br=a['source'],b['source']
                    if not ar or not br or ar.get('block_id')==br.get('block_id'):
                        continue
                    uid=token('/'.join([pid,ar['block_id'],br['block_id']]))
                    if uid not in all_links:
                        all_links[uid]={'id':uid,'paper_id':pid,'rule':row['assembly_role'],'section':row['section_path'],
                            'a':{**ar,'role':a['role'],'mineru':a['text'],'pdf':extract(pdf,ar)},
                            'b':{**br,'role':b['role'],'mineru':b['text'],'pdf':extract(pdf,br)}}
    selected=sorted(all_links)[:20]
    save(OUT/'join_sample.json',{'population':len(all_links),'sampling':'first 20 SHA-256 ordered adjacent distinct source regions in eligible list/list_context/formula_context units of the 3 new PDFs; native list child relations included','sample':[all_links[k] for k in selected]})
    print(len(all_links),len(selected))

def blind():
    registry={}
    rubric=load_json(ROOT/'benchmarks/v5/answer_rubric.json')
    for path in (OUT/'records/new').glob('*.queries.json.gz'):
        rows=json.load(gzip.open(path.with_name(path.name.replace('.queries.','.units.')),'rt',encoding='utf8'))
        maps={k:{r['paragraph_id']:r for r in v} for k,v in rows.items()}
        for q in json.load(gzip.open(path,'rt',encoding='utf8')):
            options={}
            for method,ranked in q['rankings'].items():
                for r in ranked[:3]:
                    if not r['within_display_budget']:
                        continue
                    unit=maps['base' if method=='old_hybrid' else 'assembly'][r['id']]
                    uid=token(q['qid']+'|'+unit['text'])
                    options[uid]={'key':uid,'paper_id':q['paper_id'],'qid':q['qid'],'question':q['question'],'text':unit['text'],'section':unit['section_path'],'sources':unit['sources']}
            registry.update(options)
    save(OUT/'blind_top3.json',{'scope':'Shuffled by text hash; no model, score or rank shown. Points in benchmarks/v5/answer_rubric.json. Store reviewed zero-based point indices per key (empty list if unsupported).','rows':[registry[k] for k in sorted(registry)]})
    print(len(registry))
if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('joins','blind'))
    opt=cli.parse_args()
    (joins if opt.stage=='joins' else blind)()
