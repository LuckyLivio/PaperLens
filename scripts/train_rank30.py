"""Resumable QASPER-train LoRA fit for the locally pinned Qwen3 reranker."""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from paperlens.ranking.cross_encoder import ANSWER_INSTRUCTION, PAIR_FORMAT, PREFIX, SUFFIX
REV="e61197ed45024b0ed8a2d74b80b4d909f1255473"
MODEL=ROOT/'.local/cache/models'/f'Qwen3-Reranker-0.6B-{REV}'
TRAIN=ROOT/'artifacts/v2/train/index.json'; VAL=ROOT/'artifacts/v2/validation/index.json'
OUT=ROOT/'.local/agent30/rank-qasper-lora'

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def examples(path, seed, limit=0):
 data=json.loads(path.read_text('utf8')); rng=random.Random(seed); out=[]
 for paper in data['papers']:
  paras=paper['paragraphs']; by={p['id']:p['text'] for p in paras}
  for q in paper['queries']:
   pos=[by[x] for x in q.get('gold',[]) if x in by]
   if not pos: continue
   # Same-paper hard negative: maximize lexical overlap with query, excluding all gold.
   terms=set(q['text'].lower().split()); gold=set(q['gold'])
   pool=[p for p in paras if p['id'] not in gold]
   if not pool: continue
   def overlap(p):
    words=set(p['text'].lower().split()); return len(terms&words)/max(1,len(terms))
   hard=max(pool,key=overlap); negs=[hard['text']]
   rest=[p for p in pool if p is not hard]
   if rest: negs.append(rng.choice(rest)['text'])
   for p in pos: out.append((q['text'],p,rng.choice(negs),q['id'],paper['paper_id']))
 if limit: out=out[:limit]
 rng.shuffle(out); return out

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=1); ap.add_argument('--max-length',type=int,default=512); ap.add_argument('--accumulation',type=int,default=8); ap.add_argument('--resume',action='store_true'); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--output',type=Path,default=OUT); a=ap.parse_args()
 outdir=a.output if a.output.is_absolute() else ROOT/a.output
 if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(): raise RuntimeError('CUDA BF16 is required')
 if not (MODEL/'model.safetensors').is_file(): raise FileNotFoundError(MODEL)
 train=examples(TRAIN,30,a.limit); val=examples(VAL,31,256)
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,padding_side='left'); tok.pad_token=tok.pad_token or tok.eos_token
 pre=tok(PREFIX,add_special_tokens=False)['input_ids']; suf=tok(SUFFIX,add_special_tokens=False)['input_ids']; yes,no=(tok.convert_tokens_to_ids(x) for x in ('yes','no'))
 if tok.encode('yes',add_special_tokens=False)!=[yes] or tok.encode('no',add_special_tokens=False)!=[no]: raise RuntimeError('yes/no labels not single-token')
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda(); model.config.use_cache=False
 if a.resume and (outdir/'adapter_config.json').exists(): model=PeftModel.from_pretrained(model,outdir,is_trainable=True)
 else: model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
 model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.train()
 opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4)
 state=outdir/'resume.pt'; step=0
 if a.resume and state.exists():
  d=torch.load(state,map_location='cuda',weights_only=False); opt.load_state_dict(d['optimizer']); step=d['step']
 def batch_text(q,docs):
  ids=[]
  for doc in docs:
   body=tok(PAIR_FORMAT.format(instruction=ANSWER_INSTRUCTION,query=q,document=doc),add_special_tokens=False,truncation=True,max_length=a.max_length-len(pre)-len(suf))['input_ids']; ids.append({'input_ids':pre+body+suf})
  return tok.pad(ids,padding=True,return_tensors='pt').to('cuda')
 def margin(q,docs):
  logits=model(**batch_text(q,docs)).logits[:,-1,:][:,[yes,no]].float(); return logits[:,0]-logits[:,1]
 outdir.mkdir(parents=True,exist_ok=True); log=(outdir/'train.jsonl').open('a',encoding='utf8'); started=time.time(); torch.cuda.reset_peak_memory_stats(); opt.zero_grad(set_to_none=True); accum=0; losses=[]
 for epoch in range(a.epochs):
  for q,pos,neg,qid,pid in train:
   m=margin(q,[pos,neg]); loss=F.softplus(-(m[0]-m[1]))/a.accumulation; loss.backward(); accum+=1; losses.append(float(loss.detach()*a.accumulation))
   if accum<a.accumulation: continue
   torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.0); opt.step(); opt.zero_grad(set_to_none=True); accum=0; step+=1
   if step%25==0 or step==1:
    rec={'event':'step','step':step,'epoch':epoch,'loss_mean_25':sum(losses[-25:])/len(losses[-25:]),'gpu_allocated':torch.cuda.memory_allocated(),'gpu_reserved':torch.cuda.memory_reserved(),'seconds':time.time()-started}; log.write(json.dumps(rec)+'\n'); log.flush(); print(json.dumps(rec),flush=True)
   if step%50==0:
    model.save_pretrained(outdir); torch.save({'step':step,'optimizer':opt.state_dict()},state)
  if accum:
   torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.0); opt.step(); opt.zero_grad(set_to_none=True); accum=0; step+=1
 model.eval(); ranks=[]
 with torch.no_grad():
  for q,pos,neg,qid,pid in val:
   m=margin(q,[pos,neg]); ranks.append(1 if m[0]>=m[1] else 2)
 metrics={'event':'complete','model':'Qwen3-Reranker-0.6B','revision':REV,'train_index_sha256':digest(TRAIN),'validation_index_sha256':digest(VAL),'train_pairs':len(train),'validation_pairs':len(val),'epochs':a.epochs,'steps':step,'val_pair_accuracy':sum(r==1 for r in ranks)/max(1,len(ranks)),'val_mrr':sum(1/r for r in ranks)/max(1,len(ranks)),'max_length':a.max_length,'accumulation':a.accumulation,'cuda_peak_allocated':torch.cuda.max_memory_allocated(),'cuda_peak_reserved':torch.cuda.max_memory_reserved(),'elapsed_seconds':time.time()-started}
 model.save_pretrained(outdir); torch.save({'step':step,'optimizer':opt.state_dict()},state); log.write(json.dumps(metrics)+'\n'); log.close(); (outdir/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8'); print(json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__': main()
