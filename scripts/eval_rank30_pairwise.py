"""Compare pinned Qwen base and trained LoRA on identical QASPER val pairs."""
from pathlib import Path
import sys, json, random
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer
from paperlens.ranking.cross_encoder import ANSWER_INSTRUCTION,PAIR_FORMAT,PREFIX,SUFFIX
from scripts.train_rank30 import examples,MODEL,VAL
OUT=ROOT/'.local/agent30/rank-qasper-full'
def main():
 data=examples(VAL,31,256); tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,padding_side='left');tok.pad_token=tok.pad_token or tok.eos_token
 pre=tok(PREFIX,add_special_tokens=False)['input_ids'];suf=tok(SUFFIX,add_special_tokens=False)['input_ids'];yes,no=(tok.convert_tokens_to_ids(x) for x in ('yes','no'))
 def batch(q,docs):
  rows=[]
  for doc in docs:
   ids=tok(PAIR_FORMAT.format(instruction=ANSWER_INSTRUCTION,query=q,document=doc),add_special_tokens=False,truncation=True,max_length=512-len(pre)-len(suf))['input_ids'];rows.append({'input_ids':pre+ids+suf})
  return tok.pad(rows,padding=True,return_tensors='pt').to('cuda')
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
 def acc(m):
  correct=0
  with torch.no_grad():
   for q,p,n,*_ in data:
    x=batch(q,[p,n]); l=m(**x).logits[:,-1,:][:,[yes,no]].float();correct+=int((l[0,0]-l[0,1]) >= (l[1,0]-l[1,1]))
  return correct/len(data)
 base=acc(model); tuned=PeftModel.from_pretrained(model,str(OUT)).eval();after=acc(tuned)
 r={'pairs':len(data),'base_accuracy':base,'lora_accuracy':after,'delta':after-base,'base_model_revision':'e61197ed45024b0ed8a2d74b80b4d909f1255473'}
 (OUT/'base-paired-comparison.json').write_text(json.dumps(r,indent=2),encoding='utf8');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
