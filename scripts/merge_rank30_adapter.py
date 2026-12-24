"""Merge a locally trained PEFT adapter into a separate PaperLens model directory."""
from pathlib import Path
import torch,hashlib,json
from peft import PeftModel
from transformers import AutoModelForCausalLM,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1]
rev='e61197ed45024b0ed8a2d74b80b4d909f1255473'
base=ROOT/'.local/cache/models'/f'Qwen3-Reranker-0.6B-{rev}'
adapter=ROOT/'.local/agent30/rank-qasper-full'
out=ROOT/'.local/agent30/paperrank-qasper-0.6b-merged'
model=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
model=PeftModel.from_pretrained(model,str(adapter)).merge_and_unload()
out.mkdir(parents=True,exist_ok=True)
model.save_pretrained(out,safe_serialization=True,max_shard_size='4GB')
AutoTokenizer.from_pretrained(str(base),local_files_only=True).save_pretrained(out)
files={}
for path in sorted(out.iterdir()):
 if path.is_file() and path.name!='paperrank_finetune.json':
  h=hashlib.sha256(path.read_bytes()).hexdigest();files[path.name]={'bytes':path.stat().st_size,'sha256':h}
manifest={'model_id':'PaperLens/Qwen3-Reranker-0.6B-QASPER-LoRA-v1','base_model':'Qwen/Qwen3-Reranker-0.6B','base_revision':rev,'training_pairs':3588,'validation_pairs':256,'validation_pair_accuracy':0.8671875,'files':files}
(out/'paperrank_finetune.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
print('merged_model',out,'parameters',sum(p.numel() for p in model.parameters()),'manifest_files',len(files))
