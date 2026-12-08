import json,hashlib,statistics,os
from pathlib import Path
from collections import Counter,defaultdict
from weditor.filters import keep_trace
from weditor.runner import export_sft_row
from weditor.context import TRUNCATION_THRESHOLD, orchestrator_tokenizer, trace_max_prompt_tokens
from weditor.tools import TOOL_SCHEMAS
R=Path(__file__).resolve().parent.parent

def rows(p):return [json.loads(x) for x in open(p) if x.strip()]
def write_rows(path,rs):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with open(path,'w') as f:
  for r in rs:f.write(json.dumps(r,sort_keys=True)+'\n')
def main():
 teacher=rows(R/'results/pilot_runs/mistral-large-4__teacher-train.jsonl');scripted=rows(R/'results/scripted_train.jsonl')
 kept=[];drop=Counter()
 for r in teacher:
  ok,rs=keep_trace(r)
  # Old teacher traces were made without live truncation: never cut them, drop rows over 28k at any turn.
  if ok and trace_max_prompt_tokens(r,TOOL_SCHEMAS,orchestrator_tokenizer())>TRUNCATION_THRESHOLD:ok=False;rs=rs+['prompt_over_28k']
  if ok:kept.append(r)
  for x in rs:drop[x]+=1
 byt=defaultdict(list)
 for r in scripted:
  if r.get('reward',0)>=.9 and keep_trace(r)[0]:byt[r['subtype']].append(r)
 # favor subtypes with fewest teacher keeps; cap scripted at half teacher count
 tcount=Counter(r['subtype'] for r in kept);order=sorted(byt,key=lambda k:(tcount[k],k));chosen=[];cap=len(kept)//2
 while len(chosen)<cap and order:
  progressed=False
  for st in list(order):
   if byt[st]:chosen.append(byt[st].pop(0));progressed=True
   if not byt[st]:order.remove(st)
   if len(chosen)>=cap:break
  if not progressed:break
 allrows=[]
 for src,rr in [('teacher',kept),('scripted',chosen)]:
  for tr in rr:
   row=export_sft_row(tr);row['prompt']=row.pop('messages');row.update({'task_id':tr['task_id'],'subtype':tr['subtype'],'source':src,'reward':tr['reward'],'model':tr.get('model','scripted')});allrows.append(row)
 trn=[];val=[]
 for r in allrows:(val if int(hashlib.sha256(r['task_id'].encode()).hexdigest(),16)%20==0 else trn).append(r)
 write_rows(R/'results/sft_train.jsonl',trn);write_rows(R/'results/sft_validation.jsonl',val)
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained('nvidia/Nemotron-Orchestrator-8B')
 lens=[];assistant_ok=True
 for r in allrows:
  # Match the key order of the serialized JSONL rows, because json.dumps(sort_keys=True)
  # recursively reorder keys and the chat template renders tool schemas in mapping order.
  r = json.loads(json.dumps(r, sort_keys=True))
  txt=tok.apply_chat_template(r['prompt'] if 'prompt' in r else r['messages'],tools=r['tools'],tokenize=False)
  ids=tok.apply_chat_template(r['prompt'] if 'prompt' in r else r['messages'],tools=r['tools'],tokenize=True)
  ids=ids['input_ids'] if hasattr(ids,'keys') and 'input_ids' in ids else ids
  if ids and isinstance(ids[0],list):ids=ids[0]
  lens.append(len(ids));assistant_ok=assistant_ok and txt.count('<|im_start|>assistant\n')==sum(m.get('role')=='assistant' for m in (r['prompt'] if 'prompt' in r else r['messages']))
 lens.sort();stat={'rows':len(allrows),'train':len(trn),'validation':len(val),'teacher_kept':len(kept),'scripted_used':len(chosen),'drop_reasons':dict(drop),'token_min':lens[0],'token_median':statistics.median(lens),'token_p95':lens[int(.95*(len(lens)-1))],'token_max':lens[-1],'over_32768':sum(x>32768 for x in lens),'over_40960':sum(x>40960 for x in lens),'assistant_marker':assistant_ok,'subtype_counts':dict(Counter(r['subtype'] for r in allrows)),'source_counts':dict(Counter(r['source'] for r in allrows))}
 (R/'results/sft_export_report.json').write_text(json.dumps(stat,indent=2,sort_keys=True));print(json.dumps(stat,sort_keys=True))
if __name__=='__main__':main()
