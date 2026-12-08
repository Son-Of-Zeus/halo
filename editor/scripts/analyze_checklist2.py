import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from weditor.filters import keep_trace, EDIT_CALLS
ROOT=Path(__file__).resolve().parent.parent

def load(name): return [json.loads(x) for x in open(ROOT/'results/pilot_runs'/name) if x.strip()]
def mean(x):
 x=list(x);return sum(x)/len(x) if x else 0
def pct(x,p):
 x=sorted(x)
 if not x:return 0
 i=min(len(x)-1,int((p/100)*(len(x)-1)+0.999999))
 return x[i]
def before_edit(r):
 n=0
 for c in r.get('env_log',[]):
  if c.get('name') in EDIT_CALLS:return n
  n+=1
 return n

def stats(rows):
 groups=defaultdict(list); reasons=Counter()
 for r in rows:
  ok,rs=keep_trace(r);r['_keep']=ok;r['_reasons']=rs
  for x in rs:reasons[x]+=1
  groups[f"{r.get('category')}/{r.get('subtype')}"].append(r)
 out={}
 for k,v in groups.items():
  out[k]={
   'reward':mean(r.get('reward',0) for r in v),'pass':mean(r.get('reward',0)>=.9 for r in v),'keep':mean(r['_keep'] for r in v),
   'truncated':sum((bool(t.get('truncated')) or t.get('finish_reason')=='length' or int((t.get('usage') or {}).get('completion_tokens',0) or 0)>=8192) for r in v for t in r.get('turns',[])),
   'stops':dict(Counter(r.get('stop_reason') for r in v)),'turns':mean(len(r.get('turns',[])) for r in v),
   'cost':sum(r.get('total_cost_usd',0) for r in v),'before_edit':mean(before_edit(r) for r in v)}
 kept=[r for r in rows if r['_keep']]
 toks=[int((t.get('usage') or {}).get('completion_tokens',0) or 0) for r in kept for t in r.get('turns',[])]
 overall={'n':len(rows),'reward':mean(r.get('reward',0) for r in rows),'pass':mean(r.get('reward',0)>=.9 for r in rows),'keep':mean(r['_keep'] for r in rows),'reasons':dict(reasons),'truncated':sum((bool(t.get('truncated')) or t.get('finish_reason')=='length' or int((t.get('usage') or {}).get('completion_tokens',0) or 0)>=8192) for r in rows for t in r.get('turns',[])),'stops':dict(Counter(r.get('stop_reason') for r in rows)),'turns':mean(len(r.get('turns',[])) for r in rows),'cost':sum(r.get('total_cost_usd',0) for r in rows),'cost_per_episode':mean(r.get('total_cost_usd',0) for r in rows),'before_edit':mean(before_edit(r) for r in rows),'kept_completion_median':median(toks) if toks else 0,'kept_completion_p95':pct(toks,95),'kept_completion_max':max(toks or [0]),'kept_rows_over_4096':sum(any(int((t.get('usage') or {}).get('completion_tokens',0) or 0)>4096 for t in r.get('turns',[])) for r in kept)}
 return out,overall

def main():
 names=['mistral-large-4__checklist.jsonl','mistral-large-4__checklist2-medium.jsonl','mistral-large-4__checklist2-high.jsonl']
 labels=['checklist1','medium','high']
 data=[stats(load(n)) for n in names]
 subtypes=sorted(set().union(*(x[0].keys() for x in data)))
 lines=['subtype\trun\treward\tpass\tkeep\ttruncated_turns\tstops\tmean_turns\tcalls_before_edit\tcost']
 for st in subtypes:
  for lab,(gs,o) in zip(labels,data):
   x=gs.get(st,{'reward':0,'pass':0,'keep':0,'truncated':0,'stops':{},'turns':0,'before_edit':0,'cost':0})
   lines.append('\t'.join([st,lab,f"{x['reward']:.4f}",f"{x['pass']:.3f}",f"{x['keep']:.3f}",str(x['truncated']),json.dumps(x['stops'],sort_keys=True),f"{x['turns']:.2f}",f"{x['before_edit']:.2f}",f"{x['cost']:.5f}"]))
 lines.append('\nOVERALL')
 for lab,(gs,o) in zip(labels,data):lines.append(lab+'\t'+json.dumps(o,sort_keys=True))
 text='\n'.join(lines)+'\n'
 (ROOT/'results/checklist2_comparison.md').write_text(text)
 print(text)
if __name__=='__main__':main()
