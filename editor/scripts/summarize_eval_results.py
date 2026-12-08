import json
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parent.parent
def rows(p):return [json.loads(x) for x in open(p) if x.strip()] if Path(p).exists() else []
def key(r):return r['subtype']
def mean(xs):return sum(xs)/len(xs) if xs else 0
def locate(seed):
 for p in [R/'results/hf_eval/orchestrator-eval'/f'eval_seed{seed}'/'rows.jsonl',R/'results/hf_eval/orchestrator-eval/results'/f'eval_seed{seed}'/'rows.jsonl']:
  if p.exists():return p
 return None
def main():
 seeds={s:rows(locate(s)) for s in [0,1,2] if locate(s)}
 ids=sorted({r['task_id'] for rs in seeds.values() for r in rs})
 combined=[]
 for tid in ids:
  vals=[]
  for s,rs in seeds.items():
   m=next((x for x in rs if x['task_id']==tid),None)
   if m:vals.append((s,m))
  if len(vals)==3:
   base=vals[0][1].copy();rewards=[m['reward'] for _,m in vals];base['reward']=mean(rewards);base['reward_spread']=max(rewards)-min(rewards);base['weights_changed']=mean([m.get('weights_changed') or 0 for _,m in vals]);combined.append(base)
 methods={'base-orchestrator-mean3':combined}
 for s,rs in seeds.items():methods[f'base-seed{s}']=rs
 methods['mistral-large-4-medium']=rows(R/'results/pilot_runs/mistral-large-4__test-mistral-medium.jsonl')
 for x in ['noop','random','probefit64','probefit256','probefit','scripted']:methods[x]=rows(R/f'results/test_baseline_{x}.jsonl')
 subs=sorted({r['subtype'] for rs in methods.values() for r in rs})
 out={}
 for sub in subs:
  out[sub]={}
  for name,rs in methods.items():
   z=[r for r in rs if key(r)==sub];out[sub][name]={'n':len(z),'mean_reward':mean([r.get('reward',0) for r in z]),'pass_rate':mean([r.get('reward',0)>=.9 for r in z]),'weights_changed':mean([r.get('weights_changed') or 0 for r in z]),'reward_spread':mean([r.get('reward_spread',0) for r in z])}
 overall={}
 for name,rs in methods.items():overall[name]={'n':len(rs),'mean_reward':mean([r.get('reward',0) for r in rs]),'pass_rate':mean([r.get('reward',0)>=.9 for r in rs]),'weights_changed':mean([r.get('weights_changed') or 0 for r in rs]),'reward_spread':mean([r.get('reward_spread',0) for r in rs])}
 res={'subtypes':out,'overall':overall,'seeds_present':sorted(seeds)}
 (R/'results/test_eval_comparison.json').write_text(json.dumps(res,indent=2,sort_keys=True));print(json.dumps(res,indent=2,sort_keys=True))
if __name__=='__main__':main()
